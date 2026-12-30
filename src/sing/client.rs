//! Starting, talking to and stopping the Sing worker (`worker.rs`). One worker at a time,
//! shared by every song that needs vocals. A worker that crashes, hangs (a GPU reset) or
//! can't start on the GPU is replaced by one on the CPU, which is remembered.

use std::io::{BufReader, BufWriter};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use anyhow::Context;

use super::proto;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Auto = 0,
    Cpu = 1,
}

impl Device {
    pub fn arg(self) -> &'static str {
        match self {
            Device::Auto => "auto",
            Device::Cpu => "cpu",
        }
    }

    pub fn from_arg(s: &str) -> Option<Device> {
        match s {
            "auto" => Some(Device::Auto),
            "cpu" => Some(Device::Cpu),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ep {
    Cpu,
    DirectMl,
    CoreMl,
}

impl Ep {
    /// The GPU path this platform has, if any.
    pub fn preferred() -> Ep {
        if cfg!(windows) {
            Ep::DirectMl
        } else if cfg!(target_os = "macos") {
            Ep::CoreMl
        } else {
            Ep::Cpu
        }
    }

    pub fn arg(self) -> &'static str {
        match self {
            Ep::Cpu => "cpu",
            Ep::DirectMl => "dml",
            Ep::CoreMl => "coreml",
        }
    }

    pub fn from_arg(s: &str) -> Option<Ep> {
        [Ep::Cpu, Ep::DirectMl, Ep::CoreMl].into_iter().find(|e| e.arg() == s)
    }

    pub fn code(self) -> u32 {
        self as u32
    }
}

/// A running worker.
pub trait Conn: Send {
    fn separate(&mut self, rate: u32, l: &[f32], r: &[f32]) -> anyhow::Result<(Vec<f32>, Vec<f32>)>;
}

type Spawn = Box<dyn FnMut(Ep) -> anyhow::Result<Box<dyn Conn>> + Send>;

pub struct Client {
    spawn: Spawn,
    conn: Option<Box<dyn Conn>>,
    preferred: Ep,
    /// The GPU failed in Auto mode: the CPU from now on until cleared. Saved by `on_fallback`.
    cpu: bool,
    /// Explicit CPU choice by the user: uses CPU without triggering `on_fallback`.
    force_cpu: bool,
    on_fallback: Box<dyn FnMut() + Send>,
}

impl Client {
    pub fn new(spawn: Spawn, preferred: Ep, cpu: bool, on_fallback: Box<dyn FnMut() + Send>) -> Self {
        Self { spawn, conn: None, preferred, cpu: cpu || preferred == Ep::Cpu, force_cpu: false, on_fallback }
    }

    pub fn ep(&self) -> Ep {
        if self.force_cpu || self.cpu { Ep::Cpu } else { self.preferred }
    }

    pub fn set_force_cpu(&mut self, force: bool) {
        self.force_cpu = force;
    }

    pub fn clear_fallback(&mut self) {
        self.cpu = self.preferred == Ep::Cpu;
    }

    pub fn running(&self) -> bool {
        self.conn.is_some()
    }

    /// Stop the worker, giving back all its memory. The next segment starts another.
    pub fn stop(&mut self) {
        self.conn = None;
    }

    fn fall_back(&mut self, e: &anyhow::Error) {
        log::warn!("sing: {} worker failed, using the CPU from now on: {e:#}", self.ep().arg());
        self.cpu = true;
        (self.on_fallback)();
    }

    /// A segment's vocal. A failing GPU worker is replaced by a CPU one; a failing CPU
    /// worker is restarted once. Once `wanted` says no (Sing turned off, the song gone), it
    /// stops trying: a worker killed for that didn't fail.
    pub fn separate(&mut self, rate: u32, l: &[f32], r: &[f32], wanted: &dyn Fn() -> bool) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let mut last = None;
        for _ in 0..3 {
            if !wanted() {
                return Err(last.unwrap_or_else(|| anyhow::anyhow!("sing: cancelled")));
            }
            let ep = self.ep();
            if self.conn.is_none() {
                match (self.spawn)(ep) {
                    Ok(c) => self.conn = Some(c),
                    Err(e) if ep != Ep::Cpu && wanted() => {
                        self.fall_back(&e);
                        last = Some(e);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
            let Some(conn) = self.conn.as_mut() else { continue };
            match conn.separate(rate, l, r) {
                Ok(v) => return Ok(v),
                Err(e) => {
                    self.conn = None;
                    if !wanted() {
                        return Err(e);
                    }
                    if ep != Ep::Cpu {
                        self.fall_back(&e);
                    } else {
                        log::warn!("sing: worker failed: {e:#}");
                    }
                    last = Some(e);
                }
            }
        }
        Err(last.unwrap_or_else(|| anyhow::anyhow!("sing: no worker")))
    }
}

/// The worker process, killed when dropped.
pub struct ChildConn {
    child: Arc<Mutex<Child>>,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl Drop for ChildConn {
    fn drop(&mut self) {
        let mut c = self.child.lock().unwrap_or_else(|e| e.into_inner());
        let _ = c.kill();
        let _ = c.wait();
    }
}

impl ChildConn {
    /// How the worker ended, if it has (it may take a moment after its pipe breaks).
    fn exit(&self) -> String {
        for _ in 0..10 {
            if let Ok(Some(s)) = self.child.lock().unwrap_or_else(|e| e.into_inner()).try_wait() {
                return format!(" ({s})");
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        String::new()
    }
}

impl Conn for ChildConn {
    fn separate(&mut self, rate: u32, l: &[f32], r: &[f32]) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
        let res = proto::write_request(&mut self.stdin, rate, l, r).context("sing: write to the worker").and_then(|()| proto::read_vocal(&mut self.stdout, l.len()).context("sing: read from the worker"));
        res.map_err(|e| {
            let exit = self.exit();
            e.context(format!("sing: the worker stopped{exit}"))
        })
    }
}

/// Workers end with the app, even one that's hung when the app is killed or crashes: each is
/// put in a job that ends its processes once the app's handle to it closes.
#[cfg(windows)]
fn end_with_app(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject};
    // The job's handle, kept open as long as the app runs (0: it couldn't be made).
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let job = *JOB.get_or_init(|| {
        // SAFETY: a new job object, set up with a struct of the size given.
        let made = unsafe {
            CreateJobObjectW(None, windows::core::PCWSTR::null()).and_then(|h| {
                let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(h, JobObjectExtendedLimitInformation, (&raw const info).cast(), size_of_val(&info) as u32).map(|()| h).inspect_err(|_| {
                    let _ = CloseHandle(h);
                })
            })
        };
        match made {
            Ok(h) => h.0 as usize,
            Err(e) => {
                log::warn!("sing: no job object for the worker: {e}");
                0
            }
        }
    });
    if job != 0 {
        // SAFETY: the job's handle (never closed) and the child's, alive as `child` is.
        if let Err(e) = unsafe { AssignProcessToJobObject(HANDLE(job as *mut _), HANDLE(child.as_raw_handle())) } {
            log::warn!("sing: the worker isn't in the app's job: {e}");
        }
    }
}

/// CPU threads for a CPU worker: half the cores, 2 to 4.
pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(2, 4)
}

/// Start a worker on `ep` and wait for it to load its model. `killer` gets its process,
/// for a watchdog to kill a hung one (its pipes then end with an error).
pub fn spawn_child(ep: Ep, m: &super::Model, killer: &Mutex<Option<Arc<Mutex<Child>>>>) -> anyhow::Result<Box<dyn Conn>> {
    let dir = super::dir();
    let runtime = super::install::runtime_dir(&dir);
    let model = super::install::model_path(&dir, m);
    let exe = std::env::current_exe().context("sing: the app's own path")?;
    // The last worker's log is kept, for when it crashed.
    let _ = std::fs::rename(dir.join("worker.log"), dir.join("worker.old.log"));
    let log = std::fs::File::create(dir.join("worker.log")).map(Stdio::from).unwrap_or_else(|_| Stdio::null());
    let mut cmd = Command::new(exe);
    cmd.arg(super::worker::FLAG)
        .arg(&runtime)
        .arg(&model)
        .arg(m.id)
        .arg(ep.arg())
        .arg(threads().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
        cmd.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
    }
    let mut child = cmd.spawn().context("sing: start the worker")?;
    #[cfg(windows)]
    end_with_app(&child);
    let stdin = BufWriter::with_capacity(1 << 20, child.stdin.take().context("sing: worker stdin")?);
    let stdout = BufReader::with_capacity(1 << 20, child.stdout.take().context("sing: worker stdout")?);
    let child = Arc::new(Mutex::new(child));
    *killer.lock().unwrap() = Some(child.clone());
    let mut conn = ChildConn { child, stdin, stdout };
    let got = match proto::read_ready(&mut conn.stdout) {
        Ok(got) => got,
        Err(e) => {
            let exit = conn.exit();
            return Err(anyhow::Error::from(e).context(format!("sing: the {} worker didn't start{exit}", ep.arg())));
        }
    };
    if got != ep.code() {
        anyhow::bail!("sing: the worker started on {got}, not {}", ep.code());
    }
    log::info!("sing: worker running on {} with {}", ep.arg(), m.id);
    Ok(Box::new(conn))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A pretend worker: echoes the input halved, failing after `fail_after` segments.
    struct Fake {
        left: Option<usize>,
    }

    impl Conn for Fake {
        fn separate(&mut self, _rate: u32, l: &[f32], r: &[f32]) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
            if let Some(n) = &mut self.left {
                if *n == 0 {
                    anyhow::bail!("crashed");
                }
                *n -= 1;
            }
            Ok((l.iter().map(|v| v * 0.5).collect(), r.iter().map(|v| v * 0.5).collect()))
        }
    }

    fn client(gpu: Option<Option<usize>>, cpu_fails: bool) -> (Client, Arc<Mutex<Vec<Ep>>>, Arc<AtomicUsize>) {
        let spawned = Arc::new(Mutex::new(Vec::new()));
        let fallbacks = Arc::new(AtomicUsize::new(0));
        let s = spawned.clone();
        let spawn: Spawn = Box::new(move |ep| {
            s.lock().unwrap().push(ep);
            match (ep, gpu) {
                (Ep::Cpu, _) if cpu_fails => anyhow::bail!("no CPU either"),
                (Ep::Cpu, _) => Ok(Box::new(Fake { left: None }) as Box<dyn Conn>),
                (_, None) => anyhow::bail!("DirectML: no device"),
                (_, Some(left)) => Ok(Box::new(Fake { left })),
            }
        });
        let f = fallbacks.clone();
        (Client::new(spawn, Ep::DirectMl, false, Box::new(move || _ = f.fetch_add(1, Ordering::Relaxed))), spawned, fallbacks)
    }

    #[test]
    fn a_working_gpu_worker_is_kept() {
        let (mut c, spawned, fallbacks) = client(Some(None), false);
        for _ in 0..3 {
            assert_eq!(c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap(), (vec![0.5], vec![1.0]));
        }
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl]);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 0);
        // Stopped (Sing off, idle): the next segment starts it again.
        c.stop();
        assert!(!c.running());
        c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap();
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl, Ep::DirectMl]);
    }

    #[test]
    fn a_gpu_that_wont_start_falls_back_to_the_cpu() {
        let (mut c, spawned, fallbacks) = client(None, false);
        assert_eq!(c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap(), (vec![0.5], vec![1.0]));
        assert_eq!(c.ep(), Ep::Cpu);
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl, Ep::Cpu]);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 1);
        // And stays there after a stop.
        c.stop();
        c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap();
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl, Ep::Cpu, Ep::Cpu]);
    }

    #[test]
    fn a_gpu_worker_crashing_mid_song_is_replaced_on_the_cpu() {
        let (mut c, spawned, fallbacks) = client(Some(Some(2)), false);
        for _ in 0..5 {
            // No segment is lost to the crash.
            assert_eq!(c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap(), (vec![0.5], vec![1.0]));
        }
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl, Ep::Cpu]);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_worker_stopped_because_it_isnt_wanted_is_no_failure() {
        // Its pipe breaks as Sing is turned off: no CPU fallback, no retry.
        let (mut c, spawned, fallbacks) = client(Some(Some(0)), false);
        let wanted = std::sync::atomic::AtomicBool::new(true);
        // Wanted as it starts, no longer once the segment failed.
        let res = c.separate(48_000, &[1.0], &[2.0], &|| wanted.swap(false, Ordering::Relaxed));
        assert!(res.is_err());
        assert_eq!(c.ep(), Ep::DirectMl);
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl]);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 0);
        // Not wanted from the start: nothing is started.
        let (mut c, spawned, _) = client(Some(None), false);
        assert!(c.separate(48_000, &[1.0], &[2.0], &|| false).is_err());
        assert!(spawned.lock().unwrap().is_empty());
    }

    #[test]
    fn a_remembered_fallback_starts_on_the_cpu() {
        let s = Arc::new(Mutex::new(Vec::new()));
        let s2 = s.clone();
        let spawn: Spawn = Box::new(move |ep| {
            s2.lock().unwrap().push(ep);
            Ok(Box::new(Fake { left: None }) as Box<dyn Conn>)
        });
        let mut c = Client::new(spawn, Ep::DirectMl, true, Box::new(|| {}));
        c.separate(44_100, &[0.0], &[0.0], &|| true).unwrap();
        assert_eq!(*s.lock().unwrap(), [Ep::Cpu]);
    }

    #[test]
    fn nothing_working_is_an_error_not_a_loop() {
        let (mut c, spawned, _) = client(None, true);
        assert!(c.separate(48_000, &[1.0], &[2.0], &|| true).is_err());
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl, Ep::Cpu]);
    }

    #[test]
    fn explicit_cpu_preference_never_triggers_fallback_and_auto_restores_gpu() {
        let (mut c, spawned, fallbacks) = client(Some(None), false);
        c.set_force_cpu(true);
        assert_eq!(c.ep(), Ep::Cpu);
        c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap();
        assert_eq!(*spawned.lock().unwrap(), [Ep::Cpu]);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 0);

        // Even a failing explicit CPU worker does not set fallback.
        let (mut c_fail, spawned_fail, fallbacks_fail) = client(Some(None), true);
        c_fail.set_force_cpu(true);
        assert!(c_fail.separate(48_000, &[1.0], &[2.0], &|| true).is_err());
        assert_eq!(*spawned_fail.lock().unwrap(), [Ep::Cpu]);
        assert_eq!(fallbacks_fail.load(Ordering::Relaxed), 0);

        // Switching back to Auto restores the preferred GPU EP.
        c.stop();
        c.set_force_cpu(false);
        assert_eq!(c.ep(), Ep::DirectMl);
        c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap();
        assert_eq!(*spawned.lock().unwrap(), [Ep::Cpu, Ep::DirectMl]);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn auto_mode_still_falls_back_on_gpu_crash_and_recovers_when_cleared() {
        let gpu_works = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let gw = gpu_works.clone();
        let spawned = Arc::new(Mutex::new(Vec::new()));
        let s = spawned.clone();
        let fallbacks = Arc::new(AtomicUsize::new(0));
        let f = fallbacks.clone();
        let spawn: Spawn = Box::new(move |ep| {
            s.lock().unwrap().push(ep);
            if ep != Ep::Cpu && !gw.load(Ordering::Relaxed) {
                anyhow::bail!("GPU crashed");
            }
            Ok(Box::new(Fake { left: None }) as Box<dyn Conn>)
        });
        let mut c = Client::new(spawn, Ep::DirectMl, false, Box::new(move || _ = f.fetch_add(1, Ordering::Relaxed)));

        // GPU failure in Auto triggers on_fallback.
        c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap();
        assert_eq!(c.ep(), Ep::Cpu);
        assert_eq!(fallbacks.load(Ordering::Relaxed), 1);

        // Explicit Cpu keeps fallback intact if not cleared, while Auto + clear_fallback restores GPU.
        c.stop();
        c.set_force_cpu(true);
        c.set_force_cpu(false);
        assert_eq!(c.ep(), Ep::Cpu);

        gpu_works.store(true, Ordering::Relaxed);
        c.clear_fallback();
        assert_eq!(c.ep(), Ep::DirectMl);
        c.separate(48_000, &[1.0], &[2.0], &|| true).unwrap();
        assert_eq!(*spawned.lock().unwrap(), [Ep::DirectMl, Ep::Cpu, Ep::DirectMl]);
    }
}
