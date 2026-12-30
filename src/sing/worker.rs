//! The Sing worker: `ytm-rs --sing-worker <runtime dir> <model file> <model id> <ep> <threads>`.
//! A child process of the app's own binary, so ONNX Runtime (and DirectML, and the model's
//! memory) is only ever loaded here, and all of it goes back to the system when the app
//! stops it. It reads segments from stdin and writes their vocals to stdout (`proto`).

use std::ffi::OsString;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, anyhow, bail};
use ort::session::Session;
use ort::value::TensorRef;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use super::client::Ep;
use super::{MODEL_RATE, Model, proto};

pub const FLAG: &str = "--sing-worker";

/// Run the worker if the app was started as one. Never returns then.
pub fn run_if_asked() {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.first().is_none_or(|a| a != FLAG) {
        return;
    }
    let code = match main(&args[1..]) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("sing worker: {e:#}");
            let _ = proto::write_failed(&mut std::io::stdout().lock(), &format!("{e:#}"));
            1
        }
    };
    std::process::exit(code);
}

fn main(args: &[OsString]) -> anyhow::Result<()> {
    let [runtime, model_file, model_id, ep, threads] = args else { bail!("usage: {FLAG} <runtime> <model> <id> <ep> <threads>") };
    let runtime = PathBuf::from(runtime);
    let model = super::model(&model_id.to_string_lossy()).ok_or_else(|| anyhow!("unknown model {model_id:?}"))?;
    let ep = Ep::from_arg(&ep.to_string_lossy()).ok_or_else(|| anyhow!("unknown ep {ep:?}"))?;
    let threads: usize = threads.to_string_lossy().parse().unwrap_or(2);
    lower_priority();
    end_with_app();

    let mut sep = Mdx::load(&runtime, Path::new(model_file), model, ep, threads)?;
    let mut out = BufWriter::with_capacity(1 << 20, std::io::stdout().lock());
    proto::write_ready(&mut out, ep.code())?;
    let mut input = BufReader::with_capacity(1 << 20, std::io::stdin().lock());
    while let Some((rate, l, r)) = proto::read_request(&mut input)? {
        match separate(&mut sep, rate, &l, &r) {
            Ok((vl, vr)) => proto::write_vocal(&mut out, vl, vr)?,
            // Unrecoverable for this session (DirectML's device lost, say): the app
            // starts another worker, on the CPU if this one was on the GPU.
            Err(e) => bail!(e),
        }
    }
    Ok(())
}

/// Nice the worker on Linux and macOS (on Windows the app starts it below normal).
fn lower_priority() {
    #[cfg(unix)]
    // SAFETY: setpriority on this process only.
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
}

/// A worker hung in the model (a GPU reset, say) ends when the app does, even one killed or
/// crashed: its stdin closing only ends a worker waiting for a segment. On Windows the
/// app's job object does this.
fn end_with_app() {
    #[cfg(unix)]
    {
        let parent = std::os::unix::process::parent_id();
        let _ = std::thread::Builder::new().name("sing-parent".into()).spawn(move || {
            while std::os::unix::process::parent_id() == parent {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            // SAFETY: ends this process at once, running nothing else.
            unsafe { libc::_exit(1) };
        });
    }
}

/// One segment at the song's `rate` in, its vocal at the same rate out.
fn separate<'a>(sep: &'a mut Mdx, rate: u32, l: &[f32], r: &[f32]) -> anyhow::Result<(&'a [f32], &'a [f32])> {
    let n = l.len();
    if n == 0 {
        return Ok((&[], &[]));
    }
    let seg = sep.seg_len();
    if rate == MODEL_RATE {
        sep.scratch.ml.clear();
        sep.scratch.ml.extend_from_slice(l);
        sep.scratch.mr.clear();
        sep.scratch.mr.extend_from_slice(r);
    } else {
        sep.ensure_resamplers(rate)?;
        let resamplers = sep.resampler.as_mut().expect("resampler initialized");
        Resamplers::resample_with(&mut resamplers.to_model, &mut resamplers.buf, (l, r), (rate, MODEL_RATE), (&mut sep.scratch.ml, &mut sep.scratch.mr))?;
    }
    sep.scratch.ml.resize(seg, 0.0);
    sep.scratch.mr.resize(seg, 0.0);
    sep.run()?;
    if rate != MODEL_RATE {
        // Only what the segment had, back at its rate.
        let used = ((n as u64 * MODEL_RATE as u64).div_ceil(rate as u64) as usize + 64).min(seg);
        let resamplers = sep.resampler.as_mut().expect("resampler initialized");
        Resamplers::resample_with(
            &mut resamplers.from_model,
            &mut resamplers.buf,
            (&sep.scratch.vl[..used], &sep.scratch.vr[..used]),
            (MODEL_RATE, rate),
            (&mut sep.scratch.ml, &mut sep.scratch.mr),
        )?;
        std::mem::swap(&mut sep.scratch.vl, &mut sep.scratch.ml);
        std::mem::swap(&mut sep.scratch.vr, &mut sep.scratch.mr);
    }
    sep.scratch.vl.resize(n, 0.0);
    sep.scratch.vr.resize(n, 0.0);
    Ok((&sep.scratch.vl, &sep.scratch.vr))
}

#[derive(Default)]
struct ResampleBuf {
    inter_in: Vec<f32>,
    inter_out: Vec<f32>,
}

/// Cached bidirectional FFT resamplers for one song sample rate so consecutive segments do
/// not rebuild sinc tables, FFT plans, or interleaved scratch buffers.
struct Resamplers {
    rate: u32,
    to_model: rubato::Fft<f32>,
    from_model: rubato::Fft<f32>,
    buf: ResampleBuf,
}

impl Resamplers {
    fn new(rate: u32) -> anyhow::Result<Self> {
        let to_model = rubato::Fft::<f32>::new(rate as usize, MODEL_RATE as usize, 1024, 2, rubato::FixedSync::Both)?;
        let from_model = rubato::Fft::<f32>::new(MODEL_RATE as usize, rate as usize, 1024, 2, rubato::FixedSync::Both)?;
        Ok(Self { rate, to_model, from_model, buf: ResampleBuf::default() })
    }

    fn resample_with(fft: &mut rubato::Fft<f32>, buf: &mut ResampleBuf, src: (&[f32], &[f32]), rates: (u32, u32), dst: (&mut Vec<f32>, &mut Vec<f32>)) -> anyhow::Result<()> {
        use rubato::Resampler;
        let (l, r) = src;
        let (from, to) = rates;
        let (out_l, out_r) = dst;
        let frames = l.len();
        buf.inter_in.clear();
        buf.inter_in.reserve(frames * 2);
        for (&a, &b) in l.iter().zip(r) {
            buf.inter_in.push(a);
            buf.inter_in.push(b);
        }
        let needed_frames = fft.process_all_needed_output_len(frames);
        buf.inter_out.resize(needed_frames * 2, 0.0);
        // `process_all_into_buffer` keeps internal overlap state unless reset explicitly.
        fft.reset();
        let input = rubato::audioadapter_buffers::direct::InterleavedSlice::new(&buf.inter_in, 2, frames)?;
        let mut output = rubato::audioadapter_buffers::direct::InterleavedSlice::new_mut(&mut buf.inter_out, 2, needed_frames)?;
        let (_, produced) = fft.process_all_into_buffer(&input, &mut output, frames, None)?;
        // Clamp to the exact target frame count: `process_all` can round up by one frame, and
        // reusing `inter_out` must never read stale samples past `produced`.
        let target_frames = (frames as u64 * to as u64).div_ceil(from as u64) as usize;
        let valid = &buf.inter_out[..produced.min(target_frames) * 2];
        out_l.clear();
        out_r.clear();
        out_l.reserve(valid.len() / 2);
        out_r.reserve(valid.len() / 2);
        for &[l_s, r_s] in valid.as_chunks::<2>().0 {
            out_l.push(l_s);
            out_r.push(r_s);
        }
        Ok(())
    }
}

/// Stereo from `from` to `to` Hz, delay-compensated (rubato's `process_all`).
#[cfg(test)]
pub fn resample(l: &[f32], r: &[f32], from: u32, to: u32) -> anyhow::Result<(Vec<f32>, Vec<f32>)> {
    let mut fft = rubato::Fft::<f32>::new(from as usize, to as usize, 1024, 2, rubato::FixedSync::Both)?;
    let mut buf = ResampleBuf::default();
    let mut out_l = Vec::new();
    let mut out_r = Vec::new();
    Resamplers::resample_with(&mut fft, &mut buf, (l, r), (from, to), (&mut out_l, &mut out_r))?;
    Ok((out_l, out_r))
}

/// Reusable flat STFT, tensor, ISTFT, and segment buffers sized once for the active model so
/// inference segments do not allocate on the heap.
struct MdxScratch {
    stft_specs: Vec<Complex32>,
    tensor_buf: Vec<f32>,
    pad_buf: Vec<f32>,
    fft_in: Vec<f32>,
    fft_out: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    ifft_in: Vec<Complex32>,
    ifft_out: Vec<f32>,
    ifft_scratch: Vec<Complex32>,
    ola_y: Vec<f32>,
    ola_wss: Vec<f32>,
    ml: Vec<f32>,
    mr: Vec<f32>,
    vl: Vec<f32>,
    vr: Vec<f32>,
}

impl MdxScratch {
    fn new(m: &Model, fwd: &dyn RealToComplex<f32>, inv: &dyn ComplexToReal<f32>) -> Self {
        let (df, dt, n_fft, seg) = (m.dim_f, m.dim_t, m.n_fft, m.seg_len());
        let pad = n_fft / 2;
        Self {
            stft_specs: vec![Complex32::new(0.0, 0.0); 2 * dt * df],
            tensor_buf: vec![0.0; 4 * df * dt],
            pad_buf: vec![0.0; seg + 2 * pad],
            fft_in: fwd.make_input_vec(),
            fft_out: fwd.make_output_vec(),
            fft_scratch: fwd.make_scratch_vec(),
            ifft_in: inv.make_input_vec(),
            ifft_out: inv.make_output_vec(),
            ifft_scratch: inv.make_scratch_vec(),
            ola_y: vec![0.0; seg + 2 * pad + n_fft],
            ola_wss: vec![0.0; seg + 2 * pad + n_fft],
            ml: Vec::with_capacity(seg),
            mr: Vec::with_capacity(seg),
            vl: Vec::with_capacity(seg),
            vr: Vec::with_capacity(seg),
        }
    }

    /// Spectrogram of one channel into `stft_specs`, cut to dim_f bins, bins 0..3 zeroed.
    fn stft_channel(&mut self, fwd: &dyn RealToComplex<f32>, win: &[f32], m: &Model, channel: usize) {
        let x = if channel == 0 { &self.ml } else { &self.mr };
        if x.is_empty() {
            return;
        }
        let (n_fft, hop, df, dt) = (m.n_fft, super::HOP, m.dim_f, m.dim_t);
        let pad = n_fft / 2;
        let l = x.len() as i64;
        self.pad_buf.resize(x.len() + 2 * pad, 0.0);
        for (i, dst) in self.pad_buf.iter_mut().enumerate() {
            let j = i as i64 - pad as i64;
            let j = if j < 0 { -j } else if j >= l { 2 * (l - 1) - j } else { j };
            *dst = x[j.clamp(0, l - 1) as usize];
        }
        let ch_base = channel * dt * df;
        for t in 0..dt {
            let o = t * hop;
            for (i, f) in self.fft_in.iter_mut().enumerate() {
                *f = self.pad_buf[o + i] * win[i];
            }
            let _ = fwd.process_with_scratch(&mut self.fft_in, &mut self.fft_out, &mut self.fft_scratch);
            let dst = &mut self.stft_specs[ch_base + t * df..ch_base + (t + 1) * df];
            dst.copy_from_slice(&self.fft_out[..df]);
            for v in dst.iter_mut().take(3) {
                *v = Complex32::new(0.0, 0.0);
            }
        }
    }

    fn istft_channel(&mut self, inv: &dyn ComplexToReal<f32>, win: &[f32], m: &Model, channel: usize, y: &[f32], len: usize) {
        let (n_fft, hop, df, dt) = (m.n_fft, super::HOP, m.dim_f, m.dim_t);
        let pad = n_fft / 2;
        let ola_len = len + 2 * pad + n_fft;
        self.ola_y.resize(ola_len, 0.0);
        self.ola_y.fill(0.0);
        self.ola_wss.resize(ola_len, 0.0);
        self.ola_wss.fill(0.0);
        let scale = 1.0 / n_fft as f32;
        let ch_base = channel * dt * df;
        let comp = m.compensate;
        for t in 0..dt {
            self.ifft_in.fill(Complex32::new(0.0, 0.0));
            for f in 0..df {
                let p = Complex32::new(y[((2 * channel) * df + f) * dt + t], y[((2 * channel + 1) * df + f) * dt + t]) * comp;
                // Karaoke models give the instrumental (with backing vocals): the lead vocal
                // is the input spectrum minus it.
                self.ifft_in[f] = if m.primary_vocals { p } else { self.stft_specs[ch_base + t * df + f] - p };
            }
            self.ifft_in[0].im = 0.0;
            let _ = inv.process_with_scratch(&mut self.ifft_in, &mut self.ifft_out, &mut self.ifft_scratch);
            let o = t * hop;
            for i in 0..n_fft {
                self.ola_y[o + i] += self.ifft_out[i] * scale * win[i];
                self.ola_wss[o + i] += win[i] * win[i];
            }
        }
        let dst = if channel == 0 { &mut self.vl } else { &mut self.vr };
        dst.clear();
        dst.extend((0..len).map(|i| self.ola_y[i + pad] / self.ola_wss[i + pad].max(1e-8)));
    }
}

/// MDX-Net: the STFT is outside the graph. Input and output `[1, 4, dim_f, dim_t]` with
/// channels (L re, L im, R re, R im), periodic Hann, hop 1024, centered (reflect pad).
struct Mdx {
    s: Session,
    m: &'static Model,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    win: Vec<f32>,
    inp: String,
    out: String,
    scratch: MdxScratch,
    resampler: Option<Resamplers>,
}

impl Mdx {
    fn load(runtime: &Path, model_file: &Path, m: &'static Model, ep: Ep, threads: usize) -> anyhow::Result<Self> {
        let lib = runtime.join(super::install::RUNTIME_LIB);
        if ep == Ep::DirectMl {
            ort::util::preload_dylib(runtime.join("DirectML.dll")).map_err(|e| anyhow!("{e}")).context("load DirectML.dll")?;
        }
        // Telemetry isn't needed in a local worker process.
        let env = ort::init_from(&lib)
            .map_err(|e| anyhow!("load {}: {e}", lib.display()))?
            .with_name("ytm-rs-sing")
            .with_telemetry(false)
            .build()
            .map_err(|e| anyhow!("{e}"))?;
        let e = |e: ort::Error<ort::session::builder::SessionBuilder>| anyhow!("{e}");
        let mut b = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(e)?
            .with_dimension_override("batch_size", 1)
            .map_err(e)?;
        b = match ep {
            #[cfg(windows)]
            Ep::DirectMl => b
                // DirectML EP requires memory pattern disabled (its D3D12 allocator doesn't
                // use ORT's linear CPU memory-pattern planner). Disable the fallback CPU arena,
                // prepacking, and thread spinning, and place constant initializers on the
                // device allocator so weights aren't duplicated in CPU memory. Do not pass
                // unsupported arena prefixes like "dml:0" to `enable_memory_arena_shrinkage`.
                .with_memory_pattern(false)
                .map_err(e)?
                .with_parallel_execution(false)
                .map_err(e)?
                .with_intra_threads(1)
                .map_err(e)?
                .with_inter_threads(1)
                .map_err(e)?
                .with_intra_op_spinning(false)
                .map_err(e)?
                .with_inter_op_spinning(false)
                .map_err(e)?
                .with_prepacking(false)
                .map_err(e)?
                .with_device_allocated_initializers()
                .map_err(e)?
                .with_execution_providers([ort::ep::DirectML::default().build().error_on_failure(), ort::ep::CPU::default().with_arena_allocator(false).build()])
                .map_err(e)?,
            #[cfg(target_os = "macos")]
            Ep::CoreMl => b
                .with_intra_threads(threads)
                .map_err(e)?
                .with_inter_threads(1)
                .map_err(e)?
                .with_parallel_execution(false)
                .map_err(e)?
                .with_intra_op_spinning(false)
                .map_err(e)?
                .with_inter_op_spinning(false)
                .map_err(e)?
                .with_execution_providers([ort::ep::CoreML::default().build().error_on_failure()])
                .map_err(e)?,
            _ => b
                .with_intra_threads(threads)
                .map_err(e)?
                .with_inter_threads(1)
                .map_err(e)?
                .with_parallel_execution(false)
                .map_err(e)?
                .with_intra_op_spinning(false)
                .map_err(e)?
                .with_inter_op_spinning(false)
                .map_err(e)?
                .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(false).build()])
                .map_err(e)?,
        };
        let s = b.commit_from_file(model_file).map_err(|e| anyhow!("{e}"))?;
        let inp = s.inputs().first().ok_or_else(|| anyhow!("model without inputs"))?.name().to_string();
        let out = s.outputs().first().ok_or_else(|| anyhow!("model without outputs"))?.name().to_string();
        let mut p = RealFftPlanner::<f32>::new();
        let n = m.n_fft;
        let fwd = p.plan_fft_forward(n);
        let inv = p.plan_fft_inverse(n);
        let win = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
        let scratch = MdxScratch::new(m, &*fwd, &*inv);
        Ok(Self { fwd, inv, s, m, win, inp, out, scratch, resampler: None })
    }

    fn seg_len(&self) -> usize {
        self.m.seg_len()
    }

    fn ensure_resamplers(&mut self, rate: u32) -> anyhow::Result<()> {
        if self.resampler.as_ref().is_none_or(|r| r.rate != rate) {
            self.resampler = Some(Resamplers::new(rate)?);
        }
        Ok(())
    }

    fn run(&mut self) -> anyhow::Result<()> {
        let Self { s, m, fwd, inv, win, inp, out, scratch, .. } = self;
        let (df, dt) = (m.dim_f, m.dim_t);
        let len = scratch.ml.len();
        scratch.stft_channel(&**fwd, win, m, 0);
        scratch.stft_channel(&**fwd, win, m, 1);
        for c in 0..2 {
            let ch_base = c * dt * df;
            for t in 0..dt {
                let frame = &scratch.stft_specs[ch_base + t * df..ch_base + (t + 1) * df];
                for (f, v) in frame.iter().enumerate() {
                    scratch.tensor_buf[((2 * c) * df + f) * dt + t] = v.re;
                    scratch.tensor_buf[((2 * c + 1) * df + f) * dt + t] = v.im;
                }
            }
        }
        let tensor = TensorRef::from_array_view(([1usize, 4, df, dt], scratch.tensor_buf.as_slice())).map_err(|e| anyhow!("{e}"))?;
        let outs = s.run(ort::inputs![inp.as_str() => tensor]).map_err(|e| anyhow!("{e}"))?;
        let (_, y) = outs[out.as_str()].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        if y.len() != 4 * df * dt {
            bail!("model output of {} values, not {}", y.len(), 4 * df * dt);
        }
        scratch.istft_channel(&**inv, win, m, 0, y, len);
        scratch.istft_channel(&**inv, win, m, 1, y, len);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Resampling there and back keeps a segment where it was: no lag the vocal would then
    /// carry against the song.
    #[test]
    fn resampling_keeps_the_timing() {
        let n = 48_000;
        let tone: Vec<f32> = (0..n).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / 48_000.0).sin() * 0.5).collect();
        let (l, r) = resample(&tone, &tone, 48_000, MODEL_RATE).unwrap();
        assert_eq!(l.len(), 44_100);
        assert_eq!(l, r);
        let (back, _) = resample(&l, &r, MODEL_RATE, 48_000).unwrap();
        assert_eq!(back.len(), n);
        // Best lag within ±20 samples is 0.
        let err = |lag: i64| -> f32 { (1000..n - 1000).map(|i| (back[i] - tone[(i as i64 + lag) as usize]).abs()).sum() };
        let best = (-20..=20).min_by(|a, b| err(*a).total_cmp(&err(*b))).unwrap();
        assert_eq!(best, 0);
        assert!(err(0) / ((n - 2000) as f32) < 1e-3, "{}", err(0));
    }

    #[test]
    fn cached_resamplers_match_fresh_resample_across_calls() {
        let mut resamplers = Resamplers::new(48_000).unwrap();
        let mut ml = Vec::new();
        let mut mr = Vec::new();
        let mut vl = Vec::new();
        let mut vr = Vec::new();

        // Exercise consecutive calls with varying segment lengths (including a shorter tail) so
        // internal FFT state reset and output slice clamping are tested directly.
        for &(frames, freq_l, freq_r) in &[(48_000usize, 440.0f32, 660.0f32), (12_345, 330.0, 550.0), (48_000, 880.0, 220.0)] {
            let l: Vec<f32> = (0..frames).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * freq_l / 48_000.0).sin() * 0.4).collect();
            let r: Vec<f32> = (0..frames).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * freq_r / 48_000.0).cos() * 0.4).collect();

            Resamplers::resample_with(&mut resamplers.to_model, &mut resamplers.buf, (&l, &r), (48_000, MODEL_RATE), (&mut ml, &mut mr)).unwrap();
            let (exp_ml, exp_mr) = resample(&l, &r, 48_000, MODEL_RATE).unwrap();
            assert_eq!(ml.len(), exp_ml.len());
            assert_eq!(mr.len(), exp_mr.len());
            assert!(ml.iter().zip(&exp_ml).all(|(a, b)| (a - b).abs() < 1e-6));
            assert!(mr.iter().zip(&exp_mr).all(|(a, b)| (a - b).abs() < 1e-6));

            Resamplers::resample_with(&mut resamplers.from_model, &mut resamplers.buf, (&ml, &mr), (MODEL_RATE, 48_000), (&mut vl, &mut vr)).unwrap();
            let (exp_vl, exp_vr) = resample(&exp_ml, &exp_mr, MODEL_RATE, 48_000).unwrap();
            assert_eq!(vl.len(), exp_vl.len());
            assert_eq!(vr.len(), exp_vr.len());
            assert!(vl.iter().zip(&exp_vl).all(|(a, b)| (a - b).abs() < 1e-6));
            assert!(vr.iter().zip(&exp_vr).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }

    #[test]
    fn flat_stft_istft_scratch_round_trips_across_calls() {
        let m = &super::super::MODELS[1];
        let mut planner = RealFftPlanner::<f32>::new();
        let fwd = planner.plan_fft_forward(m.n_fft);
        let inv = planner.plan_fft_inverse(m.n_fft);
        let win: Vec<f32> = (0..m.n_fft).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / m.n_fft as f32).cos()).collect();
        let mut scratch = MdxScratch::new(m, &*fwd, &*inv);
        let seg = m.seg_len();
        let (df, dt) = (m.dim_f, m.dim_t);

        let pad = m.n_fft / 2;
        for &(freq_l, freq_r, amp) in &[(440.0f32, 880.0f32, 0.5f32), (0.0, 0.0, 0.0), (660.0, 330.0, 0.25)] {
            scratch.ml.clear();
            scratch.mr.clear();
            scratch.ml.extend((0..seg).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * freq_l / MODEL_RATE as f32).sin() * amp));
            scratch.mr.extend((0..seg).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * freq_r / MODEL_RATE as f32).sin() * amp));

            scratch.stft_channel(&*fwd, &win, m, 0);
            scratch.stft_channel(&*fwd, &win, m, 1);

            for c in 0..2 {
                let ch_base = c * dt * df;
                for t in 0..dt {
                    let frame = &scratch.stft_specs[ch_base + t * df..ch_base + (t + 1) * df];
                    for (f, v) in frame.iter().enumerate() {
                        scratch.tensor_buf[((2 * c) * df + f) * dt + t] = v.re / m.compensate;
                        scratch.tensor_buf[((2 * c + 1) * df + f) * dt + t] = v.im / m.compensate;
                    }
                }
            }
            let y = scratch.tensor_buf.clone();
            scratch.istft_channel(&*inv, &win, m, 0, &y, seg);
            scratch.istft_channel(&*inv, &win, m, 1, &y, seg);

            assert_eq!(scratch.vl.len(), seg);
            assert_eq!(scratch.vr.len(), seg);
            if amp == 0.0 {
                assert!(scratch.vl.iter().all(|&v| v == 0.0));
                assert!(scratch.vr.iter().all(|&v| v == 0.0));
            } else {
                // Compare against an independent un-flattened reference STFT -> ISTFT.
                let ref_round_trip = |x: &[f32]| -> Vec<f32> {
                    let l = x.len() as i64;
                    let p: Vec<f32> = (0..x.len() + 2 * pad)
                        .map(|i| {
                            let j = i as i64 - pad as i64;
                            let j = if j < 0 { -j } else if j >= l { 2 * (l - 1) - j } else { j };
                            x[j.clamp(0, l - 1) as usize]
                        })
                        .collect();
                    let mut frame = fwd.make_input_vec();
                    let mut spec = fwd.make_output_vec();
                    let frames: Vec<Vec<Complex32>> = (0..dt)
                        .map(|t| {
                            let o = t * super::super::HOP;
                            for (i, f) in frame.iter_mut().enumerate() {
                                *f = p[o + i] * win[i];
                            }
                            let _ = fwd.process(&mut frame, &mut spec);
                            let mut s = spec[..df].to_vec();
                            for v in s.iter_mut().take(3) {
                                *v = Complex32::new(0.0, 0.0);
                            }
                            s
                        })
                        .collect();
                    let mut y_ola = vec![0f32; seg + 2 * pad + m.n_fft];
                    let mut wss = vec![0f32; y_ola.len()];
                    let mut ispec = inv.make_input_vec();
                    let mut iout = inv.make_output_vec();
                    let scale = 1.0 / m.n_fft as f32;
                    for (t, f) in frames.iter().enumerate() {
                        ispec.fill(Complex32::new(0.0, 0.0));
                        ispec[..df].copy_from_slice(f);
                        ispec[0].im = 0.0;
                        let _ = inv.process(&mut ispec, &mut iout);
                        let o = t * super::super::HOP;
                        for i in 0..m.n_fft {
                            y_ola[o + i] += iout[i] * scale * win[i];
                            wss[o + i] += win[i] * win[i];
                        }
                    }
                    (0..seg).map(|i| y_ola[i + pad] / wss[i + pad].max(1e-8)).collect()
                };
                let ref_l = ref_round_trip(&scratch.ml);
                let ref_r = ref_round_trip(&scratch.mr);
                let ref_diff_l = scratch.vl.iter().zip(&ref_l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let ref_diff_r = scratch.vr.iter().zip(&ref_r).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(ref_diff_l < 1e-6, "left scratch differs from reference by {ref_diff_l}");
                assert!(ref_diff_r < 1e-6, "right scratch differs from reference by {ref_diff_r}");

                // Interior samples reconstruct within STFT/ISTFT f32 precision.
                let interior_err_l = scratch.vl[m.n_fft..seg - m.n_fft].iter().zip(&scratch.ml[m.n_fft..seg - m.n_fft]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let interior_err_r = scratch.vr[m.n_fft..seg - m.n_fft].iter().zip(&scratch.mr[m.n_fft..seg - m.n_fft]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(interior_err_l < 1e-3, "left interior round-trip error {interior_err_l}");
                assert!(interior_err_r < 1e-3, "right interior round-trip error {interior_err_r}");
                let full_err_l = scratch.vl.iter().zip(&scratch.ml).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let full_err_r = scratch.vr.iter().zip(&scratch.mr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(full_err_l < 0.02, "left full round-trip error {full_err_l}");
                assert!(full_err_r < 0.02, "right full round-trip error {full_err_r}");
            }
        }
    }
}
