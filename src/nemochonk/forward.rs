//! NemoChonk forward, mirroring llama.cpp PR #35028 `src/models/nemochonk.cpp`. Trace names are its callback names
//! (`STRATA_DS_DUMP=dir` writes `l_out-N.f32` and friends in llama.cpp's layout, so they diff against
//! `llama-eval-callback` dumps). The pass is layer-major over a chunk of tokens: a weight row is read once for all of
//! them, and a routed expert once for every token that picked it.
//! Prompt chunks can offload projections, experts, recurrent state and sparse attention.
//! `forward_dev` runs one decode token with the streams on the GPU. The K/V and indexer caches
//! are f32 values rounded to f16, like llama.cpp's f16 cache.
use super::{HOUSEHOLDER, NemoConfig, RELU_CLAMP};
use crate::deepseek::mat::{Mat, matvec_rows, matvec_rows_many};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::hy4::forward::{sigmoid, silu};
use anyhow::Result;
use half::f16;
use rayon::prelude::*;

mod mtp;

/// Weights of one residual-stream read and write.
struct Hc {
    read: Vec<f32>,
    write: Vec<f32>,
    /// `mix[out * 3 + in]`.
    mix: Vec<f32>,
}

enum Mixer<'a> {
    Gdp { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, gate: Mat<'a>, alpha: Mat<'a>, beta: Mat<'a>,
          /// `conv[channel * 4 + tap]`.
          conv: Vec<f32>, a: Vec<f32>, dt_b: Vec<f32>, norm: Vec<f32> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>,
           idx_k: Mat<'a>, idx_q: Mat<'a>, idx_w: Mat<'a>,
           q_norm: (Vec<f32>, Vec<f32>), k_norm: (Vec<f32>, Vec<f32>) },
}

enum Ffn<'a> {
    Dense { up: Mat<'a>, down: Mat<'a> },
    Moe { read_route: Vec<f32>, pre_norm: Vec<f32>, gate_inp: Mat<'a>, bias: Vec<f32>, lat_down: Mat<'a>, lat_up: Mat<'a>,
          routed_norm: Vec<f32>, up_exps: Mat<'a>, down_exps: Mat<'a>, up_sh: Mat<'a>, down_sh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    hc_attn: Hc,
    mixer: Mixer<'a>,
    /// FFN norm and stream weights; None on a layer without an FFN.
    ffn: Option<(Vec<f32>, Hc, Ffn<'a>)>,
}

/// Recurrent state of one layer: the last three inputs of the conv, and the delta-net state per head.
#[derive(Default, Clone)]
struct Rec {
    conv: Vec<f32>,
    state: Vec<f32>,
}

/// K, V and indexer keys of an attention layer, one row per position.
#[derive(Default, Clone)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
    idx: Vec<f32>,
    // Device mirror for sparse attention. Reset and device-to-host transitions
    // replace the whole Kv, so a new sequence cannot reuse stale rows.
    sparse: Option<crate::deepseek::mat::dev::NemoSparse>,
}

pub struct NemoModel<'a> {
    pub cfg: NemoConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    head_read: Vec<f32>,
    layers: Vec<Layer<'a>>,
    rec: Vec<Rec>,
    kv: Vec<Kv>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// CUDA can keep the squared activation between GEMMs on device, with different
    /// rounding from the old host path. Choose once when loading the model.
    device_moe: bool,
    /// Device copies of the recurrent layers (`Dev::nemo_gdp_new`), None for an attention layer; empty when a decode
    /// token cannot run them on the GPU (no GPU, or a matrix is not in VRAM).
    gdev: Vec<Option<crate::deepseek::mat::dev::NemoGdp>>,
    /// Where the recurrent state is current: the host `rec` (after a CPU forward) or the device copies (after GPU tokens).
    on_device: bool,
    /// The streams, norms and caches of the all-device decode (`dev.rs`); None when an attention layer or the head is not in VRAM.
    ndev: Option<super::dev::NemoDev>,
    /// The K/V and indexer caches are current on the device (rows `0..dev_rows`) instead of in `kv`.
    kv_dev: bool,
    dev_rows: usize,
    /// `STRATA_NEMO_CHECK_DEV`: the token that is running is the host-path reference run.
    force_host: bool,
    /// Streams after each layer of the host reference token (`STRATA_NEMO_CHECK_DEV`).
    chk: Vec<Vec<f32>>,
    /// The same, right after each layer's mixer.
    chk_mid: Vec<Vec<f32>>,
    /// The MTP head and its state (`mtp.rs`), once `attach_mtp` has loaded it.
    mtp: Option<mtp::Head<'a>>,
    /// The head's input row of every token of the last forward, while a head is attached.
    rows: Vec<Vec<f32>>,
    /// The next forward returns the logits of every token, not the last one's.
    all_logits: bool,
    /// How often the prompt's chunks used each expert (`[layer][expert]`, the MTP head's layer last), in tokens, and the
    /// tokens counted; older chunks count half (`reseed_experts`).
    uses: std::sync::Mutex<(Vec<f32>, f32)>,
    /// Mapped expert ranges (start, length) this model registered with the device (`pin_experts`), released by `Drop`.
    pinned: Vec<(usize, usize)>,
    /// Heap bytes of the MXFP8 matrices (`repack_fp8`) the `Mat`s point into: read through those `Mat`s only, never
    /// through this field. Declared last, so it drops after them; a `Mat` copied out of the model must not outlive it.
    _repacked: Vec<Box<[u8]>>,
}

impl Drop for NemoModel<'_> {
    /// Releases the registrations while the files they point into are still mapped: the model borrows them for `'a`.
    fn drop(&mut self) {
        for &(start, len) in &self.pinned {
            crate::deepseek::mat::dev::unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) });
        }
    }
}

/// A small tensor as f32 values, read from the host map (a GPU copy of it would never be used).
fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows { m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]); }
    Ok(v)
}

/// Whether weights of type `ty` can run on `backend`. A plain matrix of F16 is converted to F32 on upload; routed
/// experts (`expert`) are handed to the GPU in their own type (resident or staged), so F16 has no kernels there.
fn gpu_ok(ty: crate::quant::GgmlType, backend: &str, expert: bool) -> bool {
    ty.gpu(backend) || ty == crate::quant::GgmlType::F16 && !expert
}

/// `Mat::load`, but a weight whose GGUF shape has trailing 1-dims (`[3072, 24, 1, 1]`) goes to VRAM too.
/// A weight type without kernels on the open backend (MXFP4 on CUDA, F16 experts) is an error: the expert paths
/// would hand it to the GPU anyway. A BF16 matrix on the FP8 grid (`repack_fp8`) is loaded as its MXFP8 repack, whose
/// bytes go to `packs`.
fn load<'a>(g: &'a Gguf, name: &str, packs: &std::cell::RefCell<Packs>) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    let heap = if let Some(b) = repack_fp8(name, &m) {
        let mut p = packs.borrow_mut();
        (p.bf16, p.fp8) = (p.bf16 + m.data.len(), p.fp8 + b.len());
        // SAFETY: the box's heap bytes stay put when it moves into `NemoModel::_repacked`, which drops after every Mat
        // of the model and is never written. Their pages are never dropped either (`Dev::upload_heap` below): the CPU
        // paths read `m.data` (a matvec without a VRAM copy, `STRATA_NEMO_CHECK`).
        (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, crate::quant::GgmlType::MXFP8);
        p.boxes.push(b);
        true
    } else { false };
    if let Some((backend, ..)) = crate::deepseek::mat::dev_info() {
        anyhow::ensure!(gpu_ok(m.ty, backend, name.contains("_exps")),
            "{name} is {}, which has no {backend} kernels (STRATA_DS_GPU=0 runs the model on the CPU)", m.ty.name());
    }
    if !name.contains("_exps") {
        m.gpu = crate::deepseek::mat::dev::get().and_then(|d| {
            let mut d = d.lock().unwrap();
            if heap { d.upload_heap(m.data, m.ty, m.rows, m.cols, m.scale) } else { d.upload(m.data, m.ty, m.rows, m.cols, m.scale) }
        });
    }
    Ok(m)
}

/// The MXFP8 repacks of a model's load and their sizes (`load`).
#[derive(Default)]
struct Packs { boxes: Vec<Box<[u8]>>, bf16: usize, fp8: usize }

/// A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 along a row an E4M3
/// value times one power of two, as weights dequantised from block-scaled FP8 are) comes back as MXFP8: the same values
/// in 33 bytes a block instead of 64 (`quant::bf16_blocks_to_mxfp8`, exact to the bit or nothing: a matrix with a block off
/// the grid stays BF16, the check stopping at that block). Which of a file's matrices qualify is decided per matrix at load;
/// the `detail` line says how many. Only on the CPU and on Vulkan: CUDA and HIP have no MXFP8 kernels, so there the
/// matrices stay BF16. `STRATA_NEMO_NOFP8=1` turns it off.
fn repack_fp8(name: &str, m: &Mat) -> Option<Box<[u8]>> {
    use crate::quant::GgmlType;
    if m.ty != GgmlType::BF16 || m.cols % 32 != 0 || name.contains("_exps") || std::env::var_os("STRATA_NEMO_NOFP8").is_some() { return None; }
    if let Some((be, ..)) = crate::deepseek::mat::dev_info() && !GgmlType::MXFP8.gpu(be) { return None; }
    const CHUNK: usize = 1 << 16;  // values a task: 128 KiB of BF16
    let mut out = vec![0u8; m.data.len() / 64 * 33].into_boxed_slice();
    m.data.par_chunks(2 * CHUNK).zip(out.par_chunks_mut(CHUNK / 32 * 33)).all(|(s, d)| crate::quant::bf16_blocks_to_mxfp8(s, d)).then_some(out)
}

static HITS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
static PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TAIL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WO_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static R2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_UP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPUS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static JOIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ATT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Prompt chunks of at least this many tokens run their routed experts through `relu2_chunk`.
pub(crate) fn fast() -> bool { std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1") }

fn gpu_moe_min() -> usize { std::env::var("STRATA_NEMO_GPU_MOE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(48) }

fn hc(g: &Gguf, il: usize, what: &str) -> Result<Hc> {
    let v = |n: &str| vec_f32(g, &format!("blk.{il}.hc_{what}_{n}.weight"));
    Ok(Hc { read: v("read")?, write: v("write")?, mix: v("mix")? })
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, x), w), b) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (x - mean) * inv * w + b; }
}

/// `x / sqrt(sum x^2 + eps)`, as llama.cpp's `build_gdn_l2_norm`.
fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= inv; }
}

// Keep the exact routing order (including ties) without sorting unused experts.
fn top_experts(probs: &[f32], bias: &[f32], used: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..probs.len()).collect();
    let rank = |&a: &usize, &b: &usize| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b));
    if used < ids.len() {
        ids.select_nth_unstable_by(used, rank);
        ids.truncate(used);
    }
    ids.sort_unstable_by(rank);
    ids
}

fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

fn relu_sqr(x: f32) -> f32 {
    let y = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    y * y
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

// Each key serves all query heads. Pack one query once and vectorize across
// heads, preserving the original accumulation order within each dot product.
fn pack_heads<const H: usize>(q: &[f32], width: usize) -> Vec<[f32; H]> {
    debug_assert_eq!(q.len(), width * H);
    (0..width).map(|i| std::array::from_fn(|h| q[h * width + i])).collect()
}

#[inline]
fn head_dots<const H: usize>(q: &[[f32; H]], key: &[f32]) -> [f32; H] {
    debug_assert_eq!(q.len(), key.len());
    let mut scores = [0.0; H];
    for (row, &k) in q.iter().zip(key) {
        for h in 0..H { scores[h] += row[h] * k; }
    }
    scores
}


fn rows_of(v: &[Vec<f32>]) -> Vec<&[f32]> { v.iter().map(|x| x.as_slice()).collect() }

/// Several matrices, each on its own activations: one GPU round trip when they are all in VRAM. One flat,
/// token-major vector per matrix.
fn proj_x(jobs: &[(&Mat, &[&[f32]])]) -> Vec<Vec<f32>> {
    let mut x = Vec::new();
    for (_, xs) in jobs { for r in *xs { x.extend_from_slice(r); } }
    let y = matvec_rows_many(&jobs.iter().map(|(m, xs)| (**m, xs.len())).collect::<Vec<_>>(), &x);
    let mut at = 0;
    jobs.iter().map(|(m, xs)| { at += xs.len() * m.rows; y[at - xs.len() * m.rows..at].to_vec() }).collect()
}

/// Several matrices applied to the same activations.
fn proj(ms: &[&Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    proj_x(&ms.iter().map(|m| (*m, xs)).collect::<Vec<_>>())
}

fn round_f16(x: &[f32]) -> impl Iterator<Item = f32> + '_ { x.iter().map(|&v| f16::from_f32(v).to_f32()) }

/// The uses of each expert of a layer: (token, slot of the expert among that token's `n_used`).
type Uses = std::collections::BTreeMap<usize, Vec<(usize, usize)>>;
/// An expert, its uses, and its up and down matrices.
type Ex<'a, 'u> = (usize, &'u Vec<(usize, usize)>, Mat<'a>, Mat<'a>);

fn resident(x: &Ex) -> bool { x.2.gpu.is_some() && x.3.gpu.is_some() }

/// The experts of `by_e` and where each runs: the ones in VRAM on the GPU (one round trip for the ups, one for the downs), the
/// others on the CPU from the mapped file, both at once. `expert_opt(.., false)` fills free expert-cache room
/// and never evicts.
fn place<'a, 'u>(up_exps: &Mat<'a>, down_exps: &Mat<'a>, by_e: &'u Uses, ne: usize) -> Vec<Ex<'a, 'u>> {
    let mut exs: Vec<Ex> = by_e.iter()
        .map(|(&e, uses)| (e, uses, up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false))).collect();
    HITS[0].fetch_add(exs.iter().filter(|x| resident(x)).count() as u64, std::sync::atomic::Ordering::Relaxed);
    HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
    // The cache follows what the text routes to: the most used of the experts that missed may take the slots of
    // a less used resident one (`Dev::admit`, one expert a layer at most). `STRATA_NEMO_NOADMIT=1` turns it off.
    if std::env::var_os("STRATA_NEMO_NOADMIT").is_none() && let Some(d) = crate::deepseek::mat::dev::get() {
        let mut d = d.lock().unwrap();
        let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
        let miss: Vec<usize> = (0..exs.len()).filter(|&i| !resident(&exs[i])).collect();
        let cands: Vec<_> = miss.iter().map(|&i| [mat(exs[i].2), mat(exs[i].3)]).collect();
        if let Some(c) = d.admit(&cands) {
            let x = &mut exs[miss[c]];
            for m in [&mut x.2, &mut x.3] { m.gpu = d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0); }
            ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    exs
}

/// The down rows of the experts of `list` on the CPU, a row for each use, from the latents `lat` (rows of `nl`).
fn cpu_experts(list: &[&Ex], lat: &[f32], nl: usize) -> Vec<Vec<f32>> {
    list.par_iter().map(|x| {
        let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
        let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
        let mut y = matvec_rows(&up, &xs);
        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
        matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
    }).collect()
}

/// Add the weighted rows `outs` of the experts `list` (`cpu_experts`) to the tokens' sums, each token's in its selection order.
fn add_cpu(sums: &mut [Vec<f32>], sels: &[Vec<(usize, f32)>], list: &[&Ex], outs: &[Vec<f32>]) {
    let nl = sums[0].len();
    let mut add: Vec<Vec<(usize, &[f32])>> = vec![vec![]; sums.len()];
    for (x, dy) in list.iter().zip(outs) {
        for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { add[t].push((k, d)); }
    }
    for (t, a) in add.iter_mut().enumerate() {
        a.sort_by_key(|x| x.0);
        for &(k, d) in a.iter() { let w = sels[t][k].1; for j in 0..nl { sums[t][j] += w * d[j]; } }
    }
}

impl<'a> NemoModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = NemoConfig::from_gguf(g)?;
        // `Mat::load` puts a matrix in VRAM when the GPU path is open (STRATA_DS_GPU=1); the routed experts stay mapped.
        let packs = std::cell::RefCell::new(Packs::default());
        let t0 = std::time::Instant::now();
        let m = |il: usize, n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |il: usize, n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mixer = if cfg.recurrent(il) {
                Mixer::Gdp {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?, gate: m(il, "attn_gate")?,
                    alpha: m(il, "ssm_alpha")?, beta: m(il, "ssm_beta")?,
                    conv: v(il, "ssm_conv1d.weight")?, a: v(il, "ssm_a.weight")?, dt_b: v(il, "ssm_dt.bias")?, norm: v(il, "ssm_norm.weight")?,
                }
            } else {
                Mixer::Attn {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?,
                    idx_k: m(il, "indexer.attn_k")?, idx_q: m(il, "indexer.attn_q_b")?, idx_w: m(il, "indexer.proj")?,
                    q_norm: (v(il, "indexer.q_norm.weight")?, v(il, "indexer.q_norm.bias")?),
                    k_norm: (v(il, "indexer.k_norm.weight")?, v(il, "indexer.k_norm.bias")?),
                }
            };
            let ffn = if cfg.n_ff_exp[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Moe {
                    read_route: v(il, "hc_moe_read.weight")?, pre_norm: v(il, "ffn_pre_exp_norm.weight")?,
                    gate_inp: m(il, "ffn_gate_inp")?, bias: v(il, "exp_probs_b.bias")?,
                    lat_down: m(il, "ffn_latent_down")?, lat_up: m(il, "ffn_latent_up")?, routed_norm: v(il, "ffn_routed_norm.weight")?,
                    up_exps: m(il, "ffn_up_exps")?, down_exps: m(il, "ffn_down_exps")?,
                    up_sh: m(il, "ffn_up_shexp")?, down_sh: m(il, "ffn_down_shexp")?,
                }))
            } else if cfg.n_ff[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Dense { up: m(il, "ffn_up")?, down: m(il, "ffn_down")? }))
            } else {
                None
            };
            layers.push(Layer { attn_norm: v(il, "attn_norm.weight")?, hc_attn: hc(g, il, "attn")?, mixer, ffn });
        }
        let channels = cfg.n_group * (cfg.d_state + HOUSEHOLDER * (cfg.d_state + cfg.d_value));
        let rec = (0..cfg.n_layer).map(|il| if cfg.recurrent(il) {
            Rec { conv: vec![0.0; (cfg.d_conv - 1) * channels], state: vec![0.0; cfg.n_group * cfg.d_value * cfg.d_state] }
        } else { Rec::default() }).collect();
        let out_w = load(g, "output.weight", &packs)?;
        let packs = packs.into_inner();
        if !packs.boxes.is_empty() {
            crate::detail!("nemochonk: {} BF16 matrices on the FP8 grid repacked as MXFP8: {:.2} GB -> {:.2} GB, load {:.1} s",
                packs.boxes.len(), packs.bf16 as f64 / 1e9, packs.fp8 as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
        let mut m = NemoModel {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            head_read: vec_f32(g, "hc_head_read.weight")?,
            kv: vec![Kv::default(); cfg.n_layer],
            rec,
            layers,
            cfg,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            device_moe: crate::deepseek::mat::dev_info().is_some_and(|(backend, ..)| {
                backend != "cuda" || fast() || std::env::var("STRATA_NEMO_CUDA_MOE").as_deref() == Ok("1")
            }),
            gdev: vec![],
            on_device: false,
            ndev: None,
            kv_dev: false,
            dev_rows: 0,
            force_host: false,
            chk: vec![],
            chk_mid: vec![],
            mtp: None,
            rows: vec![],
            all_logits: false,
            uses: Default::default(),
            pinned: vec![],
            _repacked: packs.boxes,
        };
        m.pin_experts(g);
        Ok(m)
    }

    /// `STRATA_MLOCK_EXPERTS` with the model in RAM, on a GPU: page-lock the expert tensors of `g` with the device, so a
    /// prompt's staged copies DMA from the mapped file as Qwen4's do (`gpu_model.rs`). Registers the merged ranges of
    /// `Gguf::expert_ranges`: neighbouring tensors share a page, and the runtime refuses a range that overlaps one it
    /// holds. Stops at the first refusal or error (one warning line); the rest stage through the ring.
    fn pin_experts(&mut self, g: &'a Gguf) {
        if !(crate::weights::mlock_experts_on() && crate::weights::fits_ram()) { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        // A backend whose registration may copy the pages into RAM is left alone (`pin_cold_only`: CUDA on every card,
        // since its GeForce fallback remaps the pages).
        if d.lock().unwrap().parts.first().is_none_or(|p| p.be.pin_cold_only()) { return; }
        let t0 = std::time::Instant::now();
        let ranges = g.expert_ranges();
        let mut bytes = 0usize;
        for (k, &(_, start, len)) in ranges.iter().enumerate() {
            // Already registered: the head's experts when the head's file is the trunk's.
            if self.pinned.iter().any(|&(s, n)| s <= start && start + len <= s + n) { continue; }
            let data = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
            let r = d.lock().unwrap().parts.first().map(|p| p.be.pin_host(data));
            match r {
                Some(Ok(true)) => { self.pinned.push((start, len)); bytes += len; }
                // A backend that registers nothing (Vulkan) stays silent; a refusal after some registered, or an error, warns.
                Some(Ok(false)) if self.pinned.is_empty() => break,
                r => {
                    let why = match r { Some(Err(e)) => format!("{e:#}"), _ => "the backend takes no host registration".into() };
                    crate::say!("warning: registering the expert pages failed at range {} of {} ({why}); the rest stage through the ring", k + 1, ranges.len());
                    break;
                }
            }
        }
        if bytes > 0 { crate::say!("expert pages: registered {} MB with the device in {:.1} s (staging copies DMA from them)", bytes >> 20, t0.elapsed().as_secs_f64()); }
    }

    pub fn reset(&mut self) {
        for r in &mut self.rec { r.conv.fill(0.0); r.state.fill(0.0); }
        self.on_device = false;
        self.kv_dev = false;
        self.dev_rows = 0;
        for k in &mut self.kv { *k = Kv::default(); }
        self.toks.clear();
        *self.uses.lock().unwrap() = Default::default();
        if let Some(h) = &mut self.mtp { h.reset(); }
    }

    /// Dump or print `v`, token-major (`llama.cpp` layout), when tracing is on.
    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    fn dumping(&self) -> bool { self.trace || std::env::var_os("STRATA_DS_DUMP").is_some() }

    /// A block's input: the streams weighted by `w`, then RMS-normed with `norm`.
    fn read(&self, xs: &[Vec<f32>], w: &[f32], norm: &[f32]) -> Vec<Vec<f32>> {
        let n = self.cfg.n_embd;
        xs.par_iter().map(|x| {
            let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
            let mut out = vec![0f32; n];
            rms_norm_w(&sum, norm, self.cfg.eps, &mut out);
            out
        }).collect()
    }

    /// A block's output goes back: the streams are mixed, and each gets `write[s]` times the update.
    fn write(&self, xs: &mut [Vec<f32>], h: &Hc, upd: &[Vec<f32>]) {
        let n = self.cfg.n_embd;
        xs.par_iter_mut().zip(upd).for_each(|(x, u)| {
            let old = x.clone();
            for o in 0..3 {
                for e in 0..n {
                    x[o * n + e] = (0..3).map(|i| h.mix[o * 3 + i] * old[i * n + e]).sum::<f32>() + h.write[o] * u[e];
                }
            }
        });
    }

    /// The streams of every token in llama.cpp's layout: token, embedding, stream.
    fn streams_ref_layout(&self, xs: &[Vec<f32>]) -> Vec<f32> {
        let n = self.cfg.n_embd;
        xs.iter().flat_map(|x| (0..n).flat_map(move |e| (0..3).map(move |s| x[s * n + e]))).collect()
    }

    /// Open the device copies of the recurrent layers on the first call. Empty (and the CPU path for good) without a
    /// GPU, with `STRATA_NEMO_NOGDP` set, or when a recurrent layer's matrices are not all in VRAM.
    fn open_gdev(&mut self) {
        if !self.gdev.is_empty() || std::env::var_os("STRATA_NEMO_NOGDP").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let d = d.lock().unwrap();
        let cuda = d.info().0 == "cuda";
        if cuda {
            if !fast()
                || self.cfg.d_state != 128 || self.cfg.d_value != 64 || HOUSEHOLDER != 3 { return; }
        } else if !matches!(d.info().0, "vulkan" | "hip") { return; }  // the other backends keep the recurrent state on the host
        let cfg = &self.cfg;
        let (h, dv, r) = (cfg.n_group, cfg.d_value, HOUSEHOLDER);
        let ch = h * (cfg.d_state + r * (cfg.d_state + dv));
        // With an MTP head the layer takes a token and its draft together and keeps the state between them.
        let pair = self.mtp.is_some();
        let work = (cfg.n_embd + 2 * ch + h + r * h + 2 * h * dv + cfg.n_embd) * if pair { super::dev::ROWS } else { 1 };
        let mut out = vec![];
        for (il, l) in self.layers.iter().enumerate() {
            let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &l.mixer else { out.push(None); continue };
            if [q, k, v, o, gate, alpha, beta].iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(crate::deepseek::mat::dev::STAGED)) { return; }
            match d.nemo_gdp_new(conv, a, dt_b, norm, self.rec[il].conv.len(), self.rec[il].state.len(), work, pair) {
                Some(g) => out.push(Some(g)),
                None => return,
            }
        }
        self.gdev = out;
        // The attention and residual stream kernels are still Vulkan-only.
        if !cuda { self.ndev = self.build_ndev(&d); }
    }

    /// The device streams, norms and caches of the all-device decode; None unless every attention layer's matrices and the
    /// output head are in VRAM.
    fn build_ndev(&self, d: &crate::deepseek::mat::dev::Dev) -> Option<super::dev::NemoDev> {
        use super::dev::{self as nd, DevFfn, DevKv, DevLayer};
        if std::env::var_os("STRATA_NEMO_NODEV").is_some() { return None; }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let ok = |m: &Mat| m.gpu.is_some() && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
        if !ok(&self.out_w) { return None; }
        // The order of `ffn_queued` needs every FFN matrix but the experts in VRAM, and experts the grouped call takes.
        let overlap = std::env::var("STRATA_NEMO_OVERLAP").is_ok_and(|v| v == "1") && d.info().0 == "hip" && self.device_moe && self.layers.iter().all(|l| match &l.ffn {
            Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, up_exps, down_exps, .. })) =>
                [gate_inp, lat_down, lat_up, up_sh, down_sh].iter().all(|m| ok(m)) && up_exps.scale == 1.0 && down_exps.scale == 1.0,
            Some((_, _, Ffn::Dense { up, down })) => ok(up) && ok(down),
            None => true,
        });
        let mut layers = vec![];
        for l in &self.layers {
            let kv = match &l.mixer {
                Mixer::Attn { q, k, v, o, idx_k, k_norm, .. } => {
                    if ![q, k, v, o, idx_k].iter().all(|m| ok(m)) { return None; }
                    Some(DevKv { kc: nd::zeros(d, nd::CTX * cfg.head_dim)?, vc: nd::zeros(d, nd::CTX * cfg.head_dim)?, ic: nd::zeros(d, nd::CTX * cfg.idx_dim)?,
                                 nw: nd::upload(d, &k_norm.0)?, nb: nd::upload(d, &k_norm.1)? })
                }
                Mixer::Gdp { .. } => None,
            };
            let ffn = match &l.ffn {
                Some((norm, h, f)) => {
                    let route = match f { Ffn::Moe { read_route, pre_norm, .. } => Some((nd::upload(d, read_route)?, nd::upload(d, pre_norm)?)), _ => None };
                    let rnorm = match f { Ffn::Moe { routed_norm, .. } if overlap => Some(nd::upload(d, routed_norm)?), _ => None };
                    Some(DevFfn { norm: nd::upload(d, norm)?, hc: nd::hc_buf(d, &h.read, &h.write, &h.mix)?, route, rnorm })
                }
                None => None,
            };
            layers.push(DevLayer { attn_norm: nd::upload(d, &l.attn_norm)?, attn_hc: nd::hc_buf(d, &l.hc_attn.read, &l.hc_attn.write, &l.hc_attn.mix)?, ffn, kv });
        }
        let nt = if self.mtp.is_some() { nd::ROWS } else { 1 };
        // A token pair looks up two matrices for each of its experts: more than `Dev::admit` protects would let a layer
        // evict its own.
        let ov = if overlap && 2 * nt * cfg.n_used <= 96 {
            let act = self.layers.iter().filter_map(|l| l.ffn.as_ref()).map(|(_, _, f)| match f { Ffn::Dense { up, .. } => up.rows, Ffn::Moe { up_sh, .. } => up_sh.rows }).max()?;
            Some(nd::Overlap::new(d, cfg.n_layer, cfg.n_expert, cfg.latent, cfg.n_used, nt, act, n)?)
        } else { None };
        crate::detail!("nemochonk: decode {}", if ov.is_some() { "runs the FFNs on the queue (STRATA_NEMO_OVERLAP)" } else { "reads each FFN's input back" });
        Some(nd::NemoDev {
            ov,
            n, xs: nd::zeros(d, 3 * n * nt)?, cur: nd::zeros(d, n * nt)?, fin: nd::zeros(d, 2 * n * nt)?, upd: nd::zeros(d, n * nt)?,
            q: nd::zeros(d, cfg.n_head * cfg.head_dim * nt)?, k: nd::zeros(d, cfg.head_dim * nt)?, v: nd::zeros(d, cfg.head_dim * nt)?, ik: nd::zeros(d, cfg.idx_dim * nt)?,
            att: nd::zeros(d, cfg.n_head * cfg.head_dim * nt)?, logits: nd::zeros(d, cfg.n_vocab * nt)?,
            head_read: nd::upload(d, &self.head_read)?, out_norm: nd::upload(d, &self.out_norm)?, layers,
        })
    }

    fn attn_dims(&self) -> super::dev::AttnDims {
        super::dev::AttnDims { nh: self.cfg.n_head, hd: self.cfg.head_dim, id: self.cfg.idx_dim }
    }

    /// The host `kv` is current (rows `0..dev_rows` come back from the device).
    fn kv_to_host(&mut self) {
        if !self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let (k, v, idx) = nd.kv_down(&d, il, self.dev_rows, self.attn_dims()).expect("nemochonk: read back a K/V cache");
            self.kv[il] = Kv { k, v, idx, sparse: None };
        }
        self.kv_dev = false;
    }

    /// The device caches are current: `rows` rows of the host `kv` go up.
    fn kv_to_device(&mut self, rows: usize) {
        if self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let kv = &self.kv[il];
            assert_eq!(kv.k.len(), rows * self.cfg.head_dim, "nemochonk: host K cache rows");
            nd.kv_up(&d, il, &kv.k, &kv.v, &kv.idx).expect("nemochonk: upload a K/V cache");
        }
        self.kv_dev = true;
        self.dev_rows = rows;
    }

    /// Make the host `rec` current (a CPU forward follows a run of GPU tokens).
    fn rec_to_host(&mut self) {
        if !self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            let (c, s) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            self.rec[il].conv = c;
            self.rec[il].state = s;
        }
        self.on_device = false;
    }

    /// Make the device copies current (GPU tokens follow a CPU forward).
    fn rec_to_device(&mut self) {
        if self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            d.nemo_gdp_set(g, &self.rec[il].conv, &self.rec[il].state).expect("nemochonk: upload a recurrent state");
        }
        self.on_device = true;
    }

    /// `gdp_gpu` next to the CPU `gdp` on a copy of the same state: prints the relative error of the layer's output and of
    /// the state it leaves. Returns the GPU's output.
    fn gdp_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec).pop().unwrap();
        let got = self.gdp_gpu(il, &curs[0]);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp layer {il}: out {:.2e} state {:.2e} conv {:.2e}", rel(&got, &want), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        vec![got]
    }

    /// One token through recurrent layer `il` on the GPU, one round trip.
    fn gdp_gpu(&self, il: usize, cur: &[f32]) -> Vec<f32> { self.gdp_step_gpu(il, cur, 1) }

    /// `nt` tokens (rows of `cur`) through recurrent layer `il` on the GPU, one round trip. Two: the state after the first
    /// is kept (`rec_restore`).
    fn gdp_step_gpu(&self, il: usize, cur: &[f32], nt: usize) -> Vec<f32> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.nemo_gdp_step(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, cur, nt, nt > 1, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, 1e-6, cfg.decay_min)
            .expect("nemochonk: recurrent layer on the GPU")
    }

    /// The device's recurrent states go back to after the first token of the last pair.
    fn rec_restore(&mut self) {
        debug_assert!(self.on_device);
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for g in self.gdev.iter().flatten() { d.nemo_gdp_restore(g).expect("nemochonk: restore a recurrent state"); }
    }

    /// A chunk of tokens through recurrent layer `il` on the GPU, one round trip (state and conv state stay on the device).
    fn gdp_chunk_gpu(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let x = curs.concat();
        let t0 = std::time::Instant::now();
        let y = d.nemo_gdp_chunk(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, &x, curs.len(), cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, cfg.decay_min)
            .expect("nemochonk: recurrent layer chunk on the GPU");
        CORE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// `gdp_chunk_gpu` next to the CPU `gdp` on a copy of the same state (`STRATA_NEMO_CHECK_GDP`): prints the relative errors.
    fn gdp_chunk_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec);
        let got = self.gdp_chunk_gpu(il, curs);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp chunk of {} layer {il}: out {:.2e} state {:.2e} conv {:.2e}", curs.len(), rel(&got.concat(), &want.concat()), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        got
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        let logits = self.forward(&[tok], true);
        self.head_catch_up();
        logits
    }

    /// Run `toks` through the model; logits only for the last one. All but the last go in chunks of
    /// `STRATA_NEMO_CHUNK` tokens (default 1024; a tensor dump takes the prompt whole).
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let chunk: usize = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(if self.dumping() { usize::MAX } else { 1024 });
        let mut done = 0;
        while done < toks.len() {
            let n = (toks.len() - done).min(chunk.max(1));
            let last = done + n == toks.len();
            let out = self.forward(&toks[done..done + n], last);
            self.head_catch_up();
            done += n;
            if last { self.reseed_experts(); return out; }
            crate::term::prefilled(n);
        }
        vec![]
    }

    /// After a prompt: the expert cache takes the experts the prompt used most (`Dev::reseed`), so decode starts with
    /// them instead of whatever the first chunk touched first. `STRATA_NEMO_RESEED` caps the experts copied (0: off);
    /// `STRATA_NEMO_NOADMIT` keeps the cache as it is.
    fn reseed_experts(&self) {
        let max: usize = std::env::var("STRATA_NEMO_RESEED").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let (uses, nt) = std::mem::take(&mut *self.uses.lock().unwrap());
        if max == 0 || nt < 64.0 || std::env::var_os("STRATA_NEMO_NOADMIT").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let (t0, ne) = (std::time::Instant::now(), self.cfg.n_expert);
        let mut all = vec![];
        for il in 0..uses.len() / ne {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layer_at(il).ffn else { continue };
            let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
            for e in 0..ne { all.push(([mat(up_exps.expert_host(e, ne)), mat(down_exps.expert_host(e, ne))], uses[il * ne + e] / nt)); }
        }
        // A swap costs about one CPU expert run a few times over: it must save a use in some 50 tokens.
        let n = d.lock().unwrap().reseed(&all, 0.02, max);
        if std::env::var_os("STRATA_DS_PROF").is_some() { eprintln!("PROF reseed: {n} experts in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3); }
    }

    /// `STRATA_NEMO_CHECK_DEV=1`: each all-device decode token is also run on the host path from the same state, and
    /// the logits are compared.
    fn forward(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let p0 = self.toks.len();
        if std::env::var_os("STRATA_NEMO_CHECK_DEV").is_some() && toks.len() == 1 && want && !self.dumping() && !self.force_host {
            self.open_gdev();
            if self.ndev.is_some() && p0 < super::dev::CTX {
                self.rec_to_host();
                self.kv_to_host();
                let (rec, kv) = (self.rec.clone(), self.kv.clone());
                self.force_host = true;
                self.chk.clear();
                self.chk_mid.clear();
                let want_l = self.forward_inner(toks, want);
                self.force_host = false;
                self.rec = rec;
                self.kv = kv;
                self.toks.truncate(p0);
                self.on_device = false;
                self.kv_dev = false;
                let got = self.forward_inner(toks, want);
                let (num, den) = got.iter().zip(&want_l).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap();
                eprintln!("CHECK dev token {p0}: logits rel err {:.2e}, argmax {} vs {}", (num / den.max(1e-30)).sqrt(), top(&got), top(&want_l));
                return got;
            }
        }
        self.forward_inner(toks, want)
    }

    fn forward_inner(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        self.forward_impl(toks, want, None)
    }

    /// `forward_inner` of a token and its draft, keeping the recurrent state after the first: on the device when it runs there
    /// (`rec_restore`), else in `mid`.
    fn forward_pair(&mut self, toks: &[u32], want: bool, mid: &mut Vec<Rec>) -> Vec<f32> {
        self.forward_impl(toks, want, Some(mid))
    }

    fn forward_impl(&mut self, toks: &[u32], want: bool, mut mid: Option<&mut Vec<Rec>>) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let p0 = self.toks.len();
        self.toks.extend_from_slice(toks);
        let dump = self.dumping();
        // One token with no dump: the recurrent layers run on the GPU. Anything else reads the host state.
        if nt == 1 && !dump && !self.force_host { self.open_gdev(); }
        let gpu_gdp = nt == 1 && !dump && !self.force_host && !self.gdev.is_empty();
        // A prompt chunk: the recurrent layers run on the GPU too, their state staying there.
        if nt > 1 && !dump && !self.force_host && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() { self.open_gdev(); }
        let gpu_chunk = nt > 1 && !dump && !self.force_host && !self.gdev.is_empty() && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none();
        let pair = gpu_chunk && mid.is_some();
        if (gpu_gdp || pair) && self.ndev.is_some() && (p0 + nt <= super::dev::CTX || std::env::var_os("STRATA_NEMO_NODEVLONG").is_none()) {
            self.rec_to_device();
            // Past `CTX` keys the attention layers run from the host caches, between two stretches of device layers.
            if p0 + nt <= super::dev::CTX { self.kv_to_device(p0); } else { self.kv_to_host(); }
            return self.forward_dev(toks, want, p0, t0);
        }
        self.kv_to_host();
        if gpu_gdp || gpu_chunk { self.rec_to_device(); } else { self.rec_to_host(); }
        // The embedding goes into all three streams.
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb.repeat(3)
        }).collect();
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            let curs = self.read(&xs, &l.hc_attn.read, &l.attn_norm);
            // The router reads the streams as they are before the mixer, with its own weights.
            let routed = match &l.ffn { Some((_, _, Ffn::Moe { read_route, pre_norm, .. })) => Some(self.read(&xs, read_route, pre_norm)), _ => None };
            if dump { self.tr("attn_norm", il as i32, &curs.concat()); }
            let slot = mid.as_deref_mut().map(|m| &mut m[il]);
            let upd = match &l.mixer {
                Mixer::Gdp { .. } if slot.is_some() => {
                    if gpu_chunk {
                        self.gdp_step_gpu(il, &curs.concat(), curs.len()).chunks_exact(n).map(|c| c.to_vec()).collect()
                    } else {
                        let save = slot.unwrap();
                        let mut rec = std::mem::take(&mut self.rec[il]);
                        let mut out = self.gdp(il, &curs[..1], &mut rec);
                        *save = rec.clone();
                        out.extend(self.gdp(il, &curs[1..], &mut rec));
                        self.rec[il] = rec;
                        out
                    }
                }
                Mixer::Gdp { .. } if gpu_gdp && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_gdp => vec![self.gdp_gpu(il, &curs[0])],
                Mixer::Gdp { .. } if gpu_chunk && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_chunk_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_chunk => self.gdp_chunk_gpu(il, &curs),
                Mixer::Gdp { .. } => {
                    let mut rec = std::mem::take(&mut self.rec[il]);
                    let upd = self.gdp(il, &curs, &mut rec);
                    self.rec[il] = rec;
                    upd
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let upd = self.attention(il, &curs, p0, &mut kv);
                    self.kv[il] = kv;
                    upd
                }
            };
            if dump { self.tr("dbg_mixer_out", il as i32, &upd.concat()); }
            self.write(&mut xs, &l.hc_attn, &upd);
            if dump { self.tr("dbg_streams_mid", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk_mid.push(xs[0].clone()); }
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((norm, h, ffn)) = &l.ffn {
                let curs = self.read(&xs, &h.read, norm);
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap()),
                };
                if dump { self.tr("dbg_ffn_out", il as i32, &upd.concat()); }
                self.write(&mut xs, h, &upd);
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if dump { self.tr("l_out", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk.push(xs[0].clone()); }
        }
        let mut logits = vec![];
        // A head reads the normed trunk row of every token; else only the last one is needed, and only when `want`.
        let all = self.mtp.is_some();
        let hs = if all || want { self.read(if all { &xs[..] } else { &xs[nt - 1..] }, &self.head_read, &self.out_norm) } else { vec![] };
        if want {
            let from = if self.all_logits { 0 } else { hs.len() - 1 };
            if let Some(cur) = hs.last() { self.tr("result_norm", -1, cur); }
            for cur in &hs[from..] {
                let at = logits.len();
                logits.resize(at + self.out_w.rows, 0f32);
                self.out_w.matvec(cur, &mut logits[at..]);
            }
        }
        self.rows = if all { hs } else { vec![] };
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            eprintln!("  gdp proj {:.0} tail {:.0} wo {:.0} ms", PROJ_NS.swap(0, Relaxed) as f64 / 1e6, TAIL_NS.swap(0, Relaxed) as f64 / 1e6, WO_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, cpu experts {:.0} ms, join {:.0} ms", R2_NS.swap(0, Relaxed) as f64 / 1e6, M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, JOIN_NS.swap(0, Relaxed) as f64 / 1e6);
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  recurrent cores {:.1} ms, attention {:.1} ms, experts in VRAM {} of {}, admitted {}", CORE_NS.swap(0, Relaxed) as f64 / 1e6, ATT_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        logits
    }

    /// One token, or a token and its draft, with the streams on the GPU (`dev.rs`): the mixers queue without a readback; each layer's FFN runs on the host
    /// from one readback of its block input and router input.
    fn forward_dev(&mut self, toks: &[u32], want: bool, p0: usize, t0: std::time::Instant) -> Vec<f32> {
        use crate::deepseek::mat::dev;
        let cfg = &self.cfg;
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let nt = toks.len();
        let nd = self.ndev.as_ref().unwrap();
        let lock = || dev::get().unwrap().lock().unwrap();
        for (t, &tok) in toks.iter().enumerate() {
            let mut emb = vec![0f32; cfg.n_embd];
            self.tok_embd.row_into(tok as usize, &mut emb);
            nd.embed(&lock(), t, &emb).expect("nemochonk: embed");
        }
        let (mut t_mix, mut t_ffn, mut t_rb) = (0f64, 0f64, 0f64);
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            // With `Overlap` the router's rows are on their way to the host before the mixer is queued.
            let mut routed = None;
            if let (Mixer::Attn { .. }, false) = (&l.mixer, self.kv_dev) {
                {
                    let d = lock();
                    if matches!(&l.ffn, Some((_, _, Ffn::Moe { .. }))) { nd.route_read(&d, il, nt, cfg.eps).expect("nemochonk: router input"); }
                    if nd.ov.is_some() { routed = self.route_queue(&d, nd, il, nt); }
                }
                let curs = nd.mixer_in(&lock(), il, nt, cfg.eps).expect("nemochonk: attention input");
                let mut kv = std::mem::take(&mut self.kv[il]);
                let upd = self.attention(il, &curs, p0, &mut kv);
                self.kv[il] = kv;
                nd.mixer_out(&lock(), il, &upd).expect("nemochonk: attention output");
            }
            // The device lock is held for the queued ops and the readback only: the host FFN takes it for its own GPU work.
            let fin = {
                let d = lock();
                let host_attn = matches!(l.mixer, Mixer::Attn { .. }) && !self.kv_dev;
                if !host_attn && matches!(&l.ffn, Some((_, _, Ffn::Moe { .. }))) {
                    nd.route_read(&d, il, nt, cfg.eps).expect("nemochonk: router input");
                    if nd.ov.is_some() { routed = self.route_queue(&d, nd, il, nt); }
                }
                match &l.mixer {
                    Mixer::Attn { .. } if host_attn => Some(()),
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                        nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, nt, nt > 1, (h, dk, dv, r), cfg.eps, cfg.decay_min),
                    Mixer::Attn { q, k, v, o, idx_k, .. } =>
                        nd.mix_attn(&d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, nt, cfg.eps),
                }.expect("nemochonk: mixer on the GPU");
                t_mix += t1.elapsed().as_secs_f64();
                let t_r = std::time::Instant::now();
                let r = if nd.ov.is_some() { None } else { l.ffn.as_ref().map(|_| nd.ffn_in(&d, il, nt, cfg.eps).expect("nemochonk: FFN input")) };
                t_rb += t_r.elapsed().as_secs_f64();
                r
            };
            if let Some(want) = self.chk_mid.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} mixer: streams rel err {:.2e}", (num / den.max(1e-30)).sqrt());
            }
            let t1 = std::time::Instant::now();
            if let (Some((_, _, ffn)), Some((curs, routed))) = (&l.ffn, fin) {
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, &routed),
                };
                nd.ffn_out(&lock(), il, &upd).expect("nemochonk: FFN output");
            } else if nd.ov.is_some() && l.ffn.is_some() {
                t_rb += self.ffn_queued(nd, il, nt, routed);
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if let Some(want) = self.chk.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} ({}): streams rel err {:.2e}", if matches!(l.mixer, Mixer::Gdp { .. }) { "gdp" } else { "attn" }, (num / den.max(1e-30)).sqrt());
            }
        }
        if self.kv_dev { self.dev_rows = p0 + nt; }
        let from = if !want { nt } else if self.all_logits { 0 } else { nt - 1 };
        // An MTP head reads the normed trunk row of every token.
        let all = self.mtp.is_some();
        let (logits, hs) = if want || all { nd.head(&lock(), &self.out_w, nt, from, all, cfg.eps).expect("nemochonk: head") } else { (vec![], vec![]) };
        // `Overlap::mail` is written again by the next forward: the head's readback has emptied the queue.
        if nd.ov.is_some() && !(want || all) { lock().parts[0].be.sync().expect("nemochonk: sync"); }
        self.rows = hs;
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0} queued + {:.0} waited, ffn {:.0}), {} GPU round trips [device streams]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_rb * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  moe: join {:.1} ms (cpu experts {:.1}, gpu side {:.1}), host routing {:.1} ms", JOIN_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, GPUS_NS.swap(0, Relaxed) as f64 / 1e6, ROUTE_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, experts in VRAM {} of {}, admitted {}", R2_NS.swap(0, Relaxed) as f64 / 1e6,
                M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        logits
    }

    /// The router of MoE layer `il`, queued behind `route_read`; the number to wait for its rows with.
    fn route_queue(&self, d: &crate::deepseek::mat::dev::Dev, nd: &super::dev::NemoDev, il: usize, nt: usize) -> Option<u32> {
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, .. })) = &self.layers[il].ffn else { return None };
        Some(nd.route(d, gate_inp, lat_down, nt).expect("nemochonk: router on the GPU"))
    }

    /// The FFN of layer `il` with `NemoDev::ov`, the mixer queued before it. A dense FFN is queued whole. In a MoE layer the
    /// host waits for the router's rows only (`routed`): the mixer, the shared expert and the experts in VRAM run on the
    /// card while the host runs the others, whose sums then go up with the rest of the layer queued behind them. Nothing
    /// else is read back. Returns the seconds waited.
    fn ffn_queued(&self, nd: &super::dev::NemoDev, il: usize, nt: usize, routed: Option<u32>) -> f64 {
        use std::sync::atomic::Ordering::Relaxed;
        let lock = || crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let (cfg, eps) = (&self.cfg, self.cfg.eps);
        let (up_exps, down_exps, lat_up) = match &self.layers[il].ffn {
            Some((_, _, Ffn::Dense { up, down })) => {
                nd.ffn_dev(&lock(), il, up, down, false, nt, eps, RELU_CLAMP).expect("nemochonk: dense FFN on the GPU");
                return 0.0;
            }
            Some((_, _, Ffn::Moe { up_sh, down_sh, up_exps, down_exps, lat_up, .. })) => {
                nd.ffn_dev(&lock(), il, up_sh, down_sh, true, nt, eps, RELU_CLAMP).expect("nemochonk: shared expert on the GPU");
                (up_exps, down_exps, lat_up)
            }
            None => return 0.0,
        };
        let t = std::time::Instant::now();
        let (logits, lat) = nd.ov.as_ref().unwrap().wait(routed.expect("nemochonk: router not queued"), nt);
        let waited = t.elapsed().as_secs_f64();
        let (sels, by_e) = self.select(il, logits);
        let exs = place(up_exps, down_exps, &by_e, cfg.n_expert);
        let (g, mut c): (Vec<&Ex>, Vec<&Ex>) = exs.iter().partition(|x| resident(x));
        let (ups, downs): (Vec<Mat>, Vec<Mat>) = g.iter().map(|x| (x.2, x.3)).unzip();
        let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
        let t_join = std::time::Instant::now();
        let (gsum, mut outs) = rayon::join(|| {
            let r = if g.is_empty() { None } else { nd.experts(&lock(), il, &ups, &downs, &pairs, nt, RELU_CLAMP) };
            GPUS_NS.fetch_add(t_join.elapsed().as_nanos() as u64, Relaxed);
            r
        }, || { let t = std::time::Instant::now(); let r = cpu_experts(&c, lat, cfg.latent); CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); r });
        // Experts the grouped call refused run on the CPU after all.
        if gsum.is_none() && !g.is_empty() { outs.extend(cpu_experts(&g, lat, cfg.latent)); c.extend(g); }
        JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, Relaxed);
        let cpu = (!c.is_empty()).then(|| { let mut s = vec![vec![0f32; cfg.latent]; nt]; add_cpu(&mut s, &sels, &c, &outs); s.concat() });
        nd.moe_out(&lock(), il, lat_up, gsum.as_ref(), cpu.as_deref(), nt, eps).expect("nemochonk: MoE output on the GPU");
        waited
    }

    /// Layer `il`; the MTP head is the one after the last.
    fn layer_at(&self, il: usize) -> &Layer<'a> {
        if il < self.layers.len() { &self.layers[il] } else { &self.mtp.as_ref().expect("nemochonk: no MTP head").layer }
    }

    fn dense(&self, up: &Mat, down: &Mat, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut y = matvec_rows(up, &rows_of(curs));
        y.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
        let out = matvec_rows(down, &y.chunks_exact(up.rows).collect::<Vec<_>>());
        out.chunks_exact(down.rows).map(|c| c.to_vec()).collect()
    }

    /// Recurrent layer: conv over time, three Householder updates of a delta-net state per token, gated output.
    fn gdp(&self, il: usize, curs: &[Vec<f32>], rec: &mut Rec) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (h, d, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let channels = h * (d + r * (d + dv));
        let xs = rows_of(curs);
        let nt = curs.len();
        let t_proj = std::time::Instant::now();
        let mut p = proj(&[q, k, v, alpha, beta, gate], &xs).into_iter();
        let (qp, kp, vp, al, be, gt) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        PROJ_NS.fetch_add(t_proj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let scale = 1.0 / (d as f32).sqrt();
        let t_core = std::time::Instant::now();
        // Conv input: the three rows before this chunk, then the chunk's q, k and v.
        let mut inp = std::mem::take(&mut rec.conv);
        inp.reserve(nt * channels);
        for t in 0..nt {
            inp.extend_from_slice(&qp[t * h * d..(t + 1) * h * d]);
            inp.extend_from_slice(&kp[t * h * d * r..(t + 1) * h * d * r]);
            inp.extend_from_slice(&vp[t * h * dv * r..(t + 1) * h * dv * r]);
        }
        // out[c] = sum_j w[c][j] * input[t - 3 + j], then silu.
        let mut mixed = vec![0f32; nt * channels];
        mixed.par_chunks_mut(channels).enumerate().for_each(|(t, m)| {
            for (c, m) in m.iter_mut().enumerate() {
                let w = &conv[c * 4..c * 4 + 4];
                *m = silu(w[0] * inp[t * channels + c] + w[1] * inp[(t + 1) * channels + c] + w[2] * inp[(t + 2) * channels + c] + w[3] * inp[(t + 3) * channels + c]);
            }
        });
        rec.conv = inp[nt * channels..].to_vec();
        // Per token and head: the normalized q and k of each update, the decay and the update strengths.
        let mut qn = vec![0f32; nt * h * d];
        qn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, hd) = (i / h, i % h);
            x.copy_from_slice(&mixed[t * channels + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let mut kn = vec![0f32; nt * r * h * d];
        kn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, step, hd) = (i / (r * h), i / h % r, i % h);
            x.copy_from_slice(&mixed[t * channels + h * d + step * h * d + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let gs: Vec<f32> = (0..nt * h).map(|i| {
            let g = softplus(al[i] + dt_b[i % h]) * a[i % h];
            cfg.decay_min.map_or(g, |m| g.clamp(m, 0.0)).exp()
        }).collect();
        let bs: Vec<f32> = be.iter().map(|&x| sigmoid(x)).collect();
        // Every row of a head's state evolves on its own, so a task takes one row through all the tokens: the row stays
        // in cache, and a head's 64 rows run on different threads.
        let rows: Vec<Vec<f32>> = rec.state.par_chunks_mut(d).enumerate().map(|(idx, row)| {
            let (hd, j) = (idx / dv, idx % dv);
            let mut res = vec![0f32; nt];
            for t in 0..nt {
                // The decay is applied on the first update only.
                let e = gs[t * h + hd];
                for x in row.iter_mut() { *x *= e; }
                for step in 0..r {
                    let kh = &kn[((t * r + step) * h + hd) * d..][..d];
                    let vv = mixed[t * channels + h * d * (1 + r) + step * h * dv + hd * dv + j];
                    let delta = (vv - dot(row, kh)) * bs[(t * r + step) * h + hd];
                    for (x, kk) in row.iter_mut().zip(kh) { *x += delta * kk; }
                }
                // The state is read after the last update.
                res[t] = dot(row, &qn[(t * h + hd) * d..][..d]) * scale;
            }
            res
        }).collect();
        let outs: Vec<Vec<f32>> = (0..nt).map(|t| rows.iter().map(|r| r[t]).collect()).collect();
        CORE_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() {
            // llama.cpp's `attn_output` holds the read of every update ([128, heads, 3 * tokens]); only the last update of
            // a token carries the output, and `new_state` pads the value width to 128.
            let mut o3 = vec![0f32; nt * r * h * d];
            for (t, out) in outs.iter().enumerate() {
                for hd in 0..h { o3[(((t * r + r - 1) * h) + hd) * d..][..dv].copy_from_slice(&out[hd * dv..(hd + 1) * dv]); }
            }
            self.tr("attn_output", il as i32, &o3);
            let mut st = vec![0f32; h * d * d];
            for hd in 0..h { st[hd * d * d..][..dv * d].copy_from_slice(&rec.state[hd * dv * d..(hd + 1) * dv * d]); }
            self.tr("new_state", il as i32, &st);
        }
        let t_tail = std::time::Instant::now();
        // Gate, per-head RMS norm over the value width, then the output projection.
        let mut act: Vec<Vec<f32>> = outs;
        for (t, out) in act.iter_mut().enumerate() {
            for (j, x) in out.iter_mut().enumerate() { *x *= silu(gt[t * h * dv + j]); }
            if self.dumping() { self.tr("dbg_gated", il as i32, out); }
            let mut tmp = vec![0f32; dv];
            for (c, ch) in out.chunks_exact_mut(dv).enumerate() {
                let ones = vec![1f32; dv];
                rms_norm_w(ch, &ones, cfg.eps, &mut tmp);
                for (j, x) in ch.iter_mut().enumerate() { *x = tmp[j] * norm[c * dv + j]; }
            }
            if self.dumping() { self.tr("dbg_normed", il as i32, out); }
        }
        TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_wo = std::time::Instant::now();
        let y = matvec_rows(o, &rows_of(&act));
        WO_NS.fetch_add(t_wo.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// Attention layer: one K/V head, no positions, over the keys the indexer picks (all of them while the context is
    /// no longer than `top_k`).
    fn attention(&self, il: usize, curs: &[Vec<f32>], p0: usize, kv: &mut Kv) -> Vec<Vec<f32>> {
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, k_norm } = &self.layer_at(il).mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (nh, hd, nt) = (cfg.n_head, cfg.head_dim, curs.len());
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let xs = rows_of(curs);
        let mut p = proj(&[q, k, v, idx_k], &xs).into_iter();
        let (qp, kp, vp, ik) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        let mut nk = vec![0f32; id];
        for t in 0..nt {
            layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
            kv.idx.extend(round_f16(&nk));
            kv.k.extend(round_f16(&kp[t * hd..(t + 1) * hd]));
            kv.v.extend(round_f16(&vp[t * hd..(t + 1) * hd]));
        }
        // The indexer is skipped while no query can see more than `top_k` keys.
        let n_kv = p0 + nt;
        let sel_on = n_kv > cfg.idx_top_k;
        let (iq, iw) = if sel_on {
            let normed: Vec<Vec<f32>> = curs.iter().map(|c| { let mut y = vec![0f32; c.len()]; layer_norm(c, &q_norm.0, &q_norm.1, cfg.norm_eps, &mut y); y }).collect();
            (matvec_rows(idx_q, &rows_of(&normed)), matvec_rows(idx_w, &xs))
        } else { (vec![], vec![]) };
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc, ic) = (&kv.k, &kv.v, &kv.idx);
        let t_core = std::time::Instant::now();
        // A decode step takes the card's sparse attention on Vulkan; a prompt chunk, and CUDA, only with `STRATA_NEMO_FAST`.
        let sparse = fast() || nt <= super::dev::ROWS && crate::deepseek::mat::dev_info().is_some_and(|i| i.0 == "vulkan");
        if sel_on && sparse && !self.force_host && !self.dumping()
            && (ih, id, cfg.idx_top_k, nh, hd) == (4, 128, 2048, 16, 256)
            && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            // Release the device lock before projecting the attention output.
            let got = d.lock().unwrap().nemo_sparse(&mut kv.sparse, kc, vc, ic, &qp, &iq, &iw, nt, n_kv);
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let y = matvec_rows(o, &a.chunks_exact(nh * hd).collect::<Vec<_>>());
                return y.chunks_exact(o.rows).map(|c| c.to_vec()).collect();
            }
            kv.sparse = None;
        }
        // The keys each query attends, ascending (None: all that precede it).
        let picks: Vec<Option<Vec<u32>>> = (0..nt).into_par_iter().map(|t| {
            let valid = p0 + t + 1;
            (sel_on && valid > cfg.idx_top_k).then(|| {
                let qs = &iq[t * ih * id..(t + 1) * ih * id];
                let ws = &iw[t * ih..(t + 1) * ih];
                let packed = (ih == 4).then(|| pack_heads::<4>(qs, id));
                let score = |p: usize| {
                    let key = &ic[p * id..(p + 1) * id];
                    let s: f32 = if let Some(q) = &packed {
                        head_dots(q, key).into_iter().zip(ws).map(|(v, &w)| v.max(0.0) * w * wscale).sum()
                    } else {
                        (0..ih).map(|h| dot(&qs[h * id..(h + 1) * id], key).max(0.0) * ws[h] * wscale).sum()
                    };
                    (s, p as u32)
                };
                // A prompt has enough independent queries to keep the pool busy. Only
                // split one query across workers for decode and short prompt tails.
                let mut scored: Vec<_> = if nt >= 4 {
                    (0..valid).map(score).collect()
                } else {
                    (0..valid).into_par_iter().map(score).collect()
                };
                scored.select_nth_unstable_by(cfg.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                scored.truncate(cfg.idx_top_k);
                let mut p: Vec<u32> = scored.into_iter().map(|s| s.1).collect();
                p.sort_unstable();
                p
            })
        }).collect();
        if self.dumping() && sel_on {
            // llama.cpp's `indexer_top_k` layout: a row of `top_k` ids a token; -1 where a token has fewer keys.
            let mut rows = vec![-1i32; nt * cfg.idx_top_k];
            for (t, p) in picks.iter().enumerate() {
                let all: Vec<u32>;
                let p = match p { Some(p) => p, None => { all = (0..(p0 + t + 1) as u32).collect(); &all } };
                for (d, &k) in rows[t * cfg.idx_top_k..].iter_mut().zip(p) { *d = k as i32; }
            }
            self.tr("indexer_top_k", il as i32, &rows.iter().map(|&x| f32::from_bits(x as u32)).collect::<Vec<_>>());
        }
        let mut att = vec![0f32; nt * nh * hd];
        if !sel_on && !self.dumping() && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let got = { let d = d.lock().unwrap(); d.nemo_attn_chunk(&qp, &kv.k, &kv.v, p0, nt, nh, hd, scale) };
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let y = matvec_rows(o, &a.chunks_exact(nh * hd).collect::<Vec<_>>());
                return y.chunks_exact(o.rows).map(|c| c.to_vec()).collect();
            }
        }
        att.par_chunks_mut(nh * hd).zip(picks.into_par_iter()).enumerate().for_each(|(t, (out, picked))| {
            let keys = picked.unwrap_or_else(|| (0..(p0 + t + 1) as u32).collect());
            let n = keys.len();
            if nt >= 4 {
                // A chunk has a task for every token; the heads share the keys, so each K and V row is read once for all of them.
                let mut sc = vec![0f32; nh * n];
                let query = &qp[t * nh * hd..(t + 1) * nh * hd];
                let packed = (nh == 16).then(|| pack_heads::<16>(query, hd));
                for (i, &k) in keys.iter().enumerate() {
                    let kr = &kc[k as usize * hd..(k as usize + 1) * hd];
                    if let Some(q) = &packed {
                        for (h, v) in head_dots(q, kr).into_iter().enumerate() { sc[h * n + i] = v * scale; }
                    } else {
                        for h in 0..nh { sc[h * n + i] = dot(&query[h * hd..(h + 1) * hd], kr) * scale; }
                    }
                }
                for p in sc.chunks_exact_mut(n) {
                    let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                    let mut z = 0f32;
                    for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                    for s in p.iter_mut() { *s /= z; }
                }
                for (i, &k) in keys.iter().enumerate() {
                    let vr = &vc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh {
                        let w = sc[h * n + i];
                        for (x, vv) in out[h * hd..(h + 1) * hd].iter_mut().zip(vr) { *x += w * vv; }
                    }
                }
                return;
            }
            out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let qh = &qp[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = keys.iter().map(|&k| dot(qh, &kc[k as usize * hd..(k as usize + 1) * hd]) * scale).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for (s, &k) in p.iter().zip(&keys) {
                    let w = s / z;
                    for (x, vv) in o.iter_mut().zip(&vc[k as usize * hd..(k as usize + 1) * hd]) { *x += w * vv; }
                }
            });
        });
        ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let y = matvec_rows(o, &att.chunks_exact(nh * hd).collect::<Vec<_>>());
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// The routed experts of a prompt chunk on the GPU: every expert in VRAM or streamed up (`staged`), in groups that
    /// bound the temporary VRAM, each group one `relu2_chunk` call; a group the GPU cannot take runs on the CPU.
    /// Returns the weighted sums of the experts' down rows per token, and the shared expert's down rows (`shared`
    /// when the device path already produced them, else computed from `sh_act`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_chunk(&self, by_e: &std::collections::BTreeMap<usize, Vec<(usize, usize)>>, sels: &[Vec<(usize, f32)>], lat: &[f32],
                         sh_act: &[f32], up_exps: &Mat, down_exps: &Mat, down_sh: &Mat, shared: Option<Vec<f32>>) -> (Vec<Vec<f32>>, Vec<f32>) {
        let cfg = &self.cfg;
        let (ne, nl, nt, k) = (cfg.n_expert, cfg.latent, sels.len(), cfg.n_used);
        let speed = fast() && self.device_moe;
        let cpumin: usize = std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if speed { 4 } else { 24 });
        let exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter().map(|(&e, uses)| {
            // Reserve cache space for hot experts across the model. Otherwise the
            // first few layers can fill it with experts used only once in the prompt.
            if speed && uses.len() <= cpumin {
                let up = up_exps.expert_host(e, ne);
                let down = down_exps.expert_host(e, ne);
                let cached = crate::deepseek::mat::dev::get().is_some_and(|d| {
                    let d = d.lock().unwrap();
                    d.resident(up.data) && d.resident(down.data)
                });
                if !cached { return (e, uses, up.staged(), down.staged()); }
            }
            let (up, down) = (up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false));
            // An expert with only one matrix in VRAM streams both: the call needs them on one device.
            let both = up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED) && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
            if both { (e, uses, up, down) } else { (e, uses, up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) }
        }).collect();
        let resident = exs.iter().filter(|x| x.2.gpu != Some(crate::deepseek::mat::dev::STAGED)).count();
        HITS[0].fetch_add(resident as u64, std::sync::atomic::Ordering::Relaxed);
        HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            const NB: usize = 6;
            let edges = [1usize, 5, 9, 17, 33, usize::MAX];
            let mut cnt = [0usize; NB];
            let mut bts = [0usize; NB];
            let mut tot = 0usize;
            for x in &exs {
                if x.2.gpu != Some(crate::deepseek::mat::dev::STAGED) { continue; }
                let n = x.1.len();
                let b = edges.iter().position(|&e| n < e).unwrap_or(NB - 1);
                cnt[b] += 1;
                bts[b] += x.2.data.len() + x.3.data.len();
                tot += x.2.data.len() + x.3.data.len();
            }
            let names = ["1", "2..4", "5..8", "9..16", "17..32", "33+"];
            let line: Vec<String> = (0..NB).map(|i| format!("{}: {} ({:.1}%)", names[i], cnt[i], if tot > 0 { 100.0 * bts[i] as f64 / tot as f64 } else { 0.0 })).collect();
            eprintln!("CHUNK HIST staged experts {} ({} MiB): {}", cnt.iter().sum::<usize>(), tot >> 20, line.join("  "));
        }
        // Staged experts with at most `STRATA_NEMO_CPUMIN` token uses run on the CPU concurrently with the GPU groups.
        let staged = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu == Some(crate::deepseek::mat::dev::STAGED);
        let (cpu_exs, gpu_exs): (Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>, Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>) =
            exs.iter().partition(|x| cpumin > 0 && staged(x) && x.1.len() <= cpumin);
        let budget = 192usize << 20;
        let sums_gpu = || {
            let mut sums = vec![vec![0f32; nl]; nt];
            let exs = &gpu_exs;
            let mut i = 0;
            while i < exs.len() {
                let (mut j, mut bytes) = (i, 0usize);
                while j < exs.len() && (j == i || bytes + exs[j].2.data.len() + exs[j].3.data.len() <= budget) {
                    if exs[j].2.gpu == Some(crate::deepseek::mat::dev::STAGED) { bytes += exs[j].2.data.len() + exs[j].3.data.len(); }
                    j += 1;
                }
                let g = &exs[i..j];
                let ups: Vec<Mat> = g.iter().map(|x| x.2).collect();
                let downs: Vec<Mat> = g.iter().map(|x| x.3).collect();
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                let t_r2 = std::time::Instant::now();
                let got = if self.device_moe {
                    crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, lat, k, RELU_CLAMP)
                } else { None };
                R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                match got {
                    Some(y) => {
                        if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                            // The same group on the CPU, to compare the GPU kernel with.
                            let mut want = vec![0f32; nt * nl];
                            for x in g {
                                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                                let mut h = matvec_rows(&up, &xs);
                                h.iter_mut().for_each(|v| *v = relu_sqr(*v));
                                let o = matvec_rows(&down, &h.chunks_exact(up.rows).collect::<Vec<_>>());
                                for (&(t, kk), d) in x.1.iter().zip(o.chunks_exact(nl)) { for (a, b) in want[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                            }
                            let num: f32 = want.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
                            let den: f32 = want.iter().map(|a| a * a).sum();
                            eprintln!("CHECK group of {} experts: relu2_chunk vs CPU rel err {:.3e}", g.len(), (num / den).sqrt());
                        }
                        for (s, y) in sums.iter_mut().zip(y.chunks_exact(nl)) { for (a, b) in s.iter_mut().zip(y) { *a += b; } }
                    }
                    None => {
                        let outs: Vec<Vec<f32>> = g.par_iter().map(|x| {
                            let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                            let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                            let mut y = matvec_rows(&up, &xs);
                            y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                            matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                        }).collect();
                        for (x, dy) in g.iter().zip(&outs) {
                            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                        }
                    }
                }
                i = j;
            }
            sums
        };
        let cpu_outs = || -> Vec<Vec<f32>> {
            let t = std::time::Instant::now();
            let r: Vec<Vec<f32>> = cpu_exs.par_iter().map(|x| {
                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                let mut y = matvec_rows(&up, &xs);
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
            }).collect();
            CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            r
        };
        let t_join = std::time::Instant::now();
        // The GPU loop stays on this thread (its staging memcpy is the bottleneck and ran 10% slower on a pool worker);
        // the CPU experts run on the pool from a helper thread.
        let (mut sums, cpu_outs) = std::thread::scope(|sc| {
            let h = sc.spawn(cpu_outs);
            let sums = sums_gpu();
            (sums, h.join().expect("nemochonk: CPU experts"))
        });
        JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The CPU experts' contributions are added after the GPU groups.
        for (x, dy) in cpu_exs.iter().zip(&cpu_outs) {
            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) {
                let w = sels[t][kk].1;
                for (a, b) in sums[t].iter_mut().zip(d) { *a += w * b; }
            }
        }
        let shared = shared.unwrap_or_else(|| matvec_rows(down_sh, &sh_act.chunks_exact(down_sh.cols).collect::<Vec<_>>()));
        (sums, shared)
    }

    /// Per token the experts with the best sigmoid score plus bias, weighted by the plain score, and the (token, slot)
    /// uses of each expert chosen.
    fn select(&self, il: usize, logits: &[f32]) -> (Vec<Vec<(usize, f32)>>, Uses) {
        let Some((_, _, Ffn::Moe { bias, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let cfg = &self.cfg;
        let ne = cfg.n_expert;
        let t_route = std::time::Instant::now();
        let sels: Vec<Vec<(usize, f32)>> = logits.par_chunks_exact(ne).map(|lg| {
            let probs: Vec<f32> = lg.iter().map(|&x| sigmoid(x)).collect();
            let idx = top_experts(&probs, bias, cfg.n_used);
            let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
            if cfg.weights_norm {
                let sum = w.iter().sum::<f32>().max(6.103515625e-5);
                for x in &mut w { *x /= sum; }
            }
            for x in &mut w { *x *= cfg.weights_scale; }
            idx.into_iter().zip(w).collect()
        }).collect();
        if self.dumping() {
            // Expert ids as i32, like llama.cpp's `ffn_moe_topk`.
            let ids: Vec<f32> = sels.iter().flat_map(|s| s.iter().map(|x| f32::from_bits(x.0 as u32))).collect();
            self.tr("ffn_moe_topk", il as i32, &ids);
        }
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
        }
        ROUTE_NS.fetch_add(t_route.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        (sels, by_e)
    }

    /// Latent MoE: routing on `routed`, experts on its 768-wide projection, the shared expert on `curs`.
    fn moe(&self, il: usize, curs: &[Vec<f32>], routed: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, up_exps, down_exps, up_sh, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let cfg = &self.cfg;
        let (ne, nl, nt) = (cfg.n_expert, cfg.latent, curs.len());
        let rs = rows_of(routed);
        // The router, the latent projection and the shared expert's up read inputs that are all ready: one round trip.
        let t_m = std::time::Instant::now();
        let cs = rows_of(curs);
        // One token (decode, no dump): the shared expert's down joins the same round trip, so the grouped expert call below
        // is the only other one. A prompt chunk (no dump) does the same for the whole chunk (`nemo_moe_chunk_in`).
        // `STRATA_NEMO_NOFUSE=1` keeps the separate trips.
        let flat = |v: &[Vec<f32>]| v.iter().flat_map(|r| r.iter().copied()).collect::<Vec<f32>>();
        let fused: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = if self.device_moe && !self.dumping() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none() {
            let dev = || crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap());
            if nt == 1 && nt < gpu_moe_min() {
                dev().and_then(|d| d.nemo_moe_in(gate_inp, lat_down, up_sh, down_sh, &routed[0], &curs[0], RELU_CLAMP))
            } else if nt > 1 {
                let (xr, xc) = (flat(routed), flat(curs));
                dev().and_then(|d| d.nemo_moe_chunk_in(gate_inp, lat_down, up_sh, down_sh, &xr, &xc, nt, RELU_CLAMP))
            } else { None }
        } else { None };
        let (logits, lat, sh_act, pre_shared) = match fused {
            Some((lg, la, sh)) => {
                if nt > 1 && std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                    // The same inputs through the host path, to compare the device chunk with.
                    let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                    let (wl, wla, want_sh) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                    let mut ha = want_sh;
                    ha.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    let wsh = matvec_rows(down_sh, &ha.chunks_exact(down_sh.cols).collect::<Vec<_>>());
                    let rel = |a: &[f32], b: &[f32]| {
                        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
                        (n / d.max(1e-30)).sqrt()
                    };
                    eprintln!("CHECK shared expert layer {il}: rel err {:.3e}", rel(&sh, &wsh));
                    eprintln!("CHECK moe proj layer {il}: logits {:.3e} latent {:.3e}", rel(&lg, &wl), rel(&la, &wla));
                }
                (lg, la, Vec::new(), Some(sh))
            }
            None => {
                let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                let (logits, lat, mut sh_act) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                sh_act.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                (logits, lat, sh_act, None)
            }
        };
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() && nt == 1 { self.tr("ffn_moe_logits", il as i32, &logits); }
        let (sels, by_e) = self.select(il, &logits);
        let big = nt >= gpu_moe_min() && crate::deepseek::mat::dev_info().is_some();
        if big {
            let mut u = self.uses.lock().unwrap();
            let (uses, total) = &mut *u;
            uses.resize((self.layers.len() + self.mtp.is_some() as usize) * ne, 0.0);
            // The first layer with experts starts a chunk.
            if (0..il).all(|l| !matches!(self.layers[l].ffn, Some((_, _, Ffn::Moe { .. })))) {
                uses.iter_mut().for_each(|x| *x *= 0.5);
                *total = 0.5 * *total + nt as f32;
            }
            for (&e, t) in &by_e { uses[il * ne + e] += t.len() as f32; }
        }
        let (sums, shared): (Vec<Vec<f32>>, Vec<f32>) = if big {
            self.moe_experts_chunk(&by_e, &sels, &lat, &sh_act, up_exps, down_exps, down_sh, pre_shared)
        } else {
            let exs = place(up_exps, down_exps, &by_e, ne);
            let gather = |uses: &Vec<(usize, usize)>| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| lat[t * nl..(t + 1) * nl].iter().copied()).collect() };
            if let Some(shared) = pre_shared {
                // The experts in VRAM run as one grouped pair of GEMMs, the others on the CPU at the same time.
                let g: Vec<&Ex> = exs.iter().filter(|x| resident(x)).collect();
                let c: Vec<&Ex> = exs.iter().filter(|x| !resident(x)).collect();
                let (ups, downs): (Vec<Mat>, Vec<Mat>) = g.iter().map(|x| (x.2, x.3)).unzip();
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                let t_join = std::time::Instant::now();
                let (gsum, cpu_out) = rayon::join(|| {
                    let t = std::time::Instant::now();
                    let r = if g.is_empty() { Some(vec![0f32; nt * nl]) } else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, &lat, cfg.n_used, RELU_CLAMP) };
                    GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    r
                }, || { let t = std::time::Instant::now(); let r = cpu_experts(&c, &lat, nl); CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); r });
                JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // A grouped call the GPU refused (a scaled matrix, no room): those experts run on the CPU after all.
                let (mut sums, extra): (Vec<Vec<f32>>, Vec<Vec<f32>>) = match gsum {
                    Some(v) => (v.chunks_exact(nl).map(|c| c.to_vec()).collect(), vec![]),
                    None => (vec![vec![0f32; nl]; nt], cpu_experts(&g, &lat, nl)),
                };
                let list = if extra.is_empty() { c } else { c.into_iter().chain(g).collect() };
                let outs: Vec<Vec<f32>> = cpu_out.into_iter().chain(extra).collect();
                add_cpu(&mut sums, &sels, &list, &outs);
                return self.moe_finish(il, sums, shared, nt);
            }
            // The shared expert's down rides in the round trip of the routed downs.
            let gpu_side = || -> (Vec<Vec<f32>>, Vec<f32>) {
                let t = std::time::Instant::now();
                let r = (|| {
                let g: Vec<_> = exs.iter().filter(|x| resident(x)).collect();
                let x: Vec<f32> = g.iter().flat_map(|x| gather(x.1)).collect();
                let mut y = if g.is_empty() { vec![] } else { matvec_rows_many(&g.iter().map(|x| (x.2, x.1.len())).collect::<Vec<_>>(), &x) };
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                y.extend_from_slice(&sh_act);
                let mut jobs: Vec<(Mat, usize)> = g.iter().map(|x| (x.3, x.1.len())).collect();
                jobs.push((*down_sh, nt));
                let d = matvec_rows_many(&jobs, &y);
                let mut at = 0;
                let outs = g.iter().map(|x| { at += x.1.len() * nl; d[at - x.1.len() * nl..at].to_vec() }).collect();
                (outs, d[at..].to_vec())
                })();
                GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let cpu_side = || -> Vec<Vec<f32>> {
                let t = std::time::Instant::now();
                let c: Vec<_> = exs.iter().filter(|x| !resident(x)).collect();
                let r = c.par_iter().map(|x| {
                    let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                    // An expert with only one matrix in VRAM runs wholly on the CPU: its GPU half would cost a round trip.
                    let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let t_join = std::time::Instant::now();
            let ((mut a, shared), mut b) = rayon::join(gpu_side, cpu_side);
            JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let (mut a, mut b) = (a.drain(..), b.drain(..));
            let res: Vec<Vec<f32>> = exs.iter().map(|x| if resident(x) { a.next().unwrap() } else { b.next().unwrap() }).collect();
            let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
            for (x, dy) in exs.iter().zip(&res) {
                for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
            }
        // The experts of a token are summed in its selection order.
        let sums: Vec<Vec<f32>> = (0..nt).map(|t| {
            let mut sum = vec![0f32; nl];
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]) { for j in 0..nl { sum[j] += w * d[j]; } }
            sum
        }).collect();
        (sums, shared)
        };
        self.moe_finish(il, sums, shared, nt)
    }

    /// The latent sums of a MoE layer: normed, projected back up, and the shared expert's rows added.
    fn moe_finish(&self, il: usize, sums: Vec<Vec<f32>>, shared: Vec<f32>, nt: usize) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { lat_up, routed_norm, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let (cfg, nl) = (&self.cfg, self.cfg.latent);
        debug_assert_eq!(sums.len(), nt);
        let mut latent: Vec<Vec<f32>> = sums.iter().map(|sum| {
            let mut out = vec![0f32; nl];
            rms_norm_w(sum, routed_norm, cfg.eps, &mut out);
            out
        }).collect();
        let t_m = std::time::Instant::now();
        let up = matvec_rows(lat_up, &rows_of(&latent));
        M_UP_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        latent.clear();
        up.chunks_exact(lat_up.rows).zip(shared.chunks_exact(down_sh.rows)).map(|(u, s)| u.iter().zip(s).map(|(a, b)| a + b).collect()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_scores_match_scalar_attention_and_indexer() {
        fn check<const H: usize>(width: usize) {
            let query: Vec<_> = (0..H * width).map(|i| (i as f32 * 0.031).sin()).collect();
            let packed = pack_heads::<H>(&query, width);
            for offset in [0, 1, 23] {
                let key = &query[offset..offset + width];
                let scores = head_dots(&packed, key);
                for (score, q) in scores.iter().zip(query.chunks_exact(width)) {
                    assert_eq!(score.to_bits(), dot(q, key).to_bits());
                }
            }
        }
        check::<4>(128);
        check::<16>(256);
    }

    #[test]
    fn router_matches_full_sort_at_ties() {
        let p: Vec<_> = (0..256).map(|i| (i * 13 % 16) as f32 / 16.0).collect();
        let b: Vec<_> = (0..256).map(|i| (i % 3) as f32 / 8.0).collect();
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|&i, &j| (p[j] + b[j]).total_cmp(&(p[i] + b[i])));
        for n in [0, 1, 8, 24, 255, 256] {
            assert_eq!(top_experts(&p, &b, n), ids[..n]);
        }
    }

    #[test]
    fn f16_runs_as_a_plain_matrix_only() {
        use crate::quant::GgmlType::*;
        assert!(gpu_ok(F16, "vulkan", false) && gpu_ok(F16, "cuda", false));
        assert!(!gpu_ok(F16, "vulkan", true) && !gpu_ok(F16, "cuda", true), "F16 experts have no kernels");
        assert!(gpu_ok(MXFP4, "vulkan", true) && gpu_ok(MXFP4, "hip", true) && !gpu_ok(MXFP4, "cuda", true));
        assert!(gpu_ok(BF16, "vulkan", true) && gpu_ok(Q4K, "cuda", true));
    }

    #[test]
    fn relu_clamp_squares_the_clamped_value() {
        assert_eq!(relu_sqr(-3.0), 0.0);
        assert!((relu_sqr(2.0) - (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2)).abs() < 1e-6);
        assert!(relu_sqr(1000.0) < 256.0 + 1e-3);
    }

    #[test]
    fn l2_norm_matches_llama_cpp() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn softplus_is_stable() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) > 0.0);
    }
}
