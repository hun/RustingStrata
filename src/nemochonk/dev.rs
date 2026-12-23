//! NemoChonk decode with the residual streams on the GPU: one token at a time, or a token and its MTP draft, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it.
//! The attention runs here for a context of at most `CTX` keys, the model's indexer `top_k`: until then the indexer keeps
//! every key, so it needs no selection. Past that an attention layer reads its input back and runs from the host's caches
//! (`mixer_in`, `mixer_out`); the recurrent layers stay on the device.
use crate::backend::Buf;
use crate::deepseek::mat::{Mat, dev::{Dev, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Rows of the device K/V and indexer caches of an attention layer.
pub(super) const CTX: usize = 2048;

/// Tokens one device forward takes with an MTP head: the token and its draft.
pub(super) const ROWS: usize = 2;

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf }

/// `rnorm`: the MoE's `routed_norm`, with `NemoDev::ov`.
pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)>, pub rnorm: Option<Buf> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct NemoDev {
    pub n: usize,
    /// The buffers below hold a row (or three streams, `xs`) for each of up to `ROWS` tokens.
    pub xs: Buf,
    pub cur: Buf,
    /// For each token the block input of the FFN and the router input, `n` floats each, read back together.
    pub fin: Buf,
    pub upd: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    pub att: Buf,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub layers: Vec<DevLayer>,
    /// `STRATA_NEMO_OVERLAP`: the FFN runs on the queue too.
    pub ov: Option<Overlap>,
}

/// Buffers of the decode order that keeps the queue filled while the host runs experts (`NemoModel::ffn_queued`). Every
/// device write goes to the one main queue, so a device buffer may be reused while earlier work still reads it. The
/// host's own writes are not on that queue: each layer has its own part of `mail` for them, written once a forward, and a
/// forward ends with the queue empty.
pub(super) struct Overlap {
    ne: usize,
    nl: usize,
    /// Tokens and experts a token the parts of `mail` are sized for.
    cap: usize,
    k: usize,
    /// For `cap` tokens the router logits and the latents (contiguous), the FFN's up rows, the shared expert's rows, the
    /// normed latent sums, and the sums of a layer without experts on the card.
    buf: Buf,
    act: usize,
    mail: Buf,
    host: HostPtr,
    seq: std::sync::atomic::AtomicU32,
}

struct HostPtr(*mut u32);
// SAFETY: the mapping lives as long as `Overlap::mail`; one forward at a time uses it (`&mut NemoModel`).
unsafe impl Send for HostPtr {}
unsafe impl Sync for HostPtr {}

impl Overlap {
    /// Words before the router rows in `mail`: the flag, on a cache line of its own.
    const HEAD: usize = 16;

    #[allow(clippy::too_many_arguments)]
    pub fn new(d: &Dev, layers: usize, ne: usize, nl: usize, k: usize, cap: usize, act: usize, n: usize) -> Option<Self> {
        let (mail, host) = be(d).host_mailbox(Self::HEAD + cap * (ne + nl) + layers * cap * (Self::meta(k) + nl)).ok()?;
        Some(Overlap { ne, nl, cap, k, buf: zeros(d, cap * (ne + nl + act + n + 2 * nl))?, act, mail, host: HostPtr(host), seq: Default::default() })
    }

    /// Words of a token's part of the index lists of `Dev::relu2_queue`: two 4-word tiles, a row index, a weight and an
    /// inverse index for each of its `k` experts.
    fn meta(k: usize) -> usize { 11 * k }

    /// Device address of part `i` of `buf`: latents, up rows, shared rows, normed sums, sums.
    fn at(&self, i: usize, n: usize) -> u64 {
        let sizes = [self.ne, self.nl, self.act, n, self.nl];
        self.buf.addr() + 4 * (self.cap * sizes[..=i].iter().sum::<usize>()) as u64
    }

    /// Copy `v` into layer `il`'s part of `mail`, at its index lists or (`sums`) after them; its device address.
    fn post(&self, il: usize, sums: bool, v: &[u8]) -> Option<u64> {
        let (meta, nl) = (self.cap * Self::meta(self.k), self.cap * self.nl);
        if v.len() > 4 * if sums { nl } else { meta } { return None; }
        let at = Self::HEAD + self.cap * (self.ne + self.nl) + il * (meta + nl) + if sums { meta } else { 0 };
        // SAFETY: in the mapping by the check above; no queued copy reads this layer's part (see `Overlap`).
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.host.0.add(at).cast(), v.len()) };
        Some(self.mail.addr() + 4 * at as u64)
    }

    /// Wait for the router rows of `NemoDev::route` number `seq`: the logits and the latents of `nt` tokens. Takes no
    /// device lock and leaves the work queued behind them running.
    pub fn wait(&self, seq: u32, nt: usize) -> (&[f32], &[f32]) {
        let t = std::time::Instant::now();
        let mut n = 0u32;
        // SAFETY: the mapping holds the flag and the rows; `nemo_copy` writes the flag after them.
        while unsafe { std::ptr::read_volatile(self.host.0) } != seq {
            std::hint::spin_loop();
            n = n.wrapping_add(1);
            assert!(n % (1 << 16) != 0 || t.elapsed().as_secs() < 10, "nemochonk: the card did not return the router's rows");
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        let rows = unsafe { std::slice::from_raw_parts(self.host.0.add(Self::HEAD).cast::<f32>(), nt * (self.ne + self.nl)) };
        rows.split_at(nt * self.ne)
    }
}

/// Dimensions the attention ops need.
#[derive(Clone, Copy)]
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    d.small_f32(v)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> {
    if 4 * n > 1 << 20 { be(d).zeros::<f32>(n).ok() } else { d.small_f32(&vec![0f32; n]) }
}

pub(super) fn hc_buf(d: &Dev, read: &[f32], write: &[f32], mix: &[f32]) -> Option<DevHc> {
    let all: Vec<f32> = read.iter().chain(write).chain(mix).copied().collect();
    upload(d, &all).map(DevHc)
}

impl DevHc {
    fn read(&self) -> u64 { self.0.addr() }
    fn write(&self) -> u64 { self.0.addr() + 12 }
    fn mix(&self) -> u64 { self.0.addr() + 24 }
}

/// Matrices of one op, all in VRAM on the first GPU.
fn resident(d: &Dev, ms: &[&Mat]) -> bool { ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED)) }

impl NemoDev {
    fn a(b: &Buf) -> u64 { b.addr() }

    /// Row `t` of a buffer of `n`-float rows.
    fn row(b: &Buf, t: usize, n: usize) -> u64 { b.addr() + 4 * (t * n) as u64 }

    /// The embedding of token `t` into all three of its streams.
    pub fn embed(&self, d: &Dev, t: usize, emb: &[f32]) -> Option<()> {
        be(d).put(&emb.repeat(3), &self.xs, 3 * t * self.n).ok()
    }

    /// The router inputs of layer `il` (the streams before its mixer) into the second half of the rows of `fin`.
    pub fn route_read(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * self.n), Self::a(w), Self::a(norm), Self::row(&self.fin, 2 * t + 1, self.n), self.n, eps).ok()?; }
        Some(())
    }

    /// The mixer's block inputs, then the mixer into `upd`, then the stream writes.
    fn mixer_io(&self, d: &Dev, il: usize, nt: usize, eps: f32, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let (l, n) = (&self.layers[il], self.n);
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * n), l.attn_hc.read(), Self::a(&l.attn_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
        run()?;
        for t in 0..nt { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), l.attn_hc.mix(), l.attn_hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
    }

    /// The mixer's block inputs of layer `il`, read back: for an attention layer that runs from the host's caches.
    pub fn mixer_in(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<Vec<Vec<f32>>> {
        let (l, n) = (&self.layers[il], self.n);
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * n), l.attn_hc.read(), Self::a(&l.attn_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        Some(be(d).get::<f32>(&self.cur, 0, nt * n).ok()?.chunks_exact(n).map(|c| c.to_vec()).collect())
    }

    /// The mixer outputs of layer `il` go up and into the streams (queued): the other half of `mixer_in`.
    pub fn mixer_out(&self, d: &Dev, il: usize, upd: &[Vec<f32>]) -> Option<()> {
        let (l, n) = (&self.layers[il], self.n);
        be(d).put(&upd.concat(), &self.upd, 0).ok()?;
        for t in 0..upd.len() { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), l.attn_hc.mix(), l.attn_hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
    }

    /// Recurrent layer `il`, queued. `snap`: keep the state after the first token (`Dev::nemo_gdp_restore`).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, nt: usize, snap: bool, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, nt, eps, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, nt, snap, h, dk, dv, r, eps, 1e-6, dmin))
    }

    /// Attention layer `il` on the tokens at `pos..pos + nt`, queued: q, k, v and the indexer key from the block inputs, then
    /// token by token the cache row and the attention over the keys up to its own, then the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 5], norm_eps: f32, dims: AttnDims, pos: usize, nt: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        if !resident(d, &ms) || pos + nt > CTX { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, nt, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            let mv = |i: usize, x: u64, xs: usize, y: &Buf, ys: usize| if nt == 1 { b.gemv(&ts[i], x, Self::a(y)).ok() } else { b.gemvn(&ts[i], x, xs, Self::a(y), ys, nt).ok() };
            mv(0, cur, self.n, &self.q, nh * hd)?;
            mv(1, cur, self.n, &self.k, hd)?;
            mv(2, cur, self.n, &self.v, hd)?;
            mv(3, cur, self.n, &self.ik, id)?;
            for t in 0..nt {
                b.nemo_kv(Self::row(&self.k, t, hd), Self::row(&self.v, t, hd), Self::row(&self.ik, t, id), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos + t, hd, id, norm_eps).ok()?;
                b.nemo_attn(Self::row(&self.q, t, nh * hd), Self::a(&kv.kc), Self::a(&kv.vc), Self::row(&self.att, t, nh * hd), pos + t + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            }
            mv(4, Self::a(&self.att), nh * hd, &self.upd, self.n)
        })?;
        drop(owned);
        Some(())
    }

    /// The FFN's block inputs of layer `il` into the first half of the rows of `fin` (queued).
    fn ffn_read(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * n), f.hc.read(), Self::a(&f.norm), Self::row(&self.fin, 2 * t, n), n, eps).ok()?; }
        Some(())
    }

    /// The FFN's block inputs and router inputs of layer `il`, read back in one trip.
    #[allow(clippy::type_complexity)]
    pub fn ffn_in(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        self.ffn_read(d, il, nt, eps)?;
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * nt * n } else { (2 * nt - 1) * n }).ok()?;
        let rows: Vec<Vec<f32>> = v.chunks_exact(n).map(|c| c.to_vec()).collect();
        let (mut curs, mut routed) = (vec![], vec![]);
        for (i, r) in rows.into_iter().enumerate() { if i % 2 == 0 { curs.push(r) } else { routed.push(r) } }
        Some((curs, routed))
    }

    /// The FFN's outputs of layer `il` go up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[Vec<f32>]) -> Option<()> {
        be(d).put(&upd.concat(), &self.upd, 0).ok()?;
        self.ffn_write(d, il, upd.len())
    }

    /// The FFN's outputs in `upd` into the streams (queued).
    fn ffn_write(&self, d: &Dev, il: usize, nt: usize) -> Option<()> {
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        for t in 0..nt { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), f.hc.mix(), f.hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
    }

    /// `ms[i]` on the `nt` rows at `xs[i]` = (address, stride in floats) into the rows at `ys[i]` (queued). `one`: the
    /// one-row GEMV, where the readback path takes it, so both give the same bits.
    fn mvs(&self, d: &Dev, ms: &[&Mat], xs: &[(u64, usize)], ys: &[u64], nt: usize, one: bool) -> Option<()> {
        if !resident(d, ms) { return None; }
        let (p, all) = (&d.parts[0], ms.iter().map(|m| **m).collect::<Vec<_>>());
        // All resident: `owned` holds no staged copy the launches would read.
        let (_owned, ts) = d.tensors(p, &[&all[..]])?;
        for ((t, &(x, s)), &y) in ts.iter().zip(xs).zip(ys) {
            if one { p.be.gemv(t, x, y) } else { p.be.gemvn(t, x, s, y, t.rows, nt) }.ok()?;
        }
        Some(())
    }

    /// Router logits and latents of layer `il`'s router inputs (`route_read`), queued with their copy to the host; the
    /// number `Overlap::wait` takes.
    pub fn route(&self, d: &Dev, gate: &Mat, lat_down: &Mat, nt: usize) -> Option<u32> {
        let ov = self.ov.as_ref()?;
        // The rows of `nt` tokens are contiguous, for the one copy.
        let (lg, la) = (ov.buf.addr(), ov.buf.addr() + 4 * (nt * ov.ne) as u64);
        let x = (Self::row(&self.fin, 1, self.n), 2 * self.n);
        self.mvs(d, &[gate, lat_down], &[x, x], &[lg, la], nt, nt == 1)?;
        let seq = ov.seq.fetch_add(1, Relaxed).wrapping_add(1);
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        be(d).nemo_copy(lg, ov.mail.addr() + 4 * Overlap::HEAD as u64, nt * (ov.ne + ov.nl), Some((ov.mail.addr(), seq))).ok()?;
        Some(seq)
    }

    /// The FFN block inputs of layer `il` and, on them, `up`, the clamped squared ReLU and `down`, queued: a dense FFN with
    /// its stream write, or (`shared`) the shared expert, whose rows stay for `moe_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn ffn_dev(&self, d: &Dev, il: usize, up: &Mat, down: &Mat, shared: bool, nt: usize, eps: f32, lim: f32) -> Option<()> {
        let ov = self.ov.as_ref()?;
        self.ffn_read(d, il, nt, eps)?;
        let one = shared && nt == 1;
        let (act, y) = (ov.at(1, self.n), if shared { ov.at(2, self.n) } else { Self::a(&self.upd) });
        self.mvs(d, &[up], &[(Self::a(&self.fin), 2 * self.n)], &[act], nt, one)?;
        be(d).relu_sqr(act, nt * up.rows, lim).ok()?;
        self.mvs(d, &[down], &[(act, up.rows)], &[y], nt, one)?;
        if shared { Some(()) } else { self.ffn_write(d, il, nt) }
    }

    /// Resident experts of layer `il` on the card's latents, queued (`Dev::relu2_queue`): the buffer with their sums.
    pub fn experts(&self, d: &Dev, il: usize, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], nt: usize, lim: f32) -> Option<Buf> {
        let ov = self.ov.as_ref()?;
        d.relu2_queue(ups, downs, pairs, ov.buf.addr() + 4 * (nt * ov.ne) as u64, nt, ov.k, lim,
            &|meta, to| be(d).nemo_copy(ov.post(il, false, meta)?, to.addr(), meta.len() / 4, None).ok())
    }

    /// The rest of MoE layer `il`, queued: the card's expert sums (`experts`) plus the host's `cpu`, normed, projected up,
    /// the shared expert's rows added, and the stream write.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_out(&self, d: &Dev, il: usize, lat_up: &Mat, sums: Option<&Buf>, cpu: Option<&[f32]>, nt: usize, eps: f32) -> Option<()> {
        let (ov, b, n) = (self.ov.as_ref()?, be(d), self.n);
        let host = match cpu {
            // SAFETY: plain f32 data as bytes.
            Some(v) => Some(ov.post(il, true, unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) })?),
            None => None,
        };
        let s = match (sums, host) {
            (Some(s), Some(h)) => { b.add(s.addr(), h, nt * ov.nl).ok()?; s.addr() }
            (Some(s), None) => s.addr(),
            (None, h) => { b.nemo_copy(h?, ov.at(4, n), nt * ov.nl, None).ok()?; ov.at(4, n) }
        };
        b.rms_norm(s, ov.nl, Self::a(self.layers[il].ffn.as_ref()?.rnorm.as_ref()?), ov.at(3, n), ov.nl, ov.nl, nt, eps).ok()?;
        self.mvs(d, &[lat_up], &[(ov.at(3, n), ov.nl)], &[Self::a(&self.upd)], nt, false)?;
        b.add(Self::a(&self.upd), ov.at(2, n), nt * n).ok()?;
        self.ffn_write(d, il, nt)
    }

    /// The three streams of the first token (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head: the streams weighted and normed, then the output projection. Returns the logits of tokens `from..nt` (none
    /// when `from == nt`) and, with `rows`, the normed row of every token.
    pub fn head(&self, d: &Dev, out_w: &Mat, nt: usize, from: usize, rows: bool, eps: f32) -> Option<(Vec<f32>, Vec<Vec<f32>>)> {
        if !resident(d, &[out_w]) { return None; }
        let (p, n) = (&d.parts[0], self.n);
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        for t in 0..nt { p.be.nemo_read(Self::row(&self.xs, t, 3 * n), Self::a(&self.head_read), Self::a(&self.out_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
        let want = nt - from;
        match want {
            0 => {}
            1 => p.be.gemv(&ts[0], Self::row(&self.cur, from, n), Self::a(&self.logits)).ok()?,
            _ => p.be.gemvn(&ts[0], Self::row(&self.cur, from, n), n, Self::a(&self.logits), out_w.rows, want).ok()?,
        }
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = if want > 0 { p.be.get::<f32>(&self.logits, 0, want * out_w.rows).ok()? } else { vec![] };
        let hs = if rows { p.be.get::<f32>(&self.cur, 0, nt * n).ok()?.chunks_exact(n).map(|c| c.to_vec()).collect() } else { vec![] };
        drop(owned);
        Some((y, hs))
    }

    /// Rows `0..rows` of layer `il`'s caches: K, V, indexer keys.
    pub fn kv_down(&self, d: &Dev, il: usize, rows: usize, dims: AttnDims) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let kv = self.layers[il].kv.as_ref()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let b = be(d);
        Some((b.get(&kv.kc, 0, rows * dims.hd).ok()?, b.get(&kv.vc, 0, rows * dims.hd).ok()?, b.get(&kv.ic, 0, rows * dims.id).ok()?))
    }

    /// Replace layer `il`'s caches with the host's rows.
    pub fn kv_up(&self, d: &Dev, il: usize, k: &[f32], v: &[f32], idx: &[f32]) -> Option<()> {
        let kv = self.layers[il].kv.as_ref()?;
        let b = be(d);
        if !k.is_empty() { b.put(k, &kv.kc, 0).ok()?; b.put(v, &kv.vc, 0).ok()?; b.put(idx, &kv.ic, 0).ok()?; }
        Some(())
    }
}
