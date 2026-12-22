//! Read-ahead of the experts the CPU worker computes (`STRATA_CPU_WARM=N`, off by default; CUDA, hyper-connections).
//!
//! An expert that is not in VRAM is 1.7 MB of weights (Qwen4-35B-A3B at 4 bits) that come from RAM while the GPU waits
//! in `moe_combine`, and a desktop's RAM gives 12 threads no more than 6. Between two requests the GPU runs the next
//! layer's mixer and the expert threads only spin. So right before that mixer the GPU sends its guess of the layer's
//! router input (`hc_guess`: the FFN read of the streams as they are, with averaged gates), the threads rank the
//! layer's experts with its own router and read the likeliest ones that are not in VRAM into their caches until the
//! request comes. Each thread reads the rows it computes later (`cpu_moe::part_rows`), which keeps them in its own L2.
//! The request alone says which experts run, and `cpu_moe` computes them with the same kernels: a wrong guess costs
//! memory traffic and never changes a result.

use crate::cpu_moe::{Q8K, int_dot, part_rows, quantize_q8k};
use crate::model::Model;
use crate::quant::GgmlType;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, LazyLock, OnceLock};

/// Most tokens of a forward that get a guess (a longer verify leaves too little time to read).
pub const ROWS: usize = 4;
/// What a word of the guess holds until the GPU writes it (a NaN the GPU does not produce).
pub const NO_GUESS: u32 = u32::MAX;
/// Words of the guess area of a mailbox for rows of `n`: the token count, then from `HEAD` on the rows.
pub const HEAD: usize = 16;
pub fn words(n: usize) -> usize { HEAD + ROWS * n }

/// `STRATA_CPU_WARM=N`: the most experts read ahead for a layer; 0 is off.
pub fn max_experts() -> usize {
    static N: LazyLock<usize> = LazyLock::new(|| std::env::var("STRATA_CPU_WARM").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    *N
}

static NEED: AtomicU64 = AtomicU64::new(0);
static HIT: AtomicU64 = AtomicU64::new(0);
static READ: AtomicU64 = AtomicU64::new(0);

/// The end-of-run line, when the read-ahead was on and the CPU had experts to run.
pub fn report() -> Option<String> {
    let (need, hit, read) = (NEED.load(Relaxed), HIT.load(Relaxed), READ.load(Relaxed));
    (need > 0).then(|| format!("expert read-ahead: {hit} of {need} CPU experts were read before the GPU asked ({:.1}%), {read} read in all", 100.0 * hit as f64 / need as f64))
}

struct Guess { raw: Vec<Vec<f32>>, xq: Vec<Vec<Q8K>> }

pub struct Warm {
    max: usize,
    n: usize,
    k: usize,
    n_expert: usize,
    /// The router of each layer as Q8_0 rows, one an expert (empty: no read-ahead there).
    gates: Vec<Vec<u8>>,
    gate_rb: usize,
    on_card: Vec<Option<Arc<Vec<AtomicBool>>>>,
    /// Per layer, how far the router's input was from the guess on average (decaying), added to the next guess.
    bias: Vec<Vec<f32>>,
    // The layer being read ahead: the guess, the scores (`n_expert` a token) and the threads that have scored their part,
    // the experts to read (best first) and how many of them each thread has read.
    guess: OnceLock<Guess>,
    scores: Vec<AtomicU32>,
    scored: AtomicUsize,
    order: OnceLock<Vec<usize>>,
    read: Vec<AtomicUsize>,
}

impl Warm {
    /// `on_card`: per layer, which experts are in VRAM (`expert_cache::LayerExperts::on_card`).
    pub fn new(m: &Model, layers: &[usize], on_card: Vec<Option<Arc<Vec<AtomicBool>>>>, threads: usize) -> Option<Warm> {
        let (n, n_expert) = (m.cfg.n_embd, m.cfg.n_expert);
        int_dot(GgmlType::Q8_0)?;
        if n % 256 != 0 { return None; }
        let mut gates = vec![Vec::new(); layers.iter().max()? + 1];
        let mut row = vec![0f32; n];
        for &il in layers {
            let Ok(t) = m.w.layer(il, "ffn_gate_inp.weight") else { continue };
            if t.rows != n_expert || t.cols != n { continue; }
            for r in t.data.chunks_exact(t.row_bytes()) {
                crate::quant::dequant_row(t.ty, r, &mut row);
                for b in row.chunks_exact(32) {
                    let d = b.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                    gates[il].extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    gates[il].extend(b.iter().map(|v| if d > 0.0 { (v / d).round() as i8 as u8 } else { 0 }));
                }
            }
        }
        Some(Warm {
            max: max_experts(), n, k: m.cfg.n_expert_used, n_expert, gate_rb: n / 32 * 34, on_card, bias: vec![Vec::new(); gates.len()], gates,
            guess: OnceLock::new(), scores: (0..ROWS * n_expert).map(|_| AtomicU32::new(0)).collect(), scored: AtomicUsize::new(0),
            order: OnceLock::new(), read: (0..threads).map(|_| AtomicUsize::new(0)).collect(),
        })
    }

    /// Thread `me`'s share of the read-ahead for layer `il`, until `stop`. `at`: the layer's guess area.
    pub fn work(&self, m: &Model, il: usize, at: *const u32, me: usize, stop: &dyn Fn() -> bool) {
        if self.gates[il].is_empty() { return; }
        if me == 0 && let Some(g) = self.take(il, at, stop) { let _ = self.guess.set(g); }
        let Some(g) = wait(&self.guess, stop) else { return };
        let parts = self.read.len();
        let dot = int_dot(GgmlType::Q8_0).unwrap();
        for e in part_rows(self.n_expert, parts, me) {
            for (t, x) in g.xq.iter().enumerate() {
                let s = dot(&self.gates[il][e * self.gate_rb..(e + 1) * self.gate_rb], x);
                self.scores[t * self.n_expert + e].store(s.to_bits(), Relaxed);
            }
        }
        if self.scored.fetch_add(1, AcqRel) + 1 == parts { let _ = self.order.set(self.rank(il, g.xq.len())); }
        let Some(order) = wait(&self.order, stop) else { return };
        for (i, &e) in order.iter().enumerate() {
            let mats = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].map(|s| m.w.layer(il, s).map(|t| t.expert(e, self.n_expert)));
            let [Ok(g), Ok(u), Ok(d)] = mats else { return };
            // Gate and up rows are one range for `part_rows`, as in `cpu_moe`.
            let r = part_rows(g.rows + u.rows, parts, me);
            let gr = r.start.min(g.rows)..r.end.min(g.rows);
            let ur = r.start.max(g.rows) - g.rows..r.end.max(g.rows) - g.rows;
            for (t, r) in [(&g, gr), (&u, ur), (&d, part_rows(d.rows, parts, me))] {
                for page in t.data[r.start * t.row_bytes()..r.end * t.row_bytes()].chunks(4096) {
                    if stop() { return; }
                    for line in page.chunks(64) { std::hint::black_box(unsafe { line.as_ptr().read_volatile() }); }
                }
            }
            self.read[me].store(i + 1, Relaxed);
        }
    }

    /// The GPU's guess at `at` once all of its words are there (they come in any order), or None on `stop`.
    fn take(&self, il: usize, at: *const u32, stop: &dyn Fn() -> bool) -> Option<Guess> {
        let word = |i: usize| {
            let mut spins = 0u32;
            loop {
                let w = unsafe { at.add(i).read_volatile() };
                if w != NO_GUESS { return Some(w); }
                spins += 1;
                if spins % 16 == 0 && stop() { return None; }
                std::hint::spin_loop();
            }
        };
        let nt = (word(0)? as usize).min(ROWS);
        let mut g = Guess { raw: Vec::with_capacity(nt), xq: Vec::with_capacity(nt) };
        for t in 0..nt {
            let mut x = vec![0f32; self.n];
            for (i, v) in x.iter_mut().enumerate() { *v = f32::from_bits(word(HEAD + t * self.n + i)?); }
            let b = &self.bias[il];
            g.xq.push(if b.is_empty() { quantize_q8k(&x) } else { quantize_q8k(&x.iter().zip(b).map(|(x, b)| x + b).collect::<Vec<_>>()) });
            g.raw.push(x);
        }
        Some(g)
    }

    /// The experts of layer `il` to read, likeliest first: by how far above (or below) the last routed place some token
    /// scores them, without those in VRAM.
    fn rank(&self, il: usize, nt: usize) -> Vec<usize> {
        let n = self.n_expert;
        let mut best = vec![f32::MIN; n];
        for t in 0..nt {
            let s: Vec<f32> = self.scores[t * n..(t + 1) * n].iter().map(|a| f32::from_bits(a.load(Relaxed))).collect();
            let mean = s.iter().sum::<f32>() / n as f32;
            let sd = (s.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n as f32).sqrt().max(1e-9);
            let mut top = s.clone();
            let kth = *top.select_nth_unstable_by(self.k.clamp(1, n) - 1, |a, b| b.total_cmp(a)).1;
            for (b, x) in best.iter_mut().zip(&s) { *b = b.max((x - kth) / sd); }
        }
        let on_card = self.on_card[il].as_deref();
        let mut v: Vec<usize> = (0..n).filter(|&e| on_card.is_none_or(|c| !c[e].load(Relaxed))).collect();
        v.sort_unstable_by(|&a, &b| best[b].total_cmp(&best[a]));
        v.truncate(self.max);
        v
    }

    /// The request of layer `il` came and its experts are done: count the experts read in time, learn from the router's
    /// real input `h(t)`, and clear the guess for the next forward. `need`: the CPU's experts (empty for a skipped layer).
    pub fn finish(&mut self, il: usize, at: *mut u32, need: &mut Vec<usize>, nt: usize, h: impl Fn(usize) -> *const f32) {
        need.sort_unstable();
        need.dedup();
        let g = self.guess.take();
        let order = self.order.take().unwrap_or_default();
        let done = self.read.iter().map(|r| r.swap(0, Relaxed)).min().unwrap_or(0);
        self.scored.store(0, Relaxed);
        NEED.fetch_add(need.len() as u64, Relaxed);
        HIT.fetch_add(need.iter().filter(|e| order[..done].contains(e)).count() as u64, Relaxed);
        READ.fetch_add(done as u64, Relaxed);
        let rows = g.as_ref().map_or(ROWS, |g| g.raw.len());
        if let Some(g) = g.filter(|g| !need.is_empty() && g.raw.len() == nt) {
            let b = &mut self.bias[il];
            let (keep, add) = if b.is_empty() { b.resize(self.n, 0.0); (0.0, 1.0) } else { (0.9, 0.1) };
            for (i, b) in b.iter_mut().enumerate() {
                let d: f32 = g.raw.iter().enumerate().map(|(t, x)| unsafe { h(t).add(i).read_volatile() } - x[i]).sum();
                *b = *b * keep + d / nt as f32 * add;
            }
        }
        clear(at, rows * self.n);
    }
}

/// Mark the guess area at `at` as not written, up to `n` values of its rows.
pub fn clear(at: *mut u32, n: usize) {
    unsafe {
        at.write_volatile(NO_GUESS);
        std::ptr::write_bytes(at.add(HEAD), 0xff, n);
    }
}

/// `c`'s value once some thread has set it, or None on `stop`.
fn wait<'a, T>(c: &'a OnceLock<T>, stop: &dyn Fn() -> bool) -> Option<&'a T> {
    loop {
        if let Some(v) = c.get() { return Some(v); }
        if stop() { return None; }
        std::hint::spin_loop();
    }
}
