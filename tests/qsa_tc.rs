//! QSA prefill on Turing's tensor cores (`STRATA_TURING_QSA=1`, `--kv q4`) against the kernels it replaces: `qsa_pick` picks
//! the blocks of `qsa_select` but for near ties, and `attn_prefill_sel` gives the output of the fp32 gather over the same
//! cells. Its own process, since the kernel module is compiled per KV format and the switch is read at device creation.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::cuda::Gpu;
use rusting_strata::gpu_model::GpuModel;
use rusting_strata::{gguf::Gguf, model::{Model, State}, tokenizer::Tokenizer};

/// Normal-ish values in about [-1.7, 1.7], another sequence for each seed.
fn rnd(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut u = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s >> 8) as f32 / 8388608.0 - 1.0 };
    (0..n).map(|_| (u() + u() + u()) * 0.577).collect()
}

#[test]
fn qsa_tc_matches_the_kernels_it_replaces() {
    let _gpu = common::gpu_lock();
    unsafe {
        std::env::set_var("STRATA_KV", "q4");
        std::env::set_var("STRATA_TURING_QSA", "1");
    }
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: cuda: {e:#}"); return; }
        Err(e) => panic!("{e:#}"),
    };
    let g: &dyn Backend = &gpu;
    let (nh, nkv, hd, top, ctx) = (16usize, 2usize, 256usize, 512usize, 12288usize);
    if !g.has_qsa_tc(nh, nkv, hd) { eprintln!("SKIP: no Turing tensor cores"); return; }
    let (nbs, sst, ist, kv) = (ctx / 4, 1 + 4 * top + 4, top + 4, nkv * hd);
    let pool = up(g, &rnd(nbs * 128, 1));
    // The cache as prefill writes it.
    let (kc, vc) = (g.zeros::<u8>(ctx * nkv * 144).unwrap(), g.zeros::<u8>(ctx * nkv * 144).unwrap());
    let (k, v) = (up(g, &rnd(2048 * kv, 2)), up(g, &rnd(2048 * kv, 3)));
    for p in (0..ctx).step_by(2048) {
        let step = up(g, &[p as i32, 0]);
        // Shifted by whole rows, so the cache does not repeat every 2048 positions.
        let o = (4 * kv * (p / 64)) as u64;
        g.kv_store(k.addr() + o, v.addr() + o, kc.addr(), vc.addr(), kv, 2048 - p / 64, step.addr(), hd).unwrap();
        g.sync().unwrap();
    }
    // All rows dense; crossing `top` blocks; past it from a position inside a block, with a partial last CTA.
    for (pos, t) in [(0usize, 300usize), (1990, 200), (9001, 130)] {
        let step = up(g, &[pos as i32, 0]);
        let iq = up(g, &rnd(t * 512, 4));
        let (q, qg, scale) = (up(g, &rnd(t * nh * hd, 5)), up(g, &rnd(t * nh * 2 * hd, 6)), 1.0 / 16.0);
        let len = 64 * nbs * 4;
        let (score, ids) = (g.zeros::<u8>(len).unwrap(), up(g, &vec![-7i32; t * ist]));
        g.qsa_pick(iq.addr(), pool.addr(), score.addr(), len, ids.addr(), step.addr(), pos, t, nbs, top).unwrap();
        let (s0, sel) = (g.zeros::<f32>(t * nbs).unwrap(), g.zeros::<i32>(t * sst).unwrap());
        g.qsa_select(iq.addr(), pool.addr(), s0.addr(), sel.addr(), 0, step.addr(), 0, t, nbs, top, sst, 0, 0, false).unwrap();
        let (id, mut cells) = (down::<i32>(g, &ids), down::<i32>(g, &sel));
        let (mut off, mut all) = (0, 0);
        for r in 0..t {
            let (row, old, n) = (&id[r * ist..][..ist], &mut cells[r * sst..][..sst], pos + r + 1);
            if n / 4 <= top {
                assert_eq!(old[0], -1, "row {r} from {pos}: dense");
                assert!(row.iter().all(|&x| x == -7), "row {r} from {pos}: a dense row's list was written");
                continue;
            }
            assert!(row[..top].windows(2).all(|w| w[0] < w[1]) && row[0] >= 0 && (row[top - 1] as usize) < n / 4, "row {r} from {pos}: order or range");
            assert_eq!(row[top] as usize, n / 4, "row {r} from {pos}: tail block");
            let was: std::collections::HashSet<i32> = old[1..1 + 4 * top].iter().step_by(4).map(|c| c / 4).collect();
            off += row[..top].iter().filter(|b| !was.contains(b)).count();
            all += top;
            // The gather below then reads the same cells.
            for (o, b) in row[..top].iter().enumerate() { for m in 0..4 { old[1 + 4 * o + m] = 4 * b + m as i32; } }
        }
        let sel = up(g, &cells);
        let (o1, o2) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * hd).unwrap());
        g.attn_prefill_sel(q.addr(), kc.addr(), vc.addr(), qg.addr(), o1.addr(), step.addr(), t, nh, nkv, hd, scale, ids.addr(), top).unwrap();
        g.attn_prefill_gather(q.addr(), kc.addr(), vc.addr(), qg.addr(), o2.addr(), step.addr(), t, nh, nkv, hd, scale, sel.addr(), sst).unwrap();
        let (a, b) = (down::<f32>(g, &o1), down::<f32>(g, &o2));
        let worst = a.chunks(hd).zip(b.chunks(hd)).map(|(x, y)| {
            let (d, n) = x.iter().zip(y).fold((0f64, 0f64), |(d, n), (x, y)| (d + ((x - y) as f64).powi(2), n + (*y as f64).powi(2)));
            (d / n).sqrt()
        }).fold(0f64, f64::max);
        eprintln!("position {pos}, {t} rows: {off} of {all} blocks differ from qsa_select, attention within {worst:.1e} of the fp32 gather (the worst head)");
        assert!(off * 200 <= all, "{off} of {all} blocks differ");
        assert!(worst < 2e-3, "attention rel err {worst}");
    }
}

/// Qwen4-35B-A3B (`STRATA_QWEN4`) with top_k lowered to 16 cells, so that a short prompt runs sparse: the logits of a prefill
/// through these kernels are as near the CPU reference's as through the ones they replace.
#[test]
fn qwen4_prefill_through_qsa_tc_matches_cpu() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    unsafe { std::env::set_var("STRATA_KV", "q4") };
    let file = Gguf::open(&p).unwrap();
    let mut m = Model::load(&file).unwrap();
    m.cfg.idx_top_k = 16;
    let tok = Tokenizer::from_gguf(&file).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog, and the lazy dog sleeps on. Once upon a time, in a small village by the sea, \
        there lived an old fisherman who counted the ships: one, two, three, four, five,").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    let ends: Vec<usize> = (20..=ids.len()).collect();
    let mut errs = vec![];
    for on in ["0", "1"] {
        unsafe { std::env::set_var("STRATA_TURING_QSA", on) };
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: cuda: {e:#}"); return; }
            Err(e) => panic!("{e:#}"),
        };
        if on == "1" && !gpu.has_qsa_tc(m.cfg.n_head, m.cfg.n_head_kv, m.cfg.head_dim) { eprintln!("SKIP: no Turing tensor cores"); return; }
        let mut gm = GpuModel::load(&m, Box::new(gpu), 256, 64, 512 << 20, 0).unwrap();
        gm.short = 0;
        let mut err = 0f32;
        for &n in &ends {
            gm.reset().unwrap();
            let (got, w) = (gm.prefill(&ids[..n]).unwrap(), &want[n - 1]);
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = got.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs())) / range;
            err += diff / ends.len() as f32;
        }
        errs.push(err);
    }
    eprintln!("max |dlogit| over the logit range, mean of {} prompt lengths: {:.4} through the masked sweep, {:.4} on tensor cores", ends.len(), errs[0], errs[1]);
    assert!(errs[1] < 0.1 && errs[1] < 1.25 * errs[0], "{errs:?}");
}
