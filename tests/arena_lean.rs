//! `--chunk dynamic` with `STRATA_ARENA_LEAN=1`: the load takes all the device memory a prompt needs. A desktop shares an
//! 8 GB card, and what the engine left for later was gone when the first long prompt came (CUDA_ERROR_OUT_OF_MEMORY).
//! Its own process: the switches are read when the device is created.
mod common;
use cudarc::driver::{result::{device, mem_pool}, sys::CUmemPool_attribute as A};
use rusting_strata::{cuda::Gpu, gguf::Gguf, gpu_model::GpuModel, model::Model};

/// Bytes the device's default pool has given out: now, and the most since `reset`.
fn used(reset: bool) -> (u64, u64) {
    // SAFETY: device 0 is open, and both attributes are u64.
    unsafe {
        let pool = device::get_mem_pool(device::get(0).unwrap()).unwrap();
        let get = |a: A| { let mut v = 0u64; mem_pool::get_attribute(pool, a, (&raw mut v).cast()).unwrap(); v };
        let mut zero = 0u64;
        if reset { mem_pool::set_attribute(pool, A::CU_MEMPOOL_ATTR_USED_MEM_HIGH, (&raw mut zero).cast()).unwrap(); }
        (get(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT), get(A::CU_MEMPOOL_ATTR_USED_MEM_HIGH))
    }
}

#[test]
fn a_full_chunk_after_a_lean_load_takes_no_more_vram() {
    let lock = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let _env = [("STRATA_KV", "q4"), ("STRATA_KV_HOST", "all"), ("STRATA_ARENA_LEAN", "1"), ("STRATA_TURING_I8", "1"), ("STRATA_TURING_QSA", "1")]
        .map(|(k, v)| common::EnvVar::set(&lock, k, v));
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: cuda: {e:#}"); return; }
        Err(e) => panic!("{e:#}"),
    };
    let file = Gguf::open(&p).unwrap();
    let m = Model::load(&file).unwrap();
    let mut gm = GpuModel::load_split_auto(&m, vec![Box::new(gpu)], 16384, 256, &[512 << 20], None, 1, 1, Some((256, 4096))).unwrap();
    let Some((_, max)) = gm.pf_chunk_bounds().filter(|&(min, max)| max > min) else { panic!("no arena: is the card in use?") };
    let ids: Vec<u32> = (0..max as u32 + 1).map(|i| 1000 + i * 7919 % 50000).collect();
    // The warm-up of `serve`: a chunk and a decode step.
    gm.prefill(&ids[..512]).unwrap();
    gm.prefill(&ids[..1]).unwrap();
    gm.reset().unwrap();
    let (loaded, _) = used(true);
    gm.prefill_cached(&ids, 0, max).unwrap();
    let (now, high) = used(false);
    let mib = |b: u64| b as f64 / 1048576.0;
    eprintln!("a chunk of {max} tokens: {:.1} MiB after the load, {:.1} after the prompt, {:.1} at most", mib(loaded), mib(now), mib(high));
    assert!(high < loaded + (1 << 20), "the prompt took {:.1} MiB more", mib(high - loaded));
}
