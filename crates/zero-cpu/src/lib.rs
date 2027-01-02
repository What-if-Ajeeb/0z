//! CPU kernels for 0z.
//!
//! Matrix layout convention used throughout: activations are row vectors and
//! weight matrices are row-major `[in_dim, out_dim]`, so `y = x @ W`.
//!
//! Large `matmul` / `matmul_batch` calls are split across output columns
//! (preserving the per-output accumulation order) and use runtime-detected
//! SIMD (NEON on aarch64, AVX2 on x86_64) with a portable scalar fallback.
//! Parallel calls share a persistent worker pool sized from
//! `available_parallelism`; the calling thread participates as a worker.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Minimum multiply-add count before `matmul`/`matmul_batch` dispatches to
/// the persistent worker pool.
const PARALLEL_MIN_WORK: usize = 1 << 18;
/// Minimum multiply-adds each worker should receive. Kept for the parallel
/// dispatch heuristic; chunking targets roughly two chunks per worker.
const PARALLEL_MIN_WORK_PER_THREAD: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

fn select_kernel() -> Kernel {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Kernel::Neon;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return Kernel::Avx2;
        }
    }
    Kernel::Scalar
}

fn available_workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16)
    })
}

/// Scalar kernel over a contiguous output-column slice `y` starting at
/// `out_start`. Accumulates `k` in ascending order, with the same per-output
/// operation order as the original single-threaded reference.
fn scalar_chunk(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    let len = y.len();
    for (k, &xk) in x.iter().enumerate().take(in_dim) {
        if xk == 0.0 {
            continue;
        }
        let row = &w[k * out_dim + out_start..k * out_dim + out_start + len];
        for o in 0..len {
            y[o] += xk * row[o];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_row_chunk(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    use std::arch::aarch64::*;

    let len = y.len();
    let y_ptr = y.as_mut_ptr();
    let w_ptr = w.as_ptr();
    unsafe {
        for k in 0..in_dim {
            let xk = *x.get_unchecked(k);
            if xk == 0.0 {
                continue;
            }
            let row = w_ptr.add(k * out_dim + out_start);
            let xv = vdupq_n_f32(xk);
            let mut o = 0usize;
            while o + 32 <= len {
                let y0 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o)),
                    vmulq_f32(xv, vld1q_f32(row.add(o))),
                );
                let y1 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 4)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 4))),
                );
                let y2 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 8)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 8))),
                );
                let y3 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 12)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 12))),
                );
                let y4 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 16)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 16))),
                );
                let y5 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 20)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 20))),
                );
                let y6 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 24)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 24))),
                );
                let y7 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o + 28)),
                    vmulq_f32(xv, vld1q_f32(row.add(o + 28))),
                );
                vst1q_f32(y_ptr.add(o), y0);
                vst1q_f32(y_ptr.add(o + 4), y1);
                vst1q_f32(y_ptr.add(o + 8), y2);
                vst1q_f32(y_ptr.add(o + 12), y3);
                vst1q_f32(y_ptr.add(o + 16), y4);
                vst1q_f32(y_ptr.add(o + 20), y5);
                vst1q_f32(y_ptr.add(o + 24), y6);
                vst1q_f32(y_ptr.add(o + 28), y7);
                o += 32;
            }
            while o + 4 <= len {
                let y0 = vaddq_f32(
                    vld1q_f32(y_ptr.add(o)),
                    vmulq_f32(xv, vld1q_f32(row.add(o))),
                );
                vst1q_f32(y_ptr.add(o), y0);
                o += 4;
            }
            while o < len {
                *y_ptr.add(o) += xk * *row.add(o);
                o += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn neon_batch_chunk(
    x: &[f32],
    w: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    out_len: usize,
    y: &mut [f32],
) {
    use std::arch::aarch64::*;

    let x_ptr = x.as_ptr();
    let w_ptr = w.as_ptr();
    let y_ptr = y.as_mut_ptr();
    unsafe {
        let mut r = 0usize;
        // Two activation rows share each weight load; their output rows stay
        // in L1 while streaming the weight row sequentially.
        while r + 2 <= rows {
            let x0 = x_ptr.add(r * in_dim);
            let x1 = x0.add(in_dim);
            let y0 = y_ptr.add(r * out_dim + out_start);
            let y1 = y_ptr.add((r + 1) * out_dim + out_start);
            for k in 0..in_dim {
                let xk0 = *x0.add(k);
                let xk1 = *x1.add(k);
                if xk0 == 0.0 && xk1 == 0.0 {
                    continue;
                }
                let row = w_ptr.add(k * out_dim + out_start);
                let vx0 = vdupq_n_f32(xk0);
                let vx1 = vdupq_n_f32(xk1);
                if xk0 == 0.0 {
                    let mut o = 0usize;
                    while o + 16 <= out_len {
                        let w0 = vld1q_f32(row.add(o));
                        let w1 = vld1q_f32(row.add(o + 4));
                        let w2 = vld1q_f32(row.add(o + 8));
                        let w3 = vld1q_f32(row.add(o + 12));
                        vst1q_f32(
                            y1.add(o),
                            vaddq_f32(vld1q_f32(y1.add(o)), vmulq_f32(vx1, w0)),
                        );
                        vst1q_f32(
                            y1.add(o + 4),
                            vaddq_f32(vld1q_f32(y1.add(o + 4)), vmulq_f32(vx1, w1)),
                        );
                        vst1q_f32(
                            y1.add(o + 8),
                            vaddq_f32(vld1q_f32(y1.add(o + 8)), vmulq_f32(vx1, w2)),
                        );
                        vst1q_f32(
                            y1.add(o + 12),
                            vaddq_f32(vld1q_f32(y1.add(o + 12)), vmulq_f32(vx1, w3)),
                        );
                        o += 16;
                    }
                    while o + 4 <= out_len {
                        vst1q_f32(
                            y1.add(o),
                            vaddq_f32(vld1q_f32(y1.add(o)), vmulq_f32(vx1, vld1q_f32(row.add(o)))),
                        );
                        o += 4;
                    }
                    while o < out_len {
                        *y1.add(o) += xk1 * *row.add(o);
                        o += 1;
                    }
                    continue;
                }
                if xk1 == 0.0 {
                    let mut o = 0usize;
                    while o + 16 <= out_len {
                        let w0 = vld1q_f32(row.add(o));
                        let w1 = vld1q_f32(row.add(o + 4));
                        let w2 = vld1q_f32(row.add(o + 8));
                        let w3 = vld1q_f32(row.add(o + 12));
                        vst1q_f32(
                            y0.add(o),
                            vaddq_f32(vld1q_f32(y0.add(o)), vmulq_f32(vx0, w0)),
                        );
                        vst1q_f32(
                            y0.add(o + 4),
                            vaddq_f32(vld1q_f32(y0.add(o + 4)), vmulq_f32(vx0, w1)),
                        );
                        vst1q_f32(
                            y0.add(o + 8),
                            vaddq_f32(vld1q_f32(y0.add(o + 8)), vmulq_f32(vx0, w2)),
                        );
                        vst1q_f32(
                            y0.add(o + 12),
                            vaddq_f32(vld1q_f32(y0.add(o + 12)), vmulq_f32(vx0, w3)),
                        );
                        o += 16;
                    }
                    while o + 4 <= out_len {
                        vst1q_f32(
                            y0.add(o),
                            vaddq_f32(vld1q_f32(y0.add(o)), vmulq_f32(vx0, vld1q_f32(row.add(o)))),
                        );
                        o += 4;
                    }
                    while o < out_len {
                        *y0.add(o) += xk0 * *row.add(o);
                        o += 1;
                    }
                    continue;
                }
                let mut o = 0usize;
                while o + 16 <= out_len {
                    let w0 = vld1q_f32(row.add(o));
                    let w1 = vld1q_f32(row.add(o + 4));
                    let w2 = vld1q_f32(row.add(o + 8));
                    let w3 = vld1q_f32(row.add(o + 12));
                    vst1q_f32(
                        y0.add(o),
                        vaddq_f32(vld1q_f32(y0.add(o)), vmulq_f32(vx0, w0)),
                    );
                    vst1q_f32(
                        y0.add(o + 4),
                        vaddq_f32(vld1q_f32(y0.add(o + 4)), vmulq_f32(vx0, w1)),
                    );
                    vst1q_f32(
                        y0.add(o + 8),
                        vaddq_f32(vld1q_f32(y0.add(o + 8)), vmulq_f32(vx0, w2)),
                    );
                    vst1q_f32(
                        y0.add(o + 12),
                        vaddq_f32(vld1q_f32(y0.add(o + 12)), vmulq_f32(vx0, w3)),
                    );
                    vst1q_f32(
                        y1.add(o),
                        vaddq_f32(vld1q_f32(y1.add(o)), vmulq_f32(vx1, w0)),
                    );
                    vst1q_f32(
                        y1.add(o + 4),
                        vaddq_f32(vld1q_f32(y1.add(o + 4)), vmulq_f32(vx1, w1)),
                    );
                    vst1q_f32(
                        y1.add(o + 8),
                        vaddq_f32(vld1q_f32(y1.add(o + 8)), vmulq_f32(vx1, w2)),
                    );
                    vst1q_f32(
                        y1.add(o + 12),
                        vaddq_f32(vld1q_f32(y1.add(o + 12)), vmulq_f32(vx1, w3)),
                    );
                    o += 16;
                }
                while o + 4 <= out_len {
                    let wv = vld1q_f32(row.add(o));
                    vst1q_f32(
                        y0.add(o),
                        vaddq_f32(vld1q_f32(y0.add(o)), vmulq_f32(vx0, wv)),
                    );
                    vst1q_f32(
                        y1.add(o),
                        vaddq_f32(vld1q_f32(y1.add(o)), vmulq_f32(vx1, wv)),
                    );
                    o += 4;
                }
                while o < out_len {
                    *y0.add(o) += xk0 * *row.add(o);
                    *y1.add(o) += xk1 * *row.add(o);
                    o += 1;
                }
            }
            r += 2;
        }
        // Leftover rows: reuse the single-row NEON kernel.
        while r < rows {
            let xrow = std::slice::from_raw_parts(x_ptr.add(r * in_dim), in_dim);
            let wslice = std::slice::from_raw_parts(w_ptr, in_dim * out_dim);
            let yrow = std::slice::from_raw_parts_mut(y_ptr.add(r * out_dim + out_start), out_len);
            neon_row_chunk(xrow, wslice, in_dim, out_dim, out_start, yrow);
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_chunk(
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    use std::arch::x86_64::*;

    let len = y.len();
    let y_ptr = y.as_mut_ptr();
    let w_ptr = w.as_ptr();
    unsafe {
        for k in 0..in_dim {
            let xk = *x.get_unchecked(k);
            if xk == 0.0 {
                continue;
            }
            let row = w_ptr.add(k * out_dim + out_start);
            let xv = _mm256_set1_ps(xk);
            let mut o = 0;
            while o + 32 <= len {
                let y0 = _mm256_add_ps(
                    _mm256_loadu_ps(y_ptr.add(o)),
                    _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o))),
                );
                let y1 = _mm256_add_ps(
                    _mm256_loadu_ps(y_ptr.add(o + 8)),
                    _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o + 8))),
                );
                let y2 = _mm256_add_ps(
                    _mm256_loadu_ps(y_ptr.add(o + 16)),
                    _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o + 16))),
                );
                let y3 = _mm256_add_ps(
                    _mm256_loadu_ps(y_ptr.add(o + 24)),
                    _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o + 24))),
                );
                _mm256_storeu_ps(y_ptr.add(o), y0);
                _mm256_storeu_ps(y_ptr.add(o + 8), y1);
                _mm256_storeu_ps(y_ptr.add(o + 16), y2);
                _mm256_storeu_ps(y_ptr.add(o + 24), y3);
                o += 32;
            }
            while o + 8 <= len {
                let y0 = _mm256_add_ps(
                    _mm256_loadu_ps(y_ptr.add(o)),
                    _mm256_mul_ps(xv, _mm256_loadu_ps(row.add(o))),
                );
                _mm256_storeu_ps(y_ptr.add(o), y0);
                o += 8;
            }
            while o < len {
                *y_ptr.add(o) += xk * *row.add(o);
                o += 1;
            }
        }
    }
}

#[inline]
unsafe fn run_chunk(
    kernel: Kernel,
    x: &[f32],
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    out_start: usize,
    y: &mut [f32],
) {
    match kernel {
        Kernel::Scalar => scalar_chunk(x, w, in_dim, out_dim, out_start, y),
        #[cfg(target_arch = "aarch64")]
        Kernel::Neon => unsafe { neon_row_chunk(x, w, in_dim, out_dim, out_start, y) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2_chunk(x, w, in_dim, out_dim, out_start, y) },
    }
}

#[derive(Clone, Copy)]
enum JobKind {
    Single,
    Batch,
}

#[derive(Clone, Copy)]
struct PoolJob {
    kind: JobKind,
    kernel: Kernel,
    x_ptr: *const f32,
    w_ptr: *const f32,
    y_ptr: *mut f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    chunk: usize,
    chunks: usize,
}

// The job pointers are kept alive by the dispatching thread until the pool
// reports all chunks complete; each chunk writes a disjoint output column
// range.
unsafe impl Send for PoolJob {}

struct PoolState {
    generation: u64,
    job: Option<PoolJob>,
    pending: usize,
}

struct ThreadPool {
    state: Mutex<PoolState>,
    start: Condvar,
    done: Condvar,
    next_chunk: AtomicUsize,
    run_lock: Mutex<()>,
    workers: usize,
}

impl ThreadPool {
    fn new(workers: usize) -> Self {
        ThreadPool {
            state: Mutex::new(PoolState {
                generation: 0,
                job: None,
                pending: 0,
            }),
            start: Condvar::new(),
            done: Condvar::new(),
            next_chunk: AtomicUsize::new(0),
            run_lock: Mutex::new(()),
            workers,
        }
    }
}

fn block_on<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn wait_on<'a, T>(
    cv: &Condvar,
    guard: std::sync::MutexGuard<'a, T>,
) -> std::sync::MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(|e| e.into_inner())
}

unsafe fn run_pool_chunk(job: &PoolJob, chunk_idx: usize) {
    let offset = chunk_idx * job.chunk;
    if offset >= job.out_dim {
        return;
    }
    let out_len = job.chunk.min(job.out_dim - offset);
    match job.kind {
        JobKind::Single => {
            let x = unsafe { std::slice::from_raw_parts(job.x_ptr, job.in_dim) };
            let w = unsafe { std::slice::from_raw_parts(job.w_ptr, job.in_dim * job.out_dim) };
            let y = unsafe { std::slice::from_raw_parts_mut(job.y_ptr.add(offset), out_len) };
            unsafe { run_chunk(job.kernel, x, w, job.in_dim, job.out_dim, offset, y) };
        }
        JobKind::Batch => {
            let x = unsafe { std::slice::from_raw_parts(job.x_ptr, job.rows * job.in_dim) };
            let w = unsafe { std::slice::from_raw_parts(job.w_ptr, job.in_dim * job.out_dim) };
            let y = unsafe { std::slice::from_raw_parts_mut(job.y_ptr, job.rows * job.out_dim) };
            match job.kernel {
                #[cfg(target_arch = "aarch64")]
                Kernel::Neon => unsafe {
                    neon_batch_chunk(x, w, job.rows, job.in_dim, job.out_dim, offset, out_len, y)
                },
                _ => {
                    for r in 0..job.rows {
                        let xr = &x[r * job.in_dim..(r + 1) * job.in_dim];
                        let yr =
                            &mut y[r * job.out_dim + offset..r * job.out_dim + offset + out_len];
                        unsafe {
                            run_chunk(job.kernel, xr, w, job.in_dim, job.out_dim, offset, yr)
                        };
                    }
                }
            }
        }
    }
}

fn pool() -> Option<&'static ThreadPool> {
    let total = available_workers();
    if total <= 1 {
        return None;
    }
    static POOL: OnceLock<Option<std::sync::Arc<ThreadPool>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let workers = total - 1;
        let pool = std::sync::Arc::new(ThreadPool::new(workers));
        for i in 0..workers {
            let p = std::sync::Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("0z-cpu-{i}"))
                .spawn(move || pool_worker(p));
        }
        Some(pool)
    })
    .as_deref()
}

fn pool_worker(pool: std::sync::Arc<ThreadPool>) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = block_on(&pool.state);
            while st.generation == seen {
                st = wait_on(&pool.start, st);
            }
            seen = st.generation;
            st.job
        };
        let Some(job) = job else {
            continue;
        };
        loop {
            let idx = pool.next_chunk.fetch_add(1, Ordering::AcqRel);
            if idx >= job.chunks {
                break;
            }
            unsafe {
                run_pool_chunk(&job, idx);
            }
        }
        let mut st = block_on(&pool.state);
        st.pending = st.pending.saturating_sub(1);
        if st.pending == 0 {
            pool.done.notify_all();
        }
    }
}

fn run_pooled(job: PoolJob) {
    let Some(pool) = pool() else {
        unsafe {
            for idx in 0..job.chunks {
                run_pool_chunk(&job, idx);
            }
        }
        return;
    };
    let _serial = block_on(&pool.run_lock);
    {
        let mut st = block_on(&pool.state);
        st.job = Some(job);
        st.pending = pool.workers + 1;
        pool.next_chunk.store(0, Ordering::Release);
        st.generation = st.generation.wrapping_add(1);
        pool.start.notify_all();
    }
    loop {
        let idx = pool.next_chunk.fetch_add(1, Ordering::AcqRel);
        if idx >= job.chunks {
            break;
        }
        unsafe {
            run_pool_chunk(&job, idx);
        }
    }
    let mut st = block_on(&pool.state);
    st.pending = st.pending.saturating_sub(1);
    if st.pending == 0 {
        pool.done.notify_all();
    }
    while st.pending > 0 {
        st = wait_on(&pool.done, st);
    }
    st.job = None;
}

/// One-time runtime calibration: a persistent pool only pays off when the
/// platform actually gives us concurrent CPU time. On containers/quota-limited
/// hosts where waking workers is slower than running serially, dispatch stays
/// single-threaded.
fn pool_usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| {
        let Some(workers) = pool().map(|p| p.workers + 1) else {
            return false;
        };
        if workers <= 1 {
            return false;
        }
        let (in_dim, out_dim) = (768usize, 2048usize);
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 17) as f32) * 0.001 - 0.008)
            .collect();
        let w: Vec<f32> = (0..in_dim * out_dim)
            .map(|i| ((i % 13) as f32) * 0.001 - 0.006)
            .collect();
        let chunk = chunk_size(out_dim, workers);
        let chunks = out_dim.div_ceil(chunk);
        if chunks <= 1 {
            return false;
        }
        let kernel = select_kernel();
        let mut serial_best = f64::INFINITY;
        let mut z = vec![0.0f32; out_dim];
        for _ in 0..2 {
            z.fill(0.0);
            let t = Instant::now();
            unsafe {
                run_chunk(kernel, &x, &w, in_dim, out_dim, 0, &mut z);
            }
            let dt = t.elapsed().as_secs_f64();
            if dt < serial_best {
                serial_best = dt;
            }
        }
        let mut y = vec![0.0f32; out_dim];
        let mut parallel_best = f64::INFINITY;
        for _ in 0..3 {
            y.fill(0.0);
            let job = PoolJob {
                kind: JobKind::Single,
                kernel,
                x_ptr: x.as_ptr(),
                w_ptr: w.as_ptr(),
                y_ptr: y.as_mut_ptr(),
                rows: 1,
                in_dim,
                out_dim,
                chunk,
                chunks,
            };
            let t = Instant::now();
            run_pooled(job);
            let dt = t.elapsed().as_secs_f64();
            if dt < parallel_best {
                parallel_best = dt;
            }
        }
        std::hint::black_box(&y);
        parallel_best * 1.15 < serial_best
    })
}

/// Eagerly initialize runtime kernel selection and worker-pool calibration.
/// Safe to call multiple times; useful before timing inference loops.
pub fn init_runtime() {
    let _ = select_kernel();
    let _ = pool_usable();
}

fn chunk_size(out_dim: usize, workers: usize) -> usize {
    if out_dim == 0 {
        return 1;
    }
    let per = out_dim.div_ceil(workers.saturating_mul(2).max(1));
    let aligned = per.next_multiple_of(16).max(16);
    aligned.min(out_dim).max(1)
}

/// `y[o] = sum_k x[k] * w[k * out_dim + o]`.
pub fn matmul(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize, y: &mut [f32]) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(y.len(), out_dim);
    y.fill(0.0);
    if in_dim == 0 || out_dim == 0 {
        return;
    }

    let kernel = select_kernel();
    let work = in_dim.saturating_mul(out_dim);
    if work < PARALLEL_MIN_WORK || out_dim < 16 || !pool_usable() {
        unsafe {
            run_chunk(kernel, x, w, in_dim, out_dim, 0, y);
        }
        return;
    }
    let workers = available_workers();
    if workers <= 1 {
        unsafe {
            run_chunk(kernel, x, w, in_dim, out_dim, 0, y);
        }
        return;
    }
    let work_threads = (work / PARALLEL_MIN_WORK_PER_THREAD).max(1).min(workers);
    let chunk = chunk_size(out_dim, work_threads);
    let chunks = out_dim.div_ceil(chunk);
    if chunks <= 1 {
        unsafe {
            run_chunk(kernel, x, w, in_dim, out_dim, 0, y);
        }
        return;
    }
    let job = PoolJob {
        kind: JobKind::Single,
        kernel,
        x_ptr: x.as_ptr(),
        w_ptr: w.as_ptr(),
        y_ptr: y.as_mut_ptr(),
        rows: 1,
        in_dim,
        out_dim,
        chunk,
        chunks,
    };
    run_pooled(job);
    std::hint::black_box(&y);
}

/// Batched matrix multiply: `y[r, o] = sum_k x[r, k] * w[k, o]`.
///
/// Reuses each weight tile across pairs of activation rows on aarch64 and
/// falls back to per-row `matmul` elsewhere. Per-output accumulation order
/// matches [`matmul`] with the same kernel.
pub fn matmul_batch(
    x: &[f32],
    rows: usize,
    w: &[f32],
    in_dim: usize,
    out_dim: usize,
    y: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * in_dim);
    debug_assert_eq!(w.len(), in_dim * out_dim);
    debug_assert_eq!(y.len(), rows * out_dim);
    if rows == 0 || in_dim == 0 || out_dim == 0 {
        y.fill(0.0);
        return;
    }
    if rows == 1 {
        matmul(x, w, in_dim, out_dim, y);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let kernel = select_kernel();
        if kernel == Kernel::Neon {
            y.fill(0.0);
            let work = rows.saturating_mul(in_dim).saturating_mul(out_dim);
            if work >= PARALLEL_MIN_WORK && out_dim >= 16 && pool_usable() {
                let workers = available_workers();
                if workers > 1 {
                    let max_threads = (work / PARALLEL_MIN_WORK_PER_THREAD).max(1).min(workers);
                    let chunk = chunk_size(out_dim, max_threads);
                    let chunks = out_dim.div_ceil(chunk);
                    if chunks > 1 {
                        let job = PoolJob {
                            kind: JobKind::Batch,
                            kernel,
                            x_ptr: x.as_ptr(),
                            w_ptr: w.as_ptr(),
                            y_ptr: y.as_mut_ptr(),
                            rows,
                            in_dim,
                            out_dim,
                            chunk,
                            chunks,
                        };
                        run_pooled(job);
                        std::hint::black_box(&y);
                        return;
                    }
                }
            }
            unsafe {
                neon_batch_chunk(x, w, rows, in_dim, out_dim, 0, out_dim, y);
            }
            return;
        }
    }
    for r in 0..rows {
        matmul(
            &x[r * in_dim..(r + 1) * in_dim],
            w,
            in_dim,
            out_dim,
            &mut y[r * out_dim..(r + 1) * out_dim],
        );
    }
}

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// `dst[i] += scale * src[i]`.
pub fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                neon_add_scaled(dst, src, scale);
            }
            return;
        }
    }
    for i in 0..dst.len() {
        dst[i] += scale * src[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let d = dst.as_mut_ptr();
    let s = src.as_ptr();
    unsafe {
        let sv = vdupq_n_f32(scale);
        let mut i = 0;
        while i + 16 <= n {
            let d0 = vaddq_f32(vld1q_f32(d.add(i)), vmulq_f32(sv, vld1q_f32(s.add(i))));
            let d1 = vaddq_f32(
                vld1q_f32(d.add(i + 4)),
                vmulq_f32(sv, vld1q_f32(s.add(i + 4))),
            );
            let d2 = vaddq_f32(
                vld1q_f32(d.add(i + 8)),
                vmulq_f32(sv, vld1q_f32(s.add(i + 8))),
            );
            let d3 = vaddq_f32(
                vld1q_f32(d.add(i + 12)),
                vmulq_f32(sv, vld1q_f32(s.add(i + 12))),
            );
            vst1q_f32(d.add(i), d0);
            vst1q_f32(d.add(i + 4), d1);
            vst1q_f32(d.add(i + 8), d2);
            vst1q_f32(d.add(i + 12), d3);
            i += 16;
        }
        while i + 4 <= n {
            let d0 = vaddq_f32(vld1q_f32(d.add(i)), vmulq_f32(sv, vld1q_f32(s.add(i))));
            vst1q_f32(d.add(i), d0);
            i += 4;
        }
        while i < n {
            *d.add(i) += scale * *s.add(i);
            i += 1;
        }
    }
}

/// SiLU activation `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    for i in 0..out.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// Softmax in place (numerically stable).
pub fn softmax(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// RMSNorm: `out[i] = x[i] / rms(x) * weight[i]`, `rms = sqrt(mean(x^2) + eps)`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    // Keep the scalar left-to-right reduction so logits stay bitwise stable.
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                neon_rmsnorm_scale(x, weight, inv, out);
            }
            return;
        }
    }
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_rmsnorm_scale(x: &[f32], weight: &[f32], inv: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();
    unsafe {
        let iv = vdupq_n_f32(inv);
        let mut i = 0;
        while i + 16 <= n {
            let x0 = vld1q_f32(xp.add(i));
            let x1 = vld1q_f32(xp.add(i + 4));
            let x2 = vld1q_f32(xp.add(i + 8));
            let x3 = vld1q_f32(xp.add(i + 12));
            let w0 = vld1q_f32(wp.add(i));
            let w1 = vld1q_f32(wp.add(i + 4));
            let w2 = vld1q_f32(wp.add(i + 8));
            let w3 = vld1q_f32(wp.add(i + 12));
            vst1q_f32(op.add(i), vmulq_f32(vmulq_f32(x0, iv), w0));
            vst1q_f32(op.add(i + 4), vmulq_f32(vmulq_f32(x1, iv), w1));
            vst1q_f32(op.add(i + 8), vmulq_f32(vmulq_f32(x2, iv), w2));
            vst1q_f32(op.add(i + 12), vmulq_f32(vmulq_f32(x3, iv), w3));
            i += 16;
        }
        while i + 4 <= n {
            let x0 = vld1q_f32(xp.add(i));
            let w0 = vld1q_f32(wp.add(i));
            vst1q_f32(op.add(i), vmulq_f32(vmulq_f32(x0, iv), w0));
            i += 4;
        }
        while i < n {
            *op.add(i) = *xp.add(i) * inv * *wp.add(i);
            i += 1;
        }
    }
}

/// Precomputed RoPE sin/cos table for a model's head_dim and context length.
#[derive(Clone, Debug)]
pub struct RopeTable {
    head_dim: usize,
    half: usize,
    max_seq: usize,
    theta: f32,
    sin: Vec<f32>,
    cos: Vec<f32>,
}

impl RopeTable {
    pub fn new(head_dim: usize, max_seq: usize, theta: f32) -> Self {
        assert!(head_dim % 2 == 0, "head_dim must be even for RoPE");
        let half = head_dim / 2;
        let mut sin = vec![0.0f32; max_seq * half];
        let mut cos = vec![0.0f32; max_seq * half];
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
                let angle = pos as f32 * freq;
                let (s, c) = angle.sin_cos();
                sin[pos * half + i] = s;
                cos[pos * half + i] = c;
            }
        }
        RopeTable {
            head_dim,
            half,
            max_seq,
            theta,
            sin,
            cos,
        }
    }

    /// Apply RoPE in place to `x` laid out as `n_heads * head_dim` at `pos`.
    pub fn apply(&self, x: &mut [f32], n_heads: usize, pos: usize) {
        debug_assert_eq!(x.len(), n_heads * self.head_dim);
        if pos < self.max_seq {
            let base = pos * self.half;
            let sin = &self.sin[base..base + self.half];
            let cos = &self.cos[base..base + self.half];
            for h in 0..n_heads {
                let head = &mut x[h * self.head_dim..(h + 1) * self.head_dim];
                for i in 0..self.half {
                    let x0 = head[i];
                    let x1 = head[i + self.half];
                    head[i] = x0 * cos[i] - x1 * sin[i];
                    head[i + self.half] = x0 * sin[i] + x1 * cos[i];
                }
            }
        } else {
            // Fallback for caches larger than the configured context.
            let half = self.half;
            for h in 0..n_heads {
                let head = &mut x[h * self.head_dim..(h + 1) * self.head_dim];
                for i in 0..half {
                    let freq = 1.0 / self.theta.powf((2 * i) as f32 / self.head_dim as f32);
                    let angle = pos as f32 * freq;
                    let (sin, cos) = angle.sin_cos();
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * cos - x1 * sin;
                    head[i + half] = x0 * sin + x1 * cos;
                }
            }
        }
    }
}

/// Apply rotary position embeddings in place (LLaMA rotate-half convention).
///
/// `x` is `n_heads * head_dim`, laid out head by head.
pub fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    debug_assert_eq!(x.len(), n_heads * head_dim);
    debug_assert!(head_dim % 2 == 0);
    let half = head_dim / 2;
    // Compute frequency + angle once per pair and reuse across all heads.
    for i in 0..half {
        let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
        let angle = pos as f32 * freq;
        let (sin, cos) = angle.sin_cos();
        for h in 0..n_heads {
            let head = &mut x[h * head_dim..(h + 1) * head_dim];
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x0 * sin + x1 * cos;
        }
    }
}

/// Causal single-query attention over cached keys/values.
///
/// - `q`: `[n_q_heads * head_dim]`
/// - `k_cache`, `v_cache`: `[(pos + 1) * kv_dim]`, laid out `[t * kv_dim + kv_head * head_dim + d]`
/// - writes `[n_q_heads * head_dim]` into `out`.
/// - `scores` must have length at least `seq_len` and is reused across heads.
#[allow(clippy::too_many_arguments)]
pub fn attention_last_into(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    out: &mut [f32],
    scores: &mut [f32],
) {
    debug_assert!(scores.len() >= seq_len);
    let scores = &mut scores[..seq_len];
    let kv_dim = n_kv_heads * head_dim;
    let group = n_q_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    for h in 0..n_q_heads {
        let kv_h = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for t in 0..seq_len {
            let kh = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            scores[t] = dot(qh, kh) * scale;
        }
        softmax(scores);
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        for t in 0..seq_len {
            let p = scores[t];
            let vh = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
            add_scaled(oh, vh, p);
        }
    }
}

/// Causal single-query attention (allocating scores).
#[allow(clippy::too_many_arguments)]
pub fn attention_last(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    out: &mut [f32],
) {
    let mut scores = vec![0.0f32; seq_len];
    attention_last_into(
        q,
        k_cache,
        v_cache,
        n_q_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        out,
        &mut scores,
    );
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
