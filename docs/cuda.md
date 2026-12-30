# P3 — CUDA, bf16 and multi-GPU

P3 turns the fp32 CPU reference implementation (P1/P2) into something that can
actually train 0z-v0 on 8×A100/H100. Everything is still Rust + our own CUDA C
kernels; no PyTorch, no cuBLAS/cuDNN/NCCL dependency for the basic single-GPU
path.

## Layout

| Crate | Role |
|---|---|
| `zero-core` | `Bf16` scalar/slice conversions (round-to-nearest-even) |
| `zero-gpu` | dynamic CUDA Driver API wrapper, device memory, kernel launches, `cuda/kernels.cu` |
| `zero-dist` | host reference ring all-reduce + expert-parallel dispatch planner |

## Build modes

```sh
# CPU / Termux / machines without CUDA toolkit: no CUDA dependency at all
cargo build --workspace
cargo test --workspace

# CUDA build (needs nvcc on the build machine)
cargo build -p zero-cli --features zero-gpu/cuda

# target H100 (default is compute_80 PTX, JITs on A100/H100 and newer)
CUDA_ARCH=compute_90 cargo build -p zero-cli --features zero-gpu/cuda

# check `0z gpu`
target/debug/0z gpu
```

`zero-gpu/build.rs` compiles `crates/zero-gpu/cuda/kernels.cu` to PTX with
`nvcc --ptx` and embeds it into the binary. The driver API is loaded at runtime
with `dlopen("libcuda.so.1")`, so the binary does not link `libcuda` directly.
`ZERO_CUDA_PTX=/path/to/kernels.ptx` can supply a prebuilt PTX image.

## Kernel ABI convention

- Row-major matrices, activations are row vectors, weights `[in_dim, out_dim]`.
- Device kernels are `extern "C" __global__` so `cuModuleGetFunction` can look
  them up by plain symbol name.
- Host wrappers validate buffer byte sizes before launching.
- bf16 kernels store bf16 but accumulate in fp32 (only output is rounded to
  bf16), matching mixed-precision training practice.

### Implemented kernels (P3 milestone 1)

| Kernel | Math |
|---|---|
| `cast_f32_to_bf16` / `cast_bf16_to_f32` | elementwise RNE cast |
| `gemm_f32` | tiled 16×16 `C = op(A) @ op(B)`, optional transA/transB/accum |
| `gemm_bf16` | same with bf16 inputs/output, fp32 accumulation |
| `rmsnorm_f32` | one block per row, 256-thread shared-memory reduction |
| `swiglu_f32` | `silu(gate) * up` |
| `add_scaled_f32` | `dst += scale * src` |
| `rope_f32` | in-place LLaMA rotate-half RoPE for a batch of rows |

### Implemented kernels (P3 milestone 2 — backward + training)

| Kernel | Math |
|---|---|
| `rmsnorm_bwd_f32` | overwrites `dx`, atomic-accumulates `dw` |
| `rope_bwd_f32` | inverse rotation (out-of-place), adjoint of forward RoPE |
| `swiglu_bwd_f32` | writes `dgate` and `dup` |
| `attention_fwd_f32` | causal GQA, one block per `(q_head, query)` |
| `attention_bwd_f32` | writes `dq`; wrapper zeroes `dk`/`dv` then atomics accumulate |
| `gather_rows_f32` | embedding gather / gather expert tokens |
| `scatter_add_rows_f32` | atomic scatter-add into embedding gradient / token grad |
| `scatter_add_weighted_rows_f32` | weighted atomic scatter-add of expert outputs |
| `scale_rows_f32` | per-row scaling |
| `row_dot_f32` | per-row dot products (routing-weight gradients) |
| `row_broadcast_add_f32` | `x + table[row]` (loop-index embedding) |
| `row_sum_add_f32` | `dw[row] += sum_rows dy` (loop-index embedding grad) |
| `cross_entropy_fwd_f32` / `cross_entropy_bwd_f32` | per-row CE loss and `grad_scale*(softmax-onehot)/t` |
| `adamw_step_f32` | decoupled weight-decay AdamW with bias correction and clip scale |
| `sum_sq_partial_f32` + `sum_sq_f32` | two-stage reduction for gradient norm |
| `scale_f32` | in-place elementwise scale |

## Device training graph (`zero-train`)

- `backend.rs`: `TrainBackend` trait + pure-Rust `CpuBackend` reference. All
  tensor ops used by training live here (`gemm`, norms, RoPE, attention,
  SwiGLU, row ops, cross-entropy, AdamW).
- `gpu_backend.rs`: `GpuBackend` maps every trait method to a `zero-gpu`
  wrapper (CUDA kernels above). Host-side MoE routing only downloads the small
  `[T, E]` router logits; the rest of the graph stays on the device.
- `device.rs`: `DeviceGraph` / `DeviceTrainer`, generic over `TrainBackend`.
  - Same math as the P2 tape graph: unique blocks looped `L` times, loop-index
    embeddings, shared + top-k routed SwiGLU experts (grouped per expert),
    per-loop load-balance + router z-loss, deep-supervision CE on the last
    unique block, tied/untied head, grad-norm clipping, AdamW.
  - Gradient checkpointing per `(block, loop)` segment: only segment inputs are
    kept; during backward the segment forward is recomputed and its caches are
    dropped right after use.
- `zero-train/tests/device.rs`: parity with the P2 `TrainGraph` on loss, every
  parameter gradient, checkpoint on/off, deep supervision on/off, tied/untied
  head, plus 3 AdamW steps matching the CPU trainer.
- `zero-gpu/tests/kernels.rs`: each CUDA kernel wrapper checked against host
  reference math. Skips cleanly when no GPU / no `cuda` feature.
- `zero-train/tests/gpu_device.rs`: full GPU graph + trainer step vs P2 tape
  reference; also skips cleanly without a CUDA device.
- CLI: `0z train-gpu --config ... [--device N] [--no-checkpoint]` (requires a
  build with `--features zero-gpu/cuda`).

`attention_*_f32` is currently a functional O(T²) reference kernel (one block
per head/query, dynamic shared memory for scores, atomics for `dk`/`dv`), not
yet tuned for 1.5B-scale throughput/occupancy; a FlashAttention-style tiled
kernel is a later P3 performance step. The graph also allocates temporary
device buffers per op via `cuMemAlloc`; an arena/workspace allocator and bf16
mixed-precision GEMMs/master weights are the next performance steps.

## Distributed primitives (`zero-dist`)

- **DP ring all-reduce** (`ring_all_reduce`): reduce-scatter + all-gather over a
  generic point-to-point `Transport` trait. Handles arbitrary vector lengths
  (chunks differ by at most one element) and any world size. Tested on CPU with
  an mpsc-backed multi-thread transport for world = 1, 2, 3, 4, 8.
- **EP dispatch planner** (`plan_dispatch`): contiguous expert shards per rank,
  routes grouped by `(rank, expert, token)` with per-expert counts. Tested for
  the 32-expert / 8-rank layout.

The same `Transport` trait will get an NCCL / CUDA P2P implementation in a
later P3 step.

## P3 checklist

- [x] bf16 scalar/slice type + tests
- [x] dynamic CUDA Driver API loader (no third-party crates)
- [x] `nvcc --ptx` build pipeline + embedded PTX module
- [x] first kernel set: cast, GEMM f32/bf16, RMSNorm, SwiGLU, add_scaled, RoPE
- [x] DP ring all-reduce reference + threaded tests
- [x] EP dispatch planning + tests
- [x] `0z gpu` device info command
- [x] backward kernels (RMSNorm/RoPE/SwiGLU bwd, attention fwd/bwd, row ops,
      cross-entropy, AdamW, grad-norm reduction; MoE router + aux losses live
      in the shared device graph)
- [x] GPU training graph in `zero-train`: backend-neutral graph, `GpuBackend`,
      deep supervision, tied/untied head, AdamW + grad clip, parity tests
- [x] gradient checkpointing per block/loop pass
- [ ] bf16 mixed-precision GEMM path + bf16 master weights in the trainer
- [ ] arena/workspace allocator + FlashAttention-style optimized attention
- [ ] real-GPU validation of kernels + `train-gpu` on Colab (needs OAuth creds)
- [ ] NCCL / CUDA P2P transport for `zero-dist`
- [ ] multi-GPU DP + EP launcher and 8×A100/H100 validation

## Validation note

The current development environment is an ARM64 Android/Termux container with
no GPU, no `nvcc` and no `libcuda`. The Rust side (including the
`--features cuda` build with a placeholder PTX) is compile-checked, and all
host algorithms (bf16, ring all-reduce, EP plan, and the entire device graph on
`CpuBackend`) are unit-tested. `zero-gpu` + `zero-cli` compile-check with the
`--features zero-gpu/cuda` flag using a placeholder PTX file, and kernel/GPU
parity tests are written to run automatically on GPU machines. The CUDA kernel
source itself must still be compiled with `nvcc` and exercised on a real GPU
(A100/H100 via Colab) before trusting its numbers.
