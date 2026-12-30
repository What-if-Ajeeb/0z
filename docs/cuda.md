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
- [ ] backward kernels (GEMM grads, RMSNorm/RoPE/SwiGLU bwd, attention fwd/bwd,
      MoE router + aux losses, cross-entropy, AdamW)
- [ ] GPU training graph in `zero-train` (deep supervision, bf16 master weights)
- [ ] gradient checkpointing per block/loop pass
- [ ] NCCL / CUDA P2P transport for `zero-dist`
- [ ] multi-GPU DP + EP launcher and 8×A100/H100 validation

## Validation note

The current development environment is an ARM64 Android/Termux container with
no GPU, no `nvcc` and no `libcuda`. The Rust side (including the
`--features cuda` build with a placeholder PTX) is compile-checked, and all
host algorithms (bf16, ring all-reduce, EP plan) are unit-tested. The CUDA
kernel source itself must still be compiled with `nvcc` and exercised on a real
GPU (A100/H100 via Colab) before trusting its numbers.
