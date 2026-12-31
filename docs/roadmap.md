# Roadmap

| Phase | Deliverable | Target |
|---|---|---|
| **P0** | `.0z` format, BPE tokenizer, core primitives, workspace scaffold | both |
| **P1** | fp32 CPU forward: looped MoE, KV cache, sampling, CLI chat | Termux / desktop |
| **P2** | CPU autograd, AdamW, losses, gradient check on tiny config | desktop |
| **P3** | CUDA backend: GEMM/attention/MoE kernels, bf16, grad checkpointing, deep supervision, multi-GPU DP + EP | server |
| **P4** | Staged pipeline (pretrain → midtrain → SFT → finetune) + CPU demo verified (`docs/training.md`); 1.5B pretrain on ~30B tokens | local CPU / 8×A100/H100 |
| **P5** | Q4 / int8 quantization, ARM NEON optimization | Termux / Android |
| **P6** | Vulkan/OpenCL inference (optional), HTTP server | phone / server |

## Hard constraints

- Rust only, no PyTorch / no ML framework crates
- Own tokenizer, own model, own weights format, own inference engine
- Own dataset (no third-party datasets / APIs)
