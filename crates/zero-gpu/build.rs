//! Compiles our own CUDA kernels (`cuda/kernels.cu`) to PTX when the `cuda`
//! cargo feature is enabled. Without the feature this is a no-op.
//!
//! Environment variables:
//! - `CUDA_ARCH`: nvcc virtual architecture (default `compute_80`, JITs on
//!   A100 / H100 and newer).
//! - `ZERO_CUDA_PTX`: path to a prebuilt PTX/cubin-like image; skips nvcc
//!   (used for compile checks on machines without a CUDA toolkit).
//! - `NVCC`: nvcc binary (default `nvcc`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-env-changed=ZERO_CUDA_PTX");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let dest = out_dir.join("kernels.ptx");

    if let Some(prebuilt) = env::var_os("ZERO_CUDA_PTX") {
        fs::copy(&prebuilt, &dest).unwrap_or_else(|e| {
            panic!(
                "cannot copy ZERO_CUDA_PTX {:?} to {:?}: {e}",
                prebuilt, dest
            )
        });
        return;
    }

    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "compute_80".to_string());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let status = Command::new(&nvcc)
        .args([
            "--ptx",
            "-O3",
            "-lineinfo",
            &format!("-arch={arch}"),
            "cuda/kernels.cu",
            "-o",
        ])
        .arg(&dest)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "failed to run {nvcc}: {e}\n\
                 Building zero-gpu with the `cuda` feature needs the CUDA toolkit (nvcc).\n\
                 Set NVCC=/path/to/nvcc or ZERO_CUDA_PTX=/path/to/kernels.ptx."
            )
        });
    if !status.success() {
        panic!("nvcc failed with status {status}");
    }
}
