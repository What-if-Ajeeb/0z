/// Where tensors and kernels live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    /// CUDA device ordinal.
    Cuda(u32),
}
