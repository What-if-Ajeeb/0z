// 0z CUDA kernels (own code, no third-party libraries).
//
// Row-major convention: activations are row vectors, weight matrices are
// [in_dim, out_dim]. Compiled to PTX by build.rs when the `cuda` feature is on.
//
// P3 milestone 1 kernels:
//   - cast_f32_to_bf16 / cast_bf16_to_f32
//   - gemm_f32 / gemm_bf16          (C = A @ B, optional transA/transB/accum)
//   - rmsnorm_f32
//   - swiglu_f32
//   - add_scaled_f32
//   - rope_f32                      (in place, LLaMA rotate-half)

#include <cuda_bf16.h>
#include <math_constants.h>

using bf16 = __nv_bfloat16;

extern "C" __global__ void cast_f32_to_bf16(const float* __restrict__ x,
                                            bf16* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __float2bfloat16_rn(x[i]);
    }
}

extern "C" __global__ void cast_bf16_to_f32(const bf16* __restrict__ x,
                                            float* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = __bfloat162float(x[i]);
    }
}

// C[M, N] = op(A)[M, K] @ op(B)[K, N].
// transA: A is stored [K, M]; transB: B is stored [N, K].
// accum: C += result instead of overwriting. fp32 accumulation.
extern "C" __global__ void gemm_f32(const float* __restrict__ A,
                                    const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K,
                                    int transA, int transB, int accum) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * 16 + ty;
    int col = blockIdx.x * 16 + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        int ak = k0 + tx;
        As[ty][tx] = (row < M && ak < K)
                         ? (transA ? A[ak * M + row] : A[row * K + ak])
                         : 0.0f;
        int bk = k0 + ty;
        Bs[ty][tx] = (col < N && bk < K)
                         ? (transB ? B[col * K + bk] : B[bk * N + col])
                         : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            acc += As[ty][kk] * Bs[kk][tx];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        if (accum) {
            C[row * N + col] += acc;
        } else {
            C[row * N + col] = acc;
        }
    }
}

extern "C" __global__ void gemm_bf16(const bf16* __restrict__ A,
                                     const bf16* __restrict__ B,
                                     bf16* __restrict__ C, int M, int N, int K,
                                     int transA, int transB, int accum) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * 16 + ty;
    int col = blockIdx.x * 16 + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        int ak = k0 + tx;
        As[ty][tx] = (row < M && ak < K)
                         ? __bfloat162float(transA ? A[ak * M + row]
                                                   : A[row * K + ak])
                         : 0.0f;
        int bk = k0 + ty;
        Bs[ty][tx] = (col < N && bk < K)
                         ? __bfloat162float(transB ? B[col * K + bk]
                                                   : B[bk * N + col])
                         : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            acc += As[ty][kk] * Bs[kk][tx];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        float out = accum ? __bfloat162float(C[row * N + col]) + acc : acc;
        C[row * N + col] = __float2bfloat16_rn(out);
    }
}

// One block per row; launch with blockDim.x = 256 and blockDim.x >= 1.
extern "C" __global__ void rmsnorm_f32(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ y, int rows, int cols,
                                       float eps) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* xr = x + (long long)row * cols;
    float* yr = y + (long long)row * cols;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        sum += v * v;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            red[threadIdx.x] += red[threadIdx.x + off];
        }
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// out[i] = silu(gate[i]) * up[i]
extern "C" __global__ void swiglu_f32(const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float s = 1.0f / (1.0f + expf(-g));
        out[i] = g * s * up[i];
    }
}

// dst[i] += scale * src[i]
extern "C" __global__ void add_scaled_f32(float* __restrict__ dst,
                                          const float* __restrict__ src,
                                          float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += scale * src[i];
    }
}

// In-place RoPE on x [rows, n_heads * head_dim], position of row r is
// pos_offset + r.  Launch with blockDim.x = 256 (or less).
extern "C" __global__ void rope_f32(float* __restrict__ x, int rows, int n_heads,
                                    int head_dim, int pos_offset, float theta) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    int half = head_dim / 2;
    int pairs = n_heads * half;
    int pos = pos_offset + row;
    float* xr = x + (long long)row * n_heads * head_dim;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        int h = p / half;
        int i = p - h * half;
        float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
        float angle = (float)pos * freq;
        float s = sinf(angle);
        float c = cosf(angle);
        float* head = xr + h * head_dim;
        float x0 = head[i];
        float x1 = head[i + half];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}
