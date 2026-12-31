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

// ---------------------------------------------------------------------------
// Backward / training kernels (P3 milestone 2)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum(float val, float* red) {
    int tid = threadIdx.x;
    red[tid] = val;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] += red[tid + off];
        }
        __syncthreads();
    }
    float result = red[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float block_reduce_max(float val, float* red) {
    int tid = threadIdx.x;
    red[tid] = val;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            red[tid] = fmaxf(red[tid], red[tid + off]);
        }
        __syncthreads();
    }
    float result = red[0];
    __syncthreads();
    return result;
}

// y = x * inv * w, inv = rsqrt(mean(x^2) + eps).
// dx is overwritten; dw is accumulated (atomicAdd).
extern "C" __global__ void rmsnorm_bwd_f32(const float* __restrict__ x,
                                           const float* __restrict__ w,
                                           const float* __restrict__ dy,
                                           float* __restrict__ dx,
                                           float* __restrict__ dw,
                                           int rows, int cols, float eps) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* xr = x + (long long)row * cols;
    const float* dyr = dy + (long long)row * cols;
    float* dxr = dx + (long long)row * cols;

    float ssq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        ssq += xr[i] * xr[i];
    }
    ssq = block_reduce_sum(ssq, red);
    float mean_sq = ssq / (float)cols;
    float inv = rsqrtf(mean_sq + eps);

    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        s += dyr[i] * w[i] * xr[i];
    }
    s = block_reduce_sum(s, red);
    float coeff = inv * inv * inv * s / (float)cols;

    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dxr[i] = dyr[i] * w[i] * inv - xr[i] * coeff;
        atomicAdd(&dw[i], dyr[i] * xr[i] * inv);
    }
}

// Inverse rotation (backward of rope_f32).
extern "C" __global__ void rope_bwd_f32(const float* __restrict__ dy,
                                        float* __restrict__ dx, int rows,
                                        int n_heads, int head_dim,
                                        int pos_offset, float theta) {
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    int half = head_dim / 2;
    int pairs = n_heads * half;
    int pos = pos_offset + row;
    const float* dyr = dy + (long long)row * n_heads * head_dim;
    float* dxr = dx + (long long)row * n_heads * head_dim;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        int h = p / half;
        int i = p - h * half;
        float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
        float angle = (float)pos * freq;
        float s = sinf(angle);
        float c = cosf(angle);
        const float* dh = dyr + h * head_dim;
        float* out = dxr + h * head_dim;
        float g0 = dh[i];
        float g1 = dh[i + half];
        out[i] = g0 * c + g1 * s;
        out[i + half] = -g0 * s + g1 * c;
    }
}

extern "C" __global__ void swiglu_bwd_f32(const float* __restrict__ gate,
                                          const float* __restrict__ up,
                                          const float* __restrict__ dout,
                                          float* __restrict__ dgate,
                                          float* __restrict__ dup, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        float silu_g = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        float d = dout[i];
        dgate[i] = d * up[i] * dsilu;
        dup[i] = d * silu_g;
    }
}

// Causal GQA attention forward. Grid: (n_q_heads, t). Dynamic shared memory:
// t floats. Block: 256.
extern "C" __global__ void attention_fwd_f32(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             float* __restrict__ out, int t,
                                             int n_q, int n_kv, int head_dim) {
    extern __shared__ float scores[];
    __shared__ float red[256];
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_q || row >= t) {
        return;
    }
    int group = n_q / n_kv;
    int kv_h = h / group;
    int q_dim = n_q * head_dim;
    int kv_dim = n_kv * head_dim;
    const float* qh = q + (long long)row * q_dim + h * head_dim;
    float scale = rsqrtf((float)head_dim);

    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        const float* kh = k + (long long)s * kv_dim + kv_h * head_dim;
        float d = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            d += qh[i] * kh[i];
        }
        scores[s] = d * scale;
    }
    __syncthreads();
    float local_max = -CUDART_INF_F;
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        local_max = fmaxf(local_max, scores[s]);
    }
    float mx = block_reduce_max(local_max, red);
    float local_sum = 0.0f;
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        local_sum += expf(scores[s] - mx);
    }
    float sum = block_reduce_sum(local_sum, red);
    float inv_sum = 1.0f / sum;
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        scores[s] = expf(scores[s] - mx) * inv_sum;
    }
    __syncthreads();

    float* oh = out + (long long)row * q_dim + h * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s <= row; ++s) {
            acc += scores[s] * v[(long long)s * kv_dim + kv_h * head_dim + d];
        }
        oh[d] = acc;
    }
}

// Causal GQA attention backward. Grid: (n_q_heads, t). Dynamic shared memory:
// 2*t floats (P then dS). dk and dv must be zeroed by the caller and are
// accumulated with atomicAdd; dq is overwritten.
extern "C" __global__ void attention_bwd_f32(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const float* __restrict__ out,
                                             const float* __restrict__ dout,
                                             float* __restrict__ dq,
                                             float* __restrict__ dk,
                                             float* __restrict__ dv, int t,
                                             int n_q, int n_kv, int head_dim) {
    extern __shared__ float smem[];
    __shared__ float red[256];
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_q || row >= t) {
        return;
    }
    int group = n_q / n_kv;
    int kv_h = h / group;
    int q_dim = n_q * head_dim;
    int kv_dim = n_kv * head_dim;
    float* P = smem;
    float* dS = smem + t;
    const float* qh = q + (long long)row * q_dim + h * head_dim;
    const float* doh = dout + (long long)row * q_dim + h * head_dim;
    const float* oh = out + (long long)row * q_dim + h * head_dim;
    float scale = rsqrtf((float)head_dim);

    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        const float* kh = k + (long long)s * kv_dim + kv_h * head_dim;
        float d = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            d += qh[i] * kh[i];
        }
        P[s] = d * scale;
    }
    __syncthreads();
    float local_max = -CUDART_INF_F;
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        local_max = fmaxf(local_max, P[s]);
    }
    float mx = block_reduce_max(local_max, red);
    float local_sum = 0.0f;
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        local_sum += expf(P[s] - mx);
    }
    float sum = block_reduce_sum(local_sum, red);
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        P[s] = expf(P[s] - mx) / sum;
    }
    __syncthreads();

    float local_D = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        local_D += doh[i] * oh[i];
    }
    float D = block_reduce_sum(local_D, red);

    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        const float* vh = v + (long long)s * kv_dim + kv_h * head_dim;
        float dp = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            dp += doh[i] * vh[i];
        }
        dS[s] = P[s] * (dp - D) * scale;
    }
    __syncthreads();

    float* dqh = dq + (long long)row * q_dim + h * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s <= row; ++s) {
            acc += dS[s] * k[(long long)s * kv_dim + kv_h * head_dim + i];
        }
        dqh[i] = acc;
    }
    for (int s = threadIdx.x; s <= row; s += blockDim.x) {
        long long base = (long long)s * kv_dim + kv_h * head_dim;
        float ds = dS[s];
        float p = P[s];
        for (int i = 0; i < head_dim; ++i) {
            atomicAdd(&dk[base + i], ds * qh[i]);
            atomicAdd(&dv[base + i], p * doh[i]);
        }
    }
}

extern "C" __global__ void gather_rows_f32(const float* __restrict__ table,
                                           const int* __restrict__ ids,
                                           float* __restrict__ out, int rows,
                                           int cols) {
    long long total = (long long)rows * cols;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int r = (int)(idx / cols);
        int c = (int)(idx - (long long)r * cols);
        out[idx] = table[(long long)ids[r] * cols + c];
    }
}

extern "C" __global__ void scatter_add_rows_f32(float* __restrict__ dst,
                                                const int* __restrict__ ids,
                                                const float* __restrict__ src,
                                                int rows, int cols) {
    long long total = (long long)rows * cols;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int r = (int)(idx / cols);
        int c = (int)(idx - (long long)r * cols);
        atomicAdd(&dst[(long long)ids[r] * cols + c], src[idx]);
    }
}

extern "C" __global__ void scatter_add_weighted_rows_f32(
    float* __restrict__ dst, const int* __restrict__ ids,
    const float* __restrict__ weights, const float* __restrict__ src,
    int rows, int cols) {
    long long total = (long long)rows * cols;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int r = (int)(idx / cols);
        int c = (int)(idx - (long long)r * cols);
        atomicAdd(&dst[(long long)ids[r] * cols + c],
                  weights[r] * src[idx]);
    }
}

extern "C" __global__ void scale_rows_f32(float* __restrict__ x,
                                          const float* __restrict__ weights,
                                          int rows, int cols) {
    long long total = (long long)rows * cols;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int r = (int)(idx / cols);
        x[idx] *= weights[r];
    }
}

extern "C" __global__ void row_dot_f32(const float* __restrict__ a,
                                       const float* __restrict__ b,
                                       float* __restrict__ out, int rows,
                                       int cols) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* ar = a + (long long)row * cols;
    const float* br = b + (long long)row * cols;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        s += ar[i] * br[i];
    }
    float total = block_reduce_sum(s, red);
    if (threadIdx.x == 0) {
        out[row] = total;
    }
}

extern "C" __global__ void row_broadcast_add_f32(
    const float* __restrict__ x, const float* __restrict__ table,
    float* __restrict__ out, int row, int rows, int cols) {
    long long total = (long long)rows * cols;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (long long)gridDim.x * blockDim.x) {
        int c = (int)(idx % cols);
        out[idx] = x[idx] + table[(long long)row * cols + c];
    }
}

extern "C" __global__ void row_sum_add_f32(const float* __restrict__ dy,
                                           float* __restrict__ dw, int row,
                                           int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        float s = 0.0f;
        for (int r = 0; r < rows; ++r) {
            s += dy[(long long)r * cols + c];
        }
        dw[(long long)row * cols + c] += s;
    }
}

extern "C" __global__ void cross_entropy_fwd_f32(
    const float* __restrict__ logits, const int* __restrict__ targets,
    float* __restrict__ losses, int t, int v) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= t) {
        return;
    }
    const float* lr = logits + (long long)row * v;
    float local_max = -CUDART_INF_F;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_max = fmaxf(local_max, lr[j]);
    }
    float mx = block_reduce_max(local_max, red);
    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_sum += expf(lr[j] - mx);
    }
    float sum = block_reduce_sum(local_sum, red);
    if (threadIdx.x == 0) {
        losses[row] = (mx + logf(sum)) - lr[targets[row]];
    }
}

extern "C" __global__ void cross_entropy_bwd_f32(
    const float* __restrict__ logits, const int* __restrict__ targets,
    float* __restrict__ dlogits, int t, int v, float grad_scale) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= t) {
        return;
    }
    const float* lr = logits + (long long)row * v;
    float* dr = dlogits + (long long)row * v;
    float local_max = -CUDART_INF_F;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_max = fmaxf(local_max, lr[j]);
    }
    float mx = block_reduce_max(local_max, red);
    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_sum += expf(lr[j] - mx);
    }
    float sum = block_reduce_sum(local_sum, red);
    float factor = grad_scale / (float)t;
    int tgt = targets[row];
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        float p = expf(lr[j] - mx) / sum;
        if (j == tgt) {
            p -= 1.0f;
        }
        dr[j] = factor * p;
    }
}

// Masked cross-entropy: weights[row] in [0, 1] (0 = prompt/context token).
// Writes weighted per-row CE losses; host divides by sum(weights).
extern "C" __global__ void cross_entropy_masked_fwd_f32(
    const float* __restrict__ logits, const int* __restrict__ targets,
    const float* __restrict__ weights, float* __restrict__ losses,
    int t, int v) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= t) {
        return;
    }
    const float* lr = logits + (long long)row * v;
    float local_max = -CUDART_INF_F;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_max = fmaxf(local_max, lr[j]);
    }
    float mx = block_reduce_max(local_max, red);
    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_sum += expf(lr[j] - mx);
    }
    float sum = block_reduce_sum(local_sum, red);
    if (threadIdx.x == 0) {
        losses[row] = weights[row] * ((mx + logf(sum)) - lr[targets[row]]);
    }
}

// Masked cross-entropy backward:
// dlogits[row] = grad_scale * inv_denom * weights[row] * (softmax - onehot).
extern "C" __global__ void cross_entropy_masked_bwd_f32(
    const float* __restrict__ logits, const int* __restrict__ targets,
    const float* __restrict__ weights, float* __restrict__ dlogits,
    int t, int v, float grad_scale, float inv_denom) {
    __shared__ float red[256];
    int row = blockIdx.x;
    if (row >= t) {
        return;
    }
    const float* lr = logits + (long long)row * v;
    float* dr = dlogits + (long long)row * v;
    float w = weights[row];
    if (w == 0.0f) {
        for (int j = threadIdx.x; j < v; j += blockDim.x) {
            dr[j] = 0.0f;
        }
        return;
    }
    float local_max = -CUDART_INF_F;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_max = fmaxf(local_max, lr[j]);
    }
    float mx = block_reduce_max(local_max, red);
    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        local_sum += expf(lr[j] - mx);
    }
    float sum = block_reduce_sum(local_sum, red);
    float factor = grad_scale * inv_denom * w;
    int tgt = targets[row];
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        float p = expf(lr[j] - mx) / sum;
        if (j == tgt) {
            p -= 1.0f;
        }
        dr[j] = factor * p;
    }
}

extern "C" __global__ void adamw_step_f32(
    float* __restrict__ param, const float* __restrict__ grad,
    float* __restrict__ m, float* __restrict__ v, int n, float lr,
    float beta1, float beta2, float eps, float weight_decay, float bc1,
    float bc2, float grad_scale) {
    long long total = n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (long long)gridDim.x * blockDim.x) {
        float g = grad[i] * grad_scale;
        float mj = beta1 * m[i] + (1.0f - beta1) * g;
        float vj = beta2 * v[i] + (1.0f - beta2) * g * g;
        m[i] = mj;
        v[i] = vj;
        float mhat = mj / bc1;
        float vhat = vj / bc2;
        float p = param[i];
        param[i] =
            p - lr * (mhat / (sqrtf(vhat) + eps) + weight_decay * p);
    }
}

extern "C" __global__ void sum_sq_partial_f32(const float* __restrict__ x,
                                              float* __restrict__ partial,
                                              int n) {
    __shared__ float red[256];
    long long total = n;
    float s = 0.0f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (long long)gridDim.x * blockDim.x) {
        float val = x[i];
        s += val * val;
    }
    float total_s = block_reduce_sum(s, red);
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = total_s;
    }
}

extern "C" __global__ void scale_f32(float* __restrict__ x, float scale,
                                     int n) {
    long long total = n;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (long long)gridDim.x * blockDim.x) {
        x[i] *= scale;
    }
}
