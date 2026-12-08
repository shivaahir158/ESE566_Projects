// ops_gpu.cuh - CUDA kernels for the feedforward network.
//
// Same function names and arguments as ops_cpu.h, so the network code in fnn.cu
// runs unchanged on either backend. All launches go to gpu::stream so that the
// forward pass can be captured into a CUDA Graph and the data pipeline can
// overlap with computation.
//
// Kernels derived from Project 1:
//   k_gemm_naive / k_gemm_tiled / k_gemm_reg   matmul.cu, matmul_ilp.cu (now with
//                                               transposed operands and fused epilogues)
//   grid-stride elementwise kernels             add.cu
//   warp-shuffle softmax / reductions           trace.cu (warp reduction), sfu.cu (softmax)
//   k_gemm_wmma                                 matmul_half.cu (Tensor Cores)
#pragma once
#include "common.h"
#include "ops_cpu.h"
#include <mma.h>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), \
                    __FILE__, __LINE__);                                          \
            exit(EXIT_FAILURE);                                                   \
        }                                                                         \
    } while (0)

namespace gpu {

static cudaStream_t stream = 0;

// ------------------------------------------------------------------ memory
template <class T> T *dalloc(size_t n, const char *what) {
    T *p = nullptr;
    if (cudaMalloc((void **)&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess) {
        cudaGetLastError();
        alloc_failed(n * sizeof(T), what);
    }
    return p;
}
template <class T> void dfree(T *p) { if (p) CUDA_CHECK(cudaFree(p)); }
template <class T> void h2d(T *d, const T *h, size_t n) {
    CUDA_CHECK(cudaMemcpyAsync(d, h, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
template <class T> void d2h(T *h, const T *d, size_t n) {
    CUDA_CHECK(cudaMemcpyAsync(h, d, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}
template <class T> void dzero(T *d, size_t n) {
    CUDA_CHECK(cudaMemsetAsync(d, 0, n * sizeof(T), stream));
}
static inline void dsync() { CUDA_CHECK(cudaStreamSynchronize(stream)); }
static inline void check() { CUDA_CHECK(cudaGetLastError()); }

static inline unsigned grid_for(size_t n) {
    if (g.blocks > 0) return (unsigned)g.blocks;
    size_t b = (n + g.threads - 1) / g.threads;
    return (unsigned)std::max<size_t>(1, std::min<size_t>(b, 1u << 30));
}

// ------------------------------------------------------------------ math helpers
__device__ __forceinline__ real d_exp(real x, int fast) {
#ifdef USE_DOUBLE
    (void)fast; return exp(x);
#else
    return fast ? __expf(x) : expf(x);
#endif
}
__device__ __forceinline__ real d_log(real x, int fast) {
#ifdef USE_DOUBLE
    (void)fast; return log(x);
#else
    return fast ? __logf(x) : logf(x);
#endif
}
__device__ __forceinline__ real d_rcp(real x, int fast) {
#ifdef USE_DOUBLE
    (void)fast; return 1 / x;
#else
    return fast ? __fdividef(1.0f, x) : 1.0f / x;
#endif
}
__device__ __forceinline__ real d_act(real v, int act, int fast) {
    if (act == ACT_RELU) return v > 0 ? v : (real)0;
    if (act == ACT_SIGMOID) return d_rcp(1 + d_exp(-v, fast), fast);
    // tanh(v) = 2 sigmoid(2v) - 1 with SFU intrinsics, or the accurate library tanh
#ifndef USE_DOUBLE
    if (fast) return 2.0f * __fdividef(1.0f, 1.0f + __expf(-2.0f * v)) - 1.0f;
#endif
    return tanh(v);
}
__device__ __forceinline__ real d_act_grad(real a, int act) {
    if (act == ACT_RELU) return a > 0 ? (real)1 : (real)0;   // compiled to a select, no branch
    if (act == ACT_SIGMOID) return a * (1 - a);
    return 1 - a * a;
}

__device__ __forceinline__ void epi_store(real *C, int ldc, int m, int n, real v, int epi,
                                          const real *bias, real *Aout, int act, int fast) {
    if (epi >= EPI_BIAS) v += bias[n];
    if (epi == EPI_BIAS_ACT) Aout[(size_t)m * ldc + n] = d_act(v, act, fast);
    else C[(size_t)m * ldc + n] = v;
}

#define GEMM_ARGS int M, int N, int K, const real *__restrict__ A, int lda, \
    const real *__restrict__ B, int ldb, real *C, int ldc, int epi,          \
    const real *__restrict__ bias, real *Aout, int act, int fast

// ------------------------------------------------------------------ GEMM: naive
// One output per thread, operands read straight from global memory.
template <bool TA, bool TB> __global__ void k_gemm_naive(GEMM_ARGS) {
    int n = blockIdx.x * 16 + threadIdx.x, m = blockIdx.y * 16 + threadIdx.y;
    if (m >= M || n >= N) return;
    real s = 0;
    for (int k = 0; k < K; k++) {
        real a = TA ? A[(size_t)k * lda + m] : A[(size_t)m * lda + k];
        real b = TB ? B[(size_t)n * ldb + k] : B[(size_t)k * ldb + n];
        s += a * b;
    }
    epi_store(C, ldc, m, n, s, epi, bias, Aout, act, fast);
}

// ------------------------------------------------------------------ GEMM: shared-memory tiles
// TILE x TILE threads, one output each. Transposed operands are loaded so that
// consecutive threads read consecutive addresses; +1 padding avoids bank conflicts.
template <bool TA, bool TB> __global__ void k_gemm_tiled(GEMM_ARGS) {
    __shared__ real sA[TILE][TILE + 1];
    __shared__ real sB[TILE][TILE + 1];
    int tx = threadIdx.x, ty = threadIdx.y;
    int m0 = blockIdx.y * TILE, n0 = blockIdx.x * TILE;
    real s = 0;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        if (!TA) { int m = m0 + ty, k = k0 + tx; sA[ty][tx] = (m < M && k < K) ? A[(size_t)m * lda + k] : (real)0; }
        else     { int m = m0 + tx, k = k0 + ty; sA[tx][ty] = (m < M && k < K) ? A[(size_t)k * lda + m] : (real)0; }
        if (!TB) { int k = k0 + ty, n = n0 + tx; sB[ty][tx] = (k < K && n < N) ? B[(size_t)k * ldb + n] : (real)0; }
        else     { int k = k0 + tx, n = n0 + ty; sB[tx][ty] = (k < K && n < N) ? B[(size_t)n * ldb + k] : (real)0; }
        __syncthreads();
#ifdef UNROLL
        #pragma unroll
#else
        #pragma unroll 1
#endif
        for (int kk = 0; kk < TILE; kk++) s += sA[ty][kk] * sB[kk][tx];
        __syncthreads();
    }
    int m = m0 + ty, n = n0 + tx;
    if (m < M && n < N) epi_store(C, ldc, m, n, s, epi, bias, Aout, act, fast);
}

// ------------------------------------------------------------------ GEMM: register tiling
// 64x64 outputs per 256-thread block, k-step 16; each thread keeps a 4x4 block of
// C in registers (16 independent accumulators). Thread (tx, ty) owns rows ty+16i
// and columns tx+16j, which keeps shared-memory reads conflict-free.
#define RBM 64
#define RBN 64
#define RBK 16
template <bool TA, bool TB> __global__ void __launch_bounds__(256) k_gemm_reg(GEMM_ARGS) {
    __shared__ real sA[RBK][RBM + 1];
    __shared__ real sB[RBK][RBN + 4];
    int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    int m0 = blockIdx.y * RBM, n0 = blockIdx.x * RBN;
    real acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0;
    for (int k0 = 0; k0 < K; k0 += RBK) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int e = tid + 256 * i;
            int am = TA ? e % RBM : e / RBK, ak = TA ? e / RBM : e % RBK;   // coalesced either way
            int gm = m0 + am, gk = k0 + ak;
            sA[ak][am] = (gm < M && gk < K) ? (TA ? A[(size_t)gk * lda + gm] : A[(size_t)gm * lda + gk]) : (real)0;
            int bk = TB ? e % RBK : e / RBN, bn = TB ? e / RBK : e % RBN;
            int hk = k0 + bk, hn = n0 + bn;
            sB[bk][bn] = (hk < K && hn < N) ? (TB ? B[(size_t)hn * ldb + hk] : B[(size_t)hk * ldb + hn]) : (real)0;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < RBK; k++) {
            real a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) a[i] = sA[k][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; j++) b[j] = sB[k][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m = m0 + ty + 16 * i, n = n0 + tx + 16 * j;
            if (m < M && n < N) epi_store(C, ldc, m, n, acc[i][j], epi, bias, Aout, act, fast);
        }
}

#define DISPATCH_TT(KER, GRID, BLOCK)                                                         \
    do {                                                                                      \
        if (!ta && !tb) KER<false, false><<<GRID, BLOCK, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc, epi, bias, Aout, act, fast); \
        else if (ta && !tb) KER<true, false><<<GRID, BLOCK, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc, epi, bias, Aout, act, fast); \
        else if (!ta && tb) KER<false, true><<<GRID, BLOCK, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc, epi, bias, Aout, act, fast); \
        else KER<true, true><<<GRID, BLOCK, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc, epi, bias, Aout, act, fast); \
    } while (0)

// C(MxN) = op(A)(MxK) * op(B)(KxN); ta: A stored KxM; tb: B stored NxK. Epilogue as in ops_cpu.h.
static void gemm(bool ta, bool tb, int M, int N, int K, const real *A, int lda, const real *B,
                 int ldb, real *C, int ldc, int epi, const real *bias, real *Aout, int act) {
    int fast = g.fast_math;
    if (g.gemm == GEMM_NAIVE) {
        dim3 grid((N + 15) / 16, (M + 15) / 16), block(16, 16);
        DISPATCH_TT(k_gemm_naive, grid, block);
    } else if (g.gemm == GEMM_TILED) {
        dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE), block(TILE, TILE);
        DISPATCH_TT(k_gemm_tiled, grid, block);
    } else {
        dim3 grid((N + RBN - 1) / RBN, (M + RBM - 1) / RBM), block(256);
        DISPATCH_TT(k_gemm_reg, grid, block);
    }
    check();
}

// ------------------------------------------------------------------ elementwise
__global__ void k_bias_act(const real *Z, const real *b, real *A, half_t *Ah, size_t total, int N,
                           int act, int fast) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        real v = d_act(Z[i] + b[i % N], act, fast);
        A[i] = v;
        if (Ah) Ah[i] = __float2half((float)v);
    }
}
static void bias_act(const real *Z, const real *b, real *A, half_t *Ah, int M, int N, int act) {
    size_t n = (size_t)M * N;
    k_bias_act<<<grid_for(n), g.threads, 0, stream>>>(Z, b, A, Ah, n, N, act, g.fast_math);
    check();
}

__global__ void k_act_backward(const real *dA, const real *A, real *dZ, half_t *dZh, size_t n, int act) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        real v = dA[i] * d_act_grad(A[i], act);
        dZ[i] = v;
        if (dZh) dZh[i] = __float2half((float)v);
    }
}
static void act_backward(const real *dA, const real *A, real *dZ, half_t *dZh, size_t n, int act) {
    k_act_backward<<<grid_for(n), g.threads, 0, stream>>>(dA, A, dZ, dZh, n, act);
    check();
}

// ------------------------------------------------------------------ softmax + cross-entropy
// One warp per row: lanes hold up to 32 classes, max/argmax/sum reduced with shuffles.
// With C = 10, 22 of 32 lanes are idle in each reduction step (studied as divergence).
__global__ void k_softmax_warp(const real *Z, const int *y, real *dZ, int M, int C, real scale,
                               real *loss_acc, int *correct_acc, int *pred, int fast) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= M) return;                       // whole warp leaves together
    const unsigned full = 0xffffffffu;
    const real *z = Z + (size_t)row * C;
    real mx = -INFINITY;
    int arg = C;
    for (int c = lane; c < C; c += 32)
        if (z[c] > mx) { mx = z[c]; arg = c; }
    for (int off = 16; off > 0; off >>= 1) {
        real om = __shfl_down_sync(full, mx, off);
        int oa = __shfl_down_sync(full, arg, off);
        if (om > mx || (om == mx && oa < arg)) { mx = om; arg = oa; }
    }
    mx = __shfl_sync(full, mx, 0);
    arg = __shfl_sync(full, arg, 0);
    real s = 0;
    for (int c = lane; c < C; c += 32) s += d_exp(z[c] - mx, fast);
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(full, s, off);
    int yi = y ? y[row] : -1;
    if (dZ) {
        real inv = d_rcp(s, fast);
        for (int c = lane; c < C; c += 32)
            dZ[(size_t)row * C + c] = scale * (d_exp(z[c] - mx, fast) * inv - (c == yi ? (real)1 : (real)0));
    }
    if (lane == 0) {
        if (y) {
            if (loss_acc) atomicAdd(loss_acc, d_log(s, fast) + mx - z[yi]);
            if (correct_acc && arg == yi) atomicAdd(correct_acc, 1);
        }
        if (pred) pred[row] = arg;
    }
}

// One thread per row: no idle lanes, but each thread walks C values on its own.
__global__ void k_softmax_thread(const real *Z, const int *y, real *dZ, int M, int C, real scale,
                                 real *loss_acc, int *correct_acc, int *pred, int fast) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const real *z = Z + (size_t)row * C;
    real mx = z[0];
    int arg = 0;
    for (int c = 1; c < C; c++)
        if (z[c] > mx) { mx = z[c]; arg = c; }
    real s = 0;
    for (int c = 0; c < C; c++) s += d_exp(z[c] - mx, fast);
    int yi = y ? y[row] : -1;
    if (dZ) {
        real inv = d_rcp(s, fast);
        for (int c = 0; c < C; c++)
            dZ[(size_t)row * C + c] = scale * (d_exp(z[c] - mx, fast) * inv - (c == yi ? (real)1 : (real)0));
    }
    if (y) {
        if (loss_acc) atomicAdd(loss_acc, d_log(s, fast) + mx - z[yi]);
        if (correct_acc && arg == yi) atomicAdd(correct_acc, 1);
    }
    if (pred) pred[row] = arg;
}

static void softmax_xent(const real *Z, const int *y, real *dZ, int M, int C, real scale,
                         real *loss_acc, int *correct_acc, int *pred) {
    if (g.softmax == SOFTMAX_WARP) {
        int threads = 256, rows_per_block = threads / 32;
        k_softmax_warp<<<(M + rows_per_block - 1) / rows_per_block, threads, 0, stream>>>(
            Z, y, dZ, M, C, scale, loss_acc, correct_acc, pred, g.fast_math);
    } else {
        k_softmax_thread<<<(M + 127) / 128, 128, 0, stream>>>(Z, y, dZ, M, C, scale, loss_acc,
                                                             correct_acc, pred, g.fast_math);
    }
    check();
}

// Bias gradient: one thread per column walks the rows (coalesced, no synchronisation).
__global__ void k_colsum(const real *dZ, real *db, int M, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    real s = 0;
    for (int m = 0; m < M; m++) s += dZ[(size_t)m * N + n];
    db[n] = s;
}
static void colsum(const real *dZ, real *db, int M, int N) {
    k_colsum<<<(N + 255) / 256, 256, 0, stream>>>(dZ, db, M, N);
    check();
}

__global__ void k_sgd(real *W, const real *dW, real *V, size_t n, real lr, real mu, real wd, real gscale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        real v = mu * V[i] + gscale * dW[i] + wd * W[i];
        V[i] = v;
        W[i] -= lr * v;
    }
}
static void sgd(real *W, const real *dW, real *V, size_t n, real lr, real mu, real wd, real gscale) {
    k_sgd<<<grid_for(n), g.threads, 0, stream>>>(W, dW, V, n, lr, mu, wd, gscale);
    check();
}

// X may be device memory or mapped (zero-copy) host memory.
__global__ void k_gather(const real *X, const int *idx, real *Xb, int M, int D) {
    size_t total = (size_t)M * D;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        size_t m = i / D, d = i % D;
        Xb[i] = X[(size_t)idx[m] * D + d];
    }
}
static void gather(const real *X, const int *idx, real *Xb, int M, int D) {
    k_gather<<<grid_for((size_t)M * D), g.threads, 0, stream>>>(X, idx, Xb, M, D);
    check();
}
__global__ void k_gather_labels(const int *y, const int *idx, int *yb, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) yb[m] = y[idx[m]];
}
static void gather_labels(const int *y, const int *idx, int *yb, int M) {
    k_gather_labels<<<(M + 255) / 256, 256, 0, stream>>>(y, idx, yb, M);
    check();
}

__global__ void k_to_half(const real *x, half_t *h, size_t n, real scale) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        h[i] = __float2half((float)(x[i] * scale));
}
static void to_half(const real *x, half_t *h, size_t n, real scale) {
    k_to_half<<<grid_for(n), g.threads, 0, stream>>>(x, h, n, scale);
    check();
}

#ifndef USE_DOUBLE
// ------------------------------------------------------------------ Tensor Cores (FP16 in, FP32 out)
// 128 threads = 4 warps per 64x64 block; each warp computes 32x32 as 2x2 16x16 fragments.
// Transposed operands use column-major fragment layouts, so no explicit transpose.
// Requires M, N, K to be multiples of 16.
using namespace nvcuda;
template <bool TA, bool TB>
__global__ void k_gemm_wmma(int M, int N, int K, const half_t *A, int lda, const half_t *B, int ldb,
                            float *C, int ldc) {
    typedef typename std::conditional<TA, wmma::col_major, wmma::row_major>::type LA;
    typedef typename std::conditional<TB, wmma::col_major, wmma::row_major>::type LB;
    int warp = threadIdx.x / 32;
    int r0 = blockIdx.y * 64 + (warp / 2) * 32, c0 = blockIdx.x * 64 + (warp % 2) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);
    bool rok[2] = {r0 < M, r0 + 16 < M}, cok[2] = {c0 < N, c0 + 16 < N};
    if (!rok[0] || !cok[0]) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half_t, LA> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half_t, LB> fb[2];
    for (int k = 0; k < K; k += 16) {
        #pragma unroll
        for (int i = 0; i < 2; i++)
            if (rok[i]) {
                int r = r0 + 16 * i;
                wmma::load_matrix_sync(fa[i], TA ? A + (size_t)k * lda + r : A + (size_t)r * lda + k, lda);
            }
        #pragma unroll
        for (int j = 0; j < 2; j++)
            if (cok[j]) {
                int c = c0 + 16 * j;
                wmma::load_matrix_sync(fb[j], TB ? B + (size_t)c * ldb + k : B + (size_t)k * ldb + c, ldb);
            }
        #pragma unroll
        for (int i = 0; i < 2; i++)
            #pragma unroll
            for (int j = 0; j < 2; j++)
                if (rok[i] && cok[j]) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            if (rok[i] && cok[j])
                wmma::store_matrix_sync(C + (size_t)(r0 + 16 * i) * ldc + c0 + 16 * j, acc[i][j], ldc,
                                        wmma::mem_row_major);
}
static void gemm_half(bool ta, bool tb, int M, int N, int K, const half_t *A, int lda,
                      const half_t *B, int ldb, float *C, int ldc) {
    if (M % 16 || N % 16 || K % 16) die("Tensor Core GEMM needs M, N, K multiples of 16");
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    if (!ta && !tb) k_gemm_wmma<false, false><<<grid, 128, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc);
    else if (ta && !tb) k_gemm_wmma<true, false><<<grid, 128, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc);
    else if (!ta && tb) k_gemm_wmma<false, true><<<grid, 128, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc);
    else k_gemm_wmma<true, true><<<grid, 128, 0, stream>>>(M, N, K, A, lda, B, ldb, C, ldc);
    check();
}

// ------------------------------------------------------------------ INT8 inference
__device__ __forceinline__ int8_t d_sat8(float v) {
    int q = __float2int_rn(v);
    return (int8_t)min(127, max(-127, q));
}
__global__ void k_quantize(const float *x, int8_t *q, int M, int K, int Kp, float inv_s) {
    size_t total = (size_t)M * Kp;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        size_t m = i / Kp, k = i % Kp;
        q[i] = k < (size_t)K ? d_sat8(x[m * K + k] * inv_s) : (int8_t)0;
    }
}
static void quantize(const float *x, int8_t *q, int M, int K, int Kp, float inv_s) {
    k_quantize<<<grid_for((size_t)M * Kp), g.threads, 0, stream>>>(x, q, M, K, Kp, inv_s);
    check();
}

// 16x16 outputs per block; operands packed as int32 words of four int8 values.
// __dp4a multiplies four int8 pairs and adds them to an int32 accumulator.
__global__ void k_gemm_int8(int M, int N, int Kw, const int *A, const int *Bt, const float *sw, float sa,
                            const float *bias, int mode, float inv_s_next, float *out_f, int8_t *out_q, int ldq) {
    __shared__ int sA[16][17];
    __shared__ int sB[16][17];
    int tx = threadIdx.x, ty = threadIdx.y, m0 = blockIdx.y * 16, n0 = blockIdx.x * 16;
    int acc = 0;
    for (int w0 = 0; w0 < Kw; w0 += 16) {
        int w = w0 + tx;
        sA[ty][tx] = (m0 + ty < M && w < Kw) ? A[(size_t)(m0 + ty) * Kw + w] : 0;
        sB[ty][tx] = (n0 + ty < N && w < Kw) ? Bt[(size_t)(n0 + ty) * Kw + w] : 0;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; k++) acc = __dp4a(sA[ty][k], sB[tx][k], acc);
        __syncthreads();
    }
    int m = m0 + ty, n = n0 + tx;
    if (m < M && n < N) {
        float v = __fmaf_rn((float)acc, sa * sw[n], bias[n]);
        if (mode == 0) out_f[(size_t)m * N + n] = v;
        else out_q[(size_t)m * ldq + n] = d_sat8((v > 0 ? v : 0.0f) * inv_s_next);
    }
}
static void gemm_int8(int M, int N, int Kp, const int8_t *A, const int8_t *Bt, const float *sw, float sa,
                      const float *bias, int mode, float inv_s_next, float *out_f, int8_t *out_q, int ldq) {
    if (Kp % 4) die("int8 GEMM needs K padded to a multiple of 4");
    dim3 grid((N + 15) / 16, (M + 15) / 16), block(16, 16);
    k_gemm_int8<<<grid, block, 0, stream>>>(M, N, Kp / 4, (const int *)A, (const int *)Bt, sw, sa, bias,
                                            mode, inv_s_next, out_f, out_q, ldq);
    check();
}
#endif

} // namespace gpu
