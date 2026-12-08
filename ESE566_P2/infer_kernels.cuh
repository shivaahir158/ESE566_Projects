#pragma once
#include "fnn.h"
#include <type_traits>

// converts between number types (fp16 needs its own functions)
template <typename To, typename From> __device__ inline To cvt(From x) { return (To)x; }
template <> __device__ inline float cvt<float, __half>(__half x) { return __half2float(x); }
template <> __device__ inline __half cvt<__half, float>(float x) { return __float2half(x); }
template <> __device__ inline double cvt<double, __half>(__half x) { return (double)__half2float(x); }
template <> __device__ inline __half cvt<__half, double>(double x) { return __float2half((float)x); }
template <> __device__ inline __half cvt<__half, __half>(__half x) { return x; }

// C = f(A * W + bias) for a batch of images.
// T is how the numbers are stored (fp64, fp32 or fp16), ACC is the type the sums are kept in.
// Same idea as gemm_tiled: each block loads a TILE x TILE piece of A and of W into shared memory.
template <typename T, typename ACC, int TILE, int ACT>
__global__ void gemm_inf_tiled(const T* __restrict__ A, const T* __restrict__ W, T* __restrict__ C,
                               const T* __restrict__ bias, int M, int N, int K) {
    __shared__ T As[TILE][TILE + 1];
    __shared__ T Ws[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    ACC acc = cvt<ACC>(0.0f);
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // load one tile of A and one of W (0 past the edge of the matrix)
        T a = cvt<T>(0.0f);
        T w = cvt<T>(0.0f);
        if (row < M && k0 + tx < K) a = A[(size_t)row * K + k0 + tx];
        if (k0 + ty < K && col < N) w = W[(size_t)(k0 + ty) * N + col];
        As[ty][tx] = a;
        Ws[ty][tx] = w;
        __syncthreads();

        // multiply in the ACC type, so fp16 numbers can be added up in fp32
#pragma unroll
        for (int k = 0; k < TILE; ++k) acc = acc + cvt<ACC>(As[ty][k]) * cvt<ACC>(Ws[k][tx]);
        __syncthreads();
    }

    if (row < M && col < N) {
        ACC v = acc + cvt<ACC>(bias[col]);
        C[(size_t)row * N + col] = cvt<T>(activate<ACC, ACT, false>(v));
    }
}

// y = f(x * W + bias) for ONE image (matrix-vector, "GEMV").
// One thread per output. x is copied into shared memory 1024 numbers at a time,
// so every thread reads it from there instead of from global memory.
// U = how many separate sums each thread keeps (more loads can be in flight at once).
template <typename T, typename ACC, int ACT, int U>
__global__ void gemv_inf(const T* __restrict__ x, const T* __restrict__ W, const T* __restrict__ bias,
                         T* __restrict__ y, int K, int N) {
    __shared__ T xs[1024];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    ACC acc[U];
#pragma unroll
    for (int u = 0; u < U; ++u) acc[u] = cvt<ACC>(0.0f);

    for (int k0 = 0; k0 < K; k0 += 1024) {
        // all threads copy the next piece of x into shared memory
        int len = min(1024, K - k0);
        for (int i = threadIdx.x; i < len; i += blockDim.x) xs[i] = x[k0 + i];
        __syncthreads();

        if (col < N) {
            // this thread's column of W (neighbouring threads read neighbouring columns)
            const T* w = W + (size_t)k0 * N + col;
            int k = 0;
            for (; k + U <= len; k += U) {
#pragma unroll
                for (int u = 0; u < U; ++u) acc[u] = acc[u] + cvt<ACC>(xs[k + u]) * cvt<ACC>(w[(size_t)(k + u) * N]);
            }
            // whatever is left over
            for (; k < len; ++k) acc[0] = acc[0] + cvt<ACC>(xs[k]) * cvt<ACC>(w[(size_t)k * N]);
        }
        __syncthreads();                       // everyone is done before the next piece overwrites xs
    }

    if (col < N) {
        ACC sum = cvt<ACC>(bias[col]);
#pragma unroll
        for (int u = 0; u < U; ++u) sum = sum + acc[u];
        y[col] = cvt<T>(activate<ACC, ACT, false>(sum));
    }
}

// the predicted class of each row: the position of the largest score
template <typename T>
__global__ void argmax_rows(const T* __restrict__ Z, int* __restrict__ pred, int B, int C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B) return;

    const T* z = Z + (size_t)r * C;
    int best = 0;
    float bestScore = cvt<float>(z[0]);
    for (int c = 1; c < C; ++c) {
        float score = cvt<float>(z[c]);
        if (score > bestScore) {
            bestScore = score;
            best = c;
        }
    }
    pred[r] = best;
}

// converts the fp32 weights from the model file into the storage type T
template <typename T>
__global__ void float_to(const float* __restrict__ in, T* __restrict__ out, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = cvt<T>(in[i]);
}

// how to run each layer: the batch GEMM, or the GEMV for one image
enum { INF_GEMM = 0, INF_GEMV = 1 };

// a trained network loaded for classification only
// T = how the weights are stored, ACC = the type the sums are kept in
template <typename T, typename ACC>
struct InferNet {
    Layout lay;
    int act;
    int L;                         // number of layers
    int C;                         // number of classes
    int D;                         // numbers per input image
    int hw;                        // pixels per color channel
    int maxB;                      // biggest batch the buffers can hold
    T* params = nullptr;           // all weights and biases
    std::vector<T*> A;             // A[l] = output of layer l, A[0] = the normalized input
    float* dMean = nullptr;
    float* dInv = nullptr;
    int gemvU = 4;                 // number of separate sums in the GEMV

    InferNet(const Model& m, int maxBatch) {
        lay = make_layout(m.sizes);
        act = m.act;
        L = (int)m.sizes.size() - 1;
        C = m.sizes.back();
        D = m.sizes[0];
        hw = m.height * m.width;
        maxB = maxBatch;

        // copy the fp32 weights to the GPU, then convert them to type T
        float* tmp;
        CUDA_CHECK(cudaMalloc(&tmp, lay.total * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(tmp, m.params.data(), lay.total * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&params, lay.total * sizeof(T)));
        float_to<T><<<256, 256>>>(tmp, params, lay.total);
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(tmp));

        // layer outputs
        A.assign(L + 1, nullptr);
        for (int l = 0; l <= L; ++l) {
            CUDA_CHECK(cudaMalloc(&A[l], (size_t)maxB * m.sizes[l] * sizeof(T)));
        }

        // mean and 1/std used to normalize new images
        CUDA_CHECK(cudaMalloc(&dMean, m.channels * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dInv, m.channels * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dMean, m.mean.data(), m.channels * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dInv, m.invStd.data(), m.channels * sizeof(float), cudaMemcpyHostToDevice));
    }

    ~InferNet() {
        cudaFree(params);
        for (T* p : A) cudaFree(p);
        cudaFree(dMean);
        cudaFree(dInv);
    }

    // memory used by the weights
    size_t bytes() const { return lay.total * sizeof(T); }

    // runs layer l: A[l] = f(A[l-1] * W_l + b_l)
    void layer(int l, int B, int mode, cudaStream_t s) {
        int a = act;
        if (l == L) a = ACT_NONE;              // the last layer gives raw scores
        const T* W = params + lay.wOff[l - 1];
        const T* bias = params + lay.bOff[l - 1];
        int N = lay.sizes[l];
        int K = lay.sizes[l - 1];

        // one image: use the GEMV
        if (mode == INF_GEMV && B == 1) {
            int blocks = ceil_div(N, 128);
            if (a == ACT_RELU) launch_gemv<ACT_RELU>(A[l - 1], W, bias, A[l], K, N, blocks, s);
            else if (a == ACT_SIGMOID) launch_gemv<ACT_SIGMOID>(A[l - 1], W, bias, A[l], K, N, blocks, s);
            else if (a == ACT_TANH) launch_gemv<ACT_TANH>(A[l - 1], W, bias, A[l], K, N, blocks, s);
            else launch_gemv<ACT_NONE>(A[l - 1], W, bias, A[l], K, N, blocks, s);
            return;
        }

        // a batch in fp32 or fp64 with sums in the same type: reuse the fast training GEMMs
        if constexpr (std::is_same<T, ACC>::value && !std::is_same<T, __half>::value) {
            gemm_forward<T>(GEMM_AUTO, a, false, A[l - 1], W, A[l], bias, B, N, K, s);
        } else {
            // fp16 storage or mixed types: the simple tiled kernel above
            dim3 block(16, 16);
            dim3 grid(ceil_div(N, 16), ceil_div(B, 16));
            if (a == ACT_RELU) gemm_inf_tiled<T, ACC, 16, ACT_RELU><<<grid, block, 0, s>>>(A[l - 1], W, A[l], bias, B, N, K);
            else if (a == ACT_SIGMOID) gemm_inf_tiled<T, ACC, 16, ACT_SIGMOID><<<grid, block, 0, s>>>(A[l - 1], W, A[l], bias, B, N, K);
            else if (a == ACT_TANH) gemm_inf_tiled<T, ACC, 16, ACT_TANH><<<grid, block, 0, s>>>(A[l - 1], W, A[l], bias, B, N, K);
            else gemm_inf_tiled<T, ACC, 16, ACT_NONE><<<grid, block, 0, s>>>(A[l - 1], W, A[l], bias, B, N, K);
        }
    }

    // launches the GEMV with the chosen number of separate sums (128 threads per block)
    template <int ACTF>
    void launch_gemv(const T* x, const T* W, const T* bias, T* y, int K, int N, int blocks, cudaStream_t s) {
        if (gemvU == 1) gemv_inf<T, ACC, ACTF, 1><<<blocks, 128, 0, s>>>(x, W, bias, y, K, N);
        else if (gemvU == 2) gemv_inf<T, ACC, ACTF, 2><<<blocks, 128, 0, s>>>(x, W, bias, y, K, N);
        else if (gemvU == 8) gemv_inf<T, ACC, ACTF, 8><<<blocks, 128, 0, s>>>(x, W, bias, y, K, N);
        else gemv_inf<T, ACC, ACTF, 4><<<blocks, 128, 0, s>>>(x, W, bias, y, K, N);
    }

    // raw image bytes on the GPU -> predicted classes on the GPU
    void classify(const uint8_t* dIn, int* dPred, int B, int mode, cudaStream_t s) {
        int blocks = std::min(ceil_div(B * D, 256), 1024);
        normalize_input<T><<<blocks, 256, 0, s>>>(dIn, A[0], B, D, hw, dMean, dInv);
        for (int l = 1; l <= L; ++l) layer(l, B, mode, s);
        argmax_rows<T><<<ceil_div(B, 128), 128, 0, s>>>(A[L], dPred, B, C);
    }
};