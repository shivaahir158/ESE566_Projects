// This file times matrix multiplication (C = A * B) on the GPU and compares it with the CPU.
// It goes from a simple kernel to shared-memory tiles to register blocking, and also tests
// loop unrolling, fp16/fp32/fp64, CUDA streams, and splitting the work between the CPU and GPU.
#include "common.h"
#include "kernels.cuh"
#include <cuda_fp16.h>
#ifdef USE_CUBLAS
#include <cublas_v2.h>
#endif

template <typename T>
__global__ void mm_naive(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                         int n) {                       // one thread per element of C
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n) {
        T acc = 0;
        for (int k = 0; k < n; ++k) acc += A[(size_t)row * n + k] * B[(size_t)k * n + col];   // dot product
        C[(size_t)row * n + col] = acc;
    }
}

__global__ void mm_tiled16_nounroll(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int n) {   // tiled, but loop NOT unrolled on purpose
    const int TILE = 16;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0;
    for (int k0 = 0; k0 < n; k0 += TILE) {
        float aVal = 0.f;                               // 0 if past the edge
        if (row < n && k0 + tx < n) aVal = A[(size_t)row * n + k0 + tx];
        As[ty][tx] = aVal;
        float bVal = 0.f;
        if (k0 + ty < n && col < n) bVal = B[(size_t)(k0 + ty) * n + col];
        Bs[ty][tx] = bVal;
        __syncthreads();
#pragma unroll 1
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[(size_t)row * n + col] = acc;
}

template <int BM, int BN, int BK, int TM, int TN, int MINB>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MINB)
mm_regblock(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
            int M, int n) {                             // each thread computes a TM x TN patch of C
    constexpr int TX = BN / TN, TY = BM / TM, NT = TX * TY;
    __shared__ float As[BK][BM + 4];   // A tile stored flipped, +4 padding (no bank conflicts)
    __shared__ float Bs[BK][BN];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * TX + tx;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;   // corner of this block's tile

    float acc[TM][TN];                                  // the patch, kept in registers
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        for (int e = tid; e < BM * BK; e += NT) {       // load the A tile
            int r = e / BK, c = e % BK, gr = row0 + r, gc = k0 + c;
            float aVal = 0.f;
            if (gr < M && gc < n) aVal = A[(size_t)gr * n + gc];
            As[c][r] = aVal;
        }
        for (int e = tid; e < BK * BN; e += NT) {       // load the B tile
            int r = e / BN, c = e % BN, gr = k0 + r, gc = col0 + c;
            float bVal = 0.f;
            if (gr < n && gc < n) bVal = B[(size_t)gr * n + gc];
            Bs[r][c] = bVal;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];                         // copy into registers first
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[k][ty + i * TY];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx + j * TX];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);   // each value reused many times
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {                      // write the patch to C
        int r = row0 + ty + i * TY;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = col0 + tx + j * TX;
            if (r < M && c < n) C[(size_t)r * n + c] = acc[i][j];
        }
    }
}

template <int BM, int BN, int BK, int TM, int TN, int MINB>
inline void launch_regblock(const float* A, const float* B, float* C, int M, int n,
                            cudaStream_t s = 0) {
    dim3 block(BN / TN, BM / TM);                       // threads per block
    dim3 grid(ceil_div(n, BN), ceil_div(M, BM));        // blocks to cover C
    mm_regblock<BM, BN, BK, TM, TN, MINB><<<grid, block, 0, s>>>(A, B, C, M, n);
}

template <bool HALF_ACC>
__global__ void mm_half_tiled(const __half* __restrict__ A, const __half* __restrict__ B,
                              float* __restrict__ C, int n) {   // fp16 version (add up in fp16 or fp32)
    const int TILE = 16;
    __shared__ __half As[TILE][TILE];
    __shared__ __half Bs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float accf = 0.f;                                   // fp32 sum
    __half acch = __float2half(0.f);                    // fp16 sum
    const __half zero = __float2half(0.f);
    for (int k0 = 0; k0 < n; k0 += TILE) {
        __half aVal = zero;
        if (row < n && k0 + tx < n) aVal = A[(size_t)row * n + k0 + tx];
        As[ty][tx] = aVal;
        __half bVal = zero;
        if (k0 + ty < n && col < n) bVal = B[(size_t)(k0 + ty) * n + col];
        Bs[ty][tx] = bVal;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TILE; ++k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
            if (HALF_ACC) acch = __hfma(As[ty][k], Bs[k][tx], acch);   // pure fp16
            else accf = fmaf(__half2float(As[ty][k]), __half2float(Bs[k][tx]), accf);   // fp16 in, fp32 sum
#else
            accf = fmaf(__half2float(As[ty][k]), __half2float(Bs[k][tx]), accf);
#endif
        }
        __syncthreads();
    }
    if (row < n && col < n) C[(size_t)row * n + col] = __half2float(acch) + accf;
}

__global__ void f2h_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t N) {   // float to half
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = __float2half(in[i]);
}
__global__ void f2d_kernel(const float* __restrict__ in, double* __restrict__ out, size_t N) {   // float to double
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = (double)in[i];
}

static void cpu_matmul_rows(const float* A, const float* B, float* C, int n, int r0, int r1) {   // CPU version, rows r0..r1
#pragma omp parallel for schedule(dynamic, 4)
    for (int i = r0; i < r1; ++i) {
        float* c = C + (size_t)i * n;
        for (int j = 0; j < n; ++j) c[j] = 0.f;
        for (int k = 0; k < n; ++k) {
            const float a = A[(size_t)i * n + k];
            const float* b = B + (size_t)k * n;
            for (int j = 0; j < n; ++j) c[j] += a * b[j];
        }
    }
}

struct Sampler {           // checks 256 random entries (checking all of C is too slow)
    std::vector<int> ri, ci;
    std::vector<double> ref;
    Sampler(const float* A, const float* B, int n, int count = 256) {
        Lcg r(777 + n);
        for (int s = 0; s < count; ++s) {
            int i = (int)(r.next01() * n), j = (int)(r.next01() * n);   // random spot in C
            double acc = 0;
            for (int k = 0; k < n; ++k) acc += (double)A[(size_t)i * n + k] * B[(size_t)k * n + j];
            ri.push_back(i); ci.push_back(j); ref.push_back(acc);
        }
    }
    template <typename T>
    double err(const T* C, int n) const {               // biggest error over the sample
        double m = 0;
        for (size_t s = 0; s < ref.size(); ++s) {
            double d = std::fabs((double)C[(size_t)ri[s] * n + ci[s]] - ref[s]);
            if (d > m || d != d) m = d;
        }
        return m;
    }
};

static double gflops(int n, double ms) { return 2.0 * n * (double)n * n / (ms * 1e-3) / 1e9; }   // 2n^3 operations

static void run_size(int n, const Options& o) {        // runs every version for one size
    const size_t N = (size_t)n * n, bytes = N * sizeof(float);
    printf("\n--- n = %d (%.1f MB per fp32 matrix, %.2f GFLOP) ---\n", n, bytes / 1048576.0,
           2.0 * n * (double)n * n / 1e9);
    if (!fits(8.3 * bytes, "matmul", n)) return;   // 3 host + 3 device + 2 pinned buffers
    int repsSlow = o.reps;                         // slow versions get fewer runs at big n
    if (n >= 4096) repsSlow = 1;
    else if (n >= 2048) repsSlow = 2;
    int repsFast = o.reps;
    if (n >= 8192) repsFast = 1;

    std::vector<float> hA(N), hB(N), hC(N);
    fill_uniform(hA.data(), N, 5 + n);
    fill_uniform(hB.data(), N, 6 + n);
    Sampler S(hA.data(), hB.data(), n);                 // correct answers for the check

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));
    auto errC = [&]() {                                 // copy C back and check it
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
        return S.err(hC.data(), n);
    };

    // CPU baseline
    if (n <= o.cpuMax) {
        CpuTimer t;
        t.start();
        cpu_matmul_rows(hA.data(), hB.data(), hC.data(), n, 0, n);
        double ms = t.stop();
        report("matmul", "cpu", "fp32", n, "openmp_ikj", ms, gflops(n, ms), "GFLOPS",
               S.err(hC.data(), n));
    }

    // naive: try different block shapes
    if (n <= 4096) {
        const int shapes[][2] = {{8, 8}, {16, 16}, {32, 8}, {32, 32}};
        for (auto& s : shapes) {
            dim3 b(s[0], s[1]), g(ceil_div(n, s[0]), ceil_div(n, s[1]));
            float ms = time_gpu(repsSlow, [&] { mm_naive<float><<<g, b>>>(dA, dB, dC, n); });
            report("matmul", "naive", "fp32", n, cfg("thr%dx%d", s[0], s[1]), ms, gflops(n, ms),
                   "GFLOPS", errC());
        }
    }

    // shared-memory tiling
    {
        float ms;
        if (n <= 4096) {
            ms = time_gpu(repsSlow, [&] { launch_mm_tiled<float, 8>(dA, dB, dC, n); });
            report("matmul", "tiled", "fp32", n, "tile8", ms, gflops(n, ms), "GFLOPS", errC());
        }
        ms = time_gpu(repsFast, [&] { launch_mm_tiled<float, 16>(dA, dB, dC, n); });
        report("matmul", "tiled", "fp32", n, "tile16", ms, gflops(n, ms), "GFLOPS", errC());
        ms = time_gpu(repsFast, [&] { launch_mm_tiled<float, 32>(dA, dB, dC, n); });
        report("matmul", "tiled", "fp32", n, "tile32", ms, gflops(n, ms), "GFLOPS", errC());
        dim3 b(16, 16), g(ceil_div(n, 16), ceil_div(n, 16));
        ms = time_gpu(repsFast, [&] { mm_tiled16_nounroll<<<g, b>>>(dA, dB, dC, n); });
        report("matmul", "tiled16_nounroll", "fp32", n, "tile16_unroll1", ms, gflops(n, ms),
               "GFLOPS", errC());
    }

    // register blocking: patch size vs registers vs occupancy
    {
        float ms;
        ms = time_gpu(repsFast, [&] { launch_regblock<32, 32, 8, 2, 2, 1>(dA, dB, dC, n, n); });   // 2x2 patch
        report("matmul", "regblock", "fp32", n, "BM32_BN32_BK8_TM2_TN2", ms, gflops(n, ms),
               "GFLOPS", errC());
        ms = time_gpu(repsFast, [&] { launch_regblock<64, 64, 8, 4, 4, 1>(dA, dB, dC, n, n); });   // 4x4 patch
        report("matmul", "regblock", "fp32", n, "BM64_BN64_BK8_TM4_TN4", ms, gflops(n, ms),
               "GFLOPS", errC());
        ms = time_gpu(repsFast, [&] { launch_regblock<64, 64, 16, 4, 4, 1>(dA, dB, dC, n, n); });  // 4x4, BK16
        report("matmul", "regblock", "fp32", n, "BM64_BN64_BK16_TM4_TN4", ms, gflops(n, ms),
               "GFLOPS", errC());
        ms = time_gpu(repsFast, [&] { launch_regblock<64, 64, 8, 4, 4, 4>(dA, dB, dC, n, n); });   // limit registers
        report("matmul", "regblock_minB4", "fp32", n, "BM64_BN64_BK8_TM4_TN4_lb256x4", ms,
               gflops(n, ms), "GFLOPS", errC());
        ms = time_gpu(repsFast, [&] { launch_regblock<128, 64, 8, 8, 4, 1>(dA, dB, dC, n, n); });  // 8x4 patch
        report("matmul", "regblock", "fp32", n, "BM128_BN64_BK8_TM8_TN4", ms, gflops(n, ms),
               "GFLOPS", errC());
        ms = time_gpu(repsFast, [&] { launch_regblock<128, 128, 8, 8, 8, 1>(dA, dB, dC, n, n); }); // 8x8, the fastest
        report("matmul", "regblock", "fp32", n, "BM128_BN128_BK8_TM8_TN8", ms, gflops(n, ms),
               "GFLOPS", errC());
    }

#ifdef USE_CUBLAS
    {
        cublasHandle_t h;
        cublasCreate(&h);
        const float one = 1.f, zero = 0.f;
        // cuBLAS is column-major, so C^T = B^T * A^T gives us row-major C = A*B
        float ms = time_gpu(repsFast, [&] {
            cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, dC, n);
        });
        report("matmul", "cublas_sgemm", "fp32", n, "cublas", ms, gflops(n, ms), "GFLOPS", errC());
        cublasDestroy(h);
    }
#endif

    // precision vs time
    const int gConv = 256;
    if (n <= 4096 && fits(3.0 * N * sizeof(double), "matmul_fp64", n)) {   // fp64
        double *dA64, *dB64, *dC64;
        CUDA_CHECK(cudaMalloc(&dA64, N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dB64, N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dC64, N * sizeof(double)));
        f2d_kernel<<<gConv, 256>>>(dA, dA64, N);
        f2d_kernel<<<gConv, 256>>>(dB, dB64, N);
        float ms = time_gpu(repsSlow, [&] { launch_mm_tiled<double, 16>(dA64, dB64, dC64, n); });
        std::vector<double> h64(N);
        CUDA_CHECK(cudaMemcpy(h64.data(), dC64, N * sizeof(double), cudaMemcpyDeviceToHost));
        report("matmul", "precision", "fp64", n, "tile16", ms, gflops(n, ms), "GFLOPS",
               S.err(h64.data(), n));
        CUDA_CHECK(cudaFree(dA64));
        CUDA_CHECK(cudaFree(dB64));
        CUDA_CHECK(cudaFree(dC64));
    }
    {                                                   // fp32
        float ms = time_gpu(repsFast, [&] { launch_mm_tiled<float, 16>(dA, dB, dC, n); });
        report("matmul", "precision", "fp32", n, "tile16", ms, gflops(n, ms), "GFLOPS", errC());
    }
    if (fits(2.0 * N * sizeof(__half), "matmul_fp16", n)) {   // fp16
        __half *dA16, *dB16;
        CUDA_CHECK(cudaMalloc(&dA16, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dB16, N * sizeof(__half)));
        f2h_kernel<<<gConv, 256>>>(dA, dA16, N);
        f2h_kernel<<<gConv, 256>>>(dB, dB16, N);
        dim3 b(16, 16), g(ceil_div(n, 16), ceil_div(n, 16));
        float ms = time_gpu(repsFast, [&] { mm_half_tiled<false><<<g, b>>>(dA16, dB16, dC, n); });
        report("matmul", "precision", "fp16_fp32acc", n, "tile16", ms, gflops(n, ms), "GFLOPS",
               errC());
        ms = time_gpu(repsFast, [&] { mm_half_tiled<true><<<g, b>>>(dA16, dB16, dC, n); });
        report("matmul", "precision", "fp16", n, "tile16_hfma", ms, gflops(n, ms), "GFLOPS",
               errC());
        CUDA_CHECK(cudaFree(dA16));
        CUDA_CHECK(cudaFree(dB16));
    }

    // end to end with copies: plain copies vs a stream pipeline
    {
        float *pA, *pC;   // async copies need pinned buffers
        CUDA_CHECK(cudaMallocHost(&pA, bytes));
        CUDA_CHECK(cudaMallocHost(&pC, bytes));
        memcpy(pA, hA.data(), bytes);
        for (int Sn : {1, 2, 4, 8}) {                   // number of streams / chunks
            std::vector<cudaStream_t> st(Sn);
            for (auto& s : st) CUDA_CHECK(cudaStreamCreate(&s));
            int rows = ceil_div(ceil_div(n, Sn), 64) * 64;   // chunk height, multiple of 64
            GpuTimer t;
            float best = 1e30f;
            int reps = repsFast;
            for (int r = 0; r < reps; ++r) {
                t.start();
                CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));   // all chunks need B
                for (int s = 0; s < Sn; ++s) {
                    int r0 = s * rows;
                    if (r0 >= n) break;
                    int m = std::min(rows, n - r0);
                    size_t off = (size_t)r0 * n, cnt = (size_t)m * n * sizeof(float);
                    CUDA_CHECK(cudaMemcpyAsync(dA + off, pA + off, cnt, cudaMemcpyHostToDevice, st[s]));   // copy in
                    launch_regblock<64, 64, 8, 4, 4, 1>(dA + off, dB, dC + off, m, n, st[s]);              // multiply
                    CUDA_CHECK(cudaMemcpyAsync(pC + off, dC + off, cnt, cudaMemcpyDeviceToHost, st[s]));   // copy out
                }
                best = std::min(best, t.stop());        // keep the best run
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            const char* label = "streams_pipeline";
            if (Sn == 1) label = "end_to_end_sync";     // one chunk = no overlap
            report("matmul", label, "fp32", n,
                   cfg("%d_chunks_regblock64", Sn), best, gflops(n, best), "GFLOPS",
                   S.err(pC, n));
            for (auto& s : st) CUDA_CHECK(cudaStreamDestroy(s));
        }
        CUDA_CHECK(cudaFreeHost(pA));
        CUDA_CHECK(cudaFreeHost(pC));
    }

    // hybrid: GPU does the first rows, CPU does the last rows at the same time
    if (n <= 4096) {
        for (double f : {0.0, 0.01, 0.02, 0.05, 0.1}) {   // share of rows given to the CPU
            int split = n - (int)(f * n);
            CpuTimer t;
            t.start();
            if (split > 0) launch_regblock<64, 64, 8, 4, 4, 1>(dA, dB, dC, split, n);   // returns right away
            if (split < n) cpu_matmul_rows(hA.data(), hB.data(), hC.data(), n, split, n);   // CPU works meanwhile
            CUDA_CHECK(cudaDeviceSynchronize());
            double ms = t.stop();
            if (split > 0)                              // put the GPU rows next to the CPU rows
                CUDA_CHECK(cudaMemcpy(hC.data(), dC, (size_t)split * n * sizeof(float),
                                      cudaMemcpyDeviceToHost));
            report("matmul", "hybrid_cpu_gpu", "fp32", n, cfg("cpu_frac%.2f", f), ms,
                   gflops(n, ms), "GFLOPS", S.err(hC.data(), n));
        }
    }

    CUDA_CHECK(cudaFree(dA));                           // clean up
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

int main(int argc, char** argv) {
    Options o = parse_options(argc, argv, {128, 256, 512, 1024, 2048, 4096}, 1024);   // default sizes
    print_header("MATRIX MULTIPLICATION");
    print_device_info();

    kernel_info("mm_naive<float>", mm_naive<float>, 256);   // registers / occupancy for each kernel
    kernel_info("mm_tiled<float,8>", mm_tiled<float, 8>, 64);
    kernel_info("mm_tiled<float,16>", mm_tiled<float, 16>, 256);
    kernel_info("mm_tiled<float,32>", mm_tiled<float, 32>, 1024);
    kernel_info("mm_tiled16_nounroll", mm_tiled16_nounroll, 256);
    kernel_info("mm_regblock<32,32,8,2,2>", mm_regblock<32, 32, 8, 2, 2, 1>, 256);
    kernel_info("mm_regblock<64,64,8,4,4>", mm_regblock<64, 64, 8, 4, 4, 1>, 256);
    kernel_info("mm_regblock<64,64,16,4,4>", mm_regblock<64, 64, 16, 4, 4, 1>, 256);
    kernel_info("mm_regblock<64,64,8,4,4>_lb4", mm_regblock<64, 64, 8, 4, 4, 4>, 256);
    kernel_info("mm_regblock<128,64,8,8,4>", mm_regblock<128, 64, 8, 8, 4, 1>, 256);
    kernel_info("mm_regblock<128,128,8,8,8>", mm_regblock<128, 128, 8, 8, 8, 1>, 256);
    kernel_info("mm_tiled<double,16>", mm_tiled<double, 16>, 256);
    kernel_info("mm_half_tiled<fp32acc>", mm_half_tiled<false>, 256);
    kernel_info("mm_half_tiled<fp16acc>", mm_half_tiled<true>, 256);

    for (int n : o.sizes) run_size(n, o);              // run every size

    if (o.probeMax) {                                   // --max: biggest size that fits
        // host A,B,C + device A,B,C + 2 pinned buffers
        int nmax = max_square_size(sizeof(float), 8.6);
        printf("\n# Largest matmul that fits (fp32): n = %d\n", nmax);
        Options big = o;
        big.reps = 1;
        big.cpuMax = 0;
        run_size(nmax, big);
    }
    return 0;
}