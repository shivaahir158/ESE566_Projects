// This file times matrix addition (C = A + B) on the GPU and compares it with the CPU.
// It tests different block shapes and grid sizes, float4 loads, fp16/fp32/fp64, copies vs
// streams vs zero-copy, and splitting the work between the CPU and GPU.
#include "common.h"
#include <cuda_fp16.h>

template <typename T>
__global__ void add_2d(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                       int n) {                     // one thread per element, 2D blocks
    int x = blockIdx.x * blockDim.x + threadIdx.x;  // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;  // row
    if (x < n && y < n) {
        size_t i = (size_t)y * n + x;
        C[i] = A[i] + B[i];
    }
}

template <typename T>
__global__ void add_1d(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                       size_t N) {                  // 1D grid-stride loop
    size_t step = (size_t)gridDim.x * blockDim.x;   // total number of threads
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += step)
        C[i] = A[i] + B[i];
}

__global__ void add_vec4(const float4* __restrict__ A, const float4* __restrict__ B,
                         float4* __restrict__ C, size_t N4) {   // 4 floats per load
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N4; i += step) {
        float4 a = A[i], b = B[i], c;
        c.x = a.x + b.x; c.y = a.y + b.y; c.z = a.z + b.z; c.w = a.w + b.w;
        C[i] = c;
    }
}

__global__ void add_half2(const __half2* __restrict__ A, const __half2* __restrict__ B,
                          __half2* __restrict__ C, size_t N2) {   // fp16, two numbers at a time
    size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N2; i += step) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 530)
        C[i] = __hadd2(A[i], B[i]);              // packed fp16 add
#else
        float2 a = __half22float2(A[i]), b = __half22float2(B[i]);   // older GPUs: go through float
        C[i] = __floats2half2_rn(a.x + b.x, a.y + b.y);
#endif
    }
}

__global__ void f2h(const float* __restrict__ in, __half* __restrict__ out, size_t N) {   // float to half
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = __float2half(in[i]);
}
__global__ void h2f(const __half* __restrict__ in, float* __restrict__ out, size_t N) {   // half to float
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = __half2float(in[i]);
}
__global__ void f2d(const float* __restrict__ in, double* __restrict__ out, size_t N) {   // float to double
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < N;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = (double)in[i];
}

template <typename T>
static double add_err(const float* a, const float* b, const T* c, size_t N) {   // biggest error vs the exact sum
    double m = 0;
    for (size_t i = 0; i < N; ++i) {
        double d = std::fabs((double)c[i] - ((double)a[i] + (double)b[i]));
        if (d > m || d != d) m = d;              // also catches NaN
    }
    return m;
}

static void cpu_add(const float* a, const float* b, float* c, size_t lo, size_t hi) {   // CPU add on all cores
#pragma omp parallel for schedule(static)
    for (long long i = (long long)lo; i < (long long)hi; ++i) c[i] = a[i] + b[i];
}

static double gbps(size_t N, size_t elem, double ms) {
    return 3.0 * N * elem / (ms * 1e-3) / 1e9;   // 2 reads + 1 write per element
}

static void run_size(int n, const Options& o, int numSM) {   // everything for one size
    const size_t N = (size_t)n * n, bytes = N * sizeof(float);
    printf("\n--- n = %d (%.1f MB per fp32 matrix) ---\n", n, bytes / 1048576.0);
    if (!fits(9.2 * bytes, "addition", n)) return;   // skip if it won't fit

    float* pA = (float*)malloc(bytes);           // normal memory for the CPU (faster for CPU loops)
    float* pB = (float*)malloc(bytes);
    float* pC = (float*)malloc(bytes);
    fill_uniform(pA, N, 11 + n);                 // random inputs
    fill_uniform(pB, N, 22 + n);

    float *hA, *hB, *hC;   // pinned memory the GPU can also see (for copies and zero-copy)
    CUDA_CHECK(cudaHostAlloc(&hA, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&hB, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostAlloc(&hC, bytes, cudaHostAllocMapped));
    memcpy(hA, pA, bytes);
    memcpy(hB, pB, bytes);

    {                                            // CPU baselines
        CpuTimer t;
        if (n <= o.cpuMax) {                     // one core, small sizes only
            t.start();
            for (size_t i = 0; i < N; ++i) pC[i] = pA[i] + pB[i];
            double ms = t.stop();
            report("addition", "cpu", "fp32", n, "1thread", ms, gbps(N, 4, ms), "GB/s", 0);
        }
        t.start();
        cpu_add(pA, pB, pC, 0, N);               // all cores
        double ms = t.stop();
        report("addition", "cpu", "fp32", n, "openmp", ms, gbps(N, 4, ms), "GB/s",
               add_err(pA, pB, pC, N));
        t.start();
        cpu_add(hA, hB, hC, 0, N);               // same thing on pinned memory, to compare
        ms = t.stop();
        report("addition", "cpu", "fp32", n, "openmp_on_pinned_mem", ms, gbps(N, 4, ms), "GB/s",
               add_err(pA, pB, hC, N));
    }

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));          // GPU buffers
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    auto checkC = [&]() {                        // copy C back and check it
        CUDA_CHECK(cudaMemcpy(pC, dC, bytes, cudaMemcpyDeviceToHost));
        return add_err(pA, pB, pC, N);
    };

    // try different 2D block shapes
    const int shapes[][2] = {{8, 8}, {16, 16}, {32, 4}, {32, 8}, {32, 16}, {32, 32}, {16, 64},
                             {4, 64}};
    for (auto& s : shapes) {
        dim3 b(s[0], s[1]), g(ceil_div(n, s[0]), ceil_div(n, s[1]));
        float ms = time_gpu(o.reps, [&] { add_2d<float><<<g, b>>>(dA, dB, dC, n); });
        report("addition", "add_2d", "fp32", n, cfg("thr%dx%d", s[0], s[1]), ms, gbps(N, 4, ms),
               "GB/s", checkC());
    }

    // 1D grid-stride: sweep threads/block and blocks/grid
    for (int B : {64, 128, 256, 512, 1024}) {
        for (int G : {1, 4, 16, 64, 0}) {   // G blocks per SM, 0 means one thread per element
            int g = (int)std::min<size_t>((N + B - 1) / B, 2147483647);   // one thread per element
            if (G) g = G * numSM;                                          // or a fixed number of blocks
            float ms = time_gpu(o.reps, [&] { add_1d<float><<<g, B>>>(dA, dB, dC, N); });
            report("addition", "add_1d_gridstride", "fp32", n, cfg("thr%d_blk%d", B, g), ms,
                   gbps(N, 4, ms), "GB/s", checkC());
        }
    }

    // float4 version (needs N % 4 == 0, true for any even n)
    if (N % 4 == 0) {
        for (int G : {16, 64, 0}) {
            int B = 256;
            size_t N4 = N / 4;                   // number of float4s
            int g = (int)((N4 + B - 1) / B);
            if (G) g = G * numSM;
            float ms = time_gpu(o.reps, [&] {
                add_vec4<<<g, B>>>((const float4*)dA, (const float4*)dB, (float4*)dC, N4);
            });
            report("addition", "add_vec4", "fp32", n, cfg("thr%d_blk%d", B, g), ms,
                   gbps(N, 4, ms), "GB/s", checkC());
        }
    }

    // precision: fp64 and fp16 (inputs converted on the GPU)
    const int B = 256, gConv = 64 * numSM;
    const int g = (int)((N + B - 1) / B);
    if (fits(3.0 * N * sizeof(double), "addition_fp64", n)) {   // fp64
        double *dA64, *dB64, *dC64;
        CUDA_CHECK(cudaMalloc(&dA64, N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dB64, N * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dC64, N * sizeof(double)));
        f2d<<<gConv, B>>>(dA, dA64, N);
        f2d<<<gConv, B>>>(dB, dB64, N);
        float ms = time_gpu(o.reps, [&] { add_1d<double><<<g, B>>>(dA64, dB64, dC64, N); });
        std::vector<double> h64(N);
        CUDA_CHECK(cudaMemcpy(h64.data(), dC64, N * sizeof(double), cudaMemcpyDeviceToHost));
        report("addition", "precision", "fp64", n, cfg("thr%d_blk%d", B, g), ms, gbps(N, 8, ms),
               "GB/s", add_err(pA, pB, h64.data(), N));
        std::vector<double>().swap(h64);         // free the memory now
        CUDA_CHECK(cudaFree(dA64));
        CUDA_CHECK(cudaFree(dB64));
        CUDA_CHECK(cudaFree(dC64));
    }
    {                                            // fp32
        float ms = time_gpu(o.reps, [&] { add_1d<float><<<g, B>>>(dA, dB, dC, N); });
        report("addition", "precision", "fp32", n, cfg("thr%d_blk%d", B, g), ms, gbps(N, 4, ms),
               "GB/s", checkC());
    }
    if (fits(3.0 * N * sizeof(__half), "addition_fp16", n)) {   // fp16
        __half *dA16, *dB16, *dC16;
        CUDA_CHECK(cudaMalloc(&dA16, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dB16, N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dC16, N * sizeof(__half)));
        f2h<<<gConv, B>>>(dA, dA16, N);
        f2h<<<gConv, B>>>(dB, dB16, N);
        size_t N2 = N / 2;                       // pairs of halves
        int g2 = (int)((N2 + B - 1) / B);
        float ms = time_gpu(o.reps, [&] {
            add_half2<<<g2, B>>>((const __half2*)dA16, (const __half2*)dB16, (__half2*)dC16, N2);
        });
        h2f<<<gConv, B>>>(dC16, dC, N);           // back to float to check it
        KERNEL_CHECK();
        report("addition", "precision", "fp16", n, cfg("half2_thr%d_blk%d", B, g2), ms,
               gbps(N, 2, ms), "GB/s", checkC());
        CUDA_CHECK(cudaFree(dA16));
        CUDA_CHECK(cudaFree(dB16));
        CUDA_CHECK(cudaFree(dC16));
    }

    // end to end: plain copies vs streams vs zero-copy
    const int gFull = (int)((N + B - 1) / B);
    {                                            // copy A, copy B, add, copy C back
        GpuTimer t;
        float best = 1e30f;
        for (int r = 0; r < o.reps; ++r) {
            t.start();
            CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
            add_1d<float><<<gFull, B>>>(dA, dB, dC, N);
            CUDA_CHECK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
            best = std::min(best, t.stop());
        }
        report("addition", "end_to_end_sync", "fp32", n, "h2d+h2d+kernel+d2h", best,
               gbps(N, 4, best), "GB/s", add_err(pA, pB, hC, N));
    }
    for (int S : {2, 4, 8, 16}) {                // split into S chunks so copies and adds overlap
        std::vector<cudaStream_t> st(S);
        for (auto& s : st) CUDA_CHECK(cudaStreamCreate(&s));
        size_t chunk = (N + S - 1) / S;
        GpuTimer t;
        float best = 1e30f;
        for (int r = 0; r < o.reps; ++r) {
            memset(hC, 0, bytes);
            t.start();
            for (int s = 0; s < S; ++s) {
                size_t off = s * chunk;
                if (off >= N) break;
                size_t cnt = std::min(chunk, N - off);
                CUDA_CHECK(cudaMemcpyAsync(dA + off, hA + off, cnt * 4, cudaMemcpyHostToDevice, st[s]));
                CUDA_CHECK(cudaMemcpyAsync(dB + off, hB + off, cnt * 4, cudaMemcpyHostToDevice, st[s]));
                add_1d<float><<<(int)((cnt + B - 1) / B), B, 0, st[s]>>>(dA + off, dB + off,
                                                                          dC + off, cnt);
                CUDA_CHECK(cudaMemcpyAsync(hC + off, dC + off, cnt * 4, cudaMemcpyDeviceToHost, st[s]));
            }
            best = std::min(best, t.stop());   // waits for all streams
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        report("addition", "streams_pipeline", "fp32", n, cfg("%d_streams", S), best,
               gbps(N, 4, best), "GB/s", add_err(pA, pB, hC, N));
        for (auto& s : st) CUDA_CHECK(cudaStreamDestroy(s));
    }
    float *mA, *mB, *mC;                         // GPU addresses for the pinned host memory
    CUDA_CHECK(cudaHostGetDevicePointer(&mA, hA, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&mB, hB, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&mC, hC, 0));
    {                                            // zero-copy: no copies at all
        memset(hC, 0, bytes);
        float ms = time_gpu(o.reps, [&] { add_1d<float><<<gFull, B>>>(mA, mB, mC, N); });
        report("addition", "zero_copy", "fp32", n, cfg("mapped_thr%d", B), ms, gbps(N, 4, ms),
               "GB/s", add_err(pA, pB, hC, N));
    }

    // hybrid: GPU adds the first part while the CPU adds the last fraction f at the same time
    for (double f : {0.0, 0.1, 0.2, 0.3, 0.5, 1.0}) {
        size_t split = (size_t)((1.0 - f) * N);  // where the GPU part ends
        split -= split % 4;
        CpuTimer t;
        double best = 1e30;
        for (int r = 0; r < o.reps; ++r) {
            memset(hC, 0, bytes);
            memset(pC, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            t.start();
            if (split > 0)
                add_1d<float><<<(int)((split + B - 1) / B), B>>>(mA, mB, mC, split);   // returns right away
            cpu_add(pA, pB, pC, split, N);                                            // CPU works meanwhile
            CUDA_CHECK(cudaDeviceSynchronize());
            best = std::min(best, t.stop());
        }
        double err = std::max(add_err(pA, pB, hC, split),                            // check GPU part
                              add_err(pA + split, pB + split, pC + split, N - split)); // check CPU part
        report("addition", "hybrid_cpu_gpu", "fp32", n, cfg("cpu_frac%.2f", f), best,
               gbps(N, 4, best), "GB/s", err);
    }

    CUDA_CHECK(cudaFree(dA));                    // clean up
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFreeHost(hA));
    CUDA_CHECK(cudaFreeHost(hB));
    CUDA_CHECK(cudaFreeHost(hC));
    free(pA);
    free(pB);
    free(pC);
}

int main(int argc, char** argv) {
    cudaSetDeviceFlags(cudaDeviceMapHost);       // turn on zero-copy before anything else
    cudaGetLastError();
    Options o = parse_options(argc, argv, {256, 512, 1024, 2048, 4096, 8192}, 2048);   // default sizes
    print_header("MATRIX ADDITION");
    print_device_info();
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));  // need the number of SMs

    kernel_info("add_2d<float>", add_2d<float>, 256);   // registers / occupancy for each kernel
    kernel_info("add_1d<float>", add_1d<float>, 256);
    kernel_info("add_vec4", add_vec4, 256);
    kernel_info("add_half2", add_half2, 256);
    kernel_info("add_1d<double>", add_1d<double>, 256);

    for (int n : o.sizes) run_size(n, o, p.multiProcessorCount);   // run every size

    if (o.probeMax) {                            // --max: biggest size that fits
        int nmax = max_square_size(sizeof(float), 9.5);
        printf("\n# Largest addition that fits (fp32, 6 host + 3 device matrices): n = %d\n", nmax);
        Options big = o;
        big.reps = 2;
        big.cpuMax = 0;
        run_size(nmax, big, p.multiProcessorCount);
    }
    return 0;
}