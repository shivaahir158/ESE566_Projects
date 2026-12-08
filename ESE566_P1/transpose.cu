// This file times the matrix transpose (B = A^T) on the GPU and compares it with the CPU.
// It tries a naive kernel, shared-memory tiles with and without padding, different block sizes,
// pinned vs. normal memory, and zero-copy, and prints the time and speed of each one.
#include "common.h"
#include "kernels.cuh"

template <typename T>
__global__ void copy_kernel(const T* __restrict__ in, T* __restrict__ out, int n) {   // plain copy, speed reference
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // column
    int y = blockIdx.y * blockDim.y + threadIdx.y;   // row
    if (x < n && y < n) out[(size_t)y * n + x] = in[(size_t)y * n + x];
}

template <typename T>
__global__ void transpose_naive(const T* __restrict__ in, T* __restrict__ out, int n) {   // one thread per element
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < n && y < n) out[(size_t)x * n + y] = in[(size_t)y * n + x];   // reads in order, writes jump around
}

template <typename T>
void cpu_transpose_naive(const T* in, T* out, int n) {   // simple CPU version
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) out[(size_t)j * n + i] = in[(size_t)i * n + j];
}

template <typename T>
void cpu_transpose_blocked(const T* in, T* out, int n) {   // faster CPU version, 32x32 blocks on all cores
    const int B = 32;
#pragma omp parallel for schedule(static)
    for (int ib = 0; ib < n; ib += B)
        for (int jb = 0; jb < n; jb += B)
            for (int i = ib; i < std::min(ib + B, n); ++i)
                for (int j = jb; j < std::min(jb + B, n); ++j)
                    out[(size_t)j * n + i] = in[(size_t)i * n + j];
}

template <typename T>
static double check(const T* dOut, const T* ref, std::vector<T>& tmp, int n) {   // compare GPU result to CPU
    CUDA_CHECK(cudaMemcpy(tmp.data(), dOut, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToHost));
    return max_abs_diff(tmp.data(), ref, (size_t)n * n);
}

static double gbps(int n, size_t elem, double ms) {   // counts one read + one write
    return 2.0 * (double)n * n * elem / (ms * 1e-3) / 1e9;
}

template <typename T, int TILE, int BROWS, int PAD>
static void run_tiled(const char* name, const T* dIn, T* dOut, const T* ref, std::vector<T>& tmp,
                      int n, int reps) {   // time one tiled setup
    float ms = time_gpu(reps, [&] { launch_transpose_tiled<T, TILE, BROWS, PAD>(dIn, dOut, n); });
    double err = check(dOut, ref, tmp, n);
    report("transpose", name, prec_name(T()), n,
           cfg("tile%dx%d_thr%dx%d_pad%d", TILE, TILE, TILE, BROWS, PAD), ms,
           gbps(n, sizeof(T), ms), "GB/s", err);
}

template <typename T>
static void run_size(int n, const Options& o) {   // runs every version for one matrix size
    const size_t N = (size_t)n * n, bytes = N * sizeof(T);
    const char* P = prec_name(T());
    printf("\n--- n = %d (%s, %.1f MB per matrix) ---\n", n, P, bytes / 1048576.0);
    if (!fits(10.0 * bytes, "transpose", n)) return;   // skip if it won't fit in memory

    T *hIn, *hRef;
    CUDA_CHECK(cudaMallocHost(&hIn, bytes));            // pinned
    hRef = (T*)malloc(bytes);                           // CPU answer goes here
    std::vector<T> tmp(N);
    fill_uniform(hIn, N, 1234 + n);                     // random input

    // CPU versions (these also give us the reference answer)
    CpuTimer ct;
    if (n <= o.cpuMax) {                                // simple version is slow, only small sizes
        ct.start();
        cpu_transpose_naive(hIn, hRef, n);
        double ms = ct.stop();
        report("transpose", "cpu_naive", P, n, "1thread", ms, gbps(n, sizeof(T), ms), "GB/s", 0);
    }
    ct.start();
    cpu_transpose_blocked(hIn, hRef, n);
    {
        double ms = ct.stop();
        report("transpose", "cpu_blocked", P, n, "omp_block32", ms, gbps(n, sizeof(T), ms), "GB/s",
               0);
    }

    T *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, bytes));                // GPU input
    CUDA_CHECK(cudaMalloc(&dOut, bytes));               // GPU output
    CUDA_CHECK(cudaMemcpy(dIn, hIn, bytes, cudaMemcpyHostToDevice));

    // bandwidth reference
    {
        dim3 b(32, 8), g(ceil_div(n, 32), ceil_div(n, 8));
        float ms = time_gpu(o.reps, [&] { copy_kernel<T><<<g, b>>>(dIn, dOut, n); });
        report("transpose", "copy_reference", P, n, "thr32x8", ms, gbps(n, sizeof(T), ms), "GB/s",
               0);
    }

    // naive with different block shapes (threads per block / blocks per grid)
    const int shapes[][2] = {{8, 8}, {16, 16}, {32, 8}, {32, 16}, {32, 32}, {64, 4}, {128, 2}};
    for (auto& s : shapes) {
        dim3 b(s[0], s[1]), g(ceil_div(n, s[0]), ceil_div(n, s[1]));   // block and grid size
        float ms = time_gpu(o.reps, [&] { transpose_naive<T><<<g, b>>>(dIn, dOut, n); });
        double err = check(dOut, hRef, tmp, n);
        report("transpose", "naive", P, n,
               cfg("thr%dx%d_blk%dx%d", s[0], s[1], (int)g.x, (int)g.y), ms,
               gbps(n, sizeof(T), ms), "GB/s", err);
    }

    // shared-memory tiles: bank conflicts (PAD) and how much work each thread does (BROWS)
    run_tiled<T, 32, 8, 0>("tiled_nopad", dIn, dOut, hRef, tmp, n, o.reps);   // no padding
    run_tiled<T, 32, 8, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);     // padded, the best one
    run_tiled<T, 32, 32, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);
    run_tiled<T, 32, 16, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);
    run_tiled<T, 32, 4, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);
    run_tiled<T, 16, 16, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);
    run_tiled<T, 16, 4, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);
    run_tiled<T, 64, 8, 1>("tiled_pad", dIn, dOut, hRef, tmp, n, o.reps);

    // end to end with the copies included: pinned (hIn) vs normal pageable (malloc) memory
    {
        T* hOutPinned;
        CUDA_CHECK(cudaMallocHost(&hOutPinned, bytes));
        GpuTimer t;
        t.start();
        CUDA_CHECK(cudaMemcpy(dIn, hIn, bytes, cudaMemcpyHostToDevice));          // copy in
        launch_transpose_tiled<T, 32, 8, 1>(dIn, dOut, n);                       // transpose
        CUDA_CHECK(cudaMemcpy(hOutPinned, dOut, bytes, cudaMemcpyDeviceToHost)); // copy out
        float ms = t.stop();
        double err = max_abs_diff(hOutPinned, hRef, N);
        report("transpose", "end_to_end", P, n, "pinned_h2d+k+d2h", ms, gbps(n, sizeof(T), ms),
               "GB/s", err);

        T* hPage = (T*)malloc(bytes);                   // same thing with normal memory
        T* hPageOut = (T*)malloc(bytes);
        memcpy(hPage, hIn, bytes);
        t.start();
        CUDA_CHECK(cudaMemcpy(dIn, hPage, bytes, cudaMemcpyHostToDevice));
        launch_transpose_tiled<T, 32, 8, 1>(dIn, dOut, n);
        CUDA_CHECK(cudaMemcpy(hPageOut, dOut, bytes, cudaMemcpyDeviceToHost));
        ms = t.stop();
        err = max_abs_diff(hPageOut, hRef, N);
        report("transpose", "end_to_end", P, n, "pageable_h2d+k+d2h", ms, gbps(n, sizeof(T), ms),
               "GB/s", err);
        free(hPage);
        free(hPageOut);
        CUDA_CHECK(cudaFreeHost(hOutPinned));
    }

    // zero-copy: the kernel works right on mapped host memory, no memcpy at all
    {
        T *hMapIn, *hMapOut, *dMapIn, *dMapOut;
        CUDA_CHECK(cudaHostAlloc(&hMapIn, bytes, cudaHostAllocMapped));    // memory both CPU and GPU can see
        CUDA_CHECK(cudaHostAlloc(&hMapOut, bytes, cudaHostAllocMapped));
        memcpy(hMapIn, hIn, bytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&dMapIn, hMapIn, 0));          // GPU address for it
        CUDA_CHECK(cudaHostGetDevicePointer(&dMapOut, hMapOut, 0));
        float ms = time_gpu(o.reps, [&] { launch_transpose_tiled<T, 32, 8, 1>(dMapIn, dMapOut, n); });
        double err = max_abs_diff(hMapOut, hRef, N);
        report("transpose", "zero_copy", P, n, "mapped_tile32x8_pad1", ms, gbps(n, sizeof(T), ms),
               "GB/s", err);
        CUDA_CHECK(cudaFreeHost(hMapIn));
        CUDA_CHECK(cudaFreeHost(hMapOut));
    }

    CUDA_CHECK(cudaFree(dIn));                          // clean up
    CUDA_CHECK(cudaFree(dOut));
    CUDA_CHECK(cudaFreeHost(hIn));
    free(hRef);
}

int main(int argc, char** argv) {
    cudaSetDeviceFlags(cudaDeviceMapHost);   // turn on zero-copy, must come first
    cudaGetLastError();
    Options o = parse_options(argc, argv, {256, 512, 1024, 2048, 4096, 8192}, 4096);   // default sizes
    print_header("MATRIX TRANSPOSE");
    print_device_info();

    // print registers, shared memory and occupancy for each kernel
    kernel_info("transpose_naive<float>", transpose_naive<float>, 256);
    kernel_info("transpose_tiled<float,32,8,0>", transpose_tiled<float, 32, 8, 0>, 256);
    kernel_info("transpose_tiled<float,32,8,1>", transpose_tiled<float, 32, 8, 1>, 256);
    kernel_info("transpose_tiled<float,32,32,1>", transpose_tiled<float, 32, 32, 1>, 1024);
    kernel_info("transpose_tiled<float,64,8,1>", transpose_tiled<float, 64, 8, 1>, 512);
    kernel_info("transpose_tiled<double,32,8,1>", transpose_tiled<double, 32, 8, 1>, 256);

    for (int n : o.sizes) run_size<float>(n, o);                    // fp32 at every size
    for (int n : o.sizes) if (n <= 4096) run_size<double>(n, o);    // fp64 up to 4096

    if (o.probeMax) {                                   // --max: biggest size that fits
        int nmax = max_square_size(sizeof(float), 10.0);   // about 10 matrices are alive at once
        printf("\n# Largest transpose that fits (fp32): n = %d\n", nmax);
        Options big = o;
        big.reps = 2;
        big.cpuMax = 0;                                 // skip the slow CPU version
        run_size<float>(nmax, big);
    }
    return 0;
}
