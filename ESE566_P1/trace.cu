// This file times the matrix trace (the sum of the diagonal) on the GPU and compares it with the CPU.
// It tries several ways of adding numbers in parallel (atomics, shared-memory trees, warp shuffles,
// two-pass), different block sizes, fp32 vs fp64, and copying vs zero-copy.
#include "common.h"

template <typename ACC>
__global__ void trace_atomic(const float* __restrict__ A, int n, ACC* out) {   // every thread adds to one total
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAddT(out, (ACC)A[(size_t)i * (n + 1)]);   // diagonal entry i
}

template <typename ACC>
__global__ void trace_reduce_divergent(const float* __restrict__ A, int n, ACC* out) {   // the "bad" version, warps diverge
    extern __shared__ unsigned char smem_raw[];
    ACC* sh = reinterpret_cast<ACC*>(smem_raw);                 // shared memory for the block
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    ACC val = 0;                                                // 0 if past the end
    if (i < n) val = (ACC)A[(size_t)i * (n + 1)];
    sh[tid] = val;
    __syncthreads();
    for (int s = 1; s < (int)blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) sh[tid] += sh[tid + s];   // only some threads in a warp do this
        __syncthreads();
    }
    if (tid == 0) atomicAddT(out, sh[0]);                      // add the block's sum to the total
}

template <typename ACC>
__global__ void trace_reduce_sequential(const float* __restrict__ A, int n, ACC* out) {   // active threads stay together
    extern __shared__ unsigned char smem_raw[];
    ACC* sh = reinterpret_cast<ACC*>(smem_raw);
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    ACC val = 0;
    if (i < n) val = (ACC)A[(size_t)i * (n + 1)];
    sh[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {             // halve the active threads each step
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAddT(out, sh[0]);
}

template <typename ACC, int UNROLL>
__global__ void trace_shuffle(const float* __restrict__ A, int n, ACC* out) {   // fastest version
    const size_t stride = (size_t)n + 1;                       // distance between diagonal entries
    const int step = gridDim.x * blockDim.x;                   // total number of threads
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ACC acc[UNROLL];                                           // separate sums so loads can overlap
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) acc[u] = 0;
    for (; i + (UNROLL - 1) * step < n; i += UNROLL * step) {   // UNROLL loads at once
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) acc[u] += (ACC)__ldg(&A[(size_t)(i + u * step) * stride]);
    }
    for (; i < n; i += step) acc[0] += (ACC)__ldg(&A[(size_t)i * stride]);   // leftover elements
    ACC v = 0;
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) v += acc[u];
    v = block_sum(v);                                          // warp shuffles, one sync
    if (threadIdx.x == 0) atomicAddT(out, v);                  // one atomic per block
}

template <typename ACC>
__global__ void trace_partials(const float* __restrict__ A, int n, ACC* partial) {   // pass 1: one sum per block
    ACC v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += (ACC)A[(size_t)i * (n + 1)];
    v = block_sum(v);
    if (threadIdx.x == 0) partial[blockIdx.x] = v;
}
template <typename ACC>
__global__ void final_sum(const ACC* __restrict__ partial, int m, ACC* out) {   // pass 2: add the block sums
    ACC v = 0;
    for (int i = threadIdx.x; i < m; i += blockDim.x) v += partial[i];
    v = block_sum(v);
    if (threadIdx.x == 0) *out = v;
}

template <typename ACC>
__global__ void vec_sum(const float* __restrict__ d, int n, ACC* out) {   // sums a plain array (just the diagonal)
    ACC v = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        v += (ACC)d[i];
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAddT(out, v);
}

struct TraceCtx {          // what every test needs for one matrix size
    int n;
    const float* dA;       // matrix on the GPU
    long double ref;       // correct answer
    int reps;
};

template <typename ACC>
static double rel_err(ACC v, long double ref) {   // relative error vs the correct answer
    return (double)(fabsl((long double)v - ref) / fabsl(ref));
}

template <typename ACC, typename F>
static void run_variant(const char* name, const std::string& conf, const TraceCtx& c, F launch) {   // time one version
    ACC* dOut;
    CUDA_CHECK(cudaMalloc(&dOut, sizeof(ACC)));
    float ms = time_gpu(c.reps, [&] {
        CUDA_CHECK(cudaMemsetAsync(dOut, 0, sizeof(ACC)));   // reset the sum (counted in the time)
        launch(dOut);
    });
    CUDA_CHECK(cudaMemset(dOut, 0, sizeof(ACC)));            // one more clean run to check the answer
    launch(dOut);
    KERNEL_CHECK();
    ACC h;
    CUDA_CHECK(cudaMemcpy(&h, dOut, sizeof(ACC), cudaMemcpyDeviceToHost));
    double gbs = (double)c.n * sizeof(float) / (ms * 1e-3) / 1e9;   // only count the bytes we need
    report("trace", name, prec_name(ACC()), c.n, conf, ms, gbs, "GB/s", rel_err(h, c.ref));
    CUDA_CHECK(cudaFree(dOut));
}

template <typename ACC>
static void run_kernels(const TraceCtx& c, int numSM) {   // runs every GPU version
    const int n = c.n;
    const float* dA = c.dA;

    run_variant<ACC>("atomic_only", "thr256", c, [&](ACC* o) {
        trace_atomic<ACC><<<ceil_div(n, 256), 256>>>(dA, n, o);
    });

    for (int B : {128, 256, 512, 1024}) {                      // different block sizes
        size_t sm = B * sizeof(ACC);
        run_variant<ACC>("reduce_divergent", cfg("thr%d", B), c, [&](ACC* o) {
            trace_reduce_divergent<ACC><<<ceil_div(n, B), B, sm>>>(dA, n, o);
        });
        run_variant<ACC>("reduce_sequential", cfg("thr%d", B), c, [&](ACC* o) {
            trace_reduce_sequential<ACC><<<ceil_div(n, B), B, sm>>>(dA, n, o);
        });
    }

    // sweep threads per block and blocks per grid for the shuffle kernel
    for (int B : {64, 128, 256, 512, 1024}) {
        for (int G : {1, 2, 4, 8, 16, 32}) {
            int g = std::min(G * numSM, ceil_div(n, B));       // blocks per grid
            run_variant<ACC>("reduce_shuffle_u4", cfg("thr%d_blk%d", B, g), c, [&](ACC* o) {
                trace_shuffle<ACC, 4><<<g, B>>>(dA, n, o);
            });
        }
    }
    // now sweep the unroll factor with the launch config fixed
    {
        int B = 256, g = std::min(8 * numSM, ceil_div(n, B));
        run_variant<ACC>("reduce_shuffle_u1", cfg("thr%d_blk%d", B, g), c,
                         [&](ACC* o) { trace_shuffle<ACC, 1><<<g, B>>>(dA, n, o); });
        run_variant<ACC>("reduce_shuffle_u2", cfg("thr%d_blk%d", B, g), c,
                         [&](ACC* o) { trace_shuffle<ACC, 2><<<g, B>>>(dA, n, o); });
        run_variant<ACC>("reduce_shuffle_u8", cfg("thr%d_blk%d", B, g), c,
                         [&](ACC* o) { trace_shuffle<ACC, 8><<<g, B>>>(dA, n, o); });
    }
    // two-pass, no atomics
    {
        int B = 256, g = std::min(8 * numSM, ceil_div(n, B));
        ACC* partial;
        CUDA_CHECK(cudaMalloc(&partial, g * sizeof(ACC)));     // one slot per block
        run_variant<ACC>("two_pass", cfg("thr%d_blk%d", B, g), c, [&](ACC* o) {
            trace_partials<ACC><<<g, B>>>(dA, n, partial);
            final_sum<ACC><<<1, 256>>>(partial, g, o);
        });
        CUDA_CHECK(cudaFree(partial));
    }
}

static void run_size(int n, const Options& o, int numSM) {   // everything for one matrix size
    const size_t N = (size_t)n * n, bytes = N * sizeof(float);
    printf("\n--- n = %d (%.1f MB matrix) ---\n", n, bytes / 1048576.0);
    if (!fits(2.1 * bytes, "trace", n)) return;              // skip if it won't fit

    float* hA;
    CUDA_CHECK(cudaHostAlloc(&hA, bytes, cudaHostAllocMapped));   // works for copies and zero-copy
    fill_uniform(hA, N, 99 + n, 0.0, 1.0);                        // random input

    long double ref = 0;                                     // very precise correct answer
    for (int i = 0; i < n; ++i) ref += hA[(size_t)i * (n + 1)];
    {
        CpuTimer t;
        t.start();
        float s = 0;
        for (int r = 0; r < o.reps; ++r) {                   // CPU in float
            s = 0;
            for (int i = 0; i < n; ++i) s += hA[(size_t)i * (n + 1)];
        }
        double ms = t.stop() / o.reps;
        report("trace", "cpu", "fp32", n, "1thread", ms, n * 4.0 / (ms * 1e-3) / 1e9, "GB/s",
               rel_err(s, ref));
        t.start();
        double d = 0;
        for (int r = 0; r < o.reps; ++r) {                   // CPU in double
            d = 0;
            for (int i = 0; i < n; ++i) d += hA[(size_t)i * (n + 1)];
        }
        ms = t.stop() / o.reps;
        report("trace", "cpu", "fp64", n, "1thread", ms, n * 4.0 / (ms * 1e-3) / 1e9, "GB/s",
               rel_err(d, ref));
    }

    float* dA;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));   // matrix to the GPU

    TraceCtx c{n, dA, ref, o.reps};
    run_kernels<float>(c, numSM);    // add up in fp32
    run_kernels<double>(c, numSM);   // add up in fp64

    // end to end: how long it takes when the matrix starts in CPU memory
    {
        const int B = 256, g = std::min(8 * numSM, ceil_div(n, B));
        float* dOut;
        float* dDiag;
        CUDA_CHECK(cudaMalloc(&dOut, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dDiag, n * sizeof(float)));
        float h = 0;
        GpuTimer t;

        // (a) copy the whole thing over, then reduce
        t.start();
        CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemsetAsync(dOut, 0, sizeof(float)));
        trace_shuffle<float, 4><<<g, B>>>(dA, n, dOut);
        CUDA_CHECK(cudaMemcpy(&h, dOut, sizeof(float), cudaMemcpyDeviceToHost));
        float ms = t.stop();
        report("trace", "end_to_end", "fp32", n, "full_copy+kernel", ms, 0, "-", rel_err(h, ref));

        // (b) copy only the diagonal, then reduce
        t.start();
        CUDA_CHECK(cudaMemcpy2D(dDiag, sizeof(float), hA, (n + 1) * sizeof(float), sizeof(float),
                                n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemsetAsync(dOut, 0, sizeof(float)));
        vec_sum<float><<<g, B>>>(dDiag, n, dOut);
        CUDA_CHECK(cudaMemcpy(&h, dOut, sizeof(float), cudaMemcpyDeviceToHost));
        ms = t.stop();
        report("trace", "end_to_end", "fp32", n, "diag_copy2d+kernel", ms, 0, "-", rel_err(h, ref));

        // (c) zero-copy: the kernel reads CPU memory directly
        float* dMapped;
        CUDA_CHECK(cudaHostGetDevicePointer(&dMapped, hA, 0));
        t.start();
        CUDA_CHECK(cudaMemsetAsync(dOut, 0, sizeof(float)));
        trace_shuffle<float, 4><<<g, B>>>(dMapped, n, dOut);
        CUDA_CHECK(cudaMemcpy(&h, dOut, sizeof(float), cudaMemcpyDeviceToHost));
        ms = t.stop();
        report("trace", "end_to_end", "fp32", n, "zero_copy_mapped", ms, 0, "-", rel_err(h, ref));

        CUDA_CHECK(cudaFree(dOut));
        CUDA_CHECK(cudaFree(dDiag));
    }

    CUDA_CHECK(cudaFree(dA));                                // clean up
    CUDA_CHECK(cudaFreeHost(hA));
}

int main(int argc, char** argv) {
    Options o = parse_options(argc, argv, {256, 512, 1024, 2048, 4096, 8192}, 0);   // default sizes
    cudaSetDeviceFlags(cudaDeviceMapHost);                   // turn on zero-copy before anything else
    cudaGetLastError();
    print_header("MATRIX TRACE");
    print_device_info();
    int numSM = 1;
    {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        numSM = p.multiProcessorCount;                       // number of SMs on the GPU
    }
    kernel_info("trace_reduce_divergent<float>", trace_reduce_divergent<float>, 256,
                256 * sizeof(float));                        // registers / occupancy info
    kernel_info("trace_reduce_sequential<float>", trace_reduce_sequential<float>, 256,
                256 * sizeof(float));
    kernel_info("trace_shuffle<float,4>", trace_shuffle<float, 4>, 256);
    kernel_info("trace_shuffle<double,4>", trace_shuffle<double, 4>, 256);

    for (int n : o.sizes) run_size(n, o, numSM);             // run every size

    if (o.probeMax) {                                        // --max: biggest size that fits
        int nmax = max_square_size(sizeof(float), 2.2);      // mapped host matrix + one device copy
        printf("\n# Largest trace that fits (fp32, host + device copy): n = %d\n", nmax);
        Options big = o;
        big.reps = 2;
        run_size(nmax, big, numSM);
    }
    return 0;
}