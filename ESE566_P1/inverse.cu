// This file finds the inverse of a matrix on the GPU using Gauss-Jordan elimination with pivoting,
// and compares it with a CPU version. It tests a basic and an optimized elimination kernel,
// fp32 vs fp64, and one Newton-Schulz step that makes the fp32 answer more accurate.
#include "common.h"
#include "kernels.cuh"

__device__ inline float  absT(float x)  { return fabsf(x); }   // absolute value, float
__device__ inline double absT(double x) { return fabs(x); }    // absolute value, double

template <typename T>
__global__ void build_aug(const T* __restrict__ A, T* __restrict__ M, int n) {   // builds [A | I]
    int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    int w = 2 * n;                                  // M is n x 2n
    if (j < w) {
        T val = (T)0;                               // most of I is 0
        if (j < n) val = A[(size_t)i * n + j];      // left half is A
        else if (j - n == i) val = (T)1;            // diagonal of I is 1
        M[(size_t)i * w + j] = val;
    }
}

template <typename T>
__global__ void gj_pivot(const T* __restrict__ M, int n, int w, int k, int* piv, T* pval,
                         int* singular) {           // finds the row with the biggest value in column k
    T best = (T)-1;
    int bi = k;
    for (int i = k + threadIdx.x; i < n; i += blockDim.x) {   // each thread checks some rows
        T v = absT(M[(size_t)i * w + k]);
        if (v > best) { best = v; bi = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {        // find the biggest inside each warp
        T ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ T sv[32];                            // each warp's best value
    __shared__ int si[32];                          // and its row
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sv[wid] = best; si[wid] = bi; }
    __syncthreads();   // the only barrier
    if (wid == 0) {                                 // first warp compares the warp winners
        int nw = blockDim.x >> 5;
        best = (T)-1;
        bi = k;
        if (lane < nw) { best = sv[lane]; bi = si[lane]; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            T ov = __shfl_down_sync(0xffffffffu, best, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) {                            // save the pivot on the GPU (no CPU sync)
            *piv = bi;
            T p = M[(size_t)bi * w + k];
            *pval = p;
            if (absT(p) < (T)1e-30) *singular = 1;  // basically zero, no inverse
        }
    }
}

template <typename T>
__global__ void gj_swap_scale(T* __restrict__ M, int n, int w, int k, const int* __restrict__ piv,
                              const T* __restrict__ pval, T* __restrict__ col) {   // swap rows, scale, save factors
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = *piv;                             // pivot row
    const T inv = (T)1 / *pval;
    if (j < w) {
        T rk = M[(size_t)k * w + j], rp = M[(size_t)p * w + j];
        M[(size_t)k * w + j] = rp * inv;            // new row k, scaled so the pivot is 1
        if (p != k) M[(size_t)p * w + j] = rk;      // old row k goes to row p
        if (j == k && p != k) col[p] = rk;          // the old M[k][k] is in row p now
    }
    if (j < n) {                                    // save how much to subtract from each row
        if (j == k) col[k] = (T)0;
        else if (j != p) col[j] = M[(size_t)j * w + k];   // these rows didn't move
    }
}

template <typename T>
__global__ void gj_elim_basic(T* __restrict__ M, int n, int w, int k, const T* __restrict__ col) {   // one element per thread
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < w && i != k) M[(size_t)i * w + j] -= col[i] * M[(size_t)k * w + j];
}

template <typename T, int R>
__global__ void gj_elim_opt(T* __restrict__ M, int n, int w, int k, const T* __restrict__ col) {   // each thread does R rows
    __shared__ T f[8 * R];                          // factors for this block's rows
    const int j = k + blockIdx.x * 32 + threadIdx.x;   // skip columns left of k (already done)
    const int ibase = blockIdx.y * (8 * R);
    const int t = threadIdx.y * 32 + threadIdx.x;
    if (t < 8 * R) {
        T fv = (T)0;
        if (ibase + t < n) fv = col[ibase + t];
        f[t] = fv;
    }
    __syncthreads();
    if (j >= w) return;
    const T rk = M[(size_t)k * w + j];   // pivot-row value: load it once, reuse it R times
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int i = ibase + threadIdx.y + r * 8;   // whole warp has the same i, so no divergence
        if (i < n && i != k) M[(size_t)i * w + j] -= f[threadIdx.y + r * 8] * rk;
    }
}

template <typename T>
__global__ void resid_max(const T* __restrict__ Rm, int n, double* partial) {   // max |R - I| per block
    double m = 0;
    size_t N = (size_t)n * n;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < N;
         e += (size_t)gridDim.x * blockDim.x) {
        size_t i = e / n, j = e % n;
        double target = 0.0;                        // identity is 0 off the diagonal
        if (i == j) target = 1.0;                   // and 1 on it
        double d = fabs((double)Rm[e] - target);
        if (d > m || d != d) m = d;
    }
    __shared__ double sm[256];
    sm[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {  // find the block's max
        if ((int)threadIdx.x < s) sm[threadIdx.x] = fmax(sm[threadIdx.x], sm[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = sm[0];   // CPU finishes the rest
}

template <typename T>
__global__ void two_i_minus(const T* __restrict__ Rm, T* __restrict__ out, int n) {   // T2 = 2I - R
    size_t N = (size_t)n * n;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < N;
         e += (size_t)gridDim.x * blockDim.x) {
        size_t i = e / n, j = e % n;
        T diag = (T)0;
        if (i == j) diag = (T)2;
        out[e] = diag - Rm[e];
    }
}

enum ElimVariant { ELIM_BASIC = 0, ELIM_OPT1 = 1, ELIM_OPT2 = 2, ELIM_OPT4 = 4, ELIM_OPT8 = 8 };   // which elimination kernel

struct GJWork {            // small GPU buffers Gauss-Jordan needs
    int* piv;              // pivot row
    int* singular;         // set to 1 if there's no inverse
    void* pval;            // pivot value
    void* col;             // elimination factors
};

template <typename T>
static void gj_inverse_gpu(T* dM, int n, ElimVariant v, const GJWork& wk, int pivThreads) {   // full inverse
    const int w = 2 * n;
    T* col = (T*)wk.col;
    T* pval = (T*)wk.pval;
    for (int k = 0; k < n; ++k) {                   // 3 kernels per column, no waiting on the CPU
        gj_pivot<T><<<1, pivThreads>>>(dM, n, w, k, wk.piv, pval, wk.singular);
        gj_swap_scale<T><<<ceil_div(w, 256), 256>>>(dM, n, w, k, wk.piv, pval, col);
        if (v == ELIM_BASIC) {
            dim3 b(32, 8), g(ceil_div(w, 32), ceil_div(n, 8));
            gj_elim_basic<T><<<g, b>>>(dM, n, w, k, col);
        } else {
            int R = (int)v;                         // rows per thread
            dim3 b(32, 8), g(ceil_div(w - k, 32), ceil_div(n, 8 * R));
            switch (R) {
                case 1: gj_elim_opt<T, 1><<<g, b>>>(dM, n, w, k, col); break;
                case 2: gj_elim_opt<T, 2><<<g, b>>>(dM, n, w, k, col); break;
                case 4: gj_elim_opt<T, 4><<<g, b>>>(dM, n, w, k, col); break;
                default: gj_elim_opt<T, 8><<<g, b>>>(dM, n, w, k, col); break;
            }
        }
    }
}

static void cpu_gj_inverse(std::vector<double>& M, int n) {   // CPU version in fp64, the baseline
    const int w = 2 * n;
    for (int k = 0; k < n; ++k) {
        int p = k;                                  // find the pivot row
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(M[(size_t)i * w + k]) > std::fabs(M[(size_t)p * w + k])) p = i;
        if (p != k)                                 // swap rows
            for (int j = 0; j < w; ++j) std::swap(M[(size_t)k * w + j], M[(size_t)p * w + j]);
        double inv = 1.0 / M[(size_t)k * w + k];
        for (int j = 0; j < w; ++j) M[(size_t)k * w + j] *= inv;   // scale pivot row
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {               // clear column k in the other rows
            if (i == k) continue;
            double f = M[(size_t)i * w + k];
            if (f == 0.0) continue;
            for (int j = k; j < w; ++j) M[(size_t)i * w + j] -= f * M[(size_t)k * w + j];
        }
    }
}

template <typename T>
static double residual(const T* dA, const T* dX, T* dR, int n, double* dPartial) {   // max |A*X - I|
    launch_mm_tiled<T, 16>(dA, dX, dR, n);          // R = A * X on the GPU
    const int G = 64;
    resid_max<T><<<G, 256>>>(dR, n, dPartial);
    KERNEL_CHECK();
    double h[G];
    CUDA_CHECK(cudaMemcpy(h, dPartial, sizeof(h), cudaMemcpyDeviceToHost));
    double m = 0;
    for (int i = 0; i < G; ++i) m = std::max(m, h[i]);
    return m;
}

static double gflops_gj(int n, double ms) {   // Gauss-Jordan is about 2 n^3 flops
    return 2.0 * (double)n * n * n / (ms * 1e-3) / 1e9;
}

template <typename T>
static void run_precision(int n, const Options& o, const std::vector<float>& hA32, bool maxRun) {   // all GPU tests in one precision
    const size_t N = (size_t)n * n;
    const char* P = prec_name(T());
    int matrices = 6;                               // aug(2) + A + R + X + T2
    if (maxRun) matrices = 5;                       // no T2 on the max run
    if (!fits((double)matrices * N * sizeof(T) * 1.05, "inverse", n)) return;
    int reps = std::min(o.reps, 3);
    if (n >= 2048) reps = 1;                        // big sizes are slow, run once

    std::vector<T> hA(N);
    for (size_t i = 0; i < N; ++i) hA[i] = (T)hA32[i];
    T *dA, *dM, *dR;
    CUDA_CHECK(cudaMalloc(&dA, N * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dM, 2 * N * sizeof(T)));   // the n x 2n matrix
    CUDA_CHECK(cudaMalloc(&dR, N * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), N * sizeof(T), cudaMemcpyHostToDevice));
    GJWork wk;
    CUDA_CHECK(cudaMalloc(&wk.piv, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&wk.singular, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&wk.pval, sizeof(T)));
    CUDA_CHECK(cudaMalloc(&wk.col, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(wk.singular, 0, sizeof(int)));
    double* dPartial;
    CUDA_CHECK(cudaMalloc(&dPartial, 64 * sizeof(double)));

    T* dX = nullptr;                                // the inverse, as a normal n x n matrix
    CUDA_CHECK(cudaMalloc(&dX, N * sizeof(T)));

    auto run = [&](ElimVariant v, int pivThreads, const std::string& conf) {   // time one version
        dim3 bb(256), gb(ceil_div(2 * n, 256), n);
        float ms = time_gpu(reps, [&] {
            build_aug<T><<<gb, bb>>>(dA, dM, n);
            gj_inverse_gpu<T>(dM, n, v, wk, pivThreads);
        });
        CUDA_CHECK(cudaMemcpy2D(dX, n * sizeof(T), dM + n, 2 * n * sizeof(T), n * sizeof(T), n,
                                cudaMemcpyDeviceToDevice));   // grab the right half
        int sing = 0;
        CUDA_CHECK(cudaMemcpy(&sing, wk.singular, sizeof(int), cudaMemcpyDeviceToHost));
        double err = residual(dA, dX, dR, n, dPartial);
        if (sing) printf("#   warning: (near) singular pivot encountered\n");
        const char* label = "gj_opt";
        if (v == ELIM_BASIC) label = "gj_basic";
        report("inverse", label, P, n, conf, ms, gflops_gj(n, ms), "GFLOPS", err);
        return ms;
    };

    if (!maxRun && n >= 4096) {          // it's O(n^3), so big sizes only run the main versions
        run(ELIM_OPT4, 256, "R4_smem_factors");
        run(ELIM_OPT8, 256, "R8_smem_factors");
    } else if (!maxRun) {                // every version
        run(ELIM_BASIC, 256, "fullwidth_1elem_per_thr");
        run(ELIM_OPT1, 256, "R1_smem_factors");
        run(ELIM_OPT2, 256, "R2_smem_factors");
        run(ELIM_OPT4, 256, "R4_smem_factors");
        run(ELIM_OPT8, 256, "R8_smem_factors");
        run(ELIM_OPT4, 128, "R4_pivot128thr");
        run(ELIM_OPT4, 1024, "R4_pivot1024thr");
    } else {
        run(ELIM_OPT4, 256, "R4_smem_factors");
    }

    // Newton-Schulz: one extra step to make the fp32 answer more accurate
    if (!maxRun && sizeof(T) == 4) {
        T* dT2;
        CUDA_CHECK(cudaMalloc(&dT2, N * sizeof(T)));
        build_aug<T><<<dim3(ceil_div(2 * n, 256), n), 256>>>(dA, dM, n);
        GpuTimer t;
        t.start();
        gj_inverse_gpu<T>(dM, n, ELIM_OPT4, wk, 256);
        CUDA_CHECK(cudaMemcpy2D(dX, n * sizeof(T), dM + n, 2 * n * sizeof(T), n * sizeof(T), n,
                                cudaMemcpyDeviceToDevice));
        launch_mm_tiled<T, 16>(dA, dX, dR, n);                     // R  = A X
        two_i_minus<T><<<256, 256>>>(dR, dT2, n);                  // T2 = 2I - R
        launch_mm_tiled<T, 16>(dX, dT2, dM, n);                    // X' = X T2 (dM as scratch)
        float ms = t.stop();
        CUDA_CHECK(cudaMemcpy(dX, dM, N * sizeof(T), cudaMemcpyDeviceToDevice));
        double err = residual(dA, dX, dR, n, dPartial);
        report("inverse", "gj_opt+newton1", P, n, "R4+1_newton_schulz", ms, gflops_gj(n, ms),
               "GFLOPS", err);
        CUDA_CHECK(cudaFree(dT2));
    }

    CUDA_CHECK(cudaFree(dA));                       // clean up
    CUDA_CHECK(cudaFree(dM));
    CUDA_CHECK(cudaFree(dR));
    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(wk.piv));
    CUDA_CHECK(cudaFree(wk.singular));
    CUDA_CHECK(cudaFree(wk.pval));
    CUDA_CHECK(cudaFree(wk.col));
    CUDA_CHECK(cudaFree(dPartial));
}

static void run_size(int n, const Options& o, bool maxRun = false) {   // everything for one size
    const size_t N = (size_t)n * n;
    printf("\n--- n = %d ---\n", n);
    std::vector<float> hA(N);
    fill_uniform(hA.data(), N, 31 + n);             // random matrix, so pivoting is really needed

    if (n <= o.cpuMax && !maxRun) {                 // CPU baseline
        std::vector<double> M((size_t)n * 2 * n);   // build [A | I]
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 2 * n; ++j) {
                double val = 0.0;                   // most of I is 0
                if (j < n) val = hA[(size_t)i * n + j];   // left half is A
                else if (j - n == i) val = 1.0;     // diagonal of I is 1
                M[(size_t)i * 2 * n + j] = val;
            }
        CpuTimer t;
        t.start();
        cpu_gj_inverse(M, n);
        double ms = t.stop();
        double err = 0;                             // check A * X - I on some of the rows
        for (int i = 0; i < n; i += std::max(1, n / 64))
            for (int j = 0; j < n; ++j) {
                double s = 0;
                for (int k = 0; k < n; ++k) s += (double)hA[(size_t)i * n + k] * M[(size_t)k * 2 * n + n + j];
                double target = 0.0;
                if (i == j) target = 1.0;
                err = std::max(err, std::fabs(s - target));
            }
        report("inverse", "cpu_gj", "fp64", n, "openmp", ms, gflops_gj(n, ms), "GFLOPS", err);
    }
    run_precision<float>(n, o, hA, maxRun);         // fp32 GPU versions
    if (!maxRun) run_precision<double>(n, o, hA, maxRun);   // fp64 GPU versions
}

int main(int argc, char** argv) {
    Options o = parse_options(argc, argv, {64, 128, 256, 512, 1024, 2048, 4096}, 1024);   // default sizes
    print_header("MATRIX INVERSE (Gauss-Jordan, partial pivoting)");
    print_device_info();

    kernel_info("gj_pivot<float>", gj_pivot<float>, 256);   // registers / occupancy for each kernel
    kernel_info("gj_swap_scale<float>", gj_swap_scale<float>, 256);
    kernel_info("gj_elim_basic<float>", gj_elim_basic<float>, 256);
    kernel_info("gj_elim_opt<float,1>", gj_elim_opt<float, 1>, 256);
    kernel_info("gj_elim_opt<float,4>", gj_elim_opt<float, 4>, 256);
    kernel_info("gj_elim_opt<float,8>", gj_elim_opt<float, 8>, 256);
    kernel_info("gj_elim_opt<double,4>", gj_elim_opt<double, 4>, 256);

    for (int n : o.sizes) run_size(n, o);           // run every size

    if (o.probeMax) {                               // --max: biggest size that fits
        int nmax = max_square_size(sizeof(float), 5.5);   // aug(2) + A + R + X, this one is slow
        printf("\n# Largest fp32 inverse that fits in memory: n = %d (can take a long time)\n", nmax);
        Options big = o;
        big.reps = 1;
        run_size(nmax, big, true);
    }
    return 0;
}
