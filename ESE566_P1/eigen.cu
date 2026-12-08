// This file finds eigenvalues of a symmetric matrix on the GPU and compares them with the CPU.
// All eigenvalues are found with the parallel Jacobi method (naive, coalesced and SFU versions,
// fp32 and fp64), and the largest one for very big matrices with power iteration.
#include "common.h"
#include "kernels.cuh"

__device__ inline float  absT(float x)  { return fabsf(x); }    // absolute value
__device__ inline double absT(double x) { return fabs(x); }
__device__ inline float  sqrtT(float x)  { return sqrtf(x); }   // normal IEEE sqrt
__device__ inline double sqrtT(double x) { return sqrt(x); }

template <typename T>
__global__ void gen_symmetric(T* A, int n, uint64_t seed, float lo) {   // random symmetric matrix, entries in [lo, lo+1)
    size_t N = (size_t)n * n;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < N;
         e += (size_t)gridDim.x * blockDim.x) {
        size_t i = e / n, j = e % n;
        size_t a = j, b = i;                        // a = smaller index, b = bigger one
        if (i < j) { a = i; b = j; }
        A[e] = (T)(lo + hash01(seed ^ (a * 2654435761ULL + b * 0x9E3779B97F4A7C15ULL)));   // same value for (i,j) and (j,i)
    }
}

template <typename T, bool FAST>
__device__ inline void rotation(T app, T aqq, T apq, T& c, T& s) {   // cos and sin that zero out A[p][q]
    c = 1; s = 0;
    if (apq == (T)0) return;                        // already zero
    double bigD = 1e150;                            // limit for huge theta
    if (sizeof(T) == 4) bigD = 1e15;
    const T big = (T)bigD;
    T theta = (aqq - app) / ((T)2 * apq);
    T t;
    if (absT(theta) > big) {
        t = (T)0.5 / theta;                         // avoids overflow
    } else {
        T sgn = (T)-1;
        if (theta >= 0) sgn = (T)1;
        t = sgn / (absT(theta) + sqrtT(theta * theta + (T)1));
    }
    c = (T)1 / sqrtT(t * t + (T)1);
    s = t * c;
}

template <>
__device__ inline void rotation<float, true>(float app, float aqq, float apq, float& c, float& s) {   // same math using the SFUs
    c = 1.f; s = 0.f;
    if (apq == 0.f) return;
    float theta = __fdividef(aqq - app, 2.f * apq);   // fast divide
    float t;
    if (fabsf(theta) > 1e15f) {
        t = __fdividef(0.5f, theta);
    } else {
        float r = theta * theta + 1.f;
        float sq = r * rsqrtf(r);                       // sqrt(r) = r * rsqrt(r)
        float sgn = -1.f;
        if (theta >= 0.f) sgn = 1.f;
        t = __fdividef(sgn, fabsf(theta) + sq);
    }
    c = rsqrtf(t * t + 1.f);                            // fast 1/sqrt
    s = t * c;
}

template <typename T, bool FAST>
__global__ void jacobi_angles(const T* __restrict__ A, int n, const int* __restrict__ top,
                              const int* __restrict__ bot, T* __restrict__ cs, T* __restrict__ sn,
                              int half) {               // one thread per (p, q) pair
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= half) return;
    int p = top[k], q = bot[k];
    T apq = (T)0.5 * (A[(size_t)p * n + q] + A[(size_t)q * n + p]);   // average both sides to clean up rounding
    T c, s;
    rotation<T, FAST>(A[(size_t)p * n + p], A[(size_t)q * n + q], apq, c, s);
    cs[k] = c;
    sn[k] = s;
}

template <typename T>
__global__ void jacobi_rows(T* __restrict__ A, int n, const int* __restrict__ top,
                            const int* __restrict__ bot, const T* __restrict__ cs,
                            const T* __restrict__ sn) {   // rotate rows p and q (fast, coalesced)
    const int k = blockIdx.y;                       // which pair
    const T s = sn[k];
    if (s == (T)0) return;   // nothing to rotate, whole block leaves together
    int j = blockIdx.x * blockDim.x + threadIdx.x;  // which column
    if (j >= n) return;
    const int p = top[k], q = bot[k];
    const T c = cs[k];
    T apj = A[(size_t)p * n + j], aqj = A[(size_t)q * n + j];
    A[(size_t)p * n + j] = c * apj - s * aqj;
    A[(size_t)q * n + j] = s * apj + c * aqj;
}

template <typename T>
__global__ void jacobi_cols(T* __restrict__ A, int n, const int* __restrict__ top,
                            const int* __restrict__ bot, const T* __restrict__ cs,
                            const T* __restrict__ sn, int half) {   // rotate columns p and q (slow, scattered)
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= half || i >= n) return;
    const T s = sn[k];
    if (s == (T)0) return;
    const int p = top[k], q = bot[k];
    const T c = cs[k];
    T aip = A[(size_t)i * n + p], aiq = A[(size_t)i * n + q];
    A[(size_t)i * n + p] = c * aip - s * aiq;
    A[(size_t)i * n + q] = s * aip + c * aiq;
}

template <typename T>
__global__ void offdiag_norm2(const T* __restrict__ A, int n, double* out) {   // sum of squares off the diagonal
    double v = 0;
    size_t N = (size_t)n * n;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < N;
         e += (size_t)gridDim.x * blockDim.x) {
        size_t i = e / n, j = e % n;
        if (i != j) v += (double)A[e] * (double)A[e];
    }
    v = block_sum(v);
    if (threadIdx.x == 0) atomicAddDbl(out, v);
}

static void make_schedule(int n, std::vector<int>& top, std::vector<int>& bot) {   // which pairs to rotate each round
    const int half = n / 2;
    top.resize((size_t)(n - 1) * half);
    bot.resize((size_t)(n - 1) * half);
    std::vector<int> pos(n);
    for (int r = 0; r < n - 1; ++r) {               // n-1 rounds
        pos[0] = 0;                                 // index 0 stays put, the rest rotate around
        for (int i = 1; i < n; ++i) pos[i] = ((i - 1 + r) % (n - 1)) + 1;
        for (int k = 0; k < half; ++k) {            // pair the ends together
            int a = pos[k], b = pos[n - 1 - k];
            top[(size_t)r * half + k] = std::min(a, b);
            bot[(size_t)r * half + k] = std::max(a, b);
        }
    }
}

struct JacobiOut {         // what a Jacobi run gives back
    int sweeps;
    double offRel;         // how much is left off the diagonal
};

template <typename T, bool FAST>
static JacobiOut jacobi_gpu(T*& dA, T*& dTmp, int n, const int* dTop, const int* dBot, T* dC,
                            T* dS, double* dOff, bool coalesced, double tol, int maxSweeps,
                            double frob2) {             // full Jacobi solve on the GPU
    const int half = n / 2;
    JacobiOut res{0, 1.0};
    double prevOff = 1e300;
    for (int sw = 0; sw < maxSweeps; ++sw) {
        for (int r = 0; r < n - 1; ++r) {           // one sweep = n-1 rounds
            const int* tp = dTop + (size_t)r * half;
            const int* bt = dBot + (size_t)r * half;
            jacobi_angles<T, FAST><<<ceil_div(half, 128), 128>>>(dA, n, tp, bt, dC, dS, half);
            dim3 rb(128), rg(ceil_div(n, 128), half);
            if (coalesced) {                        // rows, transpose, rows again
                jacobi_rows<T><<<rg, rb>>>(dA, n, tp, bt, dC, dS);
                launch_transpose_tiled<T, 32, 8, 1>(dA, dTmp, n);
                jacobi_rows<T><<<rg, rb>>>(dTmp, n, tp, bt, dC, dS);
                std::swap(dA, dTmp);
            } else {                                // columns then rows
                dim3 cb(32, 8), cg(ceil_div(half, 32), ceil_div(n, 8));
                jacobi_cols<T><<<cg, cb>>>(dA, n, tp, bt, dC, dS, half);
                jacobi_rows<T><<<rg, rb>>>(dA, n, tp, bt, dC, dS);
            }
        }
        // check convergence: only ONE host sync per sweep
        CUDA_CHECK(cudaMemsetAsync(dOff, 0, sizeof(double)));
        offdiag_norm2<T><<<64, 256>>>(dA, n, dOff);
        double off = 0;
        CUDA_CHECK(cudaMemcpy(&off, dOff, sizeof(double), cudaMemcpyDeviceToHost));
        res.sweeps = sw + 1;
        res.offRel = std::sqrt(off / frob2);
        if (res.offRel < tol) break;                 // done
        if (sw >= 3 && off > 0.5 * prevOff) break;   // stopped improving, hit the precision limit
        prevOff = off;
    }
    KERNEL_CHECK();
    return res;
}

static int cpu_jacobi(std::vector<double>& A, int n, double tol, int maxSweeps, double frob2) {   // CPU version (fp64), the reference
    int sw = 0;
    for (; sw < maxSweeps; ++sw) {
        double off = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (i != j) off += A[(size_t)i * n + j] * A[(size_t)i * n + j];
        if (std::sqrt(off / frob2) < tol) break;    // close enough to diagonal
        for (int p = 0; p < n - 1; ++p)
            for (int q = p + 1; q < n; ++q) {       // every pair, one at a time
                double apq = A[(size_t)p * n + q];
                if (apq == 0.0) continue;
                double theta = (A[(size_t)q * n + q] - A[(size_t)p * n + p]) / (2 * apq);
                double sgn = -1.0;
                if (theta >= 0) sgn = 1.0;
                double t = sgn / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int i = 0; i < n; ++i) {       // rotate columns
                    double aip = A[(size_t)i * n + p], aiq = A[(size_t)i * n + q];
                    A[(size_t)i * n + p] = c * aip - s * aiq;
                    A[(size_t)i * n + q] = s * aip + c * aiq;
                }
                for (int j = 0; j < n; ++j) {       // rotate rows
                    double apj = A[(size_t)p * n + j], aqj = A[(size_t)q * n + j];
                    A[(size_t)p * n + j] = c * apj - s * aqj;
                    A[(size_t)q * n + j] = s * apj + c * aqj;
                }
            }
    }
    return sw;
}

template <typename T, int U>
__global__ void matvec_warp(const T* __restrict__ A, const T* __restrict__ x, T* __restrict__ y,
                            int n) {                    // y = A x, one warp per row
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;   // the whole warp leaves together
    const T* a = A + (size_t)row * n;
    T acc[U];                                       // U separate sums so loads overlap
#pragma unroll
    for (int u = 0; u < U; ++u) acc[u] = 0;
    int j = lane;
    for (; j + 32 * (U - 1) < n; j += 32 * U) {
#pragma unroll
        for (int u = 0; u < U; ++u) acc[u] += a[j + 32 * u] * __ldg(&x[j + 32 * u]);
    }
    for (; j < n; j += 32) acc[0] += a[j] * __ldg(&x[j]);   // leftovers
    T s = 0;
#pragma unroll
    for (int u = 0; u < U; ++u) s += acc[u];
    s = warp_sum(s);                                // add up across the warp
    if (lane == 0) y[row] = s;
}

template <typename T>
__global__ void dot2(const T* __restrict__ x, const T* __restrict__ y, int n, double* out) {   // out[0] = x.y, out[1] = y.y
    double a = 0, b = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        a += (double)x[i] * y[i];
        b += (double)y[i] * y[i];
    }
    a = block_sum(a);
    __syncthreads();
    b = block_sum(b);
    if (threadIdx.x == 0) { atomicAddDbl(out, a); atomicAddDbl(out + 1, b); }
}

template <typename T>
__global__ void normalize(const T* __restrict__ y, T* __restrict__ x, int n,
                          const double* __restrict__ d) {   // x = y / |y|
    const T inv = (T)(1.0 / sqrt(d[1]));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        x[i] = y[i] * inv;
}

template <typename T>
__global__ void fill_value(T* x, int n, T v) {      // set every entry to v
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = v;
}

template <bool FAST>
__global__ void sfu_bench(const float* __restrict__ in, float* __restrict__ out, int N, int iters) {   // SFU speed test
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = in[i], acc = 0.f;
    for (int t = 0; t < iters; ++t) {
        float r = x * x + 1.0f + t * 1e-3f;
        float v;
        if (FAST) v = __fdividef(1.0f, r) + r * rsqrtf(r);   // fast hardware versions
        else      v = 1.0f / r + sqrtf(r);                   // normal IEEE div and sqrt
        acc += v;
    }
    out[i] = acc;
}

static void run_sfu_bench(const Options& o) {      // runs the SFU test both ways
    printf("\n--- SFU micro-benchmark (rcp + sqrt) ---\n");
    const int N = 1 << 20, iters = 256;
    std::vector<float> h(N), r1(N), r2(N);
    fill_uniform(h.data(), N, 4242, -2.0, 2.0);
    float *dIn, *dOut;
    CUDA_CHECK(cudaMalloc(&dIn, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOut, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dIn, h.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    auto refErr = [&](const std::vector<float>& got) {   // error vs fp64 on a sample
        double m = 0;
        for (int i = 0; i < N; i += 997) {
            double x = h[i], acc = 0;
            for (int t = 0; t < iters; ++t) {
                double r = (double)((float)(x * x) + 1.0f + t * 1e-3f);
                acc += 1.0 / r + std::sqrt(r);
            }
            m = std::max(m, std::fabs(got[i] - acc) / std::fabs(acc));
        }
        return m;
    };
    double ops = 2.0 * N * iters;
    float ms = time_gpu(o.reps, [&] { sfu_bench<false><<<N / 256, 256>>>(dIn, dOut, N, iters); });   // normal
    CUDA_CHECK(cudaMemcpy(r1.data(), dOut, N * sizeof(float), cudaMemcpyDeviceToHost));
    report("eigen", "sfu_bench", "fp32", N, "ieee_div_sqrtf", ms, ops / (ms * 1e-3) / 1e9, "Gop/s",
           refErr(r1));
    ms = time_gpu(o.reps, [&] { sfu_bench<true><<<N / 256, 256>>>(dIn, dOut, N, iters); });         // SFU
    CUDA_CHECK(cudaMemcpy(r2.data(), dOut, N * sizeof(float), cudaMemcpyDeviceToHost));
    report("eigen", "sfu_bench", "fp32", N, "sfu_fdividef_rsqrtf", ms, ops / (ms * 1e-3) / 1e9,
           "Gop/s", refErr(r2));
    CUDA_CHECK(cudaFree(dIn));
    CUDA_CHECK(cudaFree(dOut));
}

template <typename T, bool FAST>
static void run_jacobi(int n, const Options& o, bool coalesced, const std::vector<double>& refEig,
                       const char* name) {          // times one Jacobi version
    const size_t N = (size_t)n * n;
    const char* P = prec_name(T());
    if (!fits(2.2 * N * sizeof(T), "eigen", n)) return;
    std::vector<int> top, bot;
    make_schedule(n, top, bot);
    int *dTop, *dBot;
    CUDA_CHECK(cudaMalloc(&dTop, top.size() * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dBot, bot.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(dTop, top.data(), top.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBot, bot.data(), bot.size() * sizeof(int), cudaMemcpyHostToDevice));
    T *dA, *dTmp, *dC, *dS;
    double* dOff;
    CUDA_CHECK(cudaMalloc(&dA, N * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dTmp, N * sizeof(T)));   // used for the transpose
    CUDA_CHECK(cudaMalloc(&dC, (n / 2) * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dS, (n / 2) * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dOff, sizeof(double)));

    std::vector<double> h64(N);                     // fp64 copy for the checks
    {
        double* d64;
        CUDA_CHECK(cudaMalloc(&d64, N * sizeof(double)));
        gen_symmetric<double><<<256, 256>>>(d64, n, 1000 + n, -0.5f);
        KERNEL_CHECK();
        CUDA_CHECK(cudaMemcpy(h64.data(), d64, N * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d64));
    }
    double tr = 0, frob2 = 0;                       // trace and sum of squares
    for (int i = 0; i < n; ++i) tr += h64[(size_t)i * n + i];
    for (size_t e = 0; e < N; ++e) frob2 += h64[e] * h64[e];

    double tol = 1e-12;                             // fp64 stopping point
    if (sizeof(T) == 4) tol = 1e-6;                 // fp32 can't get as small
    const int maxSweeps = 20;
    int reps = std::min(o.reps, 3);
    if (n >= 512) reps = 1;                         // big sizes run once
    JacobiOut jo{0, 0};
    GpuTimer t;
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        gen_symmetric<T><<<256, 256>>>(dA, n, 1000 + n, -0.5f);   // fresh matrix each run
        KERNEL_CHECK();
        CUDA_CHECK(cudaDeviceSynchronize());
        t.start();
        jo = jacobi_gpu<T, FAST>(dA, dTmp, n, dTop, dBot, dC, dS, dOff, coalesced, tol, maxSweeps,
                                 frob2);
        best = std::min(best, t.stop());
    }
    std::vector<T> d(n);                            // eigenvalues are on the diagonal
    CUDA_CHECK(cudaMemcpy2D(d.data(), sizeof(T), dA, (n + 1) * sizeof(T), sizeof(T), n,
                            cudaMemcpyDeviceToHost));
    std::vector<double> ev(d.begin(), d.end());
    std::sort(ev.begin(), ev.end());
    double err;
    std::string conf;
    if (!refEig.empty()) {                          // compare with the CPU answer
        err = 0;
        for (int i = 0; i < n; ++i) err = std::max(err, std::fabs(ev[i] - refEig[i]));
        conf = cfg("sweeps%d_off%.1e_errVsCPU", jo.sweeps, jo.offRel);
    } else {                                        // too big for the CPU, use the two math checks
        double s1 = 0, s2 = 0;
        for (double v : ev) { s1 += v; s2 += v * v; }
        err = std::max(std::fabs(s1 - tr) / std::sqrt(frob2), std::fabs(s2 - frob2) / frob2);
        conf = cfg("sweeps%d_off%.1e_errInvariants", jo.sweeps, jo.offRel);
    }
    double gf = 6.0 * n * (double)n * n * jo.sweeps / (best * 1e-3) / 1e9;   // about 6 n^3 flops per sweep
    report("eigen", name, P, n, conf, best, gf, "GFLOPS", err);

    CUDA_CHECK(cudaFree(dTop));                     // clean up
    CUDA_CHECK(cudaFree(dBot));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dTmp));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dOff));
}

template <typename T, int U>
static void run_power(int n, const Options& o, double cpuLambda) {   // largest eigenvalue with power iteration
    const size_t N = (size_t)n * n;
    const char* P = prec_name(T());
    if (!fits(1.05 * N * sizeof(T), "eigen_power", n)) return;
    T *dA, *dx, *dy;
    double* dD;
    CUDA_CHECK(cudaMalloc(&dA, N * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dD, 2 * sizeof(double)));
    gen_symmetric<T><<<256, 256>>>(dA, n, 7000 + n, 0.0f);   // all entries positive
    KERNEL_CHECK();

    const int CHECK = 10, maxIt = 1000;
    double tol = 1e-12;
    if (sizeof(T) == 4) tol = 1e-6;
    const int mvThreads = 256, mvBlocks = ceil_div(n * 32, mvThreads);   // one warp per row
    double lambda = 0;
    int it = 0;
    GpuTimer t;
    float best = 1e30f;
    for (int r = 0; r < std::min(o.reps, 3); ++r) {
        fill_value<T><<<64, 256>>>(dx, n, (T)(1.0 / std::sqrt((double)n)));   // start vector
        CUDA_CHECK(cudaDeviceSynchronize());
        t.start();
        double prev = 0;
        for (it = 1; it <= maxIt; ++it) {
            matvec_warp<T, U><<<mvBlocks, mvThreads>>>(dA, dx, dy, n);   // y = A x
            CUDA_CHECK(cudaMemsetAsync(dD, 0, 2 * sizeof(double)));
            dot2<T><<<64, 256>>>(dx, dy, n, dD);                        // estimate lambda
            normalize<T><<<64, 256>>>(dy, dx, n, dD);                   // x = y / |y|
            if (it % CHECK == 0) {   // the only time the host syncs
                double h[2];
                CUDA_CHECK(cudaMemcpy(h, dD, sizeof(h), cudaMemcpyDeviceToHost));
                lambda = h[0];
                if (std::fabs(lambda - prev) < tol * std::fabs(lambda)) break;   // stopped changing
                prev = lambda;
            }
        }
        best = std::min(best, t.stop());
    }
    KERNEL_CHECK();
    matvec_warp<T, U><<<mvBlocks, mvThreads>>>(dA, dx, dy, n);   // residual ||A x - lambda x|| / |lambda|
    std::vector<T> hx(n), hy(n);
    CUDA_CHECK(cudaMemcpy(hx.data(), dx, n * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(T), cudaMemcpyDeviceToHost));
    double res = 0;
    for (int i = 0; i < n; ++i) res += std::pow((double)hy[i] - lambda * hx[i], 2);
    res = std::sqrt(res) / std::fabs(lambda);
    double err = res;                               // use the residual by default
    const char* errLabel = "errResidual";
    if (cpuLambda != 0) {                           // compare with the CPU if we have it
        err = std::fabs(lambda - cpuLambda) / std::fabs(cpuLambda);
        errLabel = "errVsCPU";
    }
    double gbs = (double)it * N * sizeof(T) / (best * 1e-3) / 1e9;   // whole matrix read every iteration
    report("eigen", cfg("power_u%d", U).c_str(), P, n,
           cfg("iters%d_lambda%.6g_%s", it, lambda, errLabel),
           best, gbs, "GB/s", err);
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    CUDA_CHECK(cudaFree(dD));
}

static double cpu_power(int n, const Options& o, bool doReport) {   // CPU power iteration on the same matrix
    const size_t N = (size_t)n * n;
    float* dA;
    CUDA_CHECK(cudaMalloc(&dA, N * sizeof(float)));
    gen_symmetric<float><<<256, 256>>>(dA, n, 7000 + n, 0.0f);   // same matrix as the GPU
    std::vector<float> A(N);
    CUDA_CHECK(cudaMemcpy(A.data(), dA, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(dA));
    std::vector<double> x(n, 1.0 / std::sqrt((double)n)), y(n);
    double lambda = 0, prev = 0;
    CpuTimer t;
    t.start();
    int it = 1;
    for (; it <= 1000; ++it) {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {               // y = A x
            double s = 0;
            const float* a = &A[(size_t)i * n];
            for (int j = 0; j < n; ++j) s += a[j] * x[j];
            y[i] = s;
        }
        double xy = 0, yy = 0;
        for (int i = 0; i < n; ++i) { xy += x[i] * y[i]; yy += y[i] * y[i]; }
        lambda = xy;
        double inv = 1.0 / std::sqrt(yy);
        for (int i = 0; i < n; ++i) x[i] = y[i] * inv;   // normalize
        if (it % 10 == 0) {
            if (std::fabs(lambda - prev) < 1e-12 * std::fabs(lambda)) break;
            prev = lambda;
        }
    }
    double ms = t.stop();
    if (doReport)
        report("eigen", "cpu_power", "fp64", n, cfg("iters%d_lambda%.6g", it, lambda), ms,
               (double)it * N * 4 / (ms * 1e-3) / 1e9, "GB/s", 0);
    (void)o;
    return lambda;
}

static void run_size(int n, const Options& o) {    // everything for one size
    printf("\n--- n = %d ---\n", n);
    if (n % 2) {
        printf("# SKIP: the parallel Jacobi schedule needs an even n\n");
        return;
    }
    const size_t N = (size_t)n * n;
    const bool doJacobi = n <= 2048;                // Jacobi is too slow beyond this

    std::vector<double> refEig;                     // CPU eigenvalues (small n only)
    if (doJacobi && n <= o.cpuMax) {
        double* d64;
        CUDA_CHECK(cudaMalloc(&d64, N * sizeof(double)));
        gen_symmetric<double><<<256, 256>>>(d64, n, 1000 + n, -0.5f);
        std::vector<double> A(N);
        CUDA_CHECK(cudaMemcpy(A.data(), d64, N * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d64));
        double frob2 = 0;
        for (double v : A) frob2 += v * v;
        CpuTimer t;
        t.start();
        int sw = cpu_jacobi(A, n, 1e-12, 20, frob2);
        double ms = t.stop();
        refEig.resize(n);
        for (int i = 0; i < n; ++i) refEig[i] = A[(size_t)i * n + i];
        std::sort(refEig.begin(), refEig.end());
        report("eigen", "cpu_jacobi", "fp64", n, cfg("sweeps%d", sw), ms,
               2.0 * 4 * n * (double)n * n * sw / (ms * 1e-3) / 1e9, "GFLOPS", 0);
    }

    if (doJacobi) {                                 // all the GPU Jacobi versions
        run_jacobi<float, false>(n, o, false, refEig, "jacobi_naive");
        run_jacobi<float, false>(n, o, true, refEig, "jacobi_coalesced");
        run_jacobi<float, true>(n, o, true, refEig, "jacobi_coalesced_sfu");
        if (n <= 1024) run_jacobi<double, false>(n, o, false, refEig, "jacobi_naive");
        run_jacobi<double, false>(n, o, true, refEig, "jacobi_coalesced");
    }

    double cpuLambda = 0;                           // largest eigenvalue with power iteration
    if (n <= 4096) cpuLambda = cpu_power(n, o, true);
    run_power<float, 1>(n, o, cpuLambda);
    run_power<float, 4>(n, o, cpuLambda);
    run_power<double, 4>(n, o, cpuLambda);
}

int main(int argc, char** argv) {
    Options o = parse_options(argc, argv, {64, 128, 256, 512, 1024, 2048, 4096, 8192}, 256);   // default sizes
    print_header("EIGENVALUES OF A SYMMETRIC MATRIX (parallel Jacobi + power iteration)");
    print_device_info();

    kernel_info("jacobi_angles<float,ieee>", jacobi_angles<float, false>, 128);   // registers / occupancy
    kernel_info("jacobi_angles<float,sfu>", jacobi_angles<float, true>, 128);
    kernel_info("jacobi_rows<float>", jacobi_rows<float>, 128);
    kernel_info("jacobi_cols<float>", jacobi_cols<float>, 256);
    kernel_info("jacobi_rows<double>", jacobi_rows<double>, 128);
    kernel_info("matvec_warp<float,1>", matvec_warp<float, 1>, 256);
    kernel_info("matvec_warp<float,4>", matvec_warp<float, 4>, 256);
    kernel_info("sfu_bench<ieee>", sfu_bench<false>, 256);
    kernel_info("sfu_bench<sfu>", sfu_bench<true>, 256);

    run_sfu_bench(o);
    for (int n : o.sizes) run_size(n, o);           // run every size

    if (o.probeMax) {                               // --max: biggest matrix that fits
        // power iteration only needs the matrix itself, so this is the biggest we can do
        int nmax = max_square_size(sizeof(float), 1.1);
        printf("\n# Largest symmetric fp32 matrix for power iteration: n = %d\n", nmax);
        run_power<float, 4>(nmax, o, 0);
    }
    return 0;
}