// sfu.cu - Special Function Units: speed and accuracy of hardware approximations.
//
// Requirement (b) "Using the Special Function Units" and the precision tradeoff.
// The SFUs execute MUFU instructions (sin, cos, ex2, lg2, rcp, rsq). The standard
// CUDA math functions (sinf, expf, 1.0f/x, ...) are accurate software sequences that
// may use MUFU internally plus range reduction and correction steps; the intrinsics
// (__sinf, __expf, __fdividef, ...) map almost directly to one MUFU instruction.
// Whether a given function uses MUFU is checked with `bash run_extra.sh sass`
// (cuobjdump -sass), not assumed.
//
// Part 1, throughput: each thread runs 4 independent dependency chains of ITERS steps,
//   y = f(y) + c, so the measured rate is limited by the function, not by memory.
// Part 2, accuracy: f is applied once to 2^20 inputs on a stated range and compared
//   with the double-precision CPU result (max absolute and max relative error).
//   sin/cos are also tested on a wide range, where __sinf range reduction is poor.
// Part 3, applied kernel: row-wise softmax of an N x N matrix with expf vs __expf
//   (and float vs double), to show how much SFU speed matters inside a real,
//   memory-bound matrix operation. Error is against a double CPU softmax.
//
// Usage: ./sfu [N_softmax]   default 4096

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <cuda_runtime.h>

#ifndef REPEATS
#define REPEATS 5
#endif

#ifndef ITERS
#define ITERS 4096
#endif

#define CUDA_CHECK(call)                                        \
    do {                                                        \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                               \
            fprintf(stderr, "CUDA error at line %d: %s\n",       \
                    __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                 \
        }                                                       \
    } while (0)

// Function IDs. Each has a "precise" (standard library) and "fast" (intrinsic) form.
enum { F_SIN, F_COS, F_EXP, F_LOG, F_RSQRT, F_DIV, F_SQRT, NFUNC };
static const char *fname[NFUNC] = {"sin", "cos", "exp", "log", "rsqrt", "div", "sqrt"};

// Chains are written so values stay in a safe range for every iteration.
template <int F, bool FAST>
__device__ __forceinline__ float apply_f(float x) {
    if (F == F_SIN)   return FAST ? __sinf(x) : sinf(x);
    if (F == F_COS)   return FAST ? __cosf(x) : cosf(x);
    if (F == F_EXP)   return FAST ? __expf(x) : expf(x);
    if (F == F_LOG)   return FAST ? __logf(x) : logf(x);
    if (F == F_RSQRT) return FAST ? rsqrtf(x) : 1.0f / sqrtf(x);   // rsqrtf is the MUFU form
    if (F == F_DIV)   return FAST ? __fdividef(1.0f, x) : 1.0f / x;
    if (F == F_SQRT)  return FAST ? x * rsqrtf(x) : sqrtf(x);          // approx. sqrt via MUFU.RSQ
    return x;
}

template <int F>
__device__ __forceinline__ double apply_d(double x) {
    if (F == F_SIN)   return sin(x);
    if (F == F_COS)   return cos(x);
    if (F == F_EXP)   return exp(x);
    if (F == F_LOG)   return log(x);
    if (F == F_RSQRT) return rsqrt(x);
    if (F == F_DIV)   return 1.0 / x;
    if (F == F_SQRT)  return sqrt(x);
    return x;
}

// Keep the argument of the next step inside the domain/range we test.
template <int F> __device__ __forceinline__ float  wrap(float y)  {
    return (F == F_EXP) ? -0.5f * y : (F == F_LOG || F == F_RSQRT || F == F_DIV || F == F_SQRT) ? y + 1.5f : y + 0.25f;
}
template <int F> __device__ __forceinline__ double wrapd(double y) {
    return (F == F_EXP) ? -0.5 * y : (F == F_LOG || F == F_RSQRT || F == F_DIV || F == F_SQRT) ? y + 1.5 : y + 0.25;
}

template <int F, bool FAST>
__global__ void throughput_f32(float *out, float seed) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    float y0 = seed + t * 1e-7f, y1 = y0 + 0.1f, y2 = y0 + 0.2f, y3 = y0 + 0.3f;
    #pragma unroll 8
    for (int i = 0; i < ITERS; i++) {
        y0 = wrap<F>(apply_f<F, FAST>(y0));
        y1 = wrap<F>(apply_f<F, FAST>(y1));
        y2 = wrap<F>(apply_f<F, FAST>(y2));
        y3 = wrap<F>(apply_f<F, FAST>(y3));
    }
    out[t] = y0 + y1 + y2 + y3;   // keep the work observable
}

template <int F>
__global__ void throughput_f64(double *out, double seed) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    double y0 = seed + t * 1e-7, y1 = y0 + 0.1, y2 = y0 + 0.2, y3 = y0 + 0.3;
    #pragma unroll 8
    for (int i = 0; i < ITERS / 16; i++) {          // FP64 is far slower; fewer steps
        y0 = wrapd<F>(apply_d<F>(y0));
        y1 = wrapd<F>(apply_d<F>(y1));
        y2 = wrapd<F>(apply_d<F>(y2));
        y3 = wrapd<F>(apply_d<F>(y3));
    }
    out[t] = y0 + y1 + y2 + y3;
}

template <int F, bool FAST>
__global__ void accuracy_f32(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = apply_f<F, FAST>(x[i]);
}

// ------------- row softmax: one block per row, 256 threads -------------
template <bool FAST>
__global__ void softmax_rows_f32(const float *A, float *S, int N) {
    __shared__ float red[256];
    const float *a = A + (size_t)blockIdx.x * N;
    float *s = S + (size_t)blockIdx.x * N;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, a[j]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + w]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = FAST ? __expf(a[j] - m) : expf(a[j] - m);
        s[j] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    float inv = FAST ? __fdividef(1.0f, red[0]) : 1.0f / red[0];
    for (int j = threadIdx.x; j < N; j += blockDim.x) s[j] *= inv;
}

__global__ void softmax_rows_f64(const double *A, double *S, int N) {
    __shared__ double red[256];
    const double *a = A + (size_t)blockIdx.x * N;
    double *s = S + (size_t)blockIdx.x * N;
    double m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmax(m, a[j]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) red[threadIdx.x] = fmax(red[threadIdx.x], red[threadIdx.x + w]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    double sum = 0.0;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        double e = exp(a[j] - m);
        s[j] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    double inv = 1.0 / red[0];
    for (int j = threadIdx.x; j < N; j += blockDim.x) s[j] *= inv;
}

// ---------------------------------------------------------------------
static double host_f(int F, double x) {
    switch (F) {
    case F_SIN: return sin(x);
    case F_COS: return cos(x);
    case F_EXP: return exp(x);
    case F_LOG: return log(x);
    case F_RSQRT: return 1.0 / sqrt(x);
    case F_DIV: return 1.0 / x;
    case F_SQRT: return sqrt(x);
    }
    return x;
}

static int GRID, BLOCK = 256;
static float *d_out32;
static double *d_out64;
static cudaEvent_t ev0, ev1;

template <int F>
static void run_throughput(void) {
    double ops = (double)GRID * BLOCK * 4.0 * ITERS;
    for (int variant = 0; variant < 3; variant++) {
        const char *v = variant == 0 ? "precise_f32" : variant == 1 ? "intrinsic_f32" : "f64";
        for (int run = -1; run < REPEATS; run++) {
            CUDA_CHECK(cudaEventRecord(ev0));
            if (variant == 0) throughput_f32<F, false><<<GRID, BLOCK>>>(d_out32, 0.5f);
            if (variant == 1) throughput_f32<F, true><<<GRID, BLOCK>>>(d_out32, 0.5f);
            if (variant == 2) throughput_f64<F><<<GRID, BLOCK>>>(d_out64, 0.5);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            double my_ops = variant == 2 ? ops / 16 : ops;
            if (run >= 0)
                printf("RESULT exp=sfu_throughput func=%s variant=%s | run=%d ms=%.6f gops=%.3f\n",
                       fname[F], v, run + 1, ms, my_ops / (ms * 1e6));
        }
    }
}

template <int F>
static void run_accuracy(const char *range_name, double lo, double hi) {
    const int n = 1 << 20;
    float *x = (float *)malloc(n * sizeof(float)), *y = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) x[i] = (float)(lo + (hi - lo) * (i + 0.5) / n);
    float *dx, *dy;
    CUDA_CHECK(cudaMalloc((void **)&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, x, n * sizeof(float), cudaMemcpyHostToDevice));
    for (int fast = 0; fast < 2; fast++) {
        if (fast) accuracy_f32<F, true><<<(n + 255) / 256, 256>>>(dx, dy, n);
        else      accuracy_f32<F, false><<<(n + 255) / 256, 256>>>(dx, dy, n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(y, dy, n * sizeof(float), cudaMemcpyDeviceToHost));
        double max_abs = 0.0, max_rel = 0.0;
        for (int i = 0; i < n; i++) {
            double ref = host_f(F, (double)x[i]);
            double e = fabs((double)y[i] - ref);
            if (e > max_abs) max_abs = e;
            if (fabs(ref) > 1e-30 && e / fabs(ref) > max_rel) max_rel = e / fabs(ref);
        }
        printf("RESULT exp=sfu_accuracy func=%s variant=%s range=%s lo=%g hi=%g | "
               "max_abs_err=%.3e max_rel_err=%.3e\n",
               fname[F], fast ? "intrinsic_f32" : "precise_f32", range_name, lo, hi,
               max_abs, max_rel);
    }
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    free(x);
    free(y);
}

static void run_softmax(int N) {
    size_t count = (size_t)N * N;
    float *A = (float *)malloc(count * sizeof(float)), *S = (float *)malloc(count * sizeof(float));
    double *Ad = (double *)malloc(count * sizeof(double)), *Sd = (double *)malloc(count * sizeof(double));
    if (!A || !S || !Ad || !Sd) { fprintf(stderr, "Host allocation failed.\n"); exit(EXIT_FAILURE); }
    srand(1);
    for (size_t i = 0; i < count; i++) {
        A[i] = 8.0f * ((float)rand() / RAND_MAX - 0.5f);   // logits in [-4, 4]
        Ad[i] = A[i];
    }
    // CPU double reference on a sample of rows (full reference for N <= 2048).
    int check_rows = N <= 2048 ? N : 256;
    double *ref = (double *)malloc((size_t)check_rows * N * sizeof(double));
    for (int r = 0; r < check_rows; r++) {
        int row = (int)((long)r * N / check_rows);
        double m = -INFINITY, sum = 0.0;
        for (int j = 0; j < N; j++) m = fmax(m, (double)A[(size_t)row * N + j]);
        for (int j = 0; j < N; j++) sum += exp((double)A[(size_t)row * N + j] - m);
        for (int j = 0; j < N; j++) ref[(size_t)r * N + j] = exp((double)A[(size_t)row * N + j] - m) / sum;
    }

    float *dA, *dS;
    double *dAd, *dSd;
    CUDA_CHECK(cudaMalloc((void **)&dA, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dS, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&dAd, count * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&dSd, count * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA, A, count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dAd, Ad, count * sizeof(double), cudaMemcpyHostToDevice));

    for (int variant = 0; variant < 3; variant++) {
        const char *v = variant == 0 ? "precise_f32" : variant == 1 ? "intrinsic_f32" : "f64";
        float best = 1e30f;
        for (int run = -1; run < REPEATS; run++) {
            CUDA_CHECK(cudaEventRecord(ev0));
            if (variant == 0) softmax_rows_f32<false><<<N, 256>>>(dA, dS, N);
            if (variant == 1) softmax_rows_f32<true><<<N, 256>>>(dA, dS, N);
            if (variant == 2) softmax_rows_f64<<<N, 256>>>(dAd, dSd, N);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (ms < best) best = ms;
            double bytes = 3.0 * count * (variant == 2 ? 8 : 4);  // read twice, write once (approx.)
            if (run >= 0)
                printf("RESULT exp=sfu_softmax n=%d variant=%s | run=%d ms=%.6f approx_gbps=%.3f\n",
                       N, v, run + 1, ms, bytes / (ms * 1e6));
        }
        double max_abs = 0.0, max_rel = 0.0;
        if (variant < 2) CUDA_CHECK(cudaMemcpy(S, dS, count * sizeof(float), cudaMemcpyDeviceToHost));
        else             CUDA_CHECK(cudaMemcpy(Sd, dSd, count * sizeof(double), cudaMemcpyDeviceToHost));
        for (int r = 0; r < check_rows; r++) {
            int row = (int)((long)r * N / check_rows);
            for (int j = 0; j < N; j++) {
                double got = variant < 2 ? (double)S[(size_t)row * N + j] : Sd[(size_t)row * N + j];
                double want = ref[(size_t)r * N + j];
                double e = fabs(got - want);
                if (e > max_abs) max_abs = e;
                if (e / want > max_rel) max_rel = e / want;
            }
        }
        printf("RESULT exp=sfu_softmax_error n=%d variant=%s checked_rows=%d | "
               "max_abs_err=%.3e max_rel_err=%.3e\n", N, v, check_rows, max_abs, max_rel);
    }
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dAd)); CUDA_CHECK(cudaFree(dSd));
    free(A); free(S); free(Ad); free(Sd); free(ref);
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 4096;
    if (argc > 2 || N < 1 || N > 23170) {
        fprintf(stderr, "Usage: %s [N_softmax]\n", argv[0]);
        return EXIT_FAILURE;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    GRID = prop.multiProcessorCount * 8;
    printf("operation=sfu device=%s SMs=%d iters=%d grid=%d block=%d\n",
           prop.name, prop.multiProcessorCount, ITERS, GRID, BLOCK);
    CUDA_CHECK(cudaMalloc((void **)&d_out32, (size_t)GRID * BLOCK * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **)&d_out64, (size_t)GRID * BLOCK * sizeof(double)));
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    run_throughput<F_SIN>();
    run_throughput<F_COS>();
    run_throughput<F_EXP>();
    run_throughput<F_LOG>();
    run_throughput<F_RSQRT>();
    run_throughput<F_DIV>();
    run_throughput<F_SQRT>();

    const double PI = 3.14159265358979323846;
    run_accuracy<F_SIN>("narrow", -PI, PI);
    run_accuracy<F_SIN>("wide", -1000.0, 1000.0);
    run_accuracy<F_COS>("narrow", -PI, PI);
    run_accuracy<F_COS>("wide", -1000.0, 1000.0);
    run_accuracy<F_EXP>("normal", -10.0, 10.0);
    run_accuracy<F_LOG>("normal", 1e-3, 1e3);
    run_accuracy<F_RSQRT>("normal", 1e-3, 1e3);
    run_accuracy<F_DIV>("normal", 1e-3, 1e3);
    run_accuracy<F_SQRT>("normal", 1e-3, 1e3);

    run_softmax(N);

    CUDA_CHECK(cudaFree(d_out32));
    CUDA_CHECK(cudaFree(d_out64));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return EXIT_SUCCESS;
}
