// common.h - types, configuration, timing and random numbers shared by all builds.
//
// The project compiles two ways from the same sources:
//   GPU build (nvcc):           kernels in ops_gpu.cuh run on the Jetson GPU.
//   CPU build (g++ -DCPU_ONLY): the same network code runs on CPU reference ops
//                               (ops_cpu.h). Used as a CPU baseline and for
//                               checking the GPU kernels.
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vector>
#include <string>
#include <algorithm>

#ifndef CPU_ONLY
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

#ifdef USE_DOUBLE
typedef double real;
#define REAL_NAME "float64"
#else
typedef float real;
#define REAL_NAME "float32"
#endif

// 16-bit float used by the mixed-precision path and FP16 inference.
#ifdef CPU_ONLY
typedef _Float16 half_t;
static inline float h2f(half_t h) { return (float)h; }
static inline half_t f2h(float f) { return (half_t)f; }
#define HD
#else
typedef __half half_t;
#define HD __host__ __device__
static inline HD float h2f(half_t h) { return __half2float(h); }
static inline HD half_t f2h(float f) { return __float2half(f); }
#endif

// Activation functions.
enum { ACT_RELU = 0, ACT_SIGMOID = 1, ACT_TANH = 2 };
// GEMM implementations (study of shared memory, tiling, unrolling, latency hiding).
enum { GEMM_NAIVE = 0, GEMM_TILED = 1, GEMM_REG = 2 };
// Softmax/cross-entropy mapping (warp divergence study).
enum { SOFTMAX_WARP = 0, SOFTMAX_THREAD = 1 };
// Where the training data lives (CPU-GPU parallelism study).
enum { DATA_GPU = 0, DATA_HOST = 1, DATA_ASYNC = 2, DATA_ZEROCOPY = 3 };

// Tile size of the GEMM_TILED kernel; set with make TILE=8/16/32.
#ifndef TILE
#define TILE 16
#endif

// Run-time configuration read by both backends.
struct Config {
    int threads = 256;          // threads per block, elementwise kernels
    int blocks = 0;             // blocks per grid, elementwise kernels (0 = enough for one element per thread)
    int gemm = GEMM_REG;        // GEMM implementation
    int fused = 1;              // bias + activation fused into the GEMM epilogue
    int fast_math = 1;          // SFU intrinsics (__expf, __logf, __fdividef) in softmax/activations
    int softmax = SOFTMAX_WARP;
    int act = ACT_RELU;
};
static Config g;

static inline double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

// xorshift64* generator: reproducible across builds and platforms.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 2685821657736338717ULL + 1) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; }
    double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }       // [0,1)
    double normal() {                                                                // Box-Muller
        double u1 = uniform(), u2 = uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
    }
    int below(int n) { return (int)(next() % (uint64_t)n); }
};

static inline void shuffle(std::vector<int> &v, Rng &r) {
    for (int i = (int)v.size() - 1; i > 0; i--) std::swap(v[i], v[r.below(i + 1)]);
}

[[noreturn]] static inline void die(const char *msg) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(EXIT_FAILURE);
}

// Allocation failure gets its own exit code so the size search can recognise it.
#define EXIT_ALLOC 3
[[noreturn]] static inline void alloc_failed(size_t bytes, const char *where) {
    printf("ALLOC_FAILED bytes=%zu where=%s\n", bytes, where);
    fflush(stdout);
    exit(EXIT_ALLOC);
}
