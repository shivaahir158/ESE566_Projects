// This file holds the helper code that every program in the project shares: error checking,
// timers, command-line options and printing results. It also has a few small GPU helpers,
// like adding up values across a warp or a block.
#pragma once

#include <cstdio>          // printf
#include <cstdlib>         // exit, atoi
#include <cstring>         // strcmp
#include <cmath>           // sqrt, fabs
#include <cstdint>         // uint64_t
#include <cstdarg>         // variable arguments for cfg()
#include <vector>
#include <string>
#include <algorithm>       // min, max, replace
#include <chrono>          // CPU timer
#include <cuda_runtime.h>  // CUDA functions

// stops the program right away if a CUDA call fails and prints the file + line
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n  -> %s\n",              \
                    cudaGetErrorString(err__), __FILE__, __LINE__, #call);      \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())   // checks if the last kernel launch failed

struct GpuTimer {                                       // times GPU work using CUDA events
    cudaEvent_t t0, t1;                                 // start and stop events
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1)); }
    ~GpuTimer() { cudaEventDestroy(t0); cudaEventDestroy(t1); }
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(t0, s)); }   // mark the start
    float stop(cudaStream_t s = 0) {           // gives back milliseconds
        CUDA_CHECK(cudaEventRecord(t1, s));    // mark the end
        CUDA_CHECK(cudaEventSynchronize(t1));  // wait for the GPU to actually get there
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        return ms;
    }
};

template <typename F>
inline float time_gpu(int reps, F f) {         // runs f once to warm up, then averages reps runs
    f();                                       // warm-up run (not timed)
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());       // make sure the warm-up is done
    GpuTimer t;
    t.start();
    for (int r = 0; r < reps; ++r) f();        // the timed runs
    float ms = t.stop();
    KERNEL_CHECK();
    return ms / reps;                          // average time per run in ms
}

struct CpuTimer {                              // times CPU code
    std::chrono::high_resolution_clock::time_point t0;
    void start() { t0 = std::chrono::high_resolution_clock::now(); }
    double stop() {                             // gives back milliseconds
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

struct Options {                 // settings from the command line
    std::vector<int> sizes;      // --sizes: matrix sizes to test
    int reps = 5;                // --reps: timed runs per measurement
    int cpuMax = 1024;           // --cpu-max: skip the slow CPU version above this size
    bool quick = false;          // --quick: small sizes only, to check everything works
    bool probeMax = false;       // --max: also run the biggest size that fits in memory
};

inline std::vector<int> parse_int_list(const char* s) {   // turns "256,512,1024" into numbers
    std::vector<int> v;
    std::string str(s);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t comma = str.find(',', pos);                    // find the next comma
        if (comma == std::string::npos) comma = str.size();   // last number has no comma
        std::string tok = str.substr(pos, comma - pos);
        if (!tok.empty()) v.push_back(atoi(tok.c_str()));
        pos = comma + 1;
    }
    return v;
}

inline Options parse_options(int argc, char** argv, const std::vector<int>& defaultSizes,
                             int defaultCpuMax = 1024) {
    Options o;
    o.sizes = defaultSizes;                    // start with the program's default sizes
    o.cpuMax = defaultCpuMax;
    for (int i = 1; i < argc; ++i) {           // go through what the user typed
        if (!strcmp(argv[i], "--sizes") && i + 1 < argc)        o.sizes = parse_int_list(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc)    o.reps = std::max(1, atoi(argv[++i]));
        else if (!strcmp(argv[i], "--cpu-max") && i + 1 < argc) o.cpuMax = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quick"))                   o.quick = true;
        else if (!strcmp(argv[i], "--max"))                     o.probeMax = true;
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("usage: %s [--sizes a,b,c] [--reps N] [--cpu-max N] [--quick] [--max]\n",
                   argv[0]);
            exit(0);
        }
    }
    if (o.quick) {                             // quick test: only keep small sizes
        std::vector<int> q;
        for (int n : o.sizes) if (n <= 512) q.push_back(n);
        if (q.empty()) q.push_back(256);
        o.sizes = q;
        o.reps = std::min(o.reps, 2);
        o.probeMax = false;
    }
    return o;
}

inline void report(const char* op, const char* variant, const char* prec, int n,
                   const std::string& config, double ms, double metric, const char* unit,
                   double err) {                // prints one measurement
    printf("  %-28s %-7s n=%-6d %-22s %11.4f ms  %10.3f %-7s err=%.3e\n",   // easy to read line
           variant, prec, n, config.c_str(), ms, metric, unit, err);
    printf("RESULT,%s,%s,%s,%d,%s,%.6f,%.6f,%s,%.6e\n",                    // CSV line that run_all.sh collects
           op, variant, prec, n, config.c_str(), ms, metric, unit, err);
    fflush(stdout);
}

inline std::string cfg(const char* fmt, ...) {   // printf-style helper that returns a string
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf);
}

inline void print_device_info() {              // prints the GPU's specs at the start of each run
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));   // ask CUDA about the GPU
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));    // how much memory is free
    int clockKHz = 0;                               // clockRate was removed from cudaDeviceProp in CUDA 13
    cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev);
    printf("# Device: %s (sm_%d%d), %d SMs, %d MHz, integrated=%d\n", p.name, p.major, p.minor,
           p.multiProcessorCount, clockKHz / 1000, p.integrated);
    printf("#   regs/block=%d regs/SM=%d  smem/block=%zu B smem/SM=%zu B  warp=%d\n",
           p.regsPerBlock, p.regsPerMultiprocessor, p.sharedMemPerBlock,
           p.sharedMemPerMultiprocessor, p.warpSize);
    printf("#   max threads/block=%d max threads/SM=%d  L2=%d KB  mem bus=%d bit\n",
           p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor, p.l2CacheSize / 1024,
           p.memoryBusWidth);
    printf("#   memory: %.1f MB free / %.1f MB total (shared CPU/GPU DRAM on Jetson)\n",
           freeB / 1048576.0, totalB / 1048576.0);
    printf("#   canMapHostMemory=%d concurrentKernels=%d asyncEngines=%d\n",
           p.canMapHostMemory, p.concurrentKernels, p.asyncEngineCount);
    fflush(stdout);
}

inline int max_square_size(size_t elemBytes, double numMatrices, double fraction = 0.85,
                           int align = 256) {   // biggest n that still fits in free memory
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    double elems = (double)freeB * fraction / (elemBytes * numMatrices);   // elements per matrix
    int n = (int)std::sqrt(elems);                                         // side length
    return (n / align) * align;                                            // round down
}

inline bool fits(double bytes, const char* op, int n) {   // checks if a size fits before we try it
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    if (bytes < 0.9 * (double)freeB) return true;     // keep 10% spare
    printf("# SKIP %s n=%d: needs %.0f MB, only %.0f MB free\n", op, n, bytes / 1048576.0,
           freeB / 1048576.0);                        // skip instead of crashing
    printf("RESULT,%s,SKIPPED_out_of_memory,-,%d,-,0,0,-,0\n", op, n);
    return false;
}

template <typename Kernel>
inline void kernel_info(const char* name, Kernel k, int threadsPerBlock, size_t dynSmem = 0) {
    cudaFuncAttributes a;
    CUDA_CHECK(cudaFuncGetAttributes(&a, k));         // registers and shared memory the kernel uses
    int blocksPerSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, k, threadsPerBlock,
                                                             dynSmem));   // how many blocks fit on one SM
    cudaDeviceProp p;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    double occ = (double)(blocksPerSM * threadsPerBlock) / p.maxThreadsPerMultiProcessor;   // occupancy
    printf("#   [kernel] %-34s regs/thread=%3d smem/block=%6zu B spill(local)=%4zu B "
           "threads/block=%4d blocks/SM=%2d occupancy=%5.1f%%\n",
           name, a.numRegs, a.sharedSizeBytes + dynSmem, a.localSizeBytes, threadsPerBlock,
           blocksPerSM, 100.0 * occ);
    std::string safeName(name);   // template args have commas in them, swap those out so the CSV doesn't break
    std::replace(safeName.begin(), safeName.end(), ',', ';');
    printf("KINFO,%s,%d,%zu,%zu,%d,%d,%.4f\n", safeName.c_str(), a.numRegs, a.sharedSizeBytes + dynSmem,
           a.localSizeBytes, threadsPerBlock, blocksPerSM, occ);
    fflush(stdout);
}

struct Lcg {                                   // simple random number generator, same numbers every run
    uint64_t s;                                // current state
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    inline double next01() {  // uniform in [0,1)
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;   // step the generator
        return (double)(s >> 11) * (1.0 / 9007199254740992.0);    // top 53 bits as a double
    }
};

template <typename T>
inline void fill_uniform(T* a, size_t count, uint64_t seed, double lo = -1.0, double hi = 1.0) {
    Lcg r(seed);
    for (size_t i = 0; i < count; ++i) a[i] = (T)(lo + (hi - lo) * r.next01());   // random value in [lo, hi)
}

__host__ __device__ inline float hash01(uint64_t x) {   // random numbers made on the GPU for huge matrices
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;   // mix the bits up
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (float)((x >> 40) * (1.0 / 16777216.0));   // 24 random bits, scaled to [0,1)
}

template <typename T>
inline double max_abs_diff(const T* a, const T* b, size_t count) {   // biggest difference between two arrays
    double m = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > m || d != d) m = d;           // d != d catches NaN
    }
    return m;
}

inline const char* prec_name(float)  { return "fp32"; }   // label for float results
inline const char* prec_name(double) { return "fp64"; }   // label for double results

inline void print_header(const char* title) {             // big title banner
    printf("\n==============================================================\n");
    printf("  %s\n", title);
    printf("==============================================================\n");
    fflush(stdout);
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }   // a / b rounded up

__device__ inline double atomicAddDbl(double* address, double val) {   // atomicAdd for doubles, built from atomicCAS
    unsigned long long* p = (unsigned long long*)address;   // treat the double as raw bits
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        old = atomicCAS(p, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);                  // retry if another thread changed it first
    return __longlong_as_double(old);
}

__device__ inline float  atomicAddT(float* a, float v)   { return atomicAdd(a, v); }      // float version
__device__ inline double atomicAddT(double* a, double v) { return atomicAddDbl(a, v); }   // double version

template <typename T>
__device__ inline T warp_sum(T v) {            // adds up a value across all 32 threads in a warp
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);   // halve each step
    return v;
}

template <typename T>
__device__ inline T block_sum(T v) {           // adds up a value across the whole block (answer in thread 0)
    __shared__ T warpSums[32];                 // one slot per warp
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;   // position in the warp, warp number
    v = warp_sum(v);                           // each warp adds up its own values
    if (lane == 0) warpSums[wid] = v;          // first thread of each warp saves the result
    __syncthreads();                           // the only barrier
    const int nw = blockDim.x >> 5;            // number of warps in the block
    T total = 0;
    if ((int)threadIdx.x < nw) total = warpSums[lane];   // first warp picks up the partial sums
    v = total;
    if (wid == 0) v = warp_sum(v);             // first warp adds them together
    return v;
}