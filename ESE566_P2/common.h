#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdarg>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

// if a CUDA call fails, print what failed and where, then quit
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n  -> %s\n",              \
                    cudaGetErrorString(err__), __FILE__, __LINE__, #call);      \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// check that the last kernel launch worked
#define KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

// times GPU work with CUDA events, result in ms
struct GpuTimer {
    cudaEvent_t t0, t1;

    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));
    }
    ~GpuTimer() {
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
    }

    void start(cudaStream_t s = 0) {
        CUDA_CHECK(cudaEventRecord(t0, s));
    }

    float stop(cudaStream_t s = 0) {
        CUDA_CHECK(cudaEventRecord(t1, s));
        CUDA_CHECK(cudaEventSynchronize(t1));   // wait for the GPU to finish
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        return ms;
    }
};

// run f once to warm up, then return the average time of reps runs
template <typename F>
inline float time_gpu(int reps, F f) {
    f();
    KERNEL_CHECK();
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer t;
    t.start();
    for (int r = 0; r < reps; ++r) f();
    float ms = t.stop();
    KERNEL_CHECK();
    return ms / reps;
}

// same as time_gpu, but for work that runs on stream s
template <typename F>
inline float time_gpu_s(int reps, cudaStream_t s, F f) {
    f();
    KERNEL_CHECK();
    CUDA_CHECK(cudaStreamSynchronize(s));

    GpuTimer t;
    t.start(s);
    for (int r = 0; r < reps; ++r) f();
    float ms = t.stop(s);
    KERNEL_CHECK();
    return ms / reps;
}

// times CPU code, result in ms
struct CpuTimer {
    std::chrono::high_resolution_clock::time_point t0;

    void start() {
        t0 = std::chrono::high_resolution_clock::now();
    }

    double stop() {
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

struct Options {
    std::vector<int> sizes;      // --sizes   matrix sizes to test
    int reps = 5;                // --reps    timed runs per test
    int cpuMax = 1024;           // --cpu-max biggest size to run on the CPU
    bool quick = false;          // --quick   small sizes only
    bool probeMax = false;       // --max     also find the biggest size that fits
};

// "256,512,1024" -> {256, 512, 1024}
inline std::vector<int> parse_int_list(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) v.push_back(atoi(tok.c_str()));
    }
    return v;
}

// value typed after a flag, for example "--data cifar10" gives "cifar10"
inline const char* get_str(int argc, char** argv, const char* name, const char* def) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    }
    return def;
}

inline int get_int(int argc, char** argv, const char* name, int def) {
    const char* s = get_str(argc, argv, name, nullptr);
    if (!s) return def;
    return atoi(s);
}

inline double get_double(int argc, char** argv, const char* name, double def) {
    const char* s = get_str(argc, argv, name, nullptr);
    if (!s) return def;
    return atof(s);
}

// true if the flag was typed at all
inline bool has_flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], name) == 0) return true;
    }
    return false;
}

// reads the options used by fnn_bench
inline Options parse_options(int argc, char** argv, const std::vector<int>& defaultSizes,
                             int defaultCpuMax = 1024) {
    Options o;
    o.sizes = defaultSizes;
    o.cpuMax = defaultCpuMax;

    for (int i = 1; i < argc; ++i) {
        bool hasValue = (i + 1 < argc);
        if (strcmp(argv[i], "--sizes") == 0 && hasValue) {
            o.sizes = parse_int_list(argv[++i]);
        } else if (strcmp(argv[i], "--reps") == 0 && hasValue) {
            o.reps = std::max(1, atoi(argv[++i]));
        } else if (strcmp(argv[i], "--cpu-max") == 0 && hasValue) {
            o.cpuMax = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--quick") == 0) {
            o.quick = true;
        } else if (strcmp(argv[i], "--max") == 0) {
            o.probeMax = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("usage: %s [--sizes a,b,c] [--reps N] [--cpu-max N] [--quick] [--max]\n", argv[0]);
            exit(0);
        }
    }

    // quick mode: keep only sizes up to 512 and do fewer runs
    if (o.quick) {
        std::vector<int> small;
        for (int n : o.sizes) {
            if (n <= 512) small.push_back(n);
        }
        if (small.empty()) small.push_back(256);
        o.sizes = small;
        o.reps = std::min(o.reps, 2);
        o.probeMax = false;
    }
    return o;
}

// p = 0.5 gives the median, p = 0.99 the 99th percentile
inline double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t k = (size_t)(p * (v.size() - 1) + 0.5);
    return v[k];
}

// prints one measurement twice: once easy to read, once as a CSV line for run_all.sh
inline void report(const char* op, const char* variant, const char* prec, int n,
                   const std::string& config, double ms, double metric, const char* unit,
                   double err) {
    printf("  %-28s %-7s n=%-6d %-22s %11.4f ms  %10.3f %-7s err=%.3e\n",
           variant, prec, n, config.c_str(), ms, metric, unit, err);
    printf("RESULT,%s,%s,%s,%d,%s,%.6f,%.6f,%s,%.6e\n",
           op, variant, prec, n, config.c_str(), ms, metric, unit, err);
    fflush(stdout);
}

// like printf, but gives back a string
inline std::string cfg(const char* fmt, ...) {
    char buf[256];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return std::string(buf);
}

inline void print_header(const char* title) {
    printf("\n==============================================================\n");
    printf("  %s\n", title);
    printf("==============================================================\n");
    fflush(stdout);
}

inline const char* prec_name(float)  { return "fp32"; }
inline const char* prec_name(double) { return "fp64"; }

// GPU clock in MHz (CUDA 13 removed prop.clockRate, so ask for it this way)
inline int clock_mhz(int dev) {
    int khz = 0;
    cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, dev);
    return khz / 1000;
}

// prints the GPU specs at the start of every run
inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    size_t freeB = 0, totalB = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));

    printf("# Device: %s (sm_%d%d), %d SMs, %d MHz, integrated=%d\n", p.name, p.major, p.minor,
           p.multiProcessorCount, clock_mhz(dev), p.integrated);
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

// prints how many registers and how much shared memory a kernel uses,
// and how many of its blocks fit on one SM
template <typename Kernel>
inline void kernel_info(const char* name, Kernel k, int threadsPerBlock, size_t dynSmem = 0) {
    cudaFuncAttributes a;
    CUDA_CHECK(cudaFuncGetAttributes(&a, k));

    int blocksPerSM = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSM, k, threadsPerBlock, dynSmem));

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    double occ = (double)(blocksPerSM * threadsPerBlock) / p.maxThreadsPerMultiProcessor;

    printf("#   [kernel] %-34s regs/thread=%3d smem/block=%6zu B spill(local)=%4zu B "
           "threads/block=%4d blocks/SM=%2d occupancy=%5.1f%%\n",
           name, a.numRegs, a.sharedSizeBytes + dynSmem, a.localSizeBytes, threadsPerBlock,
           blocksPerSM, 100.0 * occ);

    // kernel names have commas in them, so swap them out before writing the CSV line
    std::string safeName(name);
    std::replace(safeName.begin(), safeName.end(), ',', ';');
    printf("KINFO,%s,%d,%zu,%zu,%d,%d,%.4f\n", safeName.c_str(), a.numRegs, a.sharedSizeBytes + dynSmem,
           a.localSizeBytes, threadsPerBlock, blocksPerSM, occ);
    fflush(stdout);
}

// simple random number generator, gives the same numbers every run for the same seed
struct Lcg {
    uint64_t s;

    explicit Lcg(uint64_t seed) {
        s = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    }

    // random number in [0, 1)
    inline double next01() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (double)(s >> 11) * (1.0 / 9007199254740992.0);   // top 53 bits
    }
};

// fills a with random numbers between lo and hi
template <typename T>
inline void fill_uniform(T* a, size_t count, uint64_t seed, double lo = -1.0, double hi = 1.0) {
    Lcg r(seed);
    for (size_t i = 0; i < count; ++i) {
        a[i] = (T)(lo + (hi - lo) * r.next01());
    }
}

// mixes up the bits of x, gives the same answer on the CPU and the GPU
__host__ __device__ inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// biggest difference between two arrays (NaN counts as a difference)
template <typename T>
inline double max_abs_diff(const T* a, const T* b, size_t count) {
    double worst = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > worst || std::isnan(d)) worst = d;
    }
    return worst;
}

// a / b, rounded up
inline int ceil_div(int a, int b) {
    return (a + b - 1) / b;
}

// atomicAdd for doubles (the Orin supports this in hardware)
__device__ inline double atomicAddDbl(double* address, double val) {
    return atomicAdd(address, val);
}

// lets templated kernels call one atomicAdd for both float and double
__device__ inline float  atomicAddT(float* a, float v)   { return atomicAdd(a, v); }
__device__ inline double atomicAddT(double* a, double v) { return atomicAdd(a, v); }

// adds up a value across the 32 threads of a warp
template <typename T>
__device__ inline T warp_sum(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// adds up a value across the whole block, the answer ends up in thread 0
template <typename T>
__device__ inline T block_sum(T v) {
    __shared__ T warpSums[32];
    int lane = threadIdx.x % 32;     // thread number inside its warp
    int warp = threadIdx.x / 32;     // warp number inside the block
    int numWarps = blockDim.x / 32;

    v = warp_sum(v);                 // step 1: each warp adds up its own values
    if (lane == 0) warpSums[warp] = v;
    __syncthreads();

    T total = 0;                     // step 2: the first warp adds up the warp totals
    if ((int)threadIdx.x < numWarps) total = warpSums[lane];
    if (warp == 0) total = warp_sum(total);
    return total;
}
