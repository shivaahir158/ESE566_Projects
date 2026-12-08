// overlap.cu - CPU/GPU parallelism through asynchronous transfers and streams.
//
// Requirement (a) "Parallelism between CPU and GPU" and part of (c) "latency hiding".
// The operation is C = A + B on N x N float matrices, timed END TO END:
// from the first host-to-device transfer to the last device-to-host transfer.
// (The other programs exclude transfers; this one is about them.)
//
// Modes (all run in one process, same inputs, same kernel):
//   pageable   malloc buffers, cudaMemcpy, kernel, cudaMemcpy      (blocking baseline)
//   pinned     cudaMallocHost buffers, same three blocking steps
//   streams    pinned buffers split into CHUNKS row panels; panel i uses stream i % S.
//              Copy-in, kernel, and copy-out of different panels can overlap.
//   zerocopy   cudaHostAlloc(..., cudaHostAllocMapped); the kernel reads and writes the
//              host buffers directly, no copies. Jetson CPU and GPU share DRAM.
//   managed    cudaMallocManaged buffers; no explicit copies.
//   cpu_busy   streams mode, while the CPU thread computes the trace of A in parallel
//              with the queued GPU work, then waits. Shows the host is free during GPU work.
//
// Every mode is checked element by element against C = A + B computed on the CPU.
// Float addition is exact the same operation on both sides, so equality is required.
//
// Usage: ./overlap [N [chunks]]      default N=4096, chunks=16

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

#ifndef THREADS
#define THREADS 256
#endif

#define MAX_STREAMS 8

// Amount of CPU work in the cpu_during_gpu / cpu_after_gpu comparison.
#ifndef CPU_REPS
#define CPU_REPS 200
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

__global__ void add_cuda(const float *A, const float *B, float *C, size_t count) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)blockDim.x * gridDim.x;
    for (size_t i = idx; i < count; i += step) {
        C[i] = A[i] + B[i];
    }
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static int blocks_for(size_t count) {
    size_t b = (count + THREADS - 1) / THREADS;
    return (int)(b > 65535 ? 65535 : (b < 1 ? 1 : b));
}

static void fill(float *A, float *B, size_t count) {
    srand(1);
    for (size_t i = 0; i < count; i++) {
        A[i] = (float)rand() / RAND_MAX - 0.5f;
        B[i] = (float)rand() / RAND_MAX - 0.5f;
    }
}

static size_t mismatches(const float *A, const float *B, const float *C, size_t count) {
    size_t bad = 0;
    for (size_t i = 0; i < count; i++) {
        if (C[i] != A[i] + B[i]) {
            bad++;
        }
    }
    return bad;
}

// Work for the CPU while the GPU is busy: a trace in double precision.
static double cpu_trace(const float *A, int N) {
    double s = 0.0;
    for (int i = 0; i < N; i++) {
        s += A[(size_t)i * N + i];
    }
    return s;
}

static void report(const char *mode, int N, int streams, int chunks, int run,
                   double ms, double cpu_ms, size_t bad) {
    double bytes = 3.0 * (double)N * N * sizeof(float);
    printf("RESULT exp=overlap mode=%s n=%d streams=%d chunks=%d | run=%d ms=%.6f "
           "effective_gbps=%.3f cpu_work_ms=%.6f mismatches=%zu\n",
           mode, N, streams, chunks, run, ms, bytes / (ms * 1e6), cpu_ms, bad);
}

// One pass of the streamed pipeline over CHUNKS row panels.
static void run_streams(const float *A, const float *B, float *C,
                        float *dA, float *dB, float *dC,
                        int N, int chunks, int nstreams, cudaStream_t *s) {
    size_t rows_per = ((size_t)N + chunks - 1) / chunks;
    for (int c = 0; c < chunks; c++) {
        size_t r0 = (size_t)c * rows_per;
        if (r0 >= (size_t)N) {
            break;
        }
        size_t rows = ((size_t)N - r0 < rows_per) ? (size_t)N - r0 : rows_per;
        size_t off = r0 * N;
        size_t cnt = rows * N;
        size_t bytes = cnt * sizeof(float);
        cudaStream_t st = s[c % nstreams];
        CUDA_CHECK(cudaMemcpyAsync(dA + off, A + off, bytes, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(dB + off, B + off, bytes, cudaMemcpyHostToDevice, st));
        add_cuda<<<blocks_for(cnt), THREADS, 0, st>>>(dA + off, dB + off, dC + off, cnt);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(C + off, dC + off, bytes, cudaMemcpyDeviceToHost, st));
    }
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 4096;
    int chunks = (argc > 2) ? atoi(argv[2]) : 16;
    if (argc > 3 || N < 1 || N > 46340 || chunks < 1 || chunks > N) {
        fprintf(stderr, "Usage: %s [N [chunks]]\n", argv[0]);
        return EXIT_FAILURE;
    }
    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("operation=overlap N=%d device=%s integrated=%d asyncEngineCount=%d "
           "concurrentKernels=%d canMapHostMemory=%d concurrentManagedAccess=%d\n",
           N, prop.name, prop.integrated, prop.asyncEngineCount, prop.concurrentKernels,
           prop.canMapHostMemory, prop.concurrentManagedAccess);

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc((void **)&dA, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dB, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dC, bytes));

    // ---------------- pageable ----------------
    {
        float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes), *C = (float *)malloc(bytes);
        if (!A || !B || !C) { fprintf(stderr, "Host allocation failed.\n"); return EXIT_FAILURE; }
        fill(A, B, count);
        for (int run = -1; run < REPEATS; run++) {
            memset(C, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t0 = now_ms();
            CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));
            add_cuda<<<blocks_for(count), THREADS>>>(dA, dB, dC, count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
            double t1 = now_ms();
            if (run >= 0) report("pageable", N, 1, 1, run + 1, t1 - t0, 0.0, mismatches(A, B, C, count));
        }
        free(A); free(B); free(C);
    }

    // ---------------- pinned, single stream, and multi-stream ----------------
    {
        float *A, *B, *C;
        CUDA_CHECK(cudaMallocHost((void **)&A, bytes));
        CUDA_CHECK(cudaMallocHost((void **)&B, bytes));
        CUDA_CHECK(cudaMallocHost((void **)&C, bytes));
        fill(A, B, count);

        for (int run = -1; run < REPEATS; run++) {
            memset(C, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t0 = now_ms();
            CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));
            add_cuda<<<blocks_for(count), THREADS>>>(dA, dB, dC, count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
            double t1 = now_ms();
            if (run >= 0) report("pinned", N, 1, 1, run + 1, t1 - t0, 0.0, mismatches(A, B, C, count));
        }

        cudaStream_t s[MAX_STREAMS];
        for (int i = 0; i < MAX_STREAMS; i++) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking));
        }
        int stream_counts[] = {1, 2, 4, 8};
        for (int k = 0; k < 4; k++) {
            int ns = stream_counts[k];
            for (int run = -1; run < REPEATS; run++) {
                memset(C, 0, bytes);
                CUDA_CHECK(cudaDeviceSynchronize());
                double t0 = now_ms();
                run_streams(A, B, C, dA, dB, dC, N, chunks, ns, s);
                CUDA_CHECK(cudaDeviceSynchronize());
                double t1 = now_ms();
                if (run >= 0) report("streams", N, ns, chunks, run + 1, t1 - t0, 0.0,
                                     mismatches(A, B, C, count));
            }
        }

        // CPU does independent work while the streamed GPU pipeline is in flight.
        // "serial" variant: CPU work after the GPU finishes, for comparison.
        int ns = 4;
        for (int order = 0; order < 2; order++) {
            for (int run = -1; run < REPEATS; run++) {
                memset(C, 0, bytes);
                CUDA_CHECK(cudaDeviceSynchronize());
                double t0 = now_ms();
                double tc0, tc1;
                volatile double tr;
                if (order == 0) {
                    run_streams(A, B, C, dA, dB, dC, N, chunks, ns, s);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    tc0 = now_ms();
                    for (int rep = 0; rep < CPU_REPS; rep++) tr = cpu_trace(A, N);
                    tc1 = now_ms();
                } else {
                    run_streams(A, B, C, dA, dB, dC, N, chunks, ns, s);  // returns immediately
                    tc0 = now_ms();
                    for (int rep = 0; rep < CPU_REPS; rep++) tr = cpu_trace(A, N);
                    tc1 = now_ms();
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                (void)tr;
                double t1 = now_ms();
                if (run >= 0) report(order == 0 ? "cpu_after_gpu" : "cpu_during_gpu", N, ns, chunks,
                                     run + 1, t1 - t0, tc1 - tc0, mismatches(A, B, C, count));
            }
        }

        for (int i = 0; i < MAX_STREAMS; i++) {
            CUDA_CHECK(cudaStreamDestroy(s[i]));
        }
        CUDA_CHECK(cudaFreeHost(A));
        CUDA_CHECK(cudaFreeHost(B));
        CUDA_CHECK(cudaFreeHost(C));
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));

    // ---------------- zero-copy mapped host memory ----------------
    if (prop.canMapHostMemory) {
        float *A, *B, *C, *mA, *mB, *mC;
        CUDA_CHECK(cudaHostAlloc((void **)&A, bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **)&B, bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostAlloc((void **)&C, bytes, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer((void **)&mA, A, 0));
        CUDA_CHECK(cudaHostGetDevicePointer((void **)&mB, B, 0));
        CUDA_CHECK(cudaHostGetDevicePointer((void **)&mC, C, 0));
        fill(A, B, count);
        for (int run = -1; run < REPEATS; run++) {
            memset(C, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t0 = now_ms();
            add_cuda<<<blocks_for(count), THREADS>>>(mA, mB, mC, count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            double t1 = now_ms();
            if (run >= 0) report("zerocopy", N, 1, 1, run + 1, t1 - t0, 0.0, mismatches(A, B, C, count));
        }
        CUDA_CHECK(cudaFreeHost(A));
        CUDA_CHECK(cudaFreeHost(B));
        CUDA_CHECK(cudaFreeHost(C));
    }

    // ---------------- managed memory ----------------
    {
        float *A, *B, *C;
        CUDA_CHECK(cudaMallocManaged((void **)&A, bytes, cudaMemAttachGlobal));
        CUDA_CHECK(cudaMallocManaged((void **)&B, bytes, cudaMemAttachGlobal));
        CUDA_CHECK(cudaMallocManaged((void **)&C, bytes, cudaMemAttachGlobal));
        fill(A, B, count);
        for (int run = -1; run < REPEATS; run++) {
            memset(C, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t0 = now_ms();
            add_cuda<<<blocks_for(count), THREADS>>>(A, B, C, count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            double t1 = now_ms();
            if (run >= 0) report("managed", N, 1, 1, run + 1, t1 - t0, 0.0, mismatches(A, B, C, count));
        }
        CUDA_CHECK(cudaFree(A));
        CUDA_CHECK(cudaFree(B));
        CUDA_CHECK(cudaFree(C));
    }

    return EXIT_SUCCESS;
}
