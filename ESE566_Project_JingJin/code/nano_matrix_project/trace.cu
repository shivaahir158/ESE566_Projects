// trace.cu - standalone CUDA program, following cuda_1g_wsm2.cu.

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <float.h>
#include <cuda_runtime.h>

// Float is the default. Use -DUSE_DOUBLE to compare precision.
#ifdef USE_DOUBLE
typedef double real;
#define REAL_EPSILON DBL_EPSILON
#define DEFAULT_TOLERANCE 1e-12
#else
typedef float real;
#define REAL_EPSILON FLT_EPSILON
#define DEFAULT_TOLERANCE 1e-5
#endif

#ifndef REPEATS
#define REPEATS 3
#endif

#if REPEATS < 1
#error REPEATS must be positive
#endif

#ifndef WARMUPS
#define WARMUPS 1
#endif

#if WARMUPS < 0
#error WARMUPS must be nonnegative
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

#ifndef THREADS
#define THREADS 256
#endif

// 0 lets main calculate the number of blocks.
#ifndef BLOCKS
#define BLOCKS 0
#endif

#if THREADS < 1 || THREADS > 1024 || BLOCKS < 0
#error Invalid THREADS or BLOCKS
#endif

#if THREADS < 2 || (THREADS & (THREADS - 1)) != 0
#error Trace requires a power-of-two THREADS value of at least 2
#endif

#if defined(TRACE_WARP) && THREADS < 32
#error Warp reduction requires at least 32 threads
#endif

// The first pass reads A's diagonal; later passes sum the block results.
__global__ void sum_cuda(
    const real *A,
    real *block_sum,
    size_t count,
    int N,
    int diagonal) {

    extern __shared__ real partial_sum[];

    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t step = (size_t)blockDim.x * gridDim.x;
    real sum = 0.0;

    for (size_t i = idx; i < count; i += step) {
        if (diagonal) {
            sum += A[i * (N + 1)];
        } else {
            sum += A[i];
        }
    }

#ifdef TRACE_WARP
    // All lanes participate, including lanes whose input sum is zero.
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if ((tid & 31) == 0) {
        partial_sum[tid / 32] = sum;
    }
    __syncthreads();

    // One warp reduces the per-warp sums. Keep the same shared allocation
    // as the other variants so shared-memory capacity is held constant.
    if (tid < 32) {
        sum = (tid < blockDim.x / 32) ? partial_sum[tid] : 0.0;
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if (tid == 0) {
            block_sum[blockIdx.x] = sum;
        }
    }
#else
    partial_sum[tid] = sum;
    __syncthreads();

#ifdef TRACE_INTERLEAVED
    // Comparison baseline: active lanes are interleaved within each warp.
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) {
            partial_sum[tid] += partial_sum[tid + stride];
        }
        __syncthreads();
    }
#else
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sum[tid] += partial_sum[tid + stride];
        }
        __syncthreads();
    }
#endif

    if (tid == 0) {
        block_sum[blockIdx.x] = partial_sum[0];
    }
#endif
}

// These helpers only read and write files. CUDA memory stays in main.
void read_binary(const char *prefix, const char *suffix,
                 real *data, size_t count) {
    char filename[4096];
    int length = snprintf(filename, sizeof(filename), "%s%s", prefix, suffix);
    if (length < 0 || (size_t)length >= sizeof(filename)) {
        fprintf(stderr, "Input filename is too long.\n");
        exit(EXIT_FAILURE);
    }

    FILE *fp = fopen(filename, "rb");
    if (fp == NULL) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
    if (fread(data, sizeof(real), count, fp) != count || fgetc(fp) != EOF) {
        fprintf(stderr, "Wrong input size: %s\n", filename);
        fclose(fp);
        exit(EXIT_FAILURE);
    }
    if (fclose(fp) != 0) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
}

void write_binary(const char *prefix, const char *suffix,
                  const real *data, size_t count) {
    char filename[4096];
    int length = snprintf(filename, sizeof(filename), "%s%s", prefix, suffix);
    if (length < 0 || (size_t)length >= sizeof(filename)) {
        fprintf(stderr, "Output filename is too long.\n");
        exit(EXIT_FAILURE);
    }

    FILE *fp = fopen(filename, "wb");
    if (fp == NULL) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
    if (fwrite(data, sizeof(real), count, fp) != count) {
        fprintf(stderr, "Could not write %s\n", filename);
        fclose(fp);
        exit(EXIT_FAILURE);
    }
    if (fclose(fp) != 0) {
        perror(filename);
        exit(EXIT_FAILURE);
    }
}

int main(int argc, char **argv) {
    char *end = NULL;
    long requested_N = (argc > 1) ? strtol(argv[1], &end, 10) : 1024;

    if (argc > 4 || requested_N < 1 || requested_N > 46340 ||
        (argc > 1 && (end == argv[1] || *end != '\0'))) {
        fprintf(stderr, "Usage: %s [N [output_prefix [input_prefix]]]\n", argv[0]);
        fprintf(stderr, "N must be between 1 and 46340.\n");
        return EXIT_FAILURE;
    }

    int N = (int)requested_N;
    const char *output_prefix = (argc > 2) ? argv[2] : NULL;
    const char *input_prefix = (argc > 3) ? argv[3] : NULL;
    if (output_prefix != NULL && strcmp(output_prefix, "-") == 0) {
        output_prefix = NULL;
    }

    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(real);
    size_t output_count = 1;
    size_t output_bytes = output_count * sizeof(real);

    // Allocate host memory.
    real *A = (real *)malloc(bytes);
    real *C = (real *)malloc(output_bytes);

    if (A == NULL || C == NULL) {
        fprintf(stderr, "Host allocation failed. Try a smaller N.\n");
        free(A);
        free(C);
        return EXIT_FAILURE;
    }

    // Initialize input matrices.
    srand(1);
    for (size_t i = 0; i < count; i++) {
        A[i] = (real)rand() / RAND_MAX - (real)0.5;
    }

    if (input_prefix != NULL) {
        read_binary(input_prefix, "_A.bin", A, count);
    }

    for (size_t i = 0; i < count; i++) {
        if (!isfinite(A[i])) {
            fprintf(stderr, "Input contains NaN or infinity.\n");
            return EXIT_FAILURE;
        }
    }

    // Set the launch configuration.
    int num_blocks = (int)((N + THREADS - 1) / THREADS);
    if (num_blocks > 65535) {
        num_blocks = 65535;
    }
    if (BLOCKS > 0) {
        num_blocks = BLOCKS;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (THREADS > prop.maxThreadsPerBlock || num_blocks > prop.maxGridSize[0]) {
        fprintf(stderr, "Launch configuration exceeds the GPU limit.\n");
        return EXIT_FAILURE;
    }
    printf("operation=trace N=%d precision=%s device=%s\n",
        N, sizeof(real) == 4 ? "float32" : "float64", prop.name);
    printf("threads=%d blocks=%d\n", THREADS, num_blocks);

    // Allocate device memory.
    real *d_A = NULL;
    real *d_C = NULL;
    real *d_sum1 = NULL;
    real *d_sum2 = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_C, output_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_sum1, (size_t)num_blocks * sizeof(real)));
    CUDA_CHECK(cudaMalloc((void **)&d_sum2, (size_t)num_blocks * sizeof(real)));

    // Copy inputs to the GPU before timing.
    CUDA_CHECK(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    struct timespec t0, t1, t2;
    double best_time = 1e100;

    // Default: one warm-up, followed by measured runs. Capacity builds skip warm-up.
    for (int run = -WARMUPS; run < REPEATS; run++) {
        CUDA_CHECK(cudaDeviceSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t0);
        CUDA_CHECK(cudaEventRecord(start));

        sum_cuda<<<num_blocks, THREADS, THREADS * sizeof(real)>>>(
            d_A, d_sum1, N, N, 1);
        CUDA_CHECK(cudaGetLastError());

        // Reduce the block sums until only one value remains.
        int remaining = num_blocks;
        real *src = d_sum1;
        real *dst = d_sum2;

        while (remaining > 1) {
            int next_blocks = (remaining + THREADS - 1) / THREADS;
            sum_cuda<<<next_blocks, THREADS, THREADS * sizeof(real)>>>(
                src, dst, remaining, N, 0);
            CUDA_CHECK(cudaGetLastError());

            real *temp = src;
            src = dst;
            dst = temp;
            remaining = next_blocks;
        }

        CUDA_CHECK(cudaMemcpyAsync(d_C, src, sizeof(real), cudaMemcpyDeviceToDevice));

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        clock_gettime(CLOCK_MONOTONIC, &t1);

        float device_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&device_ms, start, stop));

        // Copy the final result back to the CPU.
        CUDA_CHECK(cudaMemcpy(C, d_C, output_bytes, cudaMemcpyDeviceToHost));
        clock_gettime(CLOCK_MONOTONIC, &t2);

        double solve_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
            (t1.tv_nsec - t0.tv_nsec) / 1e6;
        double with_output_ms = (t2.tv_sec - t0.tv_sec) * 1000.0 +
            (t2.tv_nsec - t0.tv_nsec) / 1e6;

        if (run >= 0) {
            if (solve_ms < best_time) {
                best_time = solve_ms;
            }
            printf("run=%d solve_wall_ms=%.6f device_timeline_ms=%.6f "
                "solve_with_output_ms=%.6f\n",
                run + 1, solve_ms, device_ms, with_output_ms);
        }
    }

    for (size_t i = 0; i < output_count; i++) {
        if (!isfinite(C[i])) {
            fprintf(stderr, "Output contains NaN or infinity.\n");
            return EXIT_FAILURE;
        }
    }

    printf("best_solve_wall_ms=%.6f\n", best_time);
    printf("output_first=%.17g output_last=%.17g\n",
        (double)C[0], (double)C[output_count - 1]);
    printf("trace=%.17g\n", (double)C[0]);

    // Write files only when an output prefix is supplied.
    if (output_prefix != NULL) {
        write_binary(output_prefix, "_A.bin", A, count);
        write_binary(output_prefix, "_result.bin", C, output_count);

        char filename[4096];
        int length = snprintf(filename, sizeof(filename), "%s_meta.json", output_prefix);
        if (length < 0 || (size_t)length >= sizeof(filename)) {
            fprintf(stderr, "Output filename is too long.\n");
            return EXIT_FAILURE;
        }
        FILE *fp = fopen(filename, "w");
        if (fp == NULL) {
            perror(filename);
            return EXIT_FAILURE;
        }
        int written = fprintf(fp, "{\"operation\":\"trace\",\"n\":%d,\"dtype\":\"%s\"}\n",
            N, sizeof(real) == 4 ? "float32" : "float64");
        int closed = fclose(fp);
        if (written < 0 || closed != 0) {
            fprintf(stderr, "Could not write %s\n", filename);
            return EXIT_FAILURE;
        }
    }

    // Release device and host memory.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_sum1));
    CUDA_CHECK(cudaFree(d_sum2));

    free(A);
    free(C);

    return EXIT_SUCCESS;
}
