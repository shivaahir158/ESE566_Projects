// inverse.cu - standalone CUDA program, following cuda_1g_wsm2.cu.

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

__global__ void identity_cuda(real *C, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)blockDim.x * gridDim.x;

    for (size_t i = idx; i < (size_t)N * N; i += step) {
        int row = i / N;
        int col = i % N;
        C[i] = (row == col) ? 1.0 : 0.0;
    }
}

__global__ void find_pivot_cuda(
    const real *A,
    int N,
    int k,
    int *pivot_row,
    real *pivot_value,
    int *bad_pivot,
    real threshold) {

    // One thread scans the remaining column for the largest pivot.
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    int best_row = k;
    real largest = 0.0;

    for (int row = k; row < N; row++) {
        real value = fabs(A[(size_t)row * N + k]);
        if (value > largest) {
            largest = value;
            best_row = row;
        }
    }

    *pivot_row = best_row;
    *pivot_value = A[(size_t)best_row * N + k];
    *bad_pivot = (!isfinite(largest) || largest <= threshold);
}

__global__ void swap_rows_cuda(
    real *A,
    real *C,
    int N,
    int k,
    const int *pivot_row) {

    int row = *pivot_row;
    if (row == k) {
        return;
    }

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;

    for (int col = idx; col < N; col += step) {
        real temp = A[(size_t)k * N + col];
        A[(size_t)k * N + col] = A[(size_t)row * N + col];
        A[(size_t)row * N + col] = temp;

        temp = C[(size_t)k * N + col];
        C[(size_t)k * N + col] = C[(size_t)row * N + col];
        C[(size_t)row * N + col] = temp;
    }
}

__global__ void normalize_row_cuda(
    real *A,
    real *C,
    int N,
    int k,
    const real *pivot_value) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;
    real pivot = *pivot_value;

    for (int col = idx; col < N; col += step) {
        if (col == k) {
            A[(size_t)k * N + col] = 1.0;
        } else {
            A[(size_t)k * N + col] /= pivot;
        }
        C[(size_t)k * N + col] /= pivot;
    }
}

__global__ void save_factors_cuda(const real *A, real *factors, int N, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;

    // Save these before elimination overwrites column k.
    for (int row = idx; row < N; row += step) {
        factors[row] = A[(size_t)row * N + k];
    }
}

__global__ void eliminate_cuda(
    real *A,
    real *C,
    const real *factors,
    int N,
    int k) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)blockDim.x * gridDim.x;

    for (size_t i = idx; i < (size_t)N * N; i += step) {
        int row = i / N;
        int col = i % N;

        if (row == k) {
            continue;
        }

        real factor = factors[row];
        if (col == k) {
            A[i] = 0.0;
        } else {
            A[i] -= factor * A[(size_t)k * N + col];
        }
        C[i] -= factor * C[(size_t)k * N + col];
    }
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
    long requested_N = (argc > 1) ? strtol(argv[1], &end, 10) : 64;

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
    size_t output_count = count;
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

    // Generate a symmetric, strictly diagonally dominant test matrix.
    srand(1);
    for (int row = 0; row < N; row++) {
        for (int col = row; col < N; col++) {
            real value;
            if (row == col) {
                value = (real)2 + (real)row / N;
            } else {
                value = ((real)rand() / RAND_MAX - (real)0.5) / N;
            }
            A[(size_t)row * N + col] = value;
            A[(size_t)col * N + row] = value;
        }
    }

    if (input_prefix != NULL) {
        read_binary(input_prefix, "_A.bin", A, count);
    }

    real scale = 0.0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(A[i])) {
            fprintf(stderr, "Input contains NaN or infinity.\n");
            return EXIT_FAILURE;
        }
        real value = fabs(A[i]);
        if (value > scale) {
            scale = value;
        }
    }

    // Set the launch configuration.
    int num_blocks = (int)((count + THREADS - 1) / THREADS);
    if (num_blocks > 65535) {
        num_blocks = 65535;
    }
    if (BLOCKS > 0) {
        num_blocks = BLOCKS;
    }
    int row_blocks = (N + THREADS - 1) / THREADS;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (THREADS > prop.maxThreadsPerBlock || num_blocks > prop.maxGridSize[0]) {
        fprintf(stderr, "Launch configuration exceeds the GPU limit.\n");
        return EXIT_FAILURE;
    }
    printf("operation=inverse N=%d precision=%s device=%s\n",
        N, sizeof(real) == 4 ? "float32" : "float64", prop.name);
    printf("threads=%d blocks=%d\n", THREADS, num_blocks);

    // Allocate device memory.
    real *d_A = NULL;
    real *d_C = NULL;
    real *d_factors = NULL;
    real *d_pivot_value = NULL;
    int *d_pivot_row = NULL;
    int *d_bad_pivot = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_C, output_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_factors, N * sizeof(real)));
    CUDA_CHECK(cudaMalloc((void **)&d_pivot_value, sizeof(real)));
    CUDA_CHECK(cudaMalloc((void **)&d_pivot_row, sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_bad_pivot, sizeof(int)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    struct timespec t0, t1, t2;
    double best_time = 1e100;
    real threshold = REAL_EPSILON * scale;

    // Default: one warm-up, followed by measured runs. Capacity builds skip warm-up.
    for (int run = -WARMUPS; run < REPEATS; run++) {
        // The solver overwrites d_A, so reset it before every run.
        CUDA_CHECK(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t0);
        CUDA_CHECK(cudaEventRecord(start));

        identity_cuda<<<num_blocks, THREADS>>>(d_C, N);
        CUDA_CHECK(cudaGetLastError());

        for (int k = 0; k < N; k++) {
            find_pivot_cuda<<<1, 1>>>(
                d_A, N, k, d_pivot_row, d_pivot_value, d_bad_pivot, threshold);
            CUDA_CHECK(cudaGetLastError());

            int bad_pivot = 0;
            CUDA_CHECK(cudaMemcpy(&bad_pivot, d_bad_pivot, sizeof(int),
                cudaMemcpyDeviceToHost));
            if (bad_pivot) {
                fprintf(stderr, "Singular or numerically unsafe pivot at column %d.\n", k);
                return EXIT_FAILURE;
            }

            swap_rows_cuda<<<row_blocks, THREADS>>>(d_A, d_C, N, k, d_pivot_row);
            CUDA_CHECK(cudaGetLastError());

            normalize_row_cuda<<<row_blocks, THREADS>>>(d_A, d_C, N, k, d_pivot_value);
            CUDA_CHECK(cudaGetLastError());

            save_factors_cuda<<<row_blocks, THREADS>>>(d_A, d_factors, N, k);
            CUDA_CHECK(cudaGetLastError());

            eliminate_cuda<<<num_blocks, THREADS>>>(d_A, d_C, d_factors, N, k);
            CUDA_CHECK(cudaGetLastError());
        }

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
        int written = fprintf(fp, "{\"operation\":\"inverse\",\"n\":%d,\"dtype\":\"%s\"}\n",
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
    CUDA_CHECK(cudaFree(d_factors));
    CUDA_CHECK(cudaFree(d_pivot_value));
    CUDA_CHECK(cudaFree(d_pivot_row));
    CUDA_CHECK(cudaFree(d_bad_pivot));

    free(A);
    free(C);

    return EXIT_SUCCESS;
}
