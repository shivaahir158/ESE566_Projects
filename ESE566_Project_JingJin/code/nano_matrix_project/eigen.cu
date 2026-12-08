// eigen.cu - standalone CUDA program, following cuda_1g_wsm2.cu.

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

#ifndef MAX_SWEEPS
#define MAX_SWEEPS 50
#endif

#ifndef TOLERANCE
#define TOLERANCE DEFAULT_TOLERANCE
#endif

// Each round has disjoint pairs. One sweep visits every pair once.
__host__ __device__ int find_partner(int i, int round, int M) {
    if (i == M - 1) {
        return round;
    }
    if (i == round) {
        return M - 1;
    }
    return (2 * round - i + M - 1) % (M - 1);
}

__global__ void rotation_cuda(
    const real *A,
    real *cosine,
    real *sine,
    int N,
    int round,
    int M) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;

    for (int i = idx; i < N; i += step) {
        int j = find_partner(i, round, M);
        cosine[i] = 1.0;
        sine[i] = 0.0;

        // Odd-sized matrices have one unused partner in each round.
        if (j >= N) {
            continue;
        }

        int p = (i < j) ? i : j;
        int q = (i < j) ? j : i;
        real b = A[(size_t)p * N + q];

        if (b == 0.0) {
            continue;
        }

        real delta = (A[(size_t)q * N + q] - A[(size_t)p * N + p]) / 2;
        real t;

        if (delta == 0.0) {
            t = 1.0;
        } else {
            t = b / (delta + copysign(hypot(delta, b), delta));
        }

        real c = 1 / sqrt((real)1 + t * t);
        cosine[i] = c;
        sine[i] = t * c;
    }
}

__global__ void rotate_columns_cuda(
    const real *A,
    real *B,
    const real *cosine,
    const real *sine,
    int N,
    int round,
    int M) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)blockDim.x * gridDim.x;

    for (size_t i = idx; i < (size_t)N * N; i += step) {
        int row = i / N;
        int col = i % N;
        int partner = find_partner(col, round, M);

        if (partner >= N) {
            B[i] = A[i];
            continue;
        }

        real s = (col < partner) ? -sine[col] : sine[col];
        B[i] = cosine[col] * A[i] + s * A[(size_t)row * N + partner];
    }
}

__global__ void rotate_rows_cuda(
    const real *B,
    real *A,
    const real *cosine,
    const real *sine,
    int N,
    int round,
    int M) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)blockDim.x * gridDim.x;

    for (size_t i = idx; i < (size_t)N * N; i += step) {
        int row = i / N;
        int col = i % N;
        int partner = find_partner(row, round, M);

        if (partner >= N) {
            A[i] = B[i];
            continue;
        }

        real s = (row < partner) ? -sine[row] : sine[row];
        A[i] = cosine[row] * B[i] + s * B[(size_t)partner * N + col];
    }
}

int compare_values(const void *left, const void *right) {
    real a = *(const real *)left;
    real b = *(const real *)right;
    return (a > b) - (a < b);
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
    size_t output_count = N;
    size_t output_bytes = output_count * sizeof(real);

    // Allocate host memory.
    real *A = (real *)malloc(bytes);
    real *C = (real *)malloc(output_bytes);
    real *A_work = (real *)malloc(bytes);

    if (A == NULL || C == NULL || A_work == NULL) {
        fprintf(stderr, "Host allocation failed. Try a smaller N.\n");
        free(A);
        free(C);
        free(A_work);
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

    double norm2 = 0.0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(A[i])) {
            fprintf(stderr, "Input contains NaN or infinity.\n");
            return EXIT_FAILURE;
        }
        norm2 += (double)A[i] * A[i];
    }
    for (int row = 0; row < N; row++) {
        for (int col = 0; col < row; col++) {
            if (A[(size_t)row * N + col] != A[(size_t)col * N + row]) {
                fprintf(stderr, "eigen requires a real symmetric matrix.\n");
                return EXIT_FAILURE;
            }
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
    printf("operation=eigen N=%d precision=%s device=%s\n",
        N, sizeof(real) == 4 ? "float32" : "float64", prop.name);
    printf("threads=%d blocks=%d\n", THREADS, num_blocks);

    // Allocate device memory.
    real *d_A = NULL;
    real *d_B = NULL;
    real *d_cosine = NULL;
    real *d_sine = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_cosine, N * sizeof(real)));
    CUDA_CHECK(cudaMalloc((void **)&d_sine, N * sizeof(real)));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    struct timespec t0, t1, t2;
    double best_time = 1e100;
    int M = (N % 2 == 0) ? N : N + 1;
    int used_sweeps = 0;
    double relative_offdiag = 0.0;

    // Default: one warm-up, followed by measured runs. Capacity builds skip warm-up.
    for (int run = -WARMUPS; run < REPEATS; run++) {
        // The solver overwrites d_A, so reset it before every run.
        CUDA_CHECK(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
        memcpy(A_work, A, bytes);
        CUDA_CHECK(cudaDeviceSynchronize());
        clock_gettime(CLOCK_MONOTONIC, &t0);
        CUDA_CHECK(cudaEventRecord(start));

        int converged = 0;

        for (int sweep = 0; sweep <= MAX_SWEEPS; sweep++) {
            double offdiag2 = 0.0;
            for (int row = 0; row < N; row++) {
                for (int col = 0; col < N; col++) {
                    if (row != col) {
                        double value = A_work[(size_t)row * N + col];
                        offdiag2 += value * value;
                    }
                }
            }

            relative_offdiag = (norm2 > 0.0) ? sqrt(offdiag2 / norm2) : 0.0;
            if (isfinite(relative_offdiag) && relative_offdiag <= TOLERANCE) {
                converged = 1;
                used_sweeps = sweep;
                break;
            }
            if (sweep == MAX_SWEEPS) {
                break;
            }

            for (int round = 0; round < M - 1; round++) {
                rotation_cuda<<<row_blocks, THREADS>>>(
                    d_A, d_cosine, d_sine, N, round, M);
                CUDA_CHECK(cudaGetLastError());

                rotate_columns_cuda<<<num_blocks, THREADS>>>(
                    d_A, d_B, d_cosine, d_sine, N, round, M);
                CUDA_CHECK(cudaGetLastError());

                rotate_rows_cuda<<<num_blocks, THREADS>>>(
                    d_B, d_A, d_cosine, d_sine, N, round, M);
                CUDA_CHECK(cudaGetLastError());
            }

            // Check convergence on the CPU after each complete sweep.
            CUDA_CHECK(cudaMemcpy(A_work, d_A, bytes, cudaMemcpyDeviceToHost));
        }

        if (!converged) {
            fprintf(stderr, "Jacobi did not converge in %d sweeps.\n", MAX_SWEEPS);
            return EXIT_FAILURE;
        }

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        clock_gettime(CLOCK_MONOTONIC, &t1);

        float device_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&device_ms, start, stop));

        // A_work already holds the matrix from the convergence check.
        for (int i = 0; i < N; i++) {
            C[i] = A_work[(size_t)i * N + i];
        }
        qsort(C, N, sizeof(real), compare_values);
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
    printf("sweeps=%d relative_offdiag=%.9g\n", used_sweeps, relative_offdiag);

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
        int written = fprintf(fp, "{\"operation\":\"eigen\",\"n\":%d,\"dtype\":\"%s\"}\n",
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
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_cosine));
    CUDA_CHECK(cudaFree(d_sine));

    free(A);
    free(C);
    free(A_work);

    return EXIT_SUCCESS;
}
