// matmul.cu - standalone CUDA program, following cuda_1g_wsm2.cu.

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

#ifndef TILE
#define TILE 16
#endif

#if TILE < 1 || TILE > 32
#error TILE must be between 1 and 32
#endif

__global__ void matmul_cuda(
    const real *A,
    const real *B,
    real *C,
    int N) {

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    __shared__ real tileA[TILE][TILE];
    __shared__ real tileB[TILE][TILE];

    real sum = 0.0;
    int num_tiles = (N + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;

        if (row < N && a_col < N) {
            tileA[ty][tx] = A[(size_t)row * N + a_col];
        } else {
            tileA[ty][tx] = 0.0;
        }

        if (b_row < N && col < N) {
            tileB[ty][tx] = B[(size_t)b_row * N + col];
        } else {
            tileB[ty][tx] = 0.0;
        }

        __syncthreads();

#ifdef UNROLL
        #pragma unroll
#else
        #pragma unroll 1
#endif
        for (int k = 0; k < TILE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[(size_t)row * N + col] = sum;
    }
}

__global__ void matmul_naive(
    const real *A,
    const real *B,
    real *C,
    int N) {

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        real sum = 0.0;
        for (int k = 0; k < N; k++) {
            sum += A[(size_t)row * N + k] * B[(size_t)k * N + col];
        }
        C[(size_t)row * N + col] = sum;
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
    size_t output_count = count;
    size_t output_bytes = output_count * sizeof(real);

    // Allocate host memory.
    real *A = (real *)malloc(bytes);
    real *B = (real *)malloc(bytes);
    real *C = (real *)malloc(output_bytes);

    if (A == NULL || B == NULL || C == NULL) {
        fprintf(stderr, "Host allocation failed. Try a smaller N.\n");
        free(A);
        free(B);
        free(C);
        return EXIT_FAILURE;
    }

    // Initialize input matrices.
    srand(1);
    for (size_t i = 0; i < count; i++) {
        A[i] = (real)rand() / RAND_MAX - (real)0.5;
        B[i] = (real)rand() / RAND_MAX - (real)0.5;
    }

    if (input_prefix != NULL) {
        read_binary(input_prefix, "_A.bin", A, count);
        read_binary(input_prefix, "_B.bin", B, count);
    }

    for (size_t i = 0; i < count; i++) {
        if (!isfinite(A[i]) || !isfinite(B[i])) {
            fprintf(stderr, "Input contains NaN or infinity.\n");
            return EXIT_FAILURE;
        }
    }

    // Set the launch configuration.
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (TILE * TILE > prop.maxThreadsPerBlock) {
        fprintf(stderr, "Launch configuration exceeds the GPU limit.\n");
        return EXIT_FAILURE;
    }
    printf("operation=matmul N=%d precision=%s device=%s\n",
        N, sizeof(real) == 4 ? "float32" : "float64", prop.name);
    printf("tile=%d grid=%u,%u\n", TILE, grid.x, grid.y);

    // Allocate device memory.
    real *d_A = NULL;
    real *d_B = NULL;
    real *d_C = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_C, output_bytes));

    // Copy inputs to the GPU before timing.
    CUDA_CHECK(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice));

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

#ifdef NAIVE
        matmul_naive<<<grid, block>>>(d_A, d_B, d_C, N);
#else
        matmul_cuda<<<grid, block>>>(d_A, d_B, d_C, N);
#endif
        CUDA_CHECK(cudaGetLastError());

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
        write_binary(output_prefix, "_B.bin", B, count);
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
        int written = fprintf(fp, "{\"operation\":\"matmul\",\"n\":%d,\"dtype\":\"%s\"}\n",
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
    CUDA_CHECK(cudaFree(d_C));

    free(A);
    free(B);
    free(C);

    return EXIT_SUCCESS;
}
