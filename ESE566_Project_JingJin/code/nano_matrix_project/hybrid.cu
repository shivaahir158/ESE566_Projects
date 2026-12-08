// hybrid.cu - CPU and GPU compute ONE matrix multiplication together.
//
// Requirement (a) "Parallelism between CPU and GPU".
// C = A * B (N x N, float). The GPU computes rows [0, g) with the unrolled 16x16 tiled
// kernel; at the same time the CPU computes rows [g, N) with OpenMP threads.
// The GPU launch is asynchronous, so both sides run concurrently; the program then
// waits for the GPU. The sweep changes the CPU share of rows.
//
// For each split the program prints:
//   ms        wall time of the concurrent version
//   gpu_ms    GPU part alone (CUDA events around kernel + copy of its rows of C)
//   cpu_ms    CPU part alone (wall time of the CPU loop)
//   serial_ms GPU part followed by CPU part (no overlap), measured separately
// The ideal split equalises the two sides: f* = R_cpu / (R_cpu + R_gpu), where R are
// the measured rates in GFLOP/s at fraction 0 (GPU only) and from the CPU timing.
// The CPU and GPU share DRAM on Jetson, so they also compete for bandwidth.
//
// Correctness: 512 sampled entries (from both the GPU and CPU regions) are compared
// with a double-precision dot product.
//
// Usage: ./hybrid [N]   default N=2048.  Build with -Xcompiler -fopenmp (see Makefile).

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <cuda_runtime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef REPEATS
#define REPEATS 3
#endif

#define TILE 16

#define CUDA_CHECK(call)                                        \
    do {                                                        \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                               \
            fprintf(stderr, "CUDA error at line %d: %s\n",       \
                    __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                 \
        }                                                       \
    } while (0)

// Same kernel as matmul.cu with -DUNROLL, but limited to the first `rows` rows of C.
__global__ void matmul_rows_cuda(const float *A, const float *B, float *C, int N, int rows) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];
    float sum = 0.0f;
    int num_tiles = (N + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; t++) {
        int a_col = t * TILE + tx;
        int b_row = t * TILE + ty;
        tileA[ty][tx] = (row < rows && a_col < N) ? A[(size_t)row * N + a_col] : 0.0f;
        tileB[ty][tx] = (b_row < N && col < N) ? B[(size_t)b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; k++) {
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }
    if (row < rows && col < N) {
        C[(size_t)row * N + col] = sum;
    }
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

// CPU rows [r0, r1): i-k-j order so the inner loop is contiguous and vectorisable.
static void cpu_matmul_rows(const float *A, const float *B, float *C, int N, int r0, int r1) {
    #pragma omp parallel for schedule(static)
    for (int i = r0; i < r1; i++) {
        float *c = C + (size_t)i * N;
        for (int j = 0; j < N; j++) c[j] = 0.0f;
        for (int k = 0; k < N; k++) {
            float a = A[(size_t)i * N + k];
            const float *b = B + (size_t)k * N;
            for (int j = 0; j < N; j++) {
                c[j] += a * b[j];
            }
        }
    }
}

// Kernel for the first `rows` rows, then copy those rows of C back. Asynchronous.
static void launch_gpu(const float *dA, const float *dB, float *dC, float *C,
                       int N, int rows, cudaStream_t s) {
    if (rows <= 0) return;
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    matmul_rows_cuda<<<grid, block, 0, s>>>(dA, dB, dC, N, rows);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(C, dC, (size_t)rows * N * sizeof(float),
                               cudaMemcpyDeviceToHost, s));
}

static double sampled_error(const float *A, const float *B, const float *C, int N, int g) {
    double worst = 0.0;
    srand(7);
    for (int s = 0; s < 512; s++) {
        // Half of the samples in the GPU region, half in the CPU region (if any).
        int i;
        if (g > 0 && (s % 2 == 0 || g == N)) i = rand() % g;
        else i = g + rand() % (N - g);
        int j = rand() % N;
        double ref = 0.0;
        for (int k = 0; k < N; k++) ref += (double)A[(size_t)i * N + k] * B[(size_t)k * N + j];
        double e = fabs(ref - C[(size_t)i * N + j]);
        if (e > worst) worst = e;
    }
    return worst;
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 2048;
    if (argc > 2 || N < 16 || N > 46340) {
        fprintf(stderr, "Usage: %s [N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    size_t count = (size_t)N * N, bytes = count * sizeof(float);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    printf("operation=hybrid N=%d device=%s cpu_threads=%d\n", N, prop.name, threads);

    // Host buffers are pinned so the GPU's result rows can come back asynchronously.
    // A and B are copied to the device once, before timing (as in matmul.cu).
    // The GPU part = kernel + copy of its rows of C back to the host.
    // The CPU writes only rows [g, N) of the host C, which the copy never touches.
    float *A, *B, *C, *dA, *dB, *dC;
    CUDA_CHECK(cudaMallocHost((void **)&A, bytes));
    CUDA_CHECK(cudaMallocHost((void **)&B, bytes));
    CUDA_CHECK(cudaMallocHost((void **)&C, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dA, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dB, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dC, bytes));
    srand(1);
    for (size_t i = 0; i < count; i++) {
        A[i] = (float)rand() / RAND_MAX - 0.5f;
        B[i] = (float)rand() / RAND_MAX - 0.5f;
    }
    CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    // CPU share of rows, in 1/64 units: 0, 1/64, 2/64, 4/64, 8/64, 16/64.
    int shares[] = {0, 1, 2, 4, 8, 16};
    for (int k = 0; k < 6; k++) {
        int cpu_rows = (int)((long)N * shares[k] / 64);
        cpu_rows -= cpu_rows % TILE;            // keep the GPU part tile-aligned
        int g = N - cpu_rows;

        for (int run = -1; run < REPEATS; run++) {
            // (1) GPU alone and CPU alone, back to back = serial reference.
            memset(C, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            double t0 = now_ms();
            CUDA_CHECK(cudaEventRecord(e0, s));
            launch_gpu(dA, dB, dC, C, N, g, s);
            CUDA_CHECK(cudaEventRecord(e1, s));
            CUDA_CHECK(cudaEventSynchronize(e1));
            double t1 = now_ms();
            cpu_matmul_rows(A, B, C, N, g, N);
            double t2 = now_ms();
            float gpu_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, e0, e1));
            double serial_ms = t2 - t0;
            double cpu_ms = t2 - t1;

            // (2) Concurrent: launch GPU, compute CPU rows, then wait.
            memset(C, 0, bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            double c0 = now_ms();
            launch_gpu(dA, dB, dC, C, N, g, s);
            double c1 = now_ms();
            cpu_matmul_rows(A, B, C, N, g, N);
            double c2 = now_ms();
            CUDA_CHECK(cudaStreamSynchronize(s));
            double c3 = now_ms();
            double conc_ms = c3 - c0;
            double cpu_conc_ms = c2 - c1;

            if (run >= 0) {
                double err = sampled_error(A, B, C, N, g);
                double flop_g = 2.0 * g * (double)N * N;
                double flop_c = 2.0 * cpu_rows * (double)N * N;
                printf("RESULT exp=hybrid n=%d cpu_rows=%d cpu_fraction=%.5f cpu_threads=%d | "
                       "run=%d ms=%.6f serial_ms=%.6f gpu_ms=%.6f cpu_ms=%.6f "
                       "cpu_ms_concurrent=%.6f gpu_gflops=%.3f cpu_gflops=%.3f "
                       "total_gflops=%.3f max_abs_err=%.3e\n",
                       N, cpu_rows, (double)cpu_rows / N, threads, run + 1, conc_ms, serial_ms,
                       gpu_ms, cpu_ms, cpu_conc_ms,
                       g ? flop_g / (gpu_ms * 1e6) : 0.0,
                       cpu_rows ? flop_c / (cpu_ms * 1e6) : 0.0,
                       2.0 * (double)N * N * N / (conc_ms * 1e6), err);
            }
        }
    }

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFreeHost(A));
    CUDA_CHECK(cudaFreeHost(B));
    CUDA_CHECK(cudaFreeHost(C));
    return EXIT_SUCCESS;
}
