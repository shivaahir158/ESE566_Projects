// matmul_ilp.cu - latency hiding inside matrix multiplication.
//
// Requirement (c) "Latency hiding" (also (d) shared-memory reuse and (e) unrolling).
// Three kernels compute the same C = A * B (float, row-major, any N):
//
//   tiled16      the report's baseline: 16x16 tile, one output per thread,
//                fully unrolled inner loop (same as matmul.cu -DUNROLL).
//                2 shared loads per FMA, 2 barriers per tile step.
//   reg4x4       64x64 output tile per 256-thread block, BK = 16. Each thread keeps
//                a 4x4 block of C in registers (16 independent accumulators = ILP).
//                8 shared loads per 16 FMAs; each A/B element loaded from global
//                memory is reused 64 times instead of 16.
//   reg4x4_db    reg4x4 plus double buffering: while the block computes on tile t
//                (in shared buffer t%2), each thread already has the global loads for
//                tile t+1 in flight into registers, then stores them to the other
//                buffer. One barrier per tile step instead of two.
//
// For each kernel: registers/thread, theoretical occupancy, time, GFLOP/s,
// and max abs error over 1024 sampled entries vs a double-precision dot product.
//
// Usage: ./matmul_ilp [N ...]     default: 1024 2048 4096

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#ifndef REPEATS
#define REPEATS 3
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

// ---------------------------------------------------------------- baseline
#define T16 16
__global__ void tiled16(const float *A, const float *B, float *C, int N) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * T16 + tx, row = blockIdx.y * T16 + ty;
    __shared__ float sA[T16][T16];
    __shared__ float sB[T16][T16];
    float sum = 0.0f;
    for (int t = 0; t < (N + T16 - 1) / T16; t++) {
        int ac = t * T16 + tx, br = t * T16 + ty;
        sA[ty][tx] = (row < N && ac < N) ? A[(size_t)row * N + ac] : 0.0f;
        sB[ty][tx] = (br < N && col < N) ? B[(size_t)br * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T16; k++) sum += sA[ty][k] * sB[k][tx];
        __syncthreads();
    }
    if (row < N && col < N) C[(size_t)row * N + col] = sum;
}

// ---------------------------------------------------------------- register tiling
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
// 256 threads: tx = 0..15 (columns), ty = 0..15 (rows).
// Thread (tx, ty) owns C rows ty + 16*i and columns tx + 16*j, i, j = 0..3.
// Strided ownership keeps shared-memory reads conflict-free and global stores coalesced.

// Each thread loads 4 elements of the 64x16 A tile and 4 of the 16x64 B tile.
__device__ __forceinline__ void load_tiles(const float *A, const float *B, int N,
                                           int row0, int col0, int k0, int tid,
                                           float ra[4], float rb[4]) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int e = tid + 256 * i;
        int ar = e / BK, ac = e % BK;                 // A tile: 64 rows x 16 cols
        int gr = row0 + ar, gc = k0 + ac;
        ra[i] = (gr < N && gc < N) ? A[(size_t)gr * N + gc] : 0.0f;
        int br = e / BN, bc = e % BN;                 // B tile: 16 rows x 64 cols
        int hr = k0 + br, hc = col0 + bc;
        rb[i] = (hr < N && hc < N) ? B[(size_t)hr * N + hc] : 0.0f;
    }
}

__device__ __forceinline__ void store_tiles(float (*sA)[BM + 1], float (*sB)[BN], int tid,
                                            const float ra[4], const float rb[4]) {
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int e = tid + 256 * i;
        sA[e % BK][e / BK] = ra[i];                   // stored transposed: sA[k][m]
        sB[e / BN][e % BN] = rb[i];
    }
}

__device__ __forceinline__ void compute_tile(const float (*sA)[BM + 1], const float (*sB)[BN],
                                             int tx, int ty, float acc[TM][TN]) {
    #pragma unroll
    for (int k = 0; k < BK; k++) {
        float a[TM], b[TN];
        #pragma unroll
        for (int i = 0; i < TM; i++) a[i] = sA[k][ty + 16 * i];
        #pragma unroll
        for (int j = 0; j < TN; j++) b[j] = sB[k][tx + 16 * j];
        #pragma unroll
        for (int i = 0; i < TM; i++)
            #pragma unroll
            for (int j = 0; j < TN; j++) acc[i][j] += a[i] * b[j];
    }
}

__device__ __forceinline__ void write_c(float *C, int N, int row0, int col0, int tx, int ty,
                                        const float acc[TM][TN]) {
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int r = row0 + ty + 16 * i;
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int c = col0 + tx + 16 * j;
            if (r < N && c < N) C[(size_t)r * N + c] = acc[i][j];
        }
    }
}

__global__ void __launch_bounds__(256) reg4x4(const float *A, const float *B, float *C, int N) {
    __shared__ float sA[BK][BM + 1];   // +1 column avoids bank conflicts on the transposed store
    __shared__ float sB[BK][BN];
    int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TM][TN] = {{0.0f}};
    float ra[4], rb[4];
    for (int k0 = 0; k0 < N; k0 += BK) {
        load_tiles(A, B, N, row0, col0, k0, tid, ra, rb);
        store_tiles(sA, sB, tid, ra, rb);
        __syncthreads();
        compute_tile(sA, sB, tx, ty, acc);
        __syncthreads();
    }
    write_c(C, N, row0, col0, tx, ty, acc);
}

__global__ void __launch_bounds__(256) reg4x4_db(const float *A, const float *B, float *C, int N) {
    __shared__ float sA[2][BK][BM + 1];
    __shared__ float sB[2][BK][BN];
    int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TM][TN] = {{0.0f}};
    float ra[4], rb[4];
    int steps = (N + BK - 1) / BK;

    load_tiles(A, B, N, row0, col0, 0, tid, ra, rb);
    store_tiles(sA[0], sB[0], tid, ra, rb);
    __syncthreads();
    for (int t = 0; t < steps; t++) {
        int cur = t & 1;
        // Issue global loads for the next tile now; they complete during compute.
        if (t + 1 < steps) load_tiles(A, B, N, row0, col0, (t + 1) * BK, tid, ra, rb);
        compute_tile(sA[cur], sB[cur], tx, ty, acc);
        // The other buffer was last read in step t-1, which ended with a barrier.
        if (t + 1 < steps) store_tiles(sA[cur ^ 1], sB[cur ^ 1], tid, ra, rb);
        __syncthreads();
    }
    write_c(C, N, row0, col0, tx, ty, acc);
}

// ---------------------------------------------------------------- host
static double sampled_err(const float *A, const float *B, const float *C, int N) {
    double worst = 0.0;
    srand(11);
    for (int s = 0; s < 1024; s++) {
        int i = rand() % N, j = rand() % N;
        if (s == 0) { i = N - 1; j = N - 1; }      // always test the ragged corner
        double ref = 0.0;
        for (int k = 0; k < N; k++) ref += (double)A[(size_t)i * N + k] * B[(size_t)k * N + j];
        double e = fabs(ref - C[(size_t)i * N + j]);
        if (e > worst) worst = e;
    }
    return worst;
}

int main(int argc, char **argv) {
    int sizes[16], nsizes = 0;
    if (argc == 1) { sizes[0] = 1024; sizes[1] = 2048; sizes[2] = 4096; nsizes = 3; }
    for (int a = 1; a < argc && nsizes < 16; a++) {
        sizes[nsizes] = atoi(argv[a]);
        if (sizes[nsizes] < 1 || sizes[nsizes] > 46340) {
            fprintf(stderr, "Usage: %s [N ...]\n", argv[0]);
            return EXIT_FAILURE;
        }
        nsizes++;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("operation=matmul_ilp device=%s SMs=%d\n", prop.name, prop.multiProcessorCount);

    const char *names[3] = {"tiled16", "reg4x4", "reg4x4_db"};
    const void *funcs[3] = {(const void *)tiled16, (const void *)reg4x4, (const void *)reg4x4_db};
    int regs[3], occ_blocks[3], threads_per_block[3] = {256, 256, 256};
    size_t smem[3];
    for (int k = 0; k < 3; k++) {
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, funcs[k]));
        regs[k] = attr.numRegs;
        smem[k] = attr.sharedSizeBytes;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blocks[k], funcs[k],
                                                                 threads_per_block[k], 0));
    }

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int si = 0; si < nsizes; si++) {
        int N = sizes[si];
        size_t count = (size_t)N * N, bytes = count * sizeof(float);
        float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes), *C = (float *)malloc(bytes);
        if (!A || !B || !C) { fprintf(stderr, "Host allocation failed.\n"); return EXIT_FAILURE; }
        srand(1);
        for (size_t i = 0; i < count; i++) {
            A[i] = (float)rand() / RAND_MAX - 0.5f;
            B[i] = (float)rand() / RAND_MAX - 0.5f;
        }
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc((void **)&dA, bytes));
        CUDA_CHECK(cudaMalloc((void **)&dB, bytes));
        CUDA_CHECK(cudaMalloc((void **)&dC, bytes));
        CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

        for (int k = 0; k < 3; k++) {
            for (int run = -1; run < REPEATS; run++) {
                CUDA_CHECK(cudaMemset(dC, 0, bytes));
                CUDA_CHECK(cudaEventRecord(e0));
                if (k == 0) {
                    dim3 g((N + T16 - 1) / T16, (N + T16 - 1) / T16);
                    tiled16<<<g, dim3(T16, T16)>>>(dA, dB, dC, N);
                } else {
                    dim3 g((N + BN - 1) / BN, (N + BM - 1) / BM);
                    if (k == 1) reg4x4<<<g, 256>>>(dA, dB, dC, N);
                    else        reg4x4_db<<<g, 256>>>(dA, dB, dC, N);
                }
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(e1));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                if (run >= 0) {
                    double err = -1.0;
                    if (run == 0) {
                        CUDA_CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
                        err = sampled_err(A, B, C, N);
                    }
                    int warps = occ_blocks[k] * threads_per_block[k] / 32;
                    printf("RESULT exp=matmul_ilp n=%d kernel=%s regs=%d static_smem=%zu "
                           "blocks_per_sm=%d occupancy=%.3f | run=%d ms=%.6f gflops=%.3f "
                           "max_abs_err=%.3e\n",
                           N, names[k], regs[k], smem[k], occ_blocks[k],
                           (double)warps / (prop.maxThreadsPerMultiProcessor / 32),
                           run + 1, ms, 2.0 * N * (double)N * N / (ms * 1e6), err);
                }
            }
        }
        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
        free(A); free(B); free(C);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return EXIT_SUCCESS;
}
