// latency.cu - latency hiding by thread-level and instruction-level parallelism.
//
// Requirement (c) "Latency hiding".
// A global-memory load takes hundreds of cycles. An SM hides that latency by
// switching to other warps (thread-level parallelism, TLP: needs occupancy) or by
// having several independent loads in flight per thread (instruction-level
// parallelism, ILP). This program changes only those two things on the SAME
// streaming operation, C = A + B over an N x N matrix (default N=4096, 64 MiB each):
//
//   resident blocks per SM  1..max, forced by requesting unused dynamic shared memory.
//                           The kernel does not use that memory; it only limits how
//                           many blocks fit on one SM. The occupancy API reports the
//                           resulting resident warps per SM.
//   ILP = 1, 2, 4, 8        each thread issues ILP independent loads of A and B
//                           before doing any additions/stores.
//
// Time is the CUDA-event kernel time. Bandwidth = 3 * N^2 * 4 bytes / time.
// Output is compared element by element with A + B.
//
// Usage: ./latency [N]

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#ifndef REPEATS
#define REPEATS 5
#endif

#define BLOCK 256

#define CUDA_CHECK(call)                                        \
    do {                                                        \
        cudaError_t err = (call);                                \
        if (err != cudaSuccess) {                               \
            fprintf(stderr, "CUDA error at line %d: %s\n",       \
                    __LINE__, cudaGetErrorString(err));          \
            exit(EXIT_FAILURE);                                 \
        }                                                       \
    } while (0)

// Grid-stride loop; each iteration handles ILP elements spaced one grid apart.
// All ILP loads are issued before the first use, so they are in flight together.
template <int ILP>
__global__ void add_ilp(const float *__restrict__ A, const float *__restrict__ B,
                        float *__restrict__ C, size_t count) {
    extern __shared__ float unused[];   // only reserves space to limit occupancy
    (void)unused;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (ILP - 1) * stride < count; i += ILP * stride) {
        float a[ILP], b[ILP];
        #pragma unroll
        for (int k = 0; k < ILP; k++) {
            a[k] = A[i + k * stride];
            b[k] = B[i + k * stride];
        }
        #pragma unroll
        for (int k = 0; k < ILP; k++) {
            C[i + k * stride] = a[k] + b[k];
        }
    }
    for (; i < count; i += stride) {    // remainder
        C[i] = A[i] + B[i];
    }
}

template <int ILP>
static void sweep(const float *dA, const float *dB, float *dC, const float *A,
                  const float *B, float *C, size_t count, int N, const cudaDeviceProp &prop) {
    CUDA_CHECK(cudaFuncSetAttribute(add_ilp<ILP>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)prop.sharedMemPerBlockOptin));
    // Keep the shared-memory/L1 split fixed for every configuration (maximum shared),
    // so the sweep changes occupancy without also changing the L1 cache size.
    CUDA_CHECK(cudaFuncSetAttribute(add_ilp<ILP>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, add_ilp<ILP>));
    int max_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, add_ilp<ILP>, BLOCK, 0));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    for (int target = 1; target <= max_blocks; target++) {
        // Find the largest dynamic shared memory that still allows `target` blocks/SM.
        size_t smem = 0;
        if (target < max_blocks) {
            smem = prop.sharedMemPerMultiprocessor / target;
            if (smem > prop.sharedMemPerBlockOptin) smem = prop.sharedMemPerBlockOptin;
            int got = 0;
            for (;;) {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&got, add_ilp<ILP>, BLOCK, smem));
                if (got >= target || smem < 256) break;
                smem -= 256;
            }
            if (got != target) continue;   // this target cannot be produced exactly
        }
        int resident = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, add_ilp<ILP>, BLOCK, smem));
        int warps = resident * BLOCK / 32;
        int max_warps = prop.maxThreadsPerMultiProcessor / 32;
        int grid = prop.multiProcessorCount * resident * 4;

        for (int run = -1; run < REPEATS; run++) {
            CUDA_CHECK(cudaMemset(dC, 0, count * sizeof(float)));
            CUDA_CHECK(cudaEventRecord(e0));
            add_ilp<ILP><<<grid, BLOCK, smem>>>(dA, dB, dC, count);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            if (run >= 0) {
                size_t bad = 0;
                if (run == 0) {
                    CUDA_CHECK(cudaMemcpy(C, dC, count * sizeof(float), cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < count; i++) bad += (C[i] != A[i] + B[i]);
                }
                printf("RESULT exp=latency n=%d ilp=%d blocks_per_sm=%d warps_per_sm=%d "
                       "occupancy=%.3f dyn_smem=%zu regs=%d | run=%d ms=%.6f gbps=%.3f "
                       "mismatches=%zu\n",
                       N, ILP, resident, warps, (double)warps / max_warps, smem, attr.numRegs,
                       run + 1, ms, 3.0 * count * sizeof(float) / (ms * 1e6), bad);
            }
        }
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
}

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 4096;
    if (argc > 2 || N < 1 || N > 46340) {
        fprintf(stderr, "Usage: %s [N]\n", argv[0]);
        return EXIT_FAILURE;
    }
    size_t count = (size_t)N * N, bytes = count * sizeof(float);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("operation=latency N=%d device=%s SMs=%d maxThreadsPerSM=%d smemPerSM=%zu "
           "smemPerBlockOptin=%zu memoryBusWidth=%d\n",
           N, prop.name, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor,
           prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin, prop.memoryBusWidth);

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

    sweep<1>(dA, dB, dC, A, B, C, count, N, prop);
    sweep<2>(dA, dB, dC, A, B, C, count, N, prop);
    sweep<4>(dA, dB, dC, A, B, C, count, N, prop);
    sweep<8>(dA, dB, dC, A, B, C, count, N, prop);

    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    free(A); free(B); free(C);
    return EXIT_SUCCESS;
}
