// Allocate/touch the buffers used by each float32 program, without solving.
// This is a footprint probe, not a correctness test or exact application replay.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef THREADS
#define THREADS 256
#endif
#ifndef BLOCKS
#define BLOCKS 0
#endif
#ifdef USE_DOUBLE
#error memory_probe models float32 buffers only
#endif

__global__ void touch_device(uint32_t *data, size_t count, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t step = (size_t)blockDim.x * gridDim.x;
    for (; i < count; i += step) {
        uint32_t x = (uint32_t)i + seed;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        data[i] = x ^ (x >> 16);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc != 3) {
        fprintf(stderr, "Usage: %s {matmul|add|transpose|trace|inverse|eigen} N\n", argv[0]);
        return 2;
    }
    char *end = NULL;
    long n = strtol(argv[2], &end, 10);
    if (end == argv[2] || *end != '\0' || n < 1 || n > 46340 || THREADS < 1 || BLOCKS < 0) {
        fprintf(stderr, "Invalid N/THREADS/BLOCKS\n");
        return 2;
    }
    size_t matrix = (size_t)n * n * sizeof(float);
    size_t hs[6] = {0}, ds[6] = {0};
    void *host[6] = {NULL}, *device[6] = {NULL};
    int nh = 0, nd = 0;
    if (!strcmp(argv[1], "matmul") || !strcmp(argv[1], "add")) {
        nh = nd = 3;
        for (int i = 0; i < 3; i++) hs[i] = ds[i] = matrix;
    } else if (!strcmp(argv[1], "transpose")) {
        nh = nd = 2;
        hs[0] = hs[1] = ds[0] = ds[1] = matrix;
    } else if (!strcmp(argv[1], "inverse")) {
        nh = 2; nd = 6;
        hs[0] = hs[1] = ds[0] = ds[1] = matrix;
        ds[2] = (size_t)n * sizeof(float);
        ds[3] = sizeof(float); ds[4] = ds[5] = sizeof(int);
    } else if (!strcmp(argv[1], "eigen")) {
        nh = 3; nd = 4;
        hs[0] = hs[2] = ds[0] = ds[1] = matrix;
        hs[1] = ds[2] = ds[3] = (size_t)n * sizeof(float);
    } else if (!strcmp(argv[1], "trace")) {
        nh = 2; nd = 4;
        size_t blocks = ((size_t)n + THREADS - 1) / THREADS;
        if (blocks > 65535) blocks = 65535;
        if (BLOCKS > 0) blocks = BLOCKS;
        hs[0] = ds[0] = matrix;
        hs[1] = ds[1] = sizeof(float);
        ds[2] = ds[3] = blocks * sizeof(float);
    } else {
        fprintf(stderr, "Unknown operation\n");
        return 2;
    }
    size_t total = 0;
    for (int i = 0; i < nh; i++) total += hs[i];
    for (int i = 0; i < nd; i++) total += ds[i];
    printf("operation=%s N=%ld buffer_bytes=%zu precision=float32\n", argv[1], n, total);

    cudaError_t err = cudaFree(0);  // Initialize the CUDA context first.
    if (err != cudaSuccess) {
        printf("probe_status=CUDA_ERROR stage=context message=%s\n", cudaGetErrorString(err));
        return 4;
    }
    for (int i = 0; i < nh; i++) {
        printf("stage=host_allocate buffer=%d bytes=%zu\n", i, hs[i]);
        host[i] = malloc(hs[i]);
        if (!host[i]) {
            printf("probe_status=HOST_ALLOCATION_FAILED\n");
            return 3;
        }
        // Write every word so malloc overcommit alone cannot look like success.
        // Mixed data avoids the misleadingly high compressibility of all zeros.
        volatile uint32_t *p = (volatile uint32_t *)host[i];
        for (size_t j = 0; j < hs[i] / sizeof(uint32_t); j++) {
            uint32_t x = (uint32_t)j + (uint32_t)(i + 1) * 0x9e3779b9u;
            x ^= x >> 16; x *= 0x7feb352du;
            x ^= x >> 15; x *= 0x846ca68bu;
            p[j] = x ^ (x >> 16);
        }
    }
    for (int i = 0; i < nd; i++) {
        printf("stage=device_allocate buffer=%d bytes=%zu\n", i, ds[i]);
        err = cudaMalloc(&device[i], ds[i]);
        if (err != cudaSuccess) {
            printf("probe_status=%s stage=allocate message=%s\n",
                err == cudaErrorMemoryAllocation ? "CUDA_ALLOCATION_FAILED" : "CUDA_ERROR",
                cudaGetErrorString(err));
            return err == cudaErrorMemoryAllocation ? 3 : 4;
        }
        touch_device<<<256, 256>>>((uint32_t *)device[i], ds[i] / sizeof(uint32_t), (uint32_t)(i + 19));
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            printf("probe_status=CUDA_ERROR stage=touch message=%s\n", cudaGetErrorString(err));
            return 4;
        }
    }
    // Revisit host pages with all device allocations still live.
    uint32_t checksum = 0;
    for (int i = 0; i < nh; i++) {
        volatile uint32_t *p = (volatile uint32_t *)host[i];
        for (size_t j = 0; j < hs[i] / sizeof(uint32_t); j += 1024) checksum ^= p[j];
    }
    printf("probe_status=MEMORY_OK checksum=%u\n", checksum);
    for (int i = 0; i < nd; i++) cudaFree(device[i]);
    for (int i = 0; i < nh; i++) free(host[i]);
    return 0;
}
