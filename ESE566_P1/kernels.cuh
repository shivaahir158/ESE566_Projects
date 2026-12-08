// This file holds two GPU kernels that more than one program uses: a tiled matrix transpose
// and a tiled matrix multiply. Both copy small blocks of the matrix into fast shared memory first,
// so they read the slow main memory far less often.
#pragma once
#include "common.h"  

template <typename T, int TILE, int BROWS, int PAD>
__global__ void transpose_tiled(const T* __restrict__ in, T* __restrict__ out, int n) {
    __shared__ T tile[TILE][TILE + PAD];       // the tile lives in fast shared memory
    int x = blockIdx.x * TILE + threadIdx.x;   // column this thread reads
    int y = blockIdx.y * TILE + threadIdx.y;   // first row this thread reads
#pragma unroll
    for (int j = 0; j < TILE; j += BROWS)      // each thread copies a few rows of the tile
        if (x < n && (y + j) < n) tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * n + x];
    __syncthreads();                           // wait until the whole tile is loaded
    x = blockIdx.y * TILE + threadIdx.x;       // block indices are swapped here
    y = blockIdx.x * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += BROWS)      // write the tile back out, flipped
        if (x < n && (y + j) < n) out[(size_t)(y + j) * n + x] = tile[threadIdx.x][threadIdx.y + j];
}

template <typename T, int TILE, int BROWS, int PAD>
inline void launch_transpose_tiled(const T* in, T* out, int n, cudaStream_t s = 0) {
    dim3 block(TILE, BROWS);                              // threads per block
    dim3 grid(ceil_div(n, TILE), ceil_div(n, TILE));      // one block per tile
    transpose_tiled<T, TILE, BROWS, PAD><<<grid, block, 0, s>>>(in, out, n);
}

template <typename T, int TILE>
__global__ void mm_tiled(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                         int n) {
    __shared__ T As[TILE][TILE];               // tile of A
    __shared__ T Bs[TILE][TILE + 1];           // tile of B (+1 padding to avoid bank conflicts)
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;    // row of C this thread computes
    const int col = blockIdx.x * TILE + tx;    // column of C this thread computes
    T acc = 0;                                 // running sum for C[row][col]
    for (int k0 = 0; k0 < n; k0 += TILE) {     // walk across A and down B one tile at a time
        T aVal = 0;                            // use 0 if we're past the edge of the matrix
        if (row < n && k0 + tx < n) aVal = A[(size_t)row * n + k0 + tx];
        As[ty][tx] = aVal;
        T bVal = 0;
        if (k0 + ty < n && col < n) bVal = B[(size_t)(k0 + ty) * n + col];
        Bs[ty][tx] = bVal;
        __syncthreads();                       // wait until both tiles are loaded
#pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];   // multiply-add from shared memory
        __syncthreads();                       // wait before the tiles get overwritten
    }
    if (row < n && col < n) C[(size_t)row * n + col] = acc;   // save the result
}

template <typename T, int TILE>
inline void launch_mm_tiled(const T* A, const T* B, T* C, int n, cudaStream_t s = 0) {
    dim3 block(TILE, TILE);                               // one thread per output element in the tile
    dim3 grid(ceil_div(n, TILE), ceil_div(n, TILE));      // enough blocks to cover all of C
    mm_tiled<T, TILE><<<grid, block, 0, s>>>(A, B, C, n);
}