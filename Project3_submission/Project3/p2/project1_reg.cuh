#pragma once
// Extracted from jetson_matops_final.zip / jetson_matops/src/matmul.cuh.
// Original global/shared loads, register blocking, and DB scheduling.
// The final store accepts optional bias and ReLU for a dense FNN layer.
template <typename T, int BM, int BN, int BK, int NT, int A_LD, int B_LD>
__device__ __forceinline__ void mm_load_global(const T* __restrict__ A, const T* __restrict__ B,
                                               T (&la)[A_LD], T (&lb)[B_LD], int tid, int row0,
                                               int col0, int kt, int M, int N, int K) {
#pragma unroll
  for (int u = 0; u < A_LD; u++) {
    int e = tid + u * NT, m = e / BK, kk = e % BK;
    int gr = row0 + m, gk = kt + kk;
    la[u] = (gr < M && gk < K) ? A[(size_t)gr * K + gk] : T(0);
  }
#pragma unroll
  for (int u = 0; u < B_LD; u++) {
    int e = tid + u * NT, kk = e / BN, cc = e % BN;
    int gk = kt + kk, gc = col0 + cc;
    lb[u] = (gk < K && gc < N) ? B[(size_t)gk * N + gc] : T(0);
  }
}
template <typename T, int BM, int BN, int BK, int NT, int A_LD, int B_LD, int PAD>
__device__ __forceinline__ void mm_store_shared(T (*As)[BM + PAD], T (*Bs)[BN], const T (&la)[A_LD],
                                                const T (&lb)[B_LD], int tid) {
#pragma unroll
  for (int u = 0; u < A_LD; u++) {
    int e = tid + u * NT;
    As[e % BK][e / BK] = la[u];  // transposed store: As[k][m]
  }
#pragma unroll
  for (int u = 0; u < B_LD; u++) {
    int e = tid + u * NT;
    Bs[e / BN][e % BN] = lb[u];
  }
}
template <typename T, int BM, int BN, int BK, int TM, int TN, int PAD>
__device__ __forceinline__ void mm_compute(T (*As)[BM + PAD], T (*Bs)[BN],
                                           T (&acc)[TM][TN], int tr, int tc) {
#pragma unroll
  for (int k = 0; k < BK; k++) {
    T ra[TM], rb[TN];
#pragma unroll
    for (int i = 0; i < TM; i++) ra[i] = As[k][tr + i * (BM / TM)];
#pragma unroll
    for (int j = 0; j < TN; j++) rb[j] = Bs[k][tc + j * (BN / TN)];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
      for (int j = 0; j < TN; j++) acc[i][j] += ra[i] * rb[j];
  }
}

// MM_MIN_BLOCKS = minimum resident blocks per SM requested from the compiler. It caps the
// registers per thread at 65536 / (256 * MM_MIN_BLOCKS): 1 -> 255, 2 -> 128, 4 -> 64.
// (-maxrregcount is ignored for kernels that carry __launch_bounds__.)
#ifndef MM_MIN_BLOCKS
#define MM_MIN_BLOCKS 1
#endif
template <typename T, int BM, int BN, int BK, int TM, int TN, bool DB>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MM_MIN_BLOCKS)
k_mm_reg(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C, int M, int N, int K, const T* bias, bool relu) {
  constexpr int NT = (BM / TM) * (BN / TN);
  constexpr int A_LD = BM * BK / NT;
  constexpr int B_LD = BK * BN / NT;
  constexpr int PAD = 4;
  constexpr int NBUF = DB ? 2 : 1;
  static_assert(A_LD * NT == BM * BK && B_LD * NT == BK * BN, "tile / thread mismatch");
  __shared__ T As[NBUF][BK][BM + PAD];
  __shared__ T Bs[NBUF][BK][BN];

  const int tid = threadIdx.x;
  const int tr = tid / (BN / TN), tc = tid % (BN / TN);
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
  T acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++) acc[i][j] = T(0);
  T la[A_LD], lb[B_LD];

  if (!DB) {
    for (int kt = 0; kt < K; kt += BK) {
      mm_load_global<T, BM, BN, BK, NT, A_LD, B_LD>(A, B, la, lb, tid, row0, col0, kt, M, N, K);
      mm_store_shared<T, BM, BN, BK, NT, A_LD, B_LD, PAD>(As[0], Bs[0], la, lb, tid);
      __syncthreads();
      mm_compute<T, BM, BN, BK, TM, TN, PAD>(As[0], Bs[0], acc, tr, tc);
      __syncthreads();  // two barriers per tile
    }
  } else {
    mm_load_global<T, BM, BN, BK, NT, A_LD, B_LD>(A, B, la, lb, tid, row0, col0, 0, M, N, K);
    mm_store_shared<T, BM, BN, BK, NT, A_LD, B_LD, PAD>(As[0], Bs[0], la, lb, tid);
    __syncthreads();
    int buf = 0;
    for (int kt = 0; kt < K; kt += BK) {
      const bool more = kt + BK < K;
      // issue the DRAM loads of the next tile first; their latency overlaps the FMAs below
      if (more) mm_load_global<T, BM, BN, BK, NT, A_LD, B_LD>(A, B, la, lb, tid, row0, col0, kt + BK, M, N, K);
      mm_compute<T, BM, BN, BK, TM, TN, PAD>(As[buf], Bs[buf], acc, tr, tc);
      if (more) mm_store_shared<T, BM, BN, BK, NT, A_LD, B_LD, PAD>(As[NBUF - 1 - buf], Bs[NBUF - 1 - buf], la, lb, tid);
      __syncthreads();  // one barrier per tile
      buf = NBUF - 1 - buf;
    }
  }
#pragma unroll
  for (int i = 0; i < TM; i++)
#pragma unroll
    for (int j = 0; j < TN; j++) {
      int r = row0 + tr + i * (BM / TM), cidx = col0 + tc + j * (BN / TN);
      if (r < M && cidx < N) {
        T value = acc[i][j];
        if (bias) value += bias[cidx];
        C[(size_t)r * N + cidx] = relu && value < 0 ? T(0) : value;
      }
    }
}

