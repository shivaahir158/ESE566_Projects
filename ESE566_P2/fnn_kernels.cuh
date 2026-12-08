#pragma once
#include "common.h"
#include <cuda_fp16.h>

// activation functions
enum { ACT_NONE = 0, ACT_RELU = 1, ACT_SIGMOID = 2, ACT_TANH = 3 };

// exp and divide: FAST = true uses the special function units (SFU), which are faster but a tiny bit less exact
template <bool FAST> __device__ inline float expT(float x) {
    if (FAST) return __expf(x);
    return expf(x);
}
template <bool FAST> __device__ inline double expT(double x) { return exp(x); }   // doubles have no SFU version
template <bool FAST> __device__ inline __half expT(__half x) { return __float2half(expT<FAST>(__half2float(x))); }

template <bool FAST> __device__ inline float divT(float a, float b) {
    if (FAST) return __fdividef(a, b);
    return a / b;
}
template <bool FAST> __device__ inline double divT(double a, double b) { return a / b; }
template <bool FAST> __device__ inline __half divT(__half a, __half b) { return __float2half(divT<FAST>(__half2float(a), __half2float(b))); }

__device__ inline float  logT(float x)  { return logf(x); }
__device__ inline double logT(double x) { return log(x); }

// the activation function f(z)
template <typename T, int ACT, bool FAST>
__device__ inline T activate(T z) {
    if (ACT == ACT_RELU) {
        if (z > (T)0) return z;
        return (T)0;
    }
    if (ACT == ACT_SIGMOID) {
        return divT<FAST>((T)1, (T)1 + expT<FAST>(-z));
    }
    if (ACT == ACT_TANH) {
        // tanh(z) = 2 * sigmoid(2z) - 1
        T s = divT<FAST>((T)1, (T)1 + expT<FAST>((T)-2 * z));
        return (T)2 * s - (T)1;
    }
    return z;
}

// the derivative f'(z), written using the layer output a = f(z) so z doesn't have to be stored
template <typename T, int ACT>
__device__ inline T act_deriv(T a) {
    if (ACT == ACT_RELU) return (T)(a > (T)0);   // 1 or 0, without an if
    if (ACT == ACT_SIGMOID) return a * ((T)1 - a);
    if (ACT == ACT_TANH) return (T)1 - a * a;
    return (T)1;
}

// what the GEMM does to each result right before storing it
// forward pass: add the bias and apply the activation
// backward pass (DERIV = true): multiply by f'(a)
template <typename T, int ACT, bool FAST, bool DERIV>
__device__ inline T epilogue(T v, const T* bias, const T* aux, int r, int c, int N) {
    if (DERIV) return v * act_deriv<T, ACT>(aux[(size_t)r * N + c]);
    if (bias) v += bias[c];
    return activate<T, ACT, FAST>(v);
}

// All three GEMMs compute C (M x N) = A (M x K) * B (K x N).
// TA = true means A is stored transposed (K x M) and we use A^T. Same for B with TB.
// That way the backward pass never has to make a transposed copy of a matrix.

// naive GEMM: one thread per element of C, everything read straight from global memory
template <typename T, bool TA, bool TB, int ACT, bool FAST, bool DERIV>
__global__ void gemm_naive(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                           const T* __restrict__ bias, const T* __restrict__ aux, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    T acc = 0;
    for (int k = 0; k < K; ++k) {
        T a, b;
        if (TA) a = A[(size_t)k * M + row];
        else    a = A[(size_t)row * K + k];
        if (TB) b = B[(size_t)col * K + k];
        else    b = B[(size_t)k * N + col];
        acc += a * b;
    }
    C[(size_t)row * N + col] = epilogue<T, ACT, FAST, DERIV>(acc, bias, aux, row, col, N);
}

// tiled GEMM (Project 1): each block loads a TILE x TILE piece of A and of B into shared memory,
// then every thread uses those pieces for its one element of C
template <typename T, int TILE, bool TA, bool TB, int ACT, bool FAST, bool DERIV>
__global__ void gemm_tiled(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
                           const T* __restrict__ bias, const T* __restrict__ aux, int M, int N, int K) {
    // +1 column of padding so threads reading a column don't all hit the same memory bank
    __shared__ T As[TILE][TILE + 1];
    __shared__ T Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row0 = blockIdx.y * TILE;        // top-left corner of this block's tile of C
    const int col0 = blockIdx.x * TILE;
    const int row = row0 + ty;
    const int col = col0 + tx;

    T acc = 0;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // load the A tile (0 past the edge of the matrix)
        T v = 0;
        if (!TA) {
            if (row < M && k0 + tx < K) v = A[(size_t)row * K + k0 + tx];
            As[ty][tx] = v;
        } else {
            // A is transposed: neighbouring threads still read neighbouring addresses,
            // and the tile is flipped while storing it, like the Project 1 transpose
            int m = row0 + tx;
            int k = k0 + ty;
            if (m < M && k < K) v = A[(size_t)k * M + m];
            As[tx][ty] = v;
        }

        // load the B tile the same way
        v = 0;
        if (!TB) {
            if (k0 + ty < K && col < N) v = B[(size_t)(k0 + ty) * N + col];
            Bs[ty][tx] = v;
        } else {
            int n = col0 + ty;
            int k = k0 + tx;
            if (n < N && k < K) v = B[(size_t)n * K + k];
            Bs[tx][ty] = v;
        }
        __syncthreads();                       // both tiles are loaded

#pragma unroll
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();                       // everyone is done before the tiles get overwritten
    }

    if (row < M && col < N) {
        C[(size_t)row * N + col] = epilogue<T, ACT, FAST, DERIV>(acc, bias, aux, row, col, N);
    }
}

// register-blocked GEMM: like the tiled one, but each thread computes a TM x TN patch of C
// and keeps it in registers, so every value it loads from shared memory gets used many times.
// MINB tells the compiler how many blocks must fit on one SM (it limits the registers to make that work).
template <typename T, int BM, int BN, int BK, int TM, int TN, int MINB, bool TA, bool TB, int ACT,
          bool FAST, bool DERIV>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MINB)
gemm_regblock(const T* __restrict__ A, const T* __restrict__ B, T* __restrict__ C,
              const T* __restrict__ bias, const T* __restrict__ aux, int M, int N, int K) {
    constexpr int TX = BN / TN;                // threads across
    constexpr int TY = BM / TM;                // threads down
    constexpr int NT = TX * TY;                // threads per block

    // tiles stored k-major, +4 padding to avoid bank conflicts
    __shared__ T As[BK][BM + 4];
    __shared__ T Bs[BK][BN + 4];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TX + tx;
    const int row0 = blockIdx.y * BM;          // top-left corner of this block's tile of C
    const int col0 = blockIdx.x * BN;

    // this thread's TM x TN results
    T acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // all threads share the work of loading the A tile
        // the index order is picked so neighbouring threads read neighbouring global addresses
        for (int e = tid; e < BM * BK; e += NT) {
            int m, k;
            if (!TA) { m = e / BK; k = e % BK; }
            else     { m = e % BM; k = e / BM; }
            int gm = row0 + m;
            int gk = k0 + k;
            T v = 0;
            if (gm < M && gk < K) {
                if (!TA) v = A[(size_t)gm * K + gk];
                else     v = A[(size_t)gk * M + gm];
            }
            As[k][m] = v;
        }

        // same for the B tile
        for (int e = tid; e < BK * BN; e += NT) {
            int k, n;
            if (!TB) { k = e / BN; n = e % BN; }
            else     { n = e / BK; k = e % BK; }
            int gk = k0 + k;
            int gn = col0 + n;
            T v = 0;
            if (gk < K && gn < N) {
                if (!TB) v = B[(size_t)gk * N + gn];
                else     v = B[(size_t)gn * K + gk];
            }
            Bs[k][n] = v;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            // copy one column of A and one row of B into registers
            T a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[k][ty + i * TY];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx + j * TX];

            // each a[i] is used TN times and each b[j] TM times
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    // write the patch to C
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = row0 + ty + i * TY;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = col0 + tx + j * TX;
            if (r < M && c < N) {
                C[(size_t)r * N + c] = epilogue<T, ACT, FAST, DERIV>(acc[i][j], bias, aux, r, c, N);
            }
        }
    }
}

// the Project 1 tiled transpose, changed to work for any rows x cols
template <typename T, int TILE, int BROWS, int PAD>
__global__ void transpose_rect(const T* __restrict__ in, T* __restrict__ out, int rows, int cols) {
    __shared__ T tile[TILE][TILE + PAD];

    // read a tile row by row
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += BROWS)
        if (x < cols && y + j < rows) tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * cols + x];
    __syncthreads();

    // write it back with the block position swapped, reading the tile column by column
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += BROWS)
        if (x < rows && y + j < cols) out[(size_t)(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
}

template <typename T>
inline void launch_transpose(const T* in, T* out, int rows, int cols, cudaStream_t s) {
    dim3 block(32, 8);
    dim3 grid(ceil_div(cols, 32), ceil_div(rows, 32));
    transpose_rect<T, 32, 8, 1><<<grid, block, 0, s>>>(in, out, rows, cols);
}

// unfused version of the forward epilogue: Z = f(Z + bias)
template <typename T, int ACT, bool FAST>
__global__ void bias_act(T* Z, const T* __restrict__ bias, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        Z[i] = activate<T, ACT, FAST>(Z[i] + bias[i % cols]);
}

// unfused version of the backward epilogue: dZ = dZ * f'(A)
template <typename T, int ACT>
__global__ void act_backward(T* dZ, const T* __restrict__ A, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dZ[i] *= act_deriv<T, ACT>(A[i]);
}

// ReLU backward written with an if, to compare with the multiply version above
template <typename T>
__global__ void relu_backward_branch(T* dZ, const T* __restrict__ A, size_t n) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (A[i] <= (T)0) dZ[i] = (T)0;        // only some threads in a warp do this store
    }
}

// biggest value across the 32 threads of a warp (every thread gets the answer)
template <typename T>
__device__ inline T warp_max(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        T other = __shfl_xor_sync(0xffffffffu, v, offset);
        if (other > v) v = other;
    }
    return v;
}

// sum across the 32 threads of a warp (every thread gets the answer)
template <typename T>
__device__ inline T warp_sum_all(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

// softmax + cross-entropy loss + gradient + accuracy in one kernel, one warp per row.
// gradient: dZ = (softmax(z) - onehot(label)) * scale. Pass dZ = nullptr to only get loss and accuracy.
template <typename T, bool FAST>
__global__ void softmax_xent_warp(const T* __restrict__ Z, const int* __restrict__ labels, T* dZ,
                                  double* lossSum, int* correct, int B, int C, T scale) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    double myLoss = 0;
    int myCorrect = 0;

    if (row < B) {                             // the whole warp takes the same path
        const T* z = Z + (size_t)row * C;

        // largest score and its class (each lane looks at a few classes, then the warp compares)
        T maxZ = (T)-1e30;
        int best = 0;
        for (int c = lane; c < C; c += 32) {
            if (z[c] > maxZ) { maxZ = z[c]; best = c; }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            T otherMax = __shfl_xor_sync(0xffffffffu, maxZ, offset);
            int otherBest = __shfl_xor_sync(0xffffffffu, best, offset);
            if (otherMax > maxZ || (otherMax == maxZ && otherBest < best)) {
                maxZ = otherMax;
                best = otherBest;
            }
        }

        // sum of exp(z - max), subtracting the max keeps exp from overflowing
        T sum = 0;
        for (int c = lane; c < C; c += 32) sum += expT<FAST>(z[c] - maxZ);
        sum = warp_sum_all(sum);

        const int y = labels[row];
        if (dZ) {
            T inv = divT<FAST>((T)1, sum);
            for (int c = lane; c < C; c += 32) {
                T p = expT<FAST>(z[c] - maxZ) * inv;
                T target = (T)(c == y);
                dZ[(size_t)row * C + c] = (p - target) * scale;
            }
        }
        if (lane == 0) {
            myLoss = (double)(logT(sum) + maxZ - z[y]);   // = -log(softmax[y])
            myCorrect = (int)(best == y);
        }
    }

    // add up the whole block first, then only one atomic per block
    double blockLoss = block_sum(myLoss);
    __syncthreads();
    int blockCorrect = block_sum(myCorrect);
    if (threadIdx.x == 0) {
        atomicAddDbl(lossSum, blockLoss);
        atomicAdd(correct, blockCorrect);
    }
}

// the same work with one thread per row (simpler, used to compare)
template <typename T, bool FAST>
__global__ void softmax_xent_thread(const T* __restrict__ Z, const int* __restrict__ labels, T* dZ,
                                    double* lossSum, int* correct, int B, int C, T scale) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    double myLoss = 0;
    int myCorrect = 0;

    if (row < B) {
        const T* z = Z + (size_t)row * C;
        T maxZ = z[0];
        int best = 0;
        for (int c = 1; c < C; ++c) {
            if (z[c] > maxZ) { maxZ = z[c]; best = c; }
        }

        T sum = 0;
        for (int c = 0; c < C; ++c) sum += expT<FAST>(z[c] - maxZ);

        const int y = labels[row];
        if (dZ) {
            T inv = divT<FAST>((T)1, sum);
            for (int c = 0; c < C; ++c) {
                dZ[(size_t)row * C + c] = (expT<FAST>(z[c] - maxZ) * inv - (T)(c == y)) * scale;
            }
        }
        myLoss = (double)(logT(sum) + maxZ - z[y]);
        myCorrect = (int)(best == y);
    }

    double blockLoss = block_sum(myLoss);
    __syncthreads();
    int blockCorrect = block_sum(myCorrect);
    if (threadIdx.x == 0) {
        atomicAddDbl(lossSum, blockLoss);
        atomicAdd(correct, blockCorrect);
    }
}

// the unfused version is three kernels: softmax, then the gradient, then loss and accuracy

// kernel 1: probabilities P = softmax(Z), one thread per row
template <typename T, bool FAST>
__global__ void softmax_rows(const T* __restrict__ Z, T* __restrict__ P, int B, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B) return;

    const T* z = Z + (size_t)row * C;
    T maxZ = z[0];
    for (int c = 1; c < C; ++c) {
        if (z[c] > maxZ) maxZ = z[c];
    }
    T sum = 0;
    for (int c = 0; c < C; ++c) sum += expT<FAST>(z[c] - maxZ);
    for (int c = 0; c < C; ++c) P[(size_t)row * C + c] = divT<FAST>(expT<FAST>(z[c] - maxZ), sum);
}

// kernel 2: gradient dZ = (P - onehot(label)) * scale
template <typename T>
__global__ void xent_grad(const T* __restrict__ P, const int* __restrict__ labels, T* __restrict__ dZ,
                          int B, int C, T scale) {
    size_t n = (size_t)B * C;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int row = (int)(i / C);
        int c = (int)(i % C);
        dZ[i] = (P[i] - (T)(c == labels[row])) * scale;
    }
}

// kernel 3: loss and number of correct guesses, one atomic per row
template <typename T>
__global__ void xent_loss(const T* __restrict__ P, const int* __restrict__ labels, double* lossSum,
                          int* correct, int B, int C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B) return;

    const T* p = P + (size_t)row * C;
    int best = 0;
    for (int c = 1; c < C; ++c) {
        if (p[c] > p[best]) best = c;
    }
    double pTrue = (double)p[labels[row]];
    if (pTrue < 1e-30) pTrue = 1e-30;          // avoid log(0)
    atomicAddDbl(lossSum, -log(pTrue));
    atomicAdd(correct, (int)(best == labels[row]));
}

// Bias gradient: db[c] = sum of dZ[r][c] over all rows r (a column sum). Five versions to compare.

// version 1: every element does an atomicAdd
template <typename T>
__global__ void colsum_atomic(const T* __restrict__ dZ, T* db, int B, int N) {
    size_t n = (size_t)B * N;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAddT(&db[i % N], dZ[i]);
}

// version 2: one thread per column, it loops down the rows
template <typename T>
__global__ void colsum_thread(const T* __restrict__ dZ, T* db, int B, int N) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;
    T sum = 0;
    for (int r = 0; r < B; ++r) sum += dZ[(size_t)r * N + c];   // neighbouring threads read neighbouring columns
    db[c] = sum;
}

// versions 3 and 4: one block per column, threads go down the rows, then a shared-memory tree
// like in the Project 1 trace. DIVERGENT = true uses the "tid % (2s)" tree, where threads in the
// same warp take different paths. DIVERGENT = false keeps the active threads packed together.
template <typename T, bool DIVERGENT>
__global__ void colsum_tree(const T* __restrict__ dZ, T* db, int B, int N) {
    __shared__ T sh[256];
    const int c = blockIdx.x;
    const int tid = threadIdx.x;

    T sum = 0;
    for (int r = tid; r < B; r += blockDim.x) sum += dZ[(size_t)r * N + c];
    sh[tid] = sum;
    __syncthreads();

    if (DIVERGENT) {
        for (int s = 1; s < (int)blockDim.x; s *= 2) {
            if (tid % (2 * s) == 0) sh[tid] += sh[tid + s];
            __syncthreads();
        }
    } else {
        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (tid < s) sh[tid] += sh[tid + s];
            __syncthreads();
        }
    }
    if (tid == 0) db[c] = sh[0];
}

// version 5 (the one used in training): a block covers 32 columns with 8 rows of threads,
// so every warp reads 32 neighbouring numbers. Then one __syncthreads and warp shuffles finish the sum.
template <typename T>
__global__ void colsum_tiled(const T* __restrict__ dZ, T* db, int B, int N) {
    __shared__ T sh[8][33];
    const int tx = threadIdx.x;                // column inside the block (0-31)
    const int ty = threadIdx.y;                // row of threads (0-7), also the warp number

    // step 1: each thread adds up every 8th row of its column
    const int c = blockIdx.x * 32 + tx;
    T sum = 0;
    if (c < N) {
        for (int r = ty; r < B; r += 8) sum += dZ[(size_t)r * N + c];
    }
    sh[ty][tx] = sum;
    __syncthreads();                           // the only barrier

    // step 2: warp ty adds up columns 4*ty .. 4*ty+3. Each group of 8 lanes takes one column
    // and adds its 8 partial sums with shuffles.
    const int lane = tx;
    const int part = lane % 8;                 // which of the 8 partial sums
    const int localCol = ty * 4 + lane / 8;    // which column inside the block
    T v = sh[part][localCol];
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);

    int col = blockIdx.x * 32 + localCol;
    if (part == 0 && col < N) db[col] = v;
}

// SGD with momentum and weight decay over all the parameters at once (they sit in one buffer).
// hyper[0] = learning rate, hyper[1] = momentum, hyper[2] = weight decay. They are read from GPU memory
// so a recorded CUDA graph still picks up the new learning rate every epoch.
// U = how many independent updates each thread does per loop pass (loop unrolling).
template <typename T, int U>
__global__ void sgd_momentum(T* __restrict__ W, const T* __restrict__ G, T* __restrict__ V, size_t n,
                             const float* __restrict__ hyper) {
    const T lr = (T)hyper[0];
    const T mom = (T)hyper[1];
    const T wd = (T)hyper[2];
    const size_t step = (size_t)gridDim.x * blockDim.x;

    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + (U - 1) * step < n; i += U * step) {
#pragma unroll
        for (int u = 0; u < U; ++u) {
            size_t k = i + u * step;
            T v = mom * V[k] - lr * (G[k] + wd * W[k]);
            V[k] = v;
            W[k] += v;
        }
    }
    // whatever is left over
    for (; i < n; i += step) {
        T v = mom * V[i] - lr * (G[i] + wd * W[i]);
        V[i] = v;
        W[i] += v;
    }
}

// the same update reading 4 floats at a time (16-byte loads)
__global__ void sgd_momentum_vec4(float4* __restrict__ W, const float4* __restrict__ G, float4* __restrict__ V,
                                  size_t n4, const float* __restrict__ hyper) {
    const float lr = hyper[0];
    const float mom = hyper[1];
    const float wd = hyper[2];
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 w = W[i];
        float4 g = G[i];
        float4 v = V[i];
        v.x = mom * v.x - lr * (g.x + wd * w.x);
        v.y = mom * v.y - lr * (g.y + wd * w.y);
        v.z = mom * v.z - lr * (g.z + wd * w.z);
        v.w = mom * v.w - lr * (g.w + wd * w.w);
        w.x += v.x;
        w.y += v.y;
        w.z += v.z;
        w.w += v.w;
        V[i] = v;
        W[i] = w;
    }
}

// Builds one training batch on the GPU: picks the images using the shuffled list perm,
// turns the bytes into normalized numbers, and randomly flips some images left to right.
// The batch number is read from GPU memory, so the same launch works inside a CUDA graph.
// stepPtr = nullptr means "start at perm[0]", which is what evaluation uses.
template <typename T>
__global__ void gather_batch(const uint8_t* __restrict__ X8, const uint8_t* __restrict__ Y8,
                             const int* __restrict__ perm, const int* __restrict__ stepPtr, int B, int D,
                             int hw, int width, const float* __restrict__ mean, const float* __restrict__ invStd,
                             int flip, uint64_t seed, T* __restrict__ X, int* __restrict__ labels) {
    int step = 0;
    if (stepPtr) step = stepPtr[0];
    const int start = step * B;
    const size_t n = (size_t)B * D;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int r = (int)(i / D);                  // row in the batch
        int d = (int)(i % D);                  // number inside the image
        int src = perm[start + r];             // which image goes in this row
        int ch = d / hw;                       // color channel
        int p = d % hw;                        // pixel inside the channel

        // coin flip per image and step: read from the mirrored column
        if (flip && (mix64(seed ^ ((uint64_t)step << 32) ^ (uint64_t)src) & 1)) {
            int y = p / width;
            int x = p % width;
            p = y * width + (width - 1 - x);
        }

        float v = (float)X8[(size_t)src * D + (size_t)ch * hw + p] * (1.0f / 255.0f);
        X[i] = (T)((v - mean[ch]) * invStd[ch]);
        if (d == 0) labels[r] = Y8[src];
    }
}

// moves on to the next batch (a tiny kernel, so it can be part of the CUDA graph)
__global__ void advance_step(int* stepPtr) { stepPtr[0] += 1; }

// for classification: raw bytes to normalized numbers (no shuffling, no flips)
template <typename T>
__global__ void normalize_input(const uint8_t* __restrict__ in, T* __restrict__ out, int B, int D, int hw,
                                const float* __restrict__ mean, const float* __restrict__ invStd) {
    size_t n = (size_t)B * D;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int ch = (int)(i % D) / hw;
        float v = (float)in[i] * (1.0f / 255.0f);
        out[i] = (T)((v - mean[ch]) * invStd[ch]);
    }
}
