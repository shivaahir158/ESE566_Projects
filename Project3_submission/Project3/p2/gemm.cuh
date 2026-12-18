#pragma once
#include <cuda_runtime.h>
#include "project1_reg.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>

inline void checked(cudaError_t e, const char* expr, int line) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(expr) + " (line " +
        std::to_string(line) + "): " + cudaGetErrorString(e));
}
#define CU(expr) checked((expr), #expr, __LINE__)
inline int ceildiv(int n, int d) { return (n + d - 1) / d; }

// Row-major OP(A)[M,K] * OP(B)[K,N]. TA/TB refer to physical input storage.
// Bias and ReLU can share the final store of the forward multiplication.
template<bool trans>
__device__ inline float element(const float* a, int i, int j, int rows, int cols) {
    return trans ? a[j * rows + i] : a[i * cols + j];
}
__device__ inline float finish(float x, int col, const float* bias, bool relu) {
    if (bias) x += bias[col];
    return relu ? fmaxf(x, 0.0f) : x;
}
template<bool TA, bool TB>
__global__ void plain(const float* a, const float* b, float* c, int m, int n, int k,
                      const float* bias, bool relu) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m*n; i += gridDim.x * blockDim.x) {
        int row = i / n, col = i % n;
        float v = 0;
        for (int j = 0; j < k; ++j)
            v += element<TA>(a,row,j,m,k) * element<TB>(b,j,col,k,n);
        c[i] = finish(v,col,bias,relu);
    }
}

template<int T, int R, bool unroll, bool TA, bool TB>
__global__ void tiled(const float* a, const float* b, float* c, int m, int n, int k,
                      const float* bias, bool relu) {
    __shared__ float left[R*T][T], right[T][T];
    int x = threadIdx.x, y = threadIdx.y;
    int nx = (n+T-1)/T, ny = (m+R*T-1)/(R*T);
    for (int tile = blockIdx.x; tile < nx*ny; tile += gridDim.x) {
        int row = (tile/nx)*R*T + y, col = (tile%nx)*T + x;
        float sums[R] = {};
        for (int j = 0; j < k; j += T) {
            #pragma unroll
            for (int r=0; r<R; ++r) {
                int i = row + r*T;
                left[y+r*T][x] = (i<m && j+x<k) ? element<TA>(a,i,j+x,m,k) : 0;
            }
            right[y][x] = (j+y<k && col<n) ? element<TB>(b,j+y,col,k,n) : 0;
            __syncthreads();
            if (unroll) {
                #pragma unroll
                for (int p=0; p<T; ++p) {
                    #pragma unroll
                    for (int r=0; r<R; ++r) sums[r] += left[y+r*T][p] * right[p][x];
                }
            } else {
                #pragma unroll 1
                for (int p=0; p<T; ++p) {
                    #pragma unroll
                    for (int r=0; r<R; ++r) sums[r] += left[y+r*T][p] * right[p][x];
                }
            }
            __syncthreads(); // All lanes finish reading before the next tile overwrites shared storage.
        }
        #pragma unroll
        for (int r=0; r<R; ++r) if (row+r*T < m && col < n)
            c[(row+r*T)*n+col] = finish(sums[r],col,bias,relu);
    }
}

enum class Kernel { project1, project1_db, naive, t8, t16, t32, loop16, reg2 };
inline Kernel kernel_id(const std::string& s) {
    if (s=="project1") return Kernel::project1;
    if (s=="project1_db") return Kernel::project1_db;
    if (s=="naive") return Kernel::naive;
    if (s=="t8") return Kernel::t8;
    if (s=="t16") return Kernel::t16;
    if (s=="t32") return Kernel::t32;
    if (s=="loop16") return Kernel::loop16;
    if (s=="reg2") return Kernel::reg2;
    throw std::runtime_error("unknown GEMM variant: " + s);
}
struct Launch { dim3 block; int grid; const void* func; dim3 launch_grid; };
template<bool TA=false, bool TB=false>
Launch geometry(Kernel v,int m,int n,int cap) {
    Launch s{};
    if (v==Kernel::project1 || v==Kernel::project1_db) {
        if (!TA && !TB) {
            if (cap) throw std::runtime_error("Project 1 kernel requires GRID_CAP=0");
            s.func=v==Kernel::project1 ? (const void*)k_mm_reg<float,64,64,16,4,4,false>
                                      : (const void*)k_mm_reg<float,64,64,16,4,4,true>;
            s.block=dim3(256);
            s.launch_grid=dim3(ceildiv(n,64),ceildiv(m,64));
            s.grid=s.launch_grid.x*s.launch_grid.y;
            return s;
        }
        v=Kernel::t16; // transpose-aware path for the three backprop products
    }
    int t=16, r=1;
    switch(v) {
    case Kernel::project1: case Kernel::project1_db: break;
    case Kernel::naive:
        s.block=dim3(256); s.func=(const void*)plain<TA,TB>; s.grid=ceildiv(m*n,256); break;
    case Kernel::t8: t=8; s.func=(const void*)tiled<8,1,true,TA,TB>; break;
    case Kernel::t16: s.func=(const void*)tiled<16,1,true,TA,TB>; break;
    case Kernel::t32: t=32; s.func=(const void*)tiled<32,1,true,TA,TB>; break;
    case Kernel::loop16: s.func=(const void*)tiled<16,1,false,TA,TB>; break;
    case Kernel::reg2: r=2; s.func=(const void*)tiled<16,2,true,TA,TB>; break;
    }
    if (v!=Kernel::naive) { s.block=dim3(t,t); s.grid=ceildiv(m,t*r)*ceildiv(n,t); }
    if (cap) s.grid=std::min(s.grid,cap);
    s.launch_grid=dim3(s.grid);
    return s;
}
template<bool TA=false, bool TB=false>
void gemm(Kernel v,const float* a,const float* b,float* c,int m,int n,int k,
          const float* bias=nullptr,bool relu=false,int cap=0) {
    auto cfg=geometry<TA,TB>(v,m,n,cap);
    void* args[]={&a,&b,&c,&m,&n,&k,&bias,&relu};
    CU(cudaLaunchKernel(cfg.func,cfg.launch_grid,cfg.block,args,0,nullptr));
}

