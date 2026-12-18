// One process keeps a checkpoint resident across measurement requests.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef HOST_ONLY
#include "p2/network.cuh"
#endif
using Byte = unsigned char;
using Timer = std::chrono::steady_clock;
static double elapsed(Timer::time_point start) {
    return std::chrono::duration<double,std::micro>(Timer::now()-start).count();
}
template<class T> void get(std::ifstream& f,T* p,size_t n) {
    if(!f.read(reinterpret_cast<char*>(p),sizeof(T)*n)) throw std::runtime_error("short input file");
}
static int header(std::ifstream& f,const char* magic,int limit) {
    char m[4]; int n; get(f,m,4); get(f,&n,1);
    if(std::memcmp(m,magic,4)||n<=0||n>limit) throw std::runtime_error("bad input header");
    return n;
}
template<class T> void host_layer(const T* x,const float* w,const float* bias,float* y,
                                  int rows,int k,int n,bool first) {
    for(int r=0;r<rows;++r) {
        float* z=y+r*n;
        std::copy(bias,bias+n,z);
        for(int i=0;i<k;++i) {
            float a=float(x[r*k+i])*(first?1.f/255.f:1.f);
            for(int j=0;j<n;++j) z[j]+=a*w[i*n+j];
        }
        if(first) for(int j=0;j<n;++j) z[j]=std::max(0.f,z[j]);
    }
}
struct Params {int b,mask,t,grid,u,stage,cache,pad,pipe,reps,offset;};
#ifndef HOST_ONLY
template<class T,bool hidden>
__global__ void warp_dense(const T* x,const float* weights,const float* bias,float* out,int in,int cols) {
    int lane=threadIdx.x%32, j=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(j>=cols) return; // uniform within each warp
    float s=0;
    for(int k=lane;k<in;k+=32) {
        float v=float(x[k]); if(hidden) v*=1.f/255.f;
        s=fmaf(v,weights[j*in+k],s);
    }
    for(int off=16;off;off/=2) s+=__shfl_down_sync(0xffffffff,s,off);
    if(lane==0) {s+=bias[j];out[j]=hidden?fmaxf(s,0.f):s;}
}

// Each block belongs to one image; each warp walks its assigned output neurons.
template<class T,int U> __global__ void dense(const T* x,const float* wt,const float* bias,
        float* out,int k,int n,bool stage,bool first) {
    extern __shared__ float tile[];
    int row=blockIdx.y, lane=threadIdx.x%32;
    if(stage) {
        for(int i=threadIdx.x;i<k;i+=blockDim.x) tile[i]=float(x[row*k+i]);
        __syncthreads();
    }
    int warps=blockDim.x/32;
    for(int j=blockIdx.x*warps+threadIdx.x/32;j<n;j+=gridDim.x*warps) {
        float sum=0;
        for(int base=0;base<k;base+=32*U) {
#pragma unroll
            for(int s=0;s<U;++s) {
                int i=base+32*s+lane;
                if(i<k) sum=fmaf((stage?tile[i]:float(x[row*k+i]))*(first?1.f/255.f:1.f),wt[j*k+i],sum);
            }
        }
        for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
        if(lane==0) out[row*n+j]=first?fmaxf(0.f,sum+bias[j]):sum+bias[j];
    }
}
__global__ void disturb(unsigned* p,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n)p[i]=i+1;
}
template<class T> struct Pinned {
    T* p;
    explicit Pinned(size_t n){CU(cudaMallocHost((void**)&p,n*sizeof(T)));}
    ~Pinned(){cudaFreeHost(p);}
};
struct GPU {
    Model model; Batch buf;
    Device<float> aT,vT;
    Pinned<float> mid,out;
    cudaDeviceProp prop{};
    unsigned* scratch=nullptr;
    ~GPU(){cudaFree(scratch);}
    void pressure(int cache) {
        if(cache<2)return;
        int n=(prop.l2CacheSize/4)*(cache>=4?5:3)/4;
        if(n){disturb<<<(n+255)/256,256>>>(scratch,n);CU(cudaDeviceSynchronize());}
    }
    GPU(int h,const std::string& path,const std::vector<float>& w,const std::vector<float>& v):
        model(h),buf(32,h),aT(784*h),vT(h*10),mid(32*h),out(320) {
        model.load(path); CU(cudaGetDeviceProperties(&prop,0));
        CU(cudaMalloc((void**)&scratch,std::max(4,prop.l2CacheSize*2)));
        auto pack=[](const std::vector<float>& a,float* target,int k,int n) {
            std::vector<float> tmp(k*n);
            for(int i=0;i<k;i++)for(int j=0;j<n;j++)tmp[j*k+i]=a[i*n+j];
            CU(cudaMemcpy(target,tmp.data(),tmp.size()*4,cudaMemcpyHostToDevice));
        };
        pack(w,aT.p,784,h);pack(v,vT.p,h,10);
    }
    template<class T,int U> void layer(const T* x,float* y,int rows,int k,int n,bool first,
                                        const Params& p,bool setup=false) {
        int smem=(p.stage?k*4:0)+p.pad;
        if(setup) {
            CU(cudaFuncSetCacheConfig(dense<T,U>,(p.cache%2)?cudaFuncCachePreferShared:cudaFuncCachePreferL1));
            return;
        }
        int blocks=std::min(p.grid,(n+p.t/32-1)/(p.t/32));
        dense<T,U><<<dim3(blocks,rows),p.t,smem>>>(x,first?aT.p:vT.p,
                    first?model.b1.p:model.b2.p,y,k,n,p.stage,first);
        CU(cudaGetLastError());
    }
    template<class T> void launch(const T* x,float* y,int rows,int k,int n,bool first,
                                   const Params& p,bool setup=false) {
        if(p.u==4) layer<T,4>(x,y,rows,k,n,first,p,setup);
        else layer<T,1>(x,y,rows,k,n,first,p,setup);
    }
    template<class T> void resources(const Params& p,int k) {
        cudaFuncAttributes a{};int occ;
        auto fn=p.u==4?dense<T,4>:dense<T,1>;
        CU(cudaFuncGetAttributes(&a,fn));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,p.t,(p.stage?k*4:0)+p.pad));
        std::cout<<' '<<a.numRegs<<' '<<occ<<' '<<a.localSizeBytes;
    }
};
#endif
struct Engine {
    int h,n;
    std::vector<Byte> x,y;
    std::vector<float> w,b,v,c,mid,z;
    std::vector<int> labels;
    const float* last_scores=nullptr;
#ifndef HOST_ONLY
    GPU* gpu=nullptr;
    ~Engine(){delete gpu;}
#endif
    Engine(const char* ck,const char* data) {
        std::ifstream m(ck,std::ios::binary),d(data,std::ios::binary);
        h=header(m,"FNN1",4096);n=header(d,"FDS1",1000000);
        w.resize(784*h); b.resize(h);v.resize(h*10);c.resize(10);
        for(auto a:{&w,&b,&v,&c})get(m,a->data(),a->size());
        x.resize(n*784);y.resize(n);get(d,y.data(),n);get(d,x.data(),x.size());
        if(m.peek()!=EOF||d.peek()!=EOF||*std::max_element(y.begin(),y.end())>9)throw std::runtime_error("bad file payload");
        mid.resize(32*h);z.resize(320);labels.resize(32);
#ifndef HOST_ONLY
        gpu=new GPU(h,ck,w,v);
#endif
    }
    void first(const Byte* in,float* a,int rows){host_layer(in,w.data(),b.data(),a,rows,784,h,true);}
    void second(const float* a,float* o,int rows){host_layer(a,v.data(),c.data(),o,rows,h,10,false);}
    void predict(const Params& p,const Byte* in,int rows) {
        float* a=mid.data();float* o=z.data();
        if(p.mask==0){first(in,a,rows);second(a,o,rows);}
#ifndef HOST_ONLY
        else {
            GPU& g=*gpu; a=g.mid.p;o=g.out.p;
            if(p.mask==4 || p.mask==5) { // Original Project 2 inference kernels.
                CU(cudaMemcpy(g.buf.bytes.p,in,rows*784,cudaMemcpyHostToDevice));
                if(p.mask==4) forward(g.model,g.buf,rows,Options{});
                else {
                    // Original inference routine handled one image per call.
                    for(int i=0;i<rows;++i) {
                        warp_dense<Byte,true><<<ceildiv(h,4),128>>>(g.buf.bytes.p+i*784,g.aT.p,g.model.b1.p,g.buf.a.p+i*h,784,h);
                        warp_dense<float,false><<<ceildiv(10,4),128>>>(g.buf.a.p+i*h,g.vT.p,g.model.b2.p,g.buf.z.p+i*10,h,10);
                    }
                    CU(cudaGetLastError());
                }
                CU(cudaMemcpy(o,g.buf.z.p,rows*40,cudaMemcpyDeviceToHost));
            } else {
                int chunk=p.pipe?(rows+1)/2:rows;
                cudaEvent_t ready=nullptr;
                // GC overlaps CPU processing of the first half with GPU processing of the second.
                if(p.pipe && p.mask==1 && rows>1) {CU(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));}
                for(int i=0;i<rows;i+=chunk) {
                    int count=std::min(chunk,rows-i);
                    if(p.mask&1) {
                        CU(cudaMemcpyAsync(g.buf.bytes.p+i*784,in+i*784,count*784,cudaMemcpyHostToDevice));
                        g.launch(g.buf.bytes.p+i*784,g.buf.a.p+i*h,count,784,h,true,p);
                    } else first(in+i*784,a+i*h,count);
                    if(p.mask==1) {
                        CU(cudaMemcpyAsync(a+i*h,g.buf.a.p+i*h,count*h*4,cudaMemcpyDeviceToHost));
                        if(ready && i==0) CU(cudaEventRecord(ready));
                    } else {
                        if(p.mask==2) CU(cudaMemcpyAsync(g.buf.a.p+i*h,a+i*h,count*h*4,cudaMemcpyHostToDevice));
                        g.launch(g.buf.a.p+i*h,g.buf.z.p+i*10,count,h,10,false,p);
                        CU(cudaMemcpyAsync(o+i*10,g.buf.z.p+i*10,count*40,cudaMemcpyDeviceToHost));
                    }
                }
                if(ready){CU(cudaEventSynchronize(ready));second(a,o,chunk);}
                CU(cudaStreamSynchronize(0));
                if(p.mask==1) {
                    int start=ready?chunk:0;second(a+start*h,o+start*10,rows-start);
                    if(ready)CU(cudaEventDestroy(ready));
                }
            }
        }
#else
        else throw std::runtime_error("GPU request on host-only build");
#endif
        last_scores=o;
        for(int i=0;i<rows;++i)labels[i]=std::max_element(o+i*10,o+(i+1)*10)-(o+i*10);
    }
    void command(const std::string& mode,const Params& p) {
        if(p.b<1||p.b>32||p.mask<0||p.mask>5||p.t<32||p.t>1024||p.t%32||p.grid<1||
           p.reps<1||p.offset<0||p.pad<0||p.pad>16384)throw std::runtime_error("invalid experiment");
#ifndef HOST_ONLY
        auto& g=*gpu;
        g.launch(g.buf.bytes.p,g.buf.a.p,1,784,h,true,p,true);
        g.launch(g.buf.a.p,g.buf.z.p,1,h,10,false,p,true);
        if(mode=="device"){std::cout<<g.prop.name<<" SM="<<g.prop.multiProcessorCount<<" L2="<<g.prop.l2CacheSize
            <<" regs/SM="<<g.prop.regsPerMultiprocessor<<" shared/SM="<<g.prop.sharedMemPerMultiprocessor
            <<" maxThreads/SM="<<g.prop.maxThreadsPerMultiProcessor<<" integrated="<<g.prop.integrated<<" cc="<<g.prop.major<<'.'<<g.prop.minor;return;}
#endif
        if(mode=="profile"){
            // Warm each primitive. CPU-visible completion includes a GPU launch and fence.
            auto measure=[&](auto fn){
                std::vector<double> us;
                for(int i=-4;i<p.reps;++i){
#ifndef HOST_ONLY
                    g.pressure(p.cache);
#endif
                    auto start=Timer::now();fn();double t=elapsed(start);if(i>=0)us.push_back(t);}
                std::sort(us.begin(),us.end());std::cout<<us[us.size()/2]<<' ';
            };
            auto* pix=x.data()+size_t(std::min(p.offset,n-p.b))*784;
            measure([&]{first(pix,mid.data(),p.b);});
            measure([&]{second(mid.data(),z.data(),p.b);});
#ifndef HOST_ONLY
            CU(cudaMemcpy(g.buf.bytes.p,pix,p.b*784,cudaMemcpyHostToDevice));
            measure([&]{g.launch(g.buf.bytes.p,g.buf.a.p,p.b,784,h,true,p);CU(cudaStreamSynchronize(0));});
            measure([&]{g.launch(g.buf.a.p,g.buf.z.p,p.b,h,10,false,p);CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.buf.bytes.p,pix,p.b*784,cudaMemcpyHostToDevice));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.buf.a.p,g.mid.p,p.b*h*4,cudaMemcpyHostToDevice));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.mid.p,g.buf.a.p,p.b*h*4,cudaMemcpyDeviceToHost));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.out.p,g.buf.z.p,p.b*40,cudaMemcpyDeviceToHost));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.buf.bytes.p,pix,1,cudaMemcpyHostToDevice));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.buf.a.p,g.mid.p,1,cudaMemcpyHostToDevice));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.mid.p,g.buf.a.p,1,cudaMemcpyDeviceToHost));CU(cudaStreamSynchronize(0));});
            measure([&]{CU(cudaMemcpy(g.out.p,g.buf.z.p,1,cudaMemcpyDeviceToHost));CU(cudaStreamSynchronize(0));});
            g.resources<Byte>(p,784);g.resources<float>(p,h);
#endif
            return;
        }
        if(mode=="check") {
            std::vector<float> refmid(32*h),reference(320);
            double maxerr=0;int ties=0;
            for(int i=0;i<n;i+=p.b) {
                int rows=std::min(p.b,n-i); const auto* pix=x.data()+i*784;
                first(pix,refmid.data(),rows);second(refmid.data(),reference.data(),rows);
                predict(p,pix,rows);
                for(int j=0;j<rows*10;++j) {
                    double err=std::abs(double(reference[j])-last_scores[j]);
                    if(!std::isfinite(err)||err>0.001+1e-5*std::abs(reference[j]))
                        throw std::runtime_error("logit error exceeds tolerance");
                    maxerr=std::max(maxerr,err);
                }
                for(int r=0;r<rows;++r) {
                    auto* zref=reference.data()+10*r;
                    ties+=labels[r]!=(std::max_element(zref,zref+10)-zref);
                }
            }
            std::cout<<maxerr<<' '<<ties;return;
        }
        if(mode=="verify"){
            int conf[10][10]={};uint64_t hash=1469598103934665603ULL;
            for(int i=0;i<n;i+=p.b){int rows=std::min(p.b,n-i);predict(p,x.data()+i*784,rows);
                for(int j=0;j<rows;++j){++conf[y[i+j]][labels[j]];hash=(hash^labels[j])*1099511628211ULL;}}
            int ok=0;double macro=0;
            for(int j=0;j<10;++j){int col=0;for(auto& row:conf)col+=row[j];ok+=conf[j][j];if(col)macro+=double(conf[j][j])/col;}
            std::cout<<double(ok)/n<<' '<<macro/10<<' '<<hash;return;
        }
        if(mode!="time")throw std::runtime_error("unknown mode");
        std::vector<double> us;
        for(int i=-12;i<p.reps;++i){size_t id=(size_t(i+12+p.offset)*7919)%(n-p.b+1);
#ifndef HOST_ONLY
            g.pressure(p.cache);
#endif
            auto start=Timer::now();predict(p,x.data()+id*784,p.b);double t=elapsed(start);if(i>=0)us.push_back(t);}
        std::sort(us.begin(),us.end());
        std::cout<<us[us.size()/2]<<' '<<us[size_t(std::ceil(.95*us.size()))-1];
    }
};
int main(int argc,char** argv) {
    try{if(argc!=3)throw std::runtime_error("runner CHECKPOINT DATA");
        Engine e(argv[1],argv[2]);std::string line;
        while(std::getline(std::cin,line)){Params p{};std::string kind;std::istringstream s(line);
            if(!(s>>kind>>p.b>>p.mask>>p.t>>p.grid>>p.u>>p.stage>>p.cache>>p.pad>>p.pipe>>p.reps>>p.offset))
                throw std::runtime_error("bad command");
            std::cout<<std::setprecision(10);e.command(kind,p);std::cout<<std::endl;}
    }catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}
}
