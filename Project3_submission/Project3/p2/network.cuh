#pragma once
#include "common.cuh"

__global__ void normalize(const unsigned char* src,float* dst,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dst[i]=src[i]*(1.f/255.f);
}
__global__ void epilogue(float* a,const float* bias,int count,int cols,bool relu) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) a[i]=finish(a[i],i%cols,bias,relu);
}
// Each thread owns the ten logits of one example. Subtract the row maximum
// before exponentiation. The batch average is applied exactly once in SGD.
template<bool fast>
__global__ void cross_entropy_grad(const float* logits,const unsigned char* labels,float* dz,int n) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=n) return;
    const float* z=logits+row*C;
    float largest=z[0],sum=0,ex[C];
    #pragma unroll
    for(int j=1;j<C;++j) largest=fmaxf(largest,z[j]);
    #pragma unroll
    for(int j=0;j<C;++j) { ex[j]=fast ? __expf(z[j]-largest) : expf(z[j]-largest); sum+=ex[j]; }
    #pragma unroll
    for(int j=0;j<C;++j) dz[row*C+j]=ex[j]/sum-float(labels[row]==j);
}
__global__ void relu_backward(float* da,const float* a,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count && a[i]<=0) da[i]=0;
}
__global__ void update(float* w,const float* dw,int count,float step) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) w[i]-=step*dw[i];
}
__global__ void update_bias(float* bias,const float* dz,int rows,int cols,float step) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=cols) return;
    float sum=0;
    for(int r=0;r<rows;++r) sum+=dz[r*cols+c];
    bias[c]-=step*sum;
}

struct Options {
    Kernel kernel=Kernel::project1;
    bool pipeline=true, fused=true, fast=false;
};
struct Batch {
    Device<unsigned char> bytes, labels;
    Device<float> x,a,z,dz,da,dw1,dw2;
    Batch(int n,int h):bytes(n*D),labels(n),x(n*D),a(n*h),z(n*C),dz(n*C),da(n*h),dw1(D*h),dw2(h*C) {}
};
inline void forward(Model& model,Batch& b,int n,const Options& opt) {
    normalize<<<ceildiv(n*D,256),256>>>(b.bytes.p,b.x.p,n*D);
    auto layer=[&](const float* x,const float* w,float* out,int k,int cols,const float* bias,bool relu) {
        gemm(opt.kernel,x,w,out,n,cols,k,opt.fused?bias:nullptr,opt.fused&&relu);
        if(!opt.fused) epilogue<<<ceildiv(n*cols,256),256>>>(out,bias,n*cols,cols,relu);
    };
    layer(b.x.p,model.w1.p,b.a.p,D,model.h,model.b1.p,true);
    layer(b.a.p,model.w2.p,b.z.p,model.h,C,model.b2.p,false);
    CU(cudaGetLastError());
}
inline void backward(Model& model,Batch& b,int n,float lr,const Options& opt) {
    int h=model.h;
    if(opt.fast) cross_entropy_grad<true><<<ceildiv(n,128),128>>>(b.z.p,b.labels.p,b.dz.p,n);
    else cross_entropy_grad<false><<<ceildiv(n,128),128>>>(b.z.p,b.labels.p,b.dz.p,n);
    gemm<false,true>(opt.kernel,b.dz.p,model.w2.p,b.da.p,n,h,C);
    relu_backward<<<ceildiv(n*h,256),256>>>(b.da.p,b.a.p,n*h);
    gemm<true,false>(opt.kernel,b.a.p,b.dz.p,b.dw2.p,h,C,n);
    gemm<true,false>(opt.kernel,b.x.p,b.da.p,b.dw1.p,D,h,n);
    float step=lr/n;
    update<<<ceildiv(D*h,256),256>>>(model.w1.p,b.dw1.p,D*h,step);
    update<<<ceildiv(h*C,256),256>>>(model.w2.p,b.dw2.p,h*C,step);
    update_bias<<<ceildiv(h,128),128>>>(model.b1.p,b.da.p,n,h,step);
    update_bias<<<1,32>>>(model.b2.p,b.dz.p,n,C,step);
    CU(cudaGetLastError());
}

struct Scores { double acc, precision, loss; };
inline Scores evaluate(Model& model,Batch& b,const Data& data,int batch,const Options& opt) {
    int conf[C][C]={}, correct=0, total=data.y.size();
    double loss=0;
    std::vector<float> z(batch*C);
    for(int i=0;i<total;i+=batch) {
        int n=std::min(batch,total-i);
        CU(cudaMemcpy(b.bytes.p,data.x.data()+size_t(i)*D,n*D,cudaMemcpyHostToDevice));
        forward(model,b,n,opt);
        CU(cudaMemcpy(z.data(),b.z.p,n*C*4,cudaMemcpyDeviceToHost));
        for(int r=0;r<n;++r) {
            const float* l=z.data()+r*C;
            int predicted=std::max_element(l,l+C)-l, y=data.y[i+r];
            double sum=0;
            for(int j=0;j<C;++j) sum+=std::exp(double(l[j])-l[predicted]);
            loss+=std::log(sum)+l[predicted]-l[y];
            conf[y][predicted]++; correct+=(predicted==y);
        }
    }
    require(std::isfinite(loss),"nonfinite evaluation loss");
    double precision=0;
    for(int p=0;p<C;++p) {
        int predicted=0; for(int y=0;y<C;++y) predicted+=conf[y][p];
        if(predicted) precision+=double(conf[p][p])/predicted;
    }
    return {double(correct)/total,precision/C,loss/total};
}

// A slot becomes reusable as soon as its two H2D copies finish. The GPU
// training steps remain ordered because every launch uses the same stream.
struct Slot {
    unsigned char* buf=nullptr;
    Event consumed;
    bool pending=false;
    explicit Slot(int batch) { CU(cudaMallocHost((void**)&buf,batch*(D+1))); }
    ~Slot() { cudaFreeHost(buf); }
};
inline void train(Model& model,const Data& trainset,const Data& valid,int batch,int epochs,
                  float lr,const Options& opt,const std::string& out,int limit) {
    Batch b(batch,model.h);
    Slot first(batch),second(batch);
    int count=limit ? std::min<int>(limit,trainset.y.size()) : int(trainset.y.size());
    std::vector<int> order(count); std::iota(order.begin(),order.end(),0);
    std::mt19937 rng(9566);
    std::cout<<"epoch,train_samples,train_ms,images_per_s,val_accuracy,val_macro_precision,val_loss\n";
    for(int e=1;e<=epochs;++e) {
        auto start=Clock::now();
        std::shuffle(order.begin(),order.end(),rng);
        for(int i=0;i<count;i+=batch) {
            int n=std::min(batch,count-i);
            Slot& slot=(opt.pipeline && (i/batch)%2) ? second:first;
            if(slot.pending) CU(cudaEventSynchronize(slot.consumed.e));
            unsigned char* y=slot.buf+batch*D;
            for(int r=0;r<n;++r) {
                int j=order[i+r];
                std::memcpy(slot.buf+r*D,trainset.x.data()+size_t(j)*D,D);
                y[r]=trainset.y[j];
            }
            CU(cudaMemcpyAsync(b.bytes.p,slot.buf,n*D,cudaMemcpyHostToDevice));
            CU(cudaMemcpyAsync(b.labels.p,y,n,cudaMemcpyHostToDevice));
            CU(cudaEventRecord(slot.consumed.e)); slot.pending=true;
            forward(model,b,n,opt);
            backward(model,b,n,lr,opt);
            if(!opt.pipeline) CU(cudaDeviceSynchronize());
        }
        CU(cudaDeviceSynchronize());
        double elapsed=ms_since(start);
        Scores s=evaluate(model,b,valid,batch,opt);
        std::cout<<e<<','<<count<<','<<elapsed<<','<<1000.*count/elapsed<<','
                 <<s.acc<<','<<s.precision<<','<<s.loss<<std::endl;
    }
    model.save(out);
}

inline int classify(Model& m,Batch& b,const unsigned char* pixels,const Options& opt) {
    float logits[C];
    CU(cudaMemcpy(b.bytes.p,pixels,D,cudaMemcpyHostToDevice));
    forward(m,b,1,opt);
    CU(cudaMemcpy(logits,b.z.p,C*sizeof(float),cudaMemcpyDeviceToHost));
    return std::max_element(logits,logits+C)-logits;
}
inline void measure(Model& m,const Data& d,const Options& opt,int samples) {
    Batch b(128,m.h);
    Scores s=evaluate(m,b,d,128,opt);
    for(int i=0;i<20;++i) classify(m,b,d.x.data()+size_t(i%d.y.size())*D,opt);
    std::vector<double> times;
    for(int i=0;i<samples;++i) {
        const unsigned char* pixels=d.x.data()+size_t(i%d.y.size())*D;
        auto start=Clock::now();
        classify(m,b,pixels,opt);
        times.push_back(ms_since(start));
    }
    std::sort(times.begin(),times.end());
    auto percentile=[&](double q) {return times[size_t(std::ceil(q*times.size()))-1];};
    std::cout<<"hidden,test_samples,accuracy,macro_precision,loss,latency_samples,p50_ms,p95_ms,mean_ms\n"
             <<m.h<<','<<d.y.size()<<','<<s.acc<<','<<s.precision<<','<<s.loss<<','<<samples<<','
             <<percentile(.5)<<','<<percentile(.95)<<','<<std::accumulate(times.begin(),times.end(),0.)/samples<<'\n';
}

