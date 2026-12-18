#pragma once
#include "gemm.cuh"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using Clock=std::chrono::steady_clock;
constexpr int D=784, C=10;
inline double ms_since(Clock::time_point time) {
    return std::chrono::duration<double,std::milli>(Clock::now()-time).count();
}
inline void require(bool ok,const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
inline int number(const char* s,int low,int high) {
    std::size_t used;
    int n=std::stoi(s,&used);
    require(used==std::strlen(s) && n>=low && n<=high,std::string("out-of-range argument: ")+s);
    return n;
}

template<class T>
struct Device {
    T* p=nullptr;
    explicit Device(size_t n) { CU(cudaMalloc((void**)&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&)=delete;
};
struct Event {
    cudaEvent_t e;
    Event() { CU(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
    Event(const Event&)=delete;
};
struct Data {
    std::vector<unsigned char> x,y;
    explicit Data(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        char magic[4]; uint32_t count=0;
        require(bool(f.read(magic,4)) && !std::memcmp(magic,"FDS1",4) &&
                bool(f.read((char*)&count,4)) && count>0 && count<=1000000,"invalid dataset: "+path);
        y.resize(count); x.resize(size_t(count)*D);
        require(bool(f.read((char*)y.data(),count)) && bool(f.read((char*)x.data(),x.size())) &&
                f.peek()==EOF && *std::max_element(y.begin(),y.end())<C,"invalid dataset payload: "+path);
    }
};
struct Model {
    int h;
    Device<float> w1,b1,w2,b2;
    explicit Model(int hidden):h(hidden),w1(D*h),b1(h),w2(h*C),b2(C) {}
    std::array<std::pair<float*,int>,4> params() {
        return {{{w1.p,D*h},{b1.p,h},{w2.p,h*C},{b2.p,C}}};
    }
    void init() {
        std::mt19937 gen(566);
        for(auto p:params()) {
            std::vector<float> v(p.second,0);
            if (p.first==w1.p || p.first==w2.p) {
                float sd=std::sqrt(2.0f/(p.first==w1.p ? D : h));
                std::normal_distribution<float> dist(0,sd);
                for (float& x:v) x=dist(gen);
            }
            CU(cudaMemcpy(p.first,v.data(),v.size()*4,cudaMemcpyHostToDevice));
        }
    }
    void save(const std::string& path) {
        std::string tmp=path+".tmp";
        std::ofstream f(tmp,std::ios::binary|std::ios::trunc);
        f.write("FNN1",4); f.write((char*)&h,4);
        for(auto p:params()) {
            std::vector<float> v(p.second);
            CU(cudaMemcpy(v.data(),p.first,v.size()*4,cudaMemcpyDeviceToHost));
            require(std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}),"nonfinite parameter");
            f.write((char*)v.data(),v.size()*4);
        }
        f.close();
        require(bool(f) && std::rename(tmp.c_str(),path.c_str())==0,"failed saving "+path);
    }
    static int width(const std::string& path) {
        std::ifstream f(path,std::ios::binary); char magic[4]; int h=0;
        require(bool(f.read(magic,4)) && !std::memcmp(magic,"FNN1",4) &&
                bool(f.read((char*)&h,4)) && h>=1 && h<=4096,"invalid checkpoint: "+path);
        return h;
    }
    void load(const std::string& path) {
        require(width(path)==h,"checkpoint width mismatch");
        std::ifstream f(path,std::ios::binary); f.seekg(8);
        for(auto p:params()) {
            std::vector<float> v(p.second);
            require(bool(f.read((char*)v.data(),v.size()*4)),"short checkpoint");
            require(std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}),"nonfinite checkpoint");
            CU(cudaMemcpy(p.first,v.data(),v.size()*4,cudaMemcpyHostToDevice));
        }
        require(f.peek()==EOF,"trailing checkpoint bytes");
    }
};

