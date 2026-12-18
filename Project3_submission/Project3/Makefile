NVCC ?= $(shell command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
ARCH ?= sm_87
CXX ?= g++
REGS = 48 64 80

all: jetson_0 $(addprefix jetson_,$(REGS))

jetson_0: runner.cu $(wildcard p2/*.cuh)
	$(NVCC) -O3 -std=c++14 -arch=$(ARCH) -o $@ $<

jetson_%: runner.cu $(wildcard p2/*.cuh)
	$(NVCC) -O3 -std=c++14 -arch=$(ARCH) --maxrregcount=$* -o $@ $<

host: runner.cu
	$(CXX) -x c++ -std=c++14 -O3 -DHOST_ONLY -o $@ $<
