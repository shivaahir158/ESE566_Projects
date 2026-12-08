# Feedforward neural network on the Jetson Orin Nano Super.
#
#   make                 GPU build ./fnn (register-tiled GEMM default, TILE=16)
#   make fnn_double      GPU build in float64 (gradient check, precision study)
#   make fnn_cpu         CPU build (OpenMP) - baseline and reference
#   make -B fnn OUT=fnn_t32 TILE=32 UNROLL=1      variant with another name
#   make -B fnn OUT=fnn_r32 EXTRA_FLAGS=-maxrregcount=32

NVCC ?= nvcc
CXX ?= g++
ARCH ?= sm_87
TILE ?= 16
UNROLL ?= 0
OUT ?= fnn
EXTRA_FLAGS ?=

DEFS = -DTILE=$(TILE)
ifeq ($(UNROLL),1)
DEFS += -DUNROLL
endif

SRC = fnn.cu common.h data.h ops_cpu.h ops_gpu.cuh
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-v -Xcompiler -fopenmp

.PHONY: all clean
all: fnn fnn_double fnn_cpu

fnn: $(SRC)
	$(NVCC) $(NVFLAGS) $(DEFS) $(EXTRA_FLAGS) fnn.cu -o $(OUT) -lgomp

fnn_double: $(SRC)
	$(NVCC) $(NVFLAGS) $(DEFS) -DUSE_DOUBLE $(EXTRA_FLAGS) fnn.cu -o fnn_double -lgomp

fnn_cpu: $(SRC)
	$(CXX) -O3 -std=c++17 -fopenmp -DCPU_ONLY -x c++ fnn.cu -o fnn_cpu

clean:
	rm -f fnn fnn_double fnn_cpu fnn_t* fnn_r* fnn_u*
