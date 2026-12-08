NVCC ?= nvcc
ARCH ?= sm_87
NVCCFLAGS ?= -O3 -std=c++11
EXTRA_FLAGS ?=

TILE ?= 16
THREADS ?= 256
BLOCKS ?= 0
REPEATS ?= 3

PROGRAMS = matmul transpose trace add inverse eigen
DEFINES = -DTILE=$(TILE) -DTHREADS=$(THREADS) -DBLOCKS=$(BLOCKS) -DREPEATS=$(REPEATS)

.PHONY: all double fast clean
all: $(PROGRAMS)

$(PROGRAMS): %: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) $(EXTRA_FLAGS) $< -o $@

double: $(addsuffix _double,$(PROGRAMS))

%_double: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) -DUSE_DOUBLE $(EXTRA_FLAGS) $< -o $@

fast: $(addsuffix _fast,$(PROGRAMS))

%_fast: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) --use_fast_math $(EXTRA_FLAGS) $< -o $@

matmul_unroll: matmul.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) -DUNROLL $(EXTRA_FLAGS) $< -o $@

trace_interleaved: trace.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) -DTRACE_INTERLEAVED $(EXTRA_FLAGS) $< -o $@

trace_warp: trace.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) -DTRACE_WARP $(EXTRA_FLAGS) $< -o $@

matmul_naive transpose_naive: %_naive: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) -DNAIVE $(EXTRA_FLAGS) $< -o $@

# Fast capacity runs use separate executables: one solve, no warm-up.
%_capacity: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(filter-out -DREPEATS=%,$(DEFINES)) -DREPEATS=1 -DWARMUPS=0 $(EXTRA_FLAGS) $< -o $@

memory_probe: memory_probe.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(DEFINES) $(EXTRA_FLAGS) $< -o $@

# ---- Additional experiments: CPU/GPU parallelism, SFU, latency hiding, precision ----
# Each is a standalone program that sweeps its own configurations (see run_extra.sh).
EXTRA_PROGRAMS = overlap hybrid sfu latency matmul_ilp matmul_half
.PHONY: extra
extra: $(EXTRA_PROGRAMS)

overlap sfu latency matmul_ilp matmul_half: %: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $(EXTRA_FLAGS) $< -o $@

# The CPU half of hybrid.cu uses OpenMP threads.
hybrid: hybrid.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -Xcompiler -fopenmp $(EXTRA_FLAGS) $< -o $@ -lgomp

clean:
	rm -f $(PROGRAMS) $(addsuffix _double,$(PROGRAMS)) $(addsuffix _fast,$(PROGRAMS))
	rm -f matmul_unroll matmul_naive transpose_naive
	rm -f trace_interleaved trace_warp
	rm -f memory_probe $(addsuffix _capacity,$(PROGRAMS))
	rm -f $(EXTRA_PROGRAMS)
