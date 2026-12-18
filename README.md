# ESE566 Projects — GPU Computing on NVIDIA Jetson Orin

**Course:** ESE 566 — GPU Computing
**Platform:** NVIDIA Jetson Orin Nano Super (sm_87, 8 SMs, 7.6 GB unified DRAM, CUDA 12.6, MAXN_SUPER 25W)
**Language:** CUDA C++ (no cuBLAS, no cuDNN, no frameworks — everything from scratch)

This repository contains five complete projects exploring GPU-accelerated matrix operations and neural network training/inference on embedded hardware. All kernels are hand-written CUDA targeting the Jetson Orin's Ampere architecture.

### Latest run reports (Dec 2026; P1 and P2 on CUDA 13.2)

| Project | Report | What it covers |
|---------|--------|----------------|
| ESE566_P1 — Matrix Operations | [**ESE566_P1/RUN_REPORT.md**](ESE566_P1/RUN_REPORT.md) | Full benchmark run (n up to 8192, 1,364 measurements): verify 103/103, all six operations, cuBLAS reference, 6-core CPU baselines, charts |
| ESE566_P2 — Feedforward Neural Network | [**ESE566_P2/RUN_REPORT.md**](ESE566_P2/RUN_REPORT.md) | Complete re-run of every experiment: verify 137/137, training on 3 datasets, real-time inference, incremental retraining, benchmarks, settings study, comparison with the original PDF |
| Project3_submission — CPU/GPU Partitioning (Huijun Han) | [**Project3_submission/Project3/RUN_REPORT.md**](Project3_submission/Project3/RUN_REPORT.md) | Analysis of the submitted Jetson measurements (not a new board run): layer and copy costs, best mapping by batch size, baselines, cost-model error, GPU settings, sensitivity, offline replay 171/171 |

The P1 and P2 reports were produced with each project's `run_all.sh`; raw logs and CSVs are in each project's `results/` folder. The Project 3 report uses the author's data in `board_results/`.

---

## Repository Structure

```
ESE566_Projects/
├── ESE566_P1/                      Faisal's Project 1 — Matrix Operations
├── ESE566_P2/                      Faisal's Project 2 — Feedforward Neural Network
├── Project3_submission/            Huijun Han's Project 3 — CPU/GPU Partitioning of an FNN
├── ESE566_Project_JingJin/         Jing Jin's Project 1 — Matrix Operations (with extra experiments)
└── ESE566_Project2_JingJin/        Jing Jin's Project 2 — FNN (with Tensor Cores & INT8)
```

---

## ESE566_P1 — Matrix Operations (Faisal)

**Goal:** Implement six fundamental matrix operations on the GPU with progressive optimization, benchmark against CPU, and find the limits of the Jetson Orin.

### Operations Implemented

| Operation | Kernel Variants |
|-----------|----------------|
| **Matrix Addition** | 2D thread blocks, 1D grid-stride loops, `float4` vectorized loads, multi-stream, zero-copy, CPU+GPU hybrid |
| **Matrix Transpose** | Naive (global memory), shared-memory tiled, tiled with +1 bank-conflict padding, zero-copy, pinned vs pageable memory |
| **Matrix Trace** | Atomic global add, divergent/sequential warp reduction, warp-shuffle `__shfl_down_sync`, two-pass (block sums then reduce) |
| **Matrix Multiply** | Naive, shared-memory tiled (16x16, 32x32), register-blocked (each thread computes TM x TN submatrix), `__launch_bounds__`, fp16/fp32/fp64, multi-stream, hybrid CPU+GPU |
| **Matrix Inverse** | Gauss-Jordan elimination with partial pivoting (one column per kernel), Newton-Schulz iterative refinement |
| **Eigenvalues** | Parallel Jacobi rotations (off-diagonal annihilation), power iteration, SFU-accelerated trig (`__sinf/__cosf`) |

### Key Files

| File | Description |
|------|-------------|
| `common.h` | CUDA error checking, GPU/CPU timers, CLI parsing, LCG random number generator, reporting utilities |
| `kernels.cuh` | Reusable tiled transpose and tiled matmul kernels |
| `matmul.cu` | Matrix multiply benchmarks across all variants and precisions |
| `addition.cu` | Matrix addition benchmarks with streams, zero-copy, hybrid |
| `transpose.cu` | Transpose benchmarks: naive vs tiled vs padded, memory types |
| `inverse.cu` | GPU Gauss-Jordan + Newton-Schulz refinement |
| `trace.cu` | Diagonal sum with atomics, reductions, warp shuffles |
| `eigen.cu` | Jacobi eigenvalues, power iteration, SFU math |
| `verify.cu` | 103 correctness tests against plain C reference implementations |
| `ESE566_Report.pdf` | Full report with results, graphs, and analysis |
| `RUN_REPORT.md` | [Report of the Dec 2026 full benchmark run](ESE566_P1/RUN_REPORT.md) (CUDA 13.2, with cuBLAS and OpenMP baselines) |
| `run_all.sh` | Builds everything, runs `verify` and all six benchmarks, collects results into one CSV |

### Best Results

- **809 GFLOPS** peak matmul (register-blocked + `__launch_bounds__`, fp32)
- **103/103** correctness tests passed
- Largest matrix tested: limited only by 7.6 GB unified memory
- Demonstrated that shared-memory tiling + bank-conflict padding eliminates >90% of global memory bottleneck
- Warp-shuffle trace is **50x faster** than naive atomic approach

### What's Strong (IJCNN Potential)

- **Systematic optimization progression**: naive -> tiled -> register-blocked -> fused, with measured speedup at each step. This is a solid methodology for a systems/optimization paper.
- **Multi-precision comparison** (fp16/fp32/fp64) with error analysis — directly relevant to precision-aware computing research.
- **Hybrid CPU+GPU** workload splitting — demonstrates heterogeneous computing on a power-constrained device.

---

## ESE566_P2 — Feedforward Neural Network (Faisal)

**Goal:** Build a complete feedforward neural network (MLP) from scratch in CUDA — training with backpropagation, real-time inference, benchmarking, and correctness verification — for image classification on CIFAR-10, Fashion-MNIST, and MNIST.

### Architecture

```
Image (D pixels) -> [Linear -> Activation] x L hidden layers -> Linear -> Softmax (C classes)
```

Training: mini-batch SGD with momentum, cosine learning rate schedule, cross-entropy loss.

### Core Components

| Component | Implementation Details |
|-----------|----------------------|
| **Forward Pass** | GEMM + fused bias + activation (ReLU/sigmoid/tanh) in a single kernel epilogue |
| **Backward Pass** | Chain rule through each layer; weight gradients via A^T * dZ GEMM, input gradients via dZ * W^T GEMM, activation derivative fused into GEMM epilogue |
| **Weight Update** | SGD with momentum: 3 variants (scalar, unrolled 4x, `float4` vectorized) |
| **Loss** | Softmax + cross-entropy: warp-based (shuffle reductions) and thread-based variants |
| **Inference** | Mixed-precision GEMM (fp16 storage, fp32 accumulation), GEMV for single-image, CUDA Graphs for minimal launch overhead |
| **Data Pipeline** | GPU-resident batches, double-buffered pinned memory (`HostPipe`), zero-copy, multi-stream overlap |

### GEMM Kernel Variants

1. **`gemm_naive`** — one thread per output element
2. **`gemm_tiled`** — 16x16 shared memory tiles, +1 padding for bank conflicts
3. **`gemm_regtiled`** — register blocking (TM x TN outputs per thread), `__launch_bounds__(256)` for register pressure control
4. All three support **transposed operands** (TA/TB) without physically transposing memory
5. All three support **fused epilogues**: bias + activation (forward), bias + f'(z) (backward)

### Key Files

| File | Description |
|------|-------------|
| `fnn.h` | Network framework: `Fnn<T>` (GPU), `CpuFnn<T>` (CPU reference), `HostPipe`, model save/load, CUDA graph capture |
| `fnn_kernels.cuh` | All GPU kernels: 3 GEMM variants with fused epilogues, activations (std + SFU), softmax, column sums (5 variants), SGD (3 variants), gather_batch |
| `infer_kernels.cuh` | Inference kernels: mixed-precision `gemm_inf_tiled`, `gemv_inf` (single-image GEMV with shared-memory input caching), `argmax_rows`, `InferNet<T,ACC>` |
| `train.cu` | Training driver: cosine LR, epoch loop, validation, per-class accuracy, incremental retraining study |
| `infer.cu` | Inference driver: fp64/fp32/fp16 comparison, GEMM vs GEMV vs CUDA Graph latency, batch sweep, multi-stream |
| `bench.cu` | Comprehensive benchmarks for every kernel variant, training step variants, pipeline study, max-size probing |
| `verify.cu` | 137 correctness tests: all kernels vs CPU, numerical gradient check, learning test |
| `ESE566_Project2.pdf` | 15-page report with results and analysis |
| `RUN_REPORT.md` | [Report of the Dec 2026 full re-run](ESE566_P2/RUN_REPORT.md) of every experiment, compared with the PDF |
| `run_all.sh` | Builds the four programs and runs every experiment (verify, bench, train, infer, incremental, settings study) |

### Best Results

| Metric | Value |
|--------|-------|
| CIFAR-10 test accuracy | 58.8% |
| Fashion-MNIST test accuracy | 89.3% |
| MNIST test accuracy | 98.1% |
| Training throughput | 19,700 images/sec |
| Single-image latency (GEMV) | 0.49 ms (~2,000 fps) |
| Best GEMM throughput | 809 GFLOPS |
| Largest network | 69,120-wide hidden layer (2.4 GB weights) |
| Correctness tests passed | 137/137 |

### Incremental Retraining Study

Explored what happens when the task changes after initial training:

| Strategy | Accuracy on Old Classes |
|----------|------------------------|
| Fine-tune only (new classes) | 17.3% (catastrophic forgetting) |
| Replay (mix old data in) | 52.6% (partial retention) |
| Full retrain | Best but most expensive |

### What's Strong (IJCNN Potential)

- **Kernel fusion** — bias + activation + derivative fused into the GEMM epilogue eliminates separate kernel launches and extra memory traffic. Quantified speedup over unfused baseline.
- **Mixed-precision inference pipeline** — fp16 storage with fp32 accumulation gives near-fp32 accuracy at half the memory. Full precision sweep (fp16/fp32/fp64) with error analysis.
- **Sub-millisecond single-image latency** — 0.49ms on a 15W edge GPU, with CUDA Graph replay reducing launch overhead. Directly relevant to real-time embedded ML.
- **137 correctness tests including numerical gradient check** — central differences verify backprop to ~1e-5 error. This level of rigor is publication-ready.
- **Incremental learning on constrained hardware** — replay vs fine-tune vs retrain with quantitative forgetting analysis.

---

## Project3_submission — CPU/GPU Partitioning of an FNN (Huijun Han)

**Goal:** Decide which layers of the Project 2 Fashion-MNIST classifier should run on the CPU and which on the GPU of the Jetson Orin Nano, for the lowest latency under a validation accuracy floor. Compute and transfer costs are measured on the board, and simulated annealing (after Eles et al., 1997) selects the checkpoint, mapping and GPU launch settings.

### Results

p95 time per batch for the `long` model (256 hidden units) at the 87% floor. In a mapping, the first letter is layer 1 and the second is layer 2 (C = CPU, G = GPU).

| Batch | Selected mapping | CPU only | Project 2 warp kernel | Selected |
|------:|:----------------:|---------:|----------------------:|---------:|
| 1 | CC | 46.3 µs | 40.3 µs | 46.3 µs |
| 8 | GC | 464.4 µs | 147.4 µs | 68.1 µs |
| 24 | GG | 1113.9 µs | 365.5 µs | 120.9 µs |

- For batches of 8 and 24, the selected schedule is 2.5 to 9.2 times faster than the CPU across all accuracy floors. For a single image, the Project 2 warp kernel is still faster on this model.
- Annealing matched exhaustive search in all 171 board cases. With only two movable layers, this says little about larger graphs.
- The cost model overestimates GPU schedules (median error -20.2%) and identified the fastest mapping in 9 of 15 direct tests.

### Key Files

| File (in `Project3_submission/Project3/`) | Description |
|------|-------------|
| `runner.cu` | CPU and GPU layer kernels, profiling, correctness checks and timing |
| `experiment.py` | Cost model, simulated annealing and experiment driver |
| `compare_mappings.py` | End-to-end timing of all four mappings |
| `p2/` | Project 2 baseline kernels |
| `models/`, `data/` | Four trained checkpoints; validation and test splits |
| `board_results/`, `results/` | Jetson measurements; archived Project 2 and host measurements |
| `Project3.pdf` | Full report by the author |
| `RUN_REPORT.md`, `report_figures/` | Detailed results report with charts |
| `replay_board.py` | Replays the 171 searches from the saved profiles, without a Jetson |

---

## ESE566_Project_JingJin — Matrix Operations (Jing Jin)

**Goal:** Same six matrix operations as P1, but with additional experiments on latency hiding, CPU-GPU overlap, SFU intrinsics, FP16 Tensor Cores, and register tiling (ILP).

### Additional Experiments Beyond the Base Six

| Experiment | File | What It Does |
|-----------|------|-------------|
| **CPU-GPU Hybrid** | `hybrid.cu` | Split matrix work between CPU (OpenMP) and GPU, overlap computation |
| **Compute-Transfer Overlap** | `overlap.cu` | Multi-stream pipelining: copy + compute overlap with CUDA streams |
| **SFU Intrinsics** | `sfu.cu` | `__sinf`, `__cosf`, `__expf`, `__rsqrtf` vs standard math: speed/accuracy tradeoff |
| **Latency Hiding** | `latency.cu` | ILP (instruction-level parallelism) experiments: multiple independent operations per thread |
| **Register-Tiled Matmul** | `matmul_ilp.cu` | Each thread computes a submatrix in registers (TM x TN accumulators) |
| **FP16 Tensor Cores** | `matmul_half.cu` | WMMA API (`nvcuda::wmma`): 16x16x16 matrix fragments on Tensor Core units |
| **Memory Probing** | `memory_probe.cu` | Find maximum allocatable matrix sizes for the Jetson's unified memory |

### Key Files

| File | Description |
|------|-------------|
| `add.cu`, `transpose.cu`, `trace.cu`, `matmul.cu`, `inverse.cu`, `eigen.cu` | The six core operations with multiple kernel variants |
| `hybrid.cu` | CPU+GPU hybrid workload splitting |
| `overlap.cu` | Multi-stream compute/transfer overlap |
| `sfu.cu` | Special Function Unit intrinsics benchmarks |
| `latency.cu` | ILP and latency-hiding experiments |
| `matmul_ilp.cu` | Register-tiled matmul (instruction-level parallelism) |
| `matmul_half.cu` | FP16 Tensor Core GEMM using WMMA |
| `memory_probe.cu` | Maximum allocation experiments |
| `Makefile`, `run_experiments.sh`, `run_extra.sh` | Build and experiment automation |
| `smoke_test.py`, `verify_ops.py` | Python-based correctness verification |
| `jetson_cuda_report.pdf` | Full report |
| `results/` | Raw logs, CSV timings, tegrastats, build logs for every experiment |

### What's Strong (IJCNN Potential)

- **Tensor Core WMMA GEMM** — hand-written Tensor Core kernels using `nvcuda::wmma` on the Orin's Ampere cores. Few papers benchmark WMMA on Jetson specifically.
- **SFU accuracy vs speed characterization** — systematic measurement of `__expf`/`__sinf` etc. error bounds vs speedup. Useful data for precision-aware deployment.
- **Latency hiding / ILP study** — controlled experiments isolating instruction-level parallelism effects on the Orin.
- **Full experiment reproducibility** — every result has raw logs, tegrastats power data, and build logs archived.

---

## ESE566_Project2_JingJin — FNN with Tensor Cores & INT8 (Jing Jin)

**Goal:** Same FNN architecture as P2, but adds **FP16 mixed-precision training** (Tensor Cores with WMMA), **INT8 post-training quantization** (`__dp4a`), and a comprehensive experiment framework with 10 stages.

### Unique Features (Beyond P2)

| Feature | Description |
|---------|-------------|
| **Tensor Core GEMM (WMMA)** | FP16 matrix fragments via `nvcuda::wmma`, 16x16x16 tiles, used for forward/backward in mixed-precision mode |
| **INT8 Quantization** | Post-training symmetric quantization: fp32 weights -> int8, inference via `__dp4a` (4-way dot product intrinsic), per-layer scale factors |
| **Mixed-Precision Training** | FP32 master weights + FP16 forward/backward GEMMs + loss scaling to prevent gradient underflow |
| **10 Experiment Stages** | setup, baseline, incremental, latency, sizes, maxsize, params, cpugpu, sfu, precision |
| **4 Data Pipeline Modes** | `gpu` (resident), `host` (copy per batch), `async` (double-buffered pinned), `zerocopy` (mapped host memory) |

### Key Files

| File | Description |
|------|-------------|
| `fnn.cu` | Complete network: training, eval, latency, memory, selftest, gradcheck modes. INT8 quantization and inference. CUDA Graph replay. |
| `ops_gpu.cuh` | GPU kernels: 3 GEMM variants (naive/tiled/reg) + Tensor Core WMMA GEMM + INT8 `__dp4a` GEMM, softmax (warp/thread), SGD, activations, all with fused epilogues |
| `ops_cpu.h` | CPU reference backend (OpenMP), same API as GPU — used for correctness and CPU baseline |
| `data.h` | CIFAR-10, MNIST, Fashion-MNIST loaders with per-channel normalization |
| `common.h` | Config, timer, types, `real` typedef (fp32 or fp64 via `USE_DOUBLE`) |
| `Makefile` | Builds `fnn` (GPU fp32), `fnn_double` (GPU fp64), `fnn_cpu` (CPU-only) |
| `run_fnn.sh` | All 10 experiment stages automated |
| `summarize.py` | Generates `summary.md`, `summary.csv`, `epochs.csv` from raw logs |
| `results/` | Complete raw output for all experiments |
| `ESE566_Project2_JingJin.pdf` | Full report |

### GEMM Kernel Hierarchy

```
k_gemm_naive    — 1 output/thread, global memory only
k_gemm_tiled    — TILE x TILE shared memory, +1 padding, configurable unroll
k_gemm_reg      — 64x64 output/block, 4x4 register tile per thread, __launch_bounds__(256)
k_gemm_wmma     — 16x16x16 Tensor Core fragments (FP16 compute, FP32 accumulate)
k_gemm_int8     — INT8 inputs, INT32 accumulate via __dp4a, per-layer scaling
```

### What's Strong (IJCNN Potential)

- **INT8 inference with `__dp4a`** — post-training quantization with accuracy/speed tradeoff analysis on edge hardware. INT8 on Jetson is under-explored in the literature.
- **Tensor Core training on Jetson** — WMMA-based mixed-precision training (FP16 compute, FP32 master weights, loss scaling) on a power-constrained device. Most WMMA papers target data-center GPUs.
- **Three precision tiers in one framework** — fp32 training -> fp16 Tensor Core inference -> INT8 `__dp4a` inference, all in the same codebase, all benchmarked on the same model/dataset.
- **Loss scaling for mixed precision** — prevents gradient underflow in FP16 backprop, a technique from Micikevicius et al. (2018) implemented from scratch.

---

## Cross-Project Comparison

| Capability | P1 (Faisal) | P1 (JingJin) | P2 (Faisal) | P2 (JingJin) |
|-----------|:-----------:|:------------:|:-----------:|:------------:|
| Naive GEMM | x | x | x | x |
| Tiled GEMM (shared mem) | x | x | x | x |
| Register-blocked GEMM | x | x | x | x |
| `__launch_bounds__` | x | x | x | x |
| Fused bias+activation | | | x | x |
| Transposed operands (TA/TB) | | x | x | x |
| FP16 Tensor Cores (WMMA) | | x | | x |
| INT8 `__dp4a` quantization | | | | x |
| Mixed-precision training | | | | x |
| SFU intrinsics | x | x | x | x |
| CUDA Streams / overlap | x | x | x | x |
| CUDA Graphs | | | x | x |
| Zero-copy / pinned memory | x | x | x | x |
| CPU+GPU hybrid | x | x | | x |
| Warp-shuffle reductions | x | x | x | x |
| Backpropagation | | | x | x |
| Numerical gradient check | | | x | x |
| Incremental retraining | | | x | x |
| Single-image GEMV | | | x | |
| Correctness tests | 103 | Python | 137 | selftest+gradcheck |

---

## IJCNN 2027 — What's Publishable?

None of these projects are IJCNN-ready as standalone submissions (they implement known techniques, not novel algorithms). However, **combining elements across the projects creates several viable research angles:**

### Angle 1: Edge-Optimized Mixed-Precision Neural Network Inference (Strongest)

**USP:** A systematic study of **fp32 -> fp16 (Tensor Core) -> INT8 (`__dp4a`) inference** on the Jetson Orin, with hand-written kernels that bypass framework overhead.

- Combine P2 (Faisal)'s sub-millisecond GEMV inference with P2 (JingJin)'s INT8 quantization
- Measure accuracy vs latency vs power (tegrastats data already collected) across all three precision tiers
- Compare against TensorRT and PyTorch as baselines
- **Why IJCNN cares:** Edge deployment is a hot topic; most papers use frameworks and don't characterize the hardware this deeply

### Angle 2: Kernel Fusion Impact on Training Throughput

**USP:** Quantified comparison of **fused vs unfused GEMM epilogues** (bias + activation + derivative baked into the matmul kernel) for neural network training on memory-bandwidth-limited hardware.

- Both P2 projects fuse operations; bench.cu already measures the speedup
- Add a roofline model analysis showing the transition from compute-bound to memory-bound
- **Why IJCNN cares:** Kernel fusion is what makes frameworks like PyTorch 2.0/Triton fast, but few papers show the effect on small-scale edge training

### Angle 3: Continual Learning Under Memory Constraints

**USP:** Incremental retraining (replay vs fine-tune vs retrain) on a **7.6 GB memory-limited edge GPU**, with quantitative forgetting curves.

- Expand the existing replay study with established baselines (EWC, PackNet, progressive nets)
- The memory constraint forces interesting trade-offs that don't exist on data-center GPUs
- **Why IJCNN cares:** Continual learning is a major IJCNN topic; the edge-constrained angle is novel

### Angle 4: WMMA Tensor Core Performance on Embedded Ampere

**USP:** First detailed characterization of **WMMA API performance on Jetson Orin** (sm_87) for neural network workloads.

- JingJin's P1 has standalone WMMA GEMM benchmarks; P2 uses it for training
- Compare hand-written WMMA vs hand-written FP32 GEMM vs cuBLAS
- Analyze where Tensor Cores help and where they don't (small matrices, memory-bound regimes)
- **Why IJCNN cares:** Most Tensor Core papers target A100/H100; embedded Ampere is undercharacterized

---

## Build & Run

Each project has its own build instructions. All require:
- NVIDIA Jetson Orin (or any CUDA GPU with sm_87+ for Tensor Core/INT8 features)
- CUDA Toolkit 12.6+
- `nvcc` compiler

```bash
# Faisal's P1: build, verify and run all six benchmarks (~11 min)
cd ESE566_P1
./run_all.sh                 # or: ./run_all.sh --quick

# Faisal's P2: needs the datasets in ESE566_P2/data/ (see ESE566_P2/RUN_REPORT.md, section 13)
cd ESE566_P2
./run_all.sh                 # everything (~20 min); QUICK=1 ./run_all.sh for a fast check

# Huijun Han's P3: check every placement against CPU logits (use `board` for the full run)
(cd Project3_submission/Project3 && python3 experiment.py smoke)

# Example: build and run JingJin's P2
cd ESE566_Project2_JingJin/code/fnn_project
bash get_data.sh          # download datasets
make                      # build ./fnn
./fnn --mode selftest     # verify correctness
./fnn --dataset cifar10 --data-dir data/cifar10 --hidden 1024,1024 --epochs 30
```

---

## Platform

All experiments run on the **NVIDIA Jetson Orin Nano Super**:
- GPU: Ampere sm_87, 8 SMs, 1024 CUDA cores
- Memory: 7.6 GB unified LPDDR5 (shared CPU/GPU)
- Power: 25W MAXN_SUPER mode
- CUDA: 12.6
- Tensor Cores: 3rd generation (FP16/INT8)

---

## Authors

- **Faisal** — ESE566_P1, ESE566_P2
- **Huijun Han** — Project3_submission
- **Jing Jin** (jing.jin.4@stonybrook.edu) — ESE566_Project_JingJin, ESE566_Project2_JingJin
