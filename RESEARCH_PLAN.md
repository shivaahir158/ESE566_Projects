# Research Plan: Speeding Up Neural Networks with CUDA on the Jetson Orin

## What This Is About

The goal is to make neural networks run faster on an NVIDIA Jetson Orin by writing better CUDA code. Not by using someone else's library (like cuBLAS or PyTorch), but by understanding exactly what happens inside the GPU and writing kernels that use the hardware as efficiently as possible.

The long-term target is making a large language model (Qwen) run fast enough for code generation on the Jetson. But we start small: first matrix operations, then a simple classifier (MLP), then work our way up.

---

## What's Already Been Done (The Foundation)

### Project 1 (ESE566_P1) — Matrix Operations

This project implemented six matrix operations from scratch in CUDA:

**What it proved:**
- A naive matrix multiply (one thread per output element, reading from slow global memory) is terribly slow
- Shared memory tiling (loading a small block into fast on-chip memory, then computing from there) gives a huge speedup
- Register blocking (each thread computes multiple outputs, keeping partial sums in registers) pushes it further
- `__launch_bounds__` (telling the compiler how many threads per block you'll use) lets the compiler allocate registers more aggressively
- The final register-blocked kernel hit **809 GFLOPS** — that's a lot for hand-written code on a 15W chip

**Key insight from P1:** The biggest performance factors are:
1. How many times each number loaded from memory gets reused (data reuse)
2. How many registers each thread uses (register pressure)
3. Whether the inner loop is unrolled (loop unrolling)
4. How threads are organized into blocks, and blocks onto SMs (occupancy)

These factors interact with each other. More registers per thread means fewer threads can run simultaneously (lower occupancy), but each thread does more useful work. Finding the sweet spot is the core research problem.

### Project 2 (ESE566_P2) — Neural Network from Scratch

This project built a complete feedforward neural network (multilayer perceptron / MLP) using the matrix kernels from P1. Everything runs on the GPU:

**What it does:**
```
Image pixels --> [Matrix multiply + bias + ReLU] x N layers --> Softmax --> Predicted class
```

**Training (learning from data):**
1. **Forward pass**: push images through the network, get predictions
2. **Loss**: measure how wrong the predictions are (cross-entropy)
3. **Backward pass**: compute how each weight contributed to the error (backpropagation)
4. **Update**: adjust weights to reduce the error (SGD with momentum)

**What makes P2 special:**
- Every operation is a hand-written CUDA kernel — no frameworks
- The GEMM (matrix multiply) has three optimization levels: naive, tiled, register-blocked
- **Kernel fusion**: instead of running separate kernels for "multiply", "add bias", and "apply ReLU", these are fused into one kernel. The activation function runs inside the GEMM's store step. This avoids writing results to slow memory and reading them back.
- **Mixed-precision inference**: weights stored in FP16 (half the memory) but accumulated in FP32 (full accuracy)
- **Single-image inference in 0.49ms** (~2000 images/second) — fast enough for real-time applications
- **137 correctness tests** including numerical gradient checking

**Key results:**

| What | Number |
|------|--------|
| CIFAR-10 accuracy | 58.8% |
| Fashion-MNIST accuracy | 89.3% |
| MNIST accuracy | 98.1% |
| Training speed | 19,700 images/sec |
| Single-image latency | 0.49 ms |
| Best GEMM speed | 809 GFLOPS |

---

## The Research Direction (What Comes Next)

The professor outlined a four-stage plan. Here's what each stage means and how to do it.

---

### Stage 1: Understand What Makes Kernels Fast or Slow

**What this means in plain language:**

When you run a CUDA kernel, its speed depends on many things. The key ones are:

- **Registers per thread**: Each SM has a fixed number of registers (on the Orin: 65,536 per SM). If your kernel uses 32 registers per thread and you launch 256 threads per block, that's 32 × 256 = 8,192 registers per block. The SM has 65,536, so you can fit 8 blocks (= 2,048 threads) on one SM. But if your kernel uses 64 registers per thread, now each block needs 16,384 registers, so only 4 blocks fit (= 1,024 threads). Fewer threads means less ability to hide memory latency.

- **Shared memory per block**: Similar story. Each SM has limited shared memory. Bigger tiles use more shared memory, which means fewer blocks can run simultaneously.

- **Occupancy**: The fraction of the SM's thread slots that are actually filled. Higher occupancy generally means better latency hiding (while one warp waits for memory, another warp runs). But sometimes lower occupancy with more registers per thread (more work per thread) wins.

- **Memory access patterns**: Coalesced reads (neighboring threads read neighboring addresses) are fast. Strided or random reads are slow. Bank conflicts in shared memory serialize what should be parallel.

- **Instruction-level parallelism (ILP)**: If a thread has multiple independent operations, the hardware can pipeline them even when occupancy is low. Register blocking gives ILP because the TM × TN accumulators are all independent.

**What to actually do:**

1. **Re-run the P2 benchmarks** (`bench.cu`) and study the output carefully. For each kernel variant, note: registers/thread (from `kernel_info()`), shared memory/block, blocks/SM, occupancy, and GFLOPS.

2. **Build a table** like this for the GEMM kernels:

   | Kernel | Regs/Thread | Smem/Block | Blocks/SM | Occupancy | GFLOPS |
   |--------|------------|------------|-----------|-----------|--------|
   | naive | ? | 0 | ? | ?% | ? |
   | tiled 16×16 | ? | 2×16×17×4 B | ? | ?% | ? |
   | regtiled 64×64 | ? | ? | ? | ?% | ? |
   | regtiled + __launch_bounds__ | ? | ? | ? | ?% | ? |

3. **Vary one thing at a time** and measure:
   - Change `--maxrregcount` (32, 48, 64, 96, 128) → see how register pressure affects occupancy and GFLOPS
   - Change tile size (8, 16, 32) → see how shared memory usage affects blocks/SM
   - Change TM/TN in the register-blocked kernel (2×2, 4×4, 8×8) → see how ILP vs occupancy trades off
   - Turn fusion on/off → measure the speedup from avoiding extra memory traffic

4. **Use NVIDIA tools**:
   - `nvprof` or Nsight Compute to get actual memory throughput, compute throughput, stall reasons
   - `cuobjdump -sass` to see the actual instructions (FFMA count, MUFU count, memory instructions)

**What you'll learn:** Which factors matter most for the neural network GEMM sizes (not just large square matrices, but the actual shapes used in training: batch × hidden, hidden × hidden, hidden × classes).

---

### Stage 2: Build a Mathematical Model of GPU Execution

**What this means in plain language:**

Right now, the approach to optimization is "try different settings, measure, pick the best." That works, but it's slow and doesn't explain *why*. A model predicts performance from the kernel's properties before you run it.

**The simplest useful model: the Roofline Model**

Every kernel is either:
- **Compute-bound**: the GPU's arithmetic units are the bottleneck. Speed is limited by FLOPS.
- **Memory-bound**: the GPU's memory bandwidth is the bottleneck. Speed is limited by bytes/second.

The **arithmetic intensity** of a kernel = FLOPS / Bytes loaded from memory.

For a matrix multiply C = A × B (all N × N):
- FLOPS = 2 × N³ (each of N² outputs needs N multiply-adds)
- Bytes loaded = 3 × N² × 4 (read A, read B, write C)
- Arithmetic intensity = 2N³ / (3 × 4 × N²) = N/6

For N = 1024: intensity = 170 FLOP/byte. The Orin's peak is ~275 GFLOPS compute and ~68 GB/s bandwidth. The crossover is at ~4 FLOP/byte. So matmul at N=1024 is deeply compute-bound. Good — that means we should focus on maximizing FLOPS utilization.

But for bias addition (N² adds, N² reads, N² writes): intensity = 1/8 FLOP/byte. That's memory-bound. No amount of compute optimization helps — we need to reduce memory traffic. This is exactly why **kernel fusion** matters: fusing bias+activation into the GEMM avoids the separate memory round-trip.

**How to build the model:**

```
Predicted time = max(compute_time, memory_time)

compute_time = total_FLOPS / (peak_GFLOPS × utilization_factor)
memory_time  = total_bytes / (peak_bandwidth × efficiency_factor)
```

The utilization and efficiency factors depend on:
- Occupancy (affects latency hiding → affects utilization)
- Coalescing (affects memory efficiency)
- Bank conflicts (affects shared memory efficiency)
- Pipeline stalls (affects compute utilization)

**The Markov-chain model (professor's suggestion):**

The idea is to model the execution of a warp as a Markov chain where the states represent what the warp is doing:
- State "compute": executing arithmetic instructions
- State "smem_load": loading from shared memory
- State "gmem_load": waiting for a global memory load
- State "sync": waiting at a `__syncthreads()` barrier

Transition probabilities come from the kernel's instruction mix. The steady-state distribution tells you what fraction of time is spent computing vs waiting. This gives a more accurate prediction than the simple roofline because it captures the interaction between occupancy, ILP, and memory latency.

**What to actually do:**

1. Start with the roofline model. Plot your measured GFLOPS against arithmetic intensity for each kernel. See where they fall relative to the theoretical peaks.

2. For the GEMM kernels specifically, build a spreadsheet model:
   - Input: N, TILE, TM, TN, registers/thread
   - Compute: occupancy, shared memory loads per output, global memory loads per output, FLOPS per output
   - Predict: time per output, total time, GFLOPS
   - Compare against measured GFLOPS

3. If the simple model doesn't explain the results (e.g., why does `__launch_bounds__` help so much? why does the optimal tile size change with N?), that's where the Markov chain comes in. The Markov chain can model the stall patterns that the roofline misses.

---

### Stage 3: Optimize the MLP (The Research Core)

**What this means in plain language:**

P2 already has a working MLP. The research is to make it **measurably faster** using the understanding from Stages 1-2, and to explain *why* each optimization works using the model.

**The operations that matter in an MLP:**

For a network with batch size B, hidden width H, L layers:

| Operation | Shape | FLOPS | Called |
|-----------|-------|-------|--------|
| Forward GEMM | (B × H) × (H × H) | 2BH² | L-1 times |
| Forward GEMM (last) | (B × H) × (H × C) | 2BHC | 1 time |
| Backward GEMM (weight grad) | (H × B)^T × (B × H) = (H × H) | 2BH² | L-1 times |
| Backward GEMM (input grad) | (B × H) × (H × H)^T | 2BH² | L-1 times |
| Softmax + cross-entropy | B × C | ~5BC | 1 time |
| SGD update | H² per layer | 3H² (read W, dW, V; write W, V) | L times |
| Bias gradient (column sum) | B × H | BH | L times |

The GEMMs completely dominate. For B=128, H=1024, L=3: forward GEMMs = 2 × 128 × 1024² × 2 = 537M FLOPS. Softmax = 5 × 128 × 10 = 6,400 FLOPS. The GEMMs are 99.99% of the work.

**Specific optimization targets:**

1. **Tune the GEMM for MLP shapes, not just square matrices**

   The P2 GEMM was benchmarked on square matrices (N×N × N×N). But in an MLP, the shapes are:
   - Forward: (128 × 1024) × (1024 × 1024) — tall-and-skinny × square
   - Last layer: (128 × 1024) × (1024 × 10) — tall-and-skinny × tall-and-thin
   - Weight grad: (1024 × 128)^T × (128 × 1024) — transposed

   The optimal tile size and thread configuration may be different for these shapes. A 64×64 tile is great for 4096×4096 matmul, but for a 128×10 output, you only need 2×1 tiles — most threads are wasted.

   **Action**: Benchmark the register-blocked GEMM at the actual MLP shapes. Try different BM/BN/BK configurations. The model from Stage 2 should predict which configuration is best.

2. **Fuse more operations**

   P2 already fuses bias+activation into the GEMM epilogue. What else can be fused?
   - **Forward + backward of the same layer**: not possible (backward needs the forward output of all layers first)
   - **Weight update into the backward GEMM**: the weight gradient GEMM writes dW, then a separate SGD kernel reads dW, V, W and writes W, V. If the GEMM could accumulate directly into the momentum buffer, that saves one round-trip.
   - **Multiple narrow GEMMs**: the last-layer GEMM (B×H → B×10) and the softmax are both tiny. Fuse them into one kernel.

3. **Use Tensor Cores (WMMA)**

   The Orin has Tensor Core units that do 16×16×16 matrix multiply-accumulate in one instruction on FP16 data. P2 doesn't use them. Adding WMMA support (following JingJin's approach from his P2) could give a significant speedup for the hidden-layer GEMMs, where the matrices are large enough to benefit.

   **Action**: Implement a WMMA-based GEMM for the forward and backward passes. Compare against the hand-written FP32 register-blocked GEMM. Measure: speedup, accuracy loss, training convergence.

4. **Quantize for inference**

   After training in FP32, convert weights to INT8 and use `__dp4a` for inference. This does 4 multiply-adds per instruction instead of 1. JingJin's P2 has a working implementation — study it, understand it, write your own.

5. **Pipeline the training loop**

   P2's `HostPipe` does double-buffered data loading. But the training loop is still synchronous: forward → backward → update → next batch. With CUDA streams, you can overlap:
   - Batch N+1 data loading (stream 2) with batch N backward+update (stream 1)
   - Or even overlap different layers' backward passes if they're independent

6. **CUDA Graphs for inference**

   P2 already has CUDA Graph support. Measure the launch overhead savings. For single-image inference with many small kernel launches, graphs can be significant.

**How to measure and report:**

For each optimization:
1. Measure baseline (P2's current code) on the exact same hardware, data, and hyperparameters
2. Apply ONE change
3. Measure again
4. Compute speedup = baseline_time / optimized_time
5. Use the model from Stage 2 to explain WHY it's faster (e.g., "register blocking increased arithmetic intensity from X to Y, moving the kernel from memory-bound to compute-bound")
6. Check accuracy is unchanged (or quantify the accuracy loss)

**Target metrics:**
- Training throughput (images/second)
- Single-image inference latency (milliseconds)
- GFLOPS achieved vs theoretical peak (utilization %)
- Power efficiency (images/second/watt, using tegrastats)

---

### Stage 4: Toward LLM Inference (Longer Term)

**What this means in plain language:**

A large language model like Qwen is, at its core, a stack of matrix multiplies — just much bigger and with extra operations (attention, layer norm, rotary embeddings). If you can make GEMM fast for the MLP, the same techniques apply to the LLM.

**What's different about LLMs vs MLPs:**

| Aspect | MLP (P2) | LLM (Qwen) |
|--------|----------|-------------|
| Weight matrices | 1024 × 1024 | 4096 × 4096 or larger |
| Batch size | 128 (training) or 1 (inference) | 1 (autoregressive generation) |
| Precision | FP32 | FP16 or INT4/INT8 |
| Memory | Weights fit in 7.6 GB easily | Qwen-1.8B = ~3.6 GB in FP16, tight fit |
| Key operation | GEMM | GEMM + Attention (which is also GEMM) |
| Generation | One forward pass | Autoregressive: one token at a time, each depending on the previous |

**The main challenges for LLM inference on Jetson:**

1. **Memory**: Qwen-1.8B barely fits. Need INT4 or INT8 quantization to fit larger models.
2. **Latency per token**: Autoregressive generation means you run the entire model once per output token. At 0.49ms per MLP forward pass, that's promising, but LLMs have many more layers.
3. **KV cache**: Attention requires storing keys and values from all previous tokens. This grows with sequence length and competes with weights for memory.
4. **Attention kernels**: Self-attention is not just GEMM — it's softmax(QK^T/sqrt(d))V, which has different memory access patterns.

**What you'd actually do:**

1. Start by profiling an existing Qwen inference (e.g., llama.cpp compiled for Jetson). Identify where time is spent.
2. Replace the GEMM with your optimized version. Measure the speedup.
3. Implement INT4/INT8 weight quantization (building on the INT8 from JingJin's P2 and extending to 4-bit).
4. Write a custom attention kernel optimized for the Orin's memory hierarchy.

This is the long-term goal. The MLP work in Stage 3 builds the skills and tools for this.

---

## Practical Roadmap

### Phase 1: Learn and Reproduce (Weeks 1-3)

**Goal**: Understand every line of P2's code and be able to modify it.

- [ ] Read `fnn_kernels.cuh` line by line. For each kernel, write a one-paragraph explanation of what it does and why it's written that way.
- [ ] Run `verify.cu` — all 137 tests should pass.
- [ ] Run `bench.cu` — record baseline numbers on your Jetson.
- [ ] Modify one kernel (e.g., change the tile size in `gemm_tiled`) and see how it affects performance. Make sure tests still pass.
- [ ] Write a small standalone CUDA program that does one matrix multiply using the register-blocked kernel. This proves you can write CUDA yourself.

### Phase 2: Measure and Model (Weeks 4-6)

**Goal**: Build the performance model from Stage 2.

- [ ] Collect data: for each GEMM variant and shape, record registers, shared memory, occupancy, GFLOPS.
- [ ] Build the roofline plot for the Orin (peak GFLOPS vs peak bandwidth, plot your kernels).
- [ ] Build a spreadsheet model that predicts GFLOPS from kernel parameters.
- [ ] Identify where the model's predictions don't match reality — these are the interesting cases.
- [ ] Read the professor's Markov-chain paper. Try to apply it to one kernel.

### Phase 3: Optimize the MLP (Weeks 7-12)

**Goal**: Measurably faster MLP training and inference, with model-based explanations.

- [ ] Tune the GEMM for actual MLP shapes (not just square).
- [ ] Add WMMA Tensor Core support for hidden-layer GEMMs.
- [ ] Implement INT8 inference with `__dp4a`.
- [ ] Try additional fusion (e.g., fuse softmax+loss into one kernel, fuse SGD into backward GEMM).
- [ ] Pipeline optimization: overlap data loading with computation.
- [ ] For each optimization: baseline → change → measure → explain with model.
- [ ] Write up results: speedup table, roofline plots, model predictions vs reality.

### Phase 4: Toward LLMs (Weeks 13+)

**Goal**: Apply MLP optimization skills to LLM inference.

- [ ] Profile Qwen inference on Jetson (using an existing framework as baseline).
- [ ] Replace GEMM with your optimized kernel.
- [ ] Implement INT4 quantization.
- [ ] Write custom attention kernel.
- [ ] Measure tokens/second, compare against baseline.

---

## Important Notes

### What You Can and Cannot Use

The professor was clear:

**You CAN:**
- Study JingJin's code to learn CUDA patterns and techniques
- Use P1 and P2 as a starting point for understanding the operations
- Reference their results as baselines to compare against
- Use the same datasets and experimental methodology

**You CANNOT:**
- Submit JingJin's code as your own work
- Include their existing kernels in your thesis without writing your own
- Skip the learning process — the point is that YOU understand the GPU

The path forward is:
1. Read and understand their code
2. Write your own implementations based on that understanding
3. Your implementations should reflect your own design choices, optimizations, and experiments
4. Your thesis contribution is the performance model + the optimizations guided by that model

### What Makes This Research (Not Just Engineering)

Building fast CUDA kernels is engineering. What makes it research is:

1. **The model**: A mathematical model that predicts GPU kernel performance from its parameters. This is a contribution because it helps others optimize their code without exhaustive search.

2. **The analysis**: Explaining WHY each optimization works in terms of the hardware. Not just "register blocking is 3× faster" but "register blocking increases arithmetic intensity from 16 to 64 FLOP/byte, moving the kernel from the memory-bound to the compute-bound regime on the roofline."

3. **The methodology**: Systematic, controlled experiments that change one variable at a time, with reproducible results.

4. **The application**: Demonstrating that the model-guided optimizations actually speed up a real workload (MLP training, MLP inference, eventually LLM inference) on a real, power-constrained device.

---

## File Reference

All code lives in the `ESE566_Projects` repository:

```
ESE566_Projects/
├── ESE566_P1/                  # Faisal's Project 1 — Matrix Operations
│   ├── common.h                # Utilities, timers, CLI, RNG
│   ├── kernels.cuh             # Reusable tiled transpose and matmul
│   ├── matmul.cu               # Matrix multiply benchmarks (the most relevant file)
│   ├── addition.cu             # Matrix addition (memory-bound baseline)
│   ├── transpose.cu            # Transpose (memory access pattern study)
│   ├── trace.cu                # Reduction (warp shuffle study)
│   ├── inverse.cu              # Gauss-Jordan + Newton-Schulz
│   ├── eigen.cu                # Jacobi eigenvalues + power iteration
│   ├── verify.cu               # 103 correctness tests
│   └── ESE566_Report.pdf       # Report
│
├── ESE566_P2/                  # Faisal's Project 2 — Neural Network (THE KEY PROJECT)
│   ├── fnn_kernels.cuh         # ALL GPU kernels: 3 GEMM variants, activations, softmax, SGD
│   ├── fnn.h                   # Network framework: Fnn<T>, CpuFnn<T>, HostPipe, CUDA graphs
│   ├── infer_kernels.cuh       # Mixed-precision inference: GEMM, GEMV, argmax
│   ├── common.h                # Utilities
│   ├── data.h                  # Dataset loading
│   ├── train.cu                # Training driver
│   ├── infer.cu                # Inference driver (latency, precision comparison)
│   ├── bench.cu                # Comprehensive benchmarks (START HERE for Stage 1)
│   ├── verify.cu               # 137 correctness tests
│   └── ESE566_Project2.pdf     # Report
│
├── ESE566_Project_JingJin/     # JingJin's P1 (reference — study but don't copy)
│   └── code/nano_matrix_project/
│       ├── matmul_ilp.cu       # Register tiling + double buffering (study this)
│       ├── matmul_half.cu      # FP16 + Tensor Core WMMA (study this)
│       ├── latency.cu          # Occupancy vs ILP study (study this)
│       ├── sfu.cu              # SFU accuracy vs speed (study this)
│       └── ...
│
└── ESE566_Project2_JingJin/    # JingJin's P2 (reference — study but don't copy)
    └── code/fnn_project/
        ├── ops_gpu.cuh         # WMMA GEMM + INT8 __dp4a GEMM (study these)
        ├── fnn.cu              # Mixed-precision training, INT8 inference, CUDA graphs
        └── ...
```

**Where to start reading:**
1. `ESE566_P2/fnn_kernels.cuh` — the GEMM kernels (lines 1-200 especially)
2. `ESE566_P2/bench.cu` — how the benchmarks work
3. `ESE566_P2/fnn.h` — how the network uses the kernels
4. `ESE566_P1/matmul.cu` — the register-blocked kernel and `__launch_bounds__`
