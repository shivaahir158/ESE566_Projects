# ESE566 Project 1: Full Benchmark Run Report (11 Dec 2026)

This report covers one **full run** of the Project 1 matrix benchmarks on the Jetson Orin: how it was built and run, what each program measures, what the numbers mean, and what they show about the hardware.

All raw data is in [`results/20261211_164116/`](results/20261211_164116/):
- `results.csv`: every measurement (1 364 rows)
- one `.log` file per program, with its full console output
- `run_info.txt`: GPU, driver and CUDA version

**Contents**
1. [Summary](#1-summary)
2. [Hardware and software](#2-hardware-and-software)
3. [What was run, and how](#3-what-was-run-and-how)
4. [How the metrics are measured](#4-how-the-metrics-are-measured)
5. [Correctness](#5-correctness)
6. [Results by operation](#6-results-by-operation): [6.1 Transpose](#61-transpose), [6.2 Trace](#62-trace), [6.3 Addition](#63-addition), [6.4 Matrix multiply](#64-matrix-multiply), [6.5 Inverse](#65-inverse), [6.6 Eigenvalues](#66-eigenvalues)
7. [Conclusions across all six operations](#7-conclusions-across-all-six-operations)
8. [Changes made to the project](#8-changes-made-to-the-project)
9. [Caveats](#9-caveats)
10. [How to reproduce](#10-how-to-reproduce)

---

## 1. Summary

| | Result |
|---|---|
| **Correctness** | **103 / 103** GPU-vs-CPU checks pass, at n = 4, 37, 256 and 1000 |
| **Run** | All 6 programs finished. Default sizes go up to n = 8192; 5 timed repeats per measurement. Total time 11 min |
| **Fastest matrix multiply of the project's own kernels** | **680 GFLOPS** at n = 512 and 649 GFLOPS at n = 4096 (register-blocked, 128×128 tile, 8×8 outputs per thread) |
| **cuBLAS reference** | **1 195 GFLOPS** (n = 2048). The best own kernel reaches **54–57 %** of cuBLAS at large n |
| **GPU vs 6-core CPU** (OpenMP) | Matrix multiply: **28×** (own kernel) / **57×** (cuBLAS) at n = 1024. Transpose: **18×**. Inverse: **2.5–3.5×**. Jacobi eigenvalues: **11×** |
| **Memory bandwidth reached** | **91 GB/s** in power iteration (n = 8192), about 89 % of the ~102 GB/s the board can do. **62–64 GB/s** in transpose and addition |
| **Biggest effects** | Register blocking: **3.0×** over shared-memory tiling. Transpose bank-conflict padding: **1.28×** at n = 4096 (2.1× at n = 256). Zero-copy versus copying in and out: **3.8×** for addition and **43×** for trace |
| **Where the CPU still wins** | Small, launch-heavy problems: inverse at n ≤ 128, Jacobi at n = 64, trace at n ≤ 1024 |

---

## 2. Hardware and software

| Item | Value |
|---|---|
| **Board** | NVIDIA Jetson Orin Nano class, integrated GPU `Orin (nvgpu)`. Power mode **25 W**. `jetson_clocks` was not used, so clocks were dynamic |
| **GPU** | Ampere **sm_87**, **8 SMs** (1 024 CUDA cores), **1 020 MHz** maximum |
| **Per SM** | 65 536 registers, 164 KB shared memory (48 KB per block), up to 1 536 resident threads |
| **L2 cache** | 2 MB (as reported by `cudaGetDeviceProperties`) |
| **Memory** | **7.5 GB LPDDR5 shared by CPU and GPU**, 128-bit bus. Only **~2–3 GB was free** during the run |
| **CPU** | 6-core Arm Cortex-A78AE, used for the OpenMP baselines |
| **Software** | Jetson Linux R39.2, driver 595.113, **CUDA 13.2**, `nvcc -O3 -std=c++17 -arch=sm_87 -Xcompiler -fopenmp`, cuBLAS for the reference |

**Theoretical limits used for comparison:**
- **fp32 peak:** 1 024 cores × 2 FLOP per FMA × 1.02 GHz ≈ **2.09 TFLOPS**.
- **fp64 peak:** about 1/64 of fp32, ≈ **33 GFLOPS**.
- **DRAM bandwidth:** about **102 GB/s** on paper.

---

## 3. What was run, and how

```bash
./run_all.sh        # no options: each program's default sizes, 5 repeats
```

`run_all.sh` works in four steps:
1. Builds each `.cu` file into `bin/` (with OpenMP; matmul also with `-DUSE_CUBLAS -lcublas`).
2. Runs `bin/verify` and stops if anything fails.
3. Runs the six benchmarks.
4. Collects every `RESULT,…` line into `results.csv`.

| Program | Sizes n | Run time | Notes |
|---|---|---:|---|
| verify | 4, 37, 256, 1000 | 1 s | 103 checks |
| transpose | 256 … 4096 (8192 skipped) | 7 s | fp32 and fp64 |
| trace | 256 … 8192 | 2 s | |
| addition | 256 … 4096 (8192 skipped) | 8 s | |
| matmul | 128 … 4096 | 88 s | CPU baseline only up to 1024 |
| inverse | 64 … 4096 | 371 s | CPU up to 1024. At n ≥ 2048 each case runs once. At 4096 only R4, R8 and Newton–Schulz run |
| eigen | 64 … 8192 | 180 s | Jacobi up to 2048 (fp64 "naive" only up to 1024). CPU Jacobi up to 256. Power iteration at all sizes |

**Skipped sizes.** At n = 8192 the program checks free memory before each test and skips any that won't fit. This skipped **transpose** (needed 2 560 MB, 2 291 MB free) and **addition** (needed 2 355 MB, 1 974 MB free). They appear as `SKIPPED_out_of_memory` rows in the CSV. Other programs and the desktop were using about half of the shared 7.5 GB.

**Inputs.** The test matrices are random values in [-1, 1) from a fixed-seed generator, so every run uses identical inputs. Eigenvalue tests use random **symmetric** matrices.

---

## 4. How the metrics are measured

Each CSV row has these columns: `op, variant, precision, n, config, ms, metric, unit, err`.

- **`variant` / `config`:** which implementation was run, and its launch settings. For example `thr32x8` is the thread-block shape, `blk128` the number of blocks, and `BM64_BN64_BK8_TM4_TN4` the tile sizes. Configs also record stream count, CPU share (`cpu_frac`), and so on.

- **`ms`:** time per run in milliseconds.
  - **GPU kernels** (`time_gpu` in `common.h`): one untimed warm-up run, then `reps` runs back to back, timed with CUDA events. The value is the **average**.
  - **End-to-end, streams and hybrid tests:** the **best** of the repeats. These include the copies.
  - **CPU code:** wall-clock time.
  - **Slow cases:** Jacobi at n ≥ 512 and inverse at n ≥ 2048 run **once**.

- **`metric`:** throughput, worked out from a formula. These are "effective" figures, not hardware counters.

  | Operation | Formula |
  |---|---|
  | Transpose | 2·n²·bytes / time (one read and one write per element) |
  | Addition | 3·n²·bytes / time (two reads and one write) |
  | Trace | 4n bytes / time (only the diagonal) |
  | Matrix multiply, inverse | 2n³ / time |
  | Jacobi | 6n³·sweeps / time |
  | Power iteration | iterations·n²·bytes / time |

- **`err`:** accuracy check against a reference.

  | Operation | What `err` is |
  |---|---|
  | Transpose, addition, matmul | Largest difference from the CPU result |
  | Trace | Relative error, against an fp64 reference |
  | Inverse | max\|A·X − I\| |
  | Jacobi | Largest eigenvalue difference from the CPU (n ≤ 256). For larger n, the check that the eigenvalues sum to the trace and their squares to ‖A‖²_F |
  | Power iteration | Relative difference in λ from the CPU (residual at n = 8192) |

---

## 5. Correctness

`verify.cu` `#include`s all six benchmark files, so it tests exactly the kernels that were benchmarked. It compares each one against simple C code:

| Size n | Purpose | Checks |
|---|---|---:|
| 4 | Small enough to print the matrices | 27 |
| 37 | Odd size: checks the edge handling | 26 |
| 256 | Normal size | 26 |
| 1000 | Large size, not a power of two | 24 |

**Result: 103 PASS, 0 FAIL.** Transpose and addition match exactly. The fp32 matrix multiply is within 8e-5 at n = 1000, the fp64 inverse residual is 8e-14, and the fp32 eigenvalues are within 5e-4.

The benchmarks also check every result they time. All errors stayed at the expected level for each precision, except fp16 matrix multiply with fp16 accumulation (see [6.4](#64-matrix-multiply)).

---

## 6. Results by operation

### 6.1 Transpose

**What it does:** B = Aᵀ. There is no arithmetic, only memory traffic. The difficulty is that reading A row by row means writing B column by column (or the other way round), so one side of the copy is always strided.

![Transpose bandwidth vs n](report_figures/bandwidth_vs_n.png)

**fp32, n = 4096 (64 MB per matrix):**

| Variant | Config | Time (ms) | GB/s | vs 6-core CPU |
|---|---|---:|---:|---:|
| CPU, 1 thread | | 176.7 | 0.8 | |
| CPU, OpenMP blocked | 32×32 blocks | 39.7 | 3.4 | 1× |
| Naive | 32-wide blocks (any shape) | 9.95 | 13.5 | 4× |
| Naive | 8×8 threads | 3.76 | 35.7 | 11× |
| Tiled, no padding | 32×32 tile, 32×8 threads | 2.76 | 48.6 | 14× |
| **Tiled, +1 padding** | **32×32 tile, 32×8 threads** | **2.16** | **62.2** | **18×** |
| Tiled, +1 padding | 32×32 tile, 32×32 threads | 5.34 | 25.1 | |
| Plain copy (reference) | 32×8 | 2.81 | 47.8 | |
| Zero-copy (mapped host memory) | tiled, padded | 3.06 | 43.9 | |
| Copy in + kernel + copy out, pinned | | 20.7 | 6.5 | |
| Same, pageable memory | | 61.9 | 2.2 | |

**What the numbers show:**

- **The padded tile is the best kernel at every size.**
  - At 4096 it reaches 62 GB/s, about 61 % of the DRAM limit.
  - It is **28 % faster than the same tile without padding**. At n = 256 the difference is 2.1×; at 2048 the fp64 version is 1.5× faster.
  - The reason is bank conflicts. Without padding, the 32 threads of a warp reading one column of a `[32][32]` float tile all hit the same shared-memory bank, so the reads happen one after another. Declaring the tile `[32][33]` shifts each row by one bank, which removes the conflicts.
  - The gain is smallest at large n because DRAM is then the main limit anyway.

- **It is even faster than the "plain copy" reference** (62.2 vs 47.8 GB/s). Both move the same bytes, but in the copy kernel each thread handles one element. The tiled kernel's 32×8 threads each move 4 elements, which keeps more loads in flight.

- **Naive kernels get 2.6–3.7× slower when a block is 32 threads wide.**
  - With a 32-wide block, each warp's 32 writes go to 32 different rows, so they cannot be combined into one memory transaction. All 32-wide shapes land at the same 13.5 GB/s, whatever the block height.
  - The 8×8 shape (35.7 GB/s) splits each warp into 4 rows of 8. Reads come in 32-byte pieces and writes in groups of 4, which the L2 cache can partly combine.

- **The 1 024-thread block (32×32) is 2.5× slower than 32×8.**
  - Only one such block fits per SM (occupancy 66.7 %), and every thread waits at the same `__syncthreads()`.
  - Smaller blocks with 4–8 elements per thread do better.

- **Copies cost far more than the transpose itself.** With pinned memory, copying in and out takes 20.7 ms against 2.2 ms for the kernel, about 10× more. Pageable memory is another 3× slower (61.9 ms).

- **fp64** transposes reach 63.5 GB/s at 4096 and up to 91.8 GB/s at 2048 (padded 32×32 tile). The n = 2048 fp64 result is the highest transpose number in the run. Some of that matrix probably stayed in L2 between the 5 repeats, so treat 91.8 as an upper bound.

### 6.2 Trace

**What it does:** sums the n diagonal elements. That is only n values, spaced 4(n+1) bytes apart. The real subject here is how to reduce values in parallel: atomics, shared-memory trees, warp shuffles, or two passes.

| | n = 512 | n = 8192 |
|---|---:|---:|
| CPU (1 thread) | **0.0008 ms** | 0.181 ms |
| Best GPU reduction (fp32) | 0.014 ms | **0.034 ms** (sequential tree, 128 threads) |
| fp32 atomics only | 0.019 ms | 0.059 ms |
| fp64 atomics (CAS loop) | 0.68 ms | **22.8 ms** |
| End to end: copy the whole matrix + kernel | 0.23 ms | **11.9 ms** |
| End to end: copy only the diagonal (`cudaMemcpy2D`) + kernel | 0.12 ms | 0.54 ms |
| End to end: zero-copy | 0.07 ms | **0.28 ms** |

**What the numbers show:**

- **A launch plus a memset costs about 7–35 µs**, and that sets the GPU time at every size.
  - At n = 512 the CPU is 18× faster, because 512 additions in cache take under 1 µs. At n = 1024 it is still 6.5× faster.
  - **The GPU wins from n = 2048** (0.007 vs 0.012 ms), and by 5× at n = 8192. The diagonal values are 8–32 KB apart, so every CPU read misses the cache and the CPU loses its advantage.

- **Choosing among reduction methods matters little here.** At n = 8192 every fp32 tree, shuffle and two-pass version lands within 0.034–0.041 ms of each other. The work is too small for the method to matter.
  - At small n the ranking is still visible: the sequential tree is 10–25 % faster than the divergent tree, and warp shuffle is the fastest single kernel.
  - Larger blocks get slower at small n, because most of their threads are idle in every tree step.

- **fp64 atomics are very slow.** At 22.8 ms, the fp64 atomic version is **600×** slower than an fp64 shuffle reduction (0.038 ms).
  - `atomicAddDbl` in `common.h` builds the fp64 add from an `atomicCAS` loop. With all threads updating the same address, most attempts fail and retry.
  - The GPU has a native `atomicAdd(double*)` (sm_60 and later) that would avoid this.

- **Copying the matrix is the real cost.** Copying the whole 256 MB matrix to read 8 192 numbers takes 11.9 ms. Copying only the diagonal takes 0.54 ms, and zero-copy, with no copy at all, takes 0.28 ms: **43× faster**.

- **The `GB/s` column means little for trace**, because the time is mostly launch overhead.

- **Repeated rows in the CSV.** At small n the shuffle kernel's grid-size sweep, `min(G×8, ceil(n/B))`, gives the same launch for several G values. That is why identical configs appear more than once. Their spread shows the measurement noise.

### 6.3 Addition

**What it does:** C = A + B. One addition per 12 bytes moved, so it is completely limited by memory speed.

**fp32, n = 4096 (64 MB per matrix):**

| Variant | Config | Time (ms) | GB/s |
|---|---|---:|---:|
| CPU, OpenMP (6 cores) | | 12.97 | 15.5 |
| CPU, OpenMP on pinned memory | | 17.48 | 11.5 |
| 2-D blocks | 32×4 | 3.57 | 56.4 |
| 1-D grid-stride loop | 512 threads × 512 blocks | 3.20 | 63.0 |
| 1-D, too few threads | 64 threads × 8 blocks | 32.85 | 6.1 |
| 1-D, one element per thread | 256 threads × 65 536 blocks | 6.45 | 31.2 |
| **float4 loads** | 256 × 16 384 | **3.12** | **64.5** |
| **Zero-copy (no copies)** | | 3.15 | 63.9 |
| Copy in + kernel + copy out | | 12.00 | 16.8 |
| Same in 8 streams | | 10.91 | 18.5 |
| CPU+GPU hybrid, 0 % on CPU (GPU only, via zero-copy) | | 3.71 | 54.2 |
| CPU+GPU hybrid, 30 % on CPU | | 5.32 | 37.8 |
| CPU+GPU hybrid, 100 % on CPU | | 7.69 | 26.2 |

**What the numbers show:**

- **At most ~64 GB/s, from three different kernels.** float4 loads, the grid-stride loop and zero-copy all top out at about 63–64 GB/s, or **63 %** of the paper DRAM speed. That is the practical memory limit for a simple streaming kernel on this board.

- **The launch shape matters by 10×.**
  - Too few threads (512 threads in total) gives 6.1 GB/s. 8 SMs need thousands of threads in flight to hide memory latency.
  - Launching one thread per element (65 536 blocks) is 2× slower than a grid-stride loop over 4 096 blocks. Each extra block costs scheduling time.
  - Good settings are between 32 and 512 blocks of 128–512 threads, a whole number of blocks per SM.

- **Copying data in and out is 3.8× slower than zero-copy** (16.8 vs 63.9 GB/s).
  - On Jetson, "host" and "device" memory are the same physical DRAM, so `cudaMemcpy` only makes a second copy in the same memory.
  - Streams help only a little (8 streams: 1.1×).
  - The best approach is to map pinned memory and let the kernel read it directly.

- **Pinned memory is slow for the CPU.** CPU OpenMP code is 1.35× slower on pinned buffers at 4096 (and 2.4× at 512). On Jetson, `cudaMallocHost` memory is not cached by the CPU.

- **Splitting the addition between CPU and GPU makes it slower** at large n. Every split was worse than GPU only: 30 % on the CPU dropped from 54 to 38 GB/s. CPU and GPU **share the same DRAM bus**, so giving work to the CPU adds no bandwidth. It only adds contention and the slower CPU path.
  - (At n = 256–512, a CPU share sometimes helped, while the data still fits in caches.)

- **Precision:** at n = 4096 the time per addition was:

  | Precision | Time (ms) |
  |---|---:|
  | fp16 (`half2`) | 2.83 |
  | fp32 | 5.03 |
  | fp64 | 7.78 |

  These use the one-element-per-thread launch, so the absolute numbers are lower than the best kernels above. Time roughly follows the number of bytes moved, as expected for memory-bound code. fp16 adds 1e-3 error.

### 6.4 Matrix multiply

**What it does:** C = A·B, 2n³ operations. With good reuse of loaded data it can be limited by arithmetic rather than memory. This is the main optimisation study of the project.

![Matmul GFLOPS vs n](report_figures/matmul_vs_n.png)

**fp32 GFLOPS by kernel and size:**

| Kernel | Config | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---:|---:|---:|---:|---:|
| CPU, OpenMP 6 cores (i-k-j) | | 23.7 | 25.3 | 20.4 | – | – |
| Naive | 8×8 threads | 30.4 | 73.2 | 89.2 | 86.1 | 89.4 |
| Naive | 32×8 threads | 62.4 | 187.2 | 181.4 | 189.2 | 188.5 |
| Tiled 16×16, no unroll | | 143.8 | 149.3 | 146.8 | 139.9 | 144.1 |
| Tiled 16×16 | | 206.9 | 216.8 | 189.0 | 204.2 | 206.4 |
| Tiled 32×32 | | 208.7 | 192.9 | 164.9 | 165.5 | 159.4 |
| Register-blocked 32×32 (2×2 per thread) | | 255.8 | 246.0 | 186.7 | 177.0 | 186.9 |
| Register-blocked 64×64 (4×4), BK = 8 | 74 registers, 50 % occupancy | 389.8 | 364.0 | 266.0 | 292.3 | 301.4 |
| Same + `__launch_bounds__(256,4)` | 64 registers, 67 % occupancy | 379.3 | 475.6 | 402.0 | 384.6 | 387.8 |
| Register-blocked 64×64 (4×4), **BK = 16** | | **456.3** | 557.7 | **580.4** | 585.9 | 599.8 |
| Register-blocked 128×64 (8×4) | | 351.4 | 452.5 | 489.2 | 479.4 | 471.8 |
| **Register-blocked 128×128 (8×8)** | 116 registers, 33 % occupancy | 278.6 | **680.2** | 547.7 | **640.5** | **648.5** |
| **cuBLAS sgemm** | | 554.1 | 968.8 | 1164.2 | **1195.3** | 1148.3 |

**What the numbers show:**

1. **Naive kernel: the thread-block shape matters by 2.1×.** In a 32-wide block, one warp reads 32 neighbouring elements of B in one transaction, and all its threads read the same element of A, which is broadcast. The 8×8 shape breaks both of these.

2. **Shared-memory tiling: 1.1× over the best naive kernel.** Each loaded value is reused 16 times from fast on-chip memory. The gain is small because the naive kernel already gets a lot of help from the L2 cache. **Unrolling the inner loop adds 1.4×** (144 → 206 GFLOPS): the 16 multiply-adds become straight-line code with fixed shared-memory offsets.

3. **Register blocking: 3.0× over tiling.** Each thread computes an 8×8 block of C held in registers. Then 16 shared-memory loads feed 64 multiply-adds, instead of 2 loads per multiply-add. This is what makes the kernel limited by arithmetic instead of by shared-memory bandwidth.

4. **`__launch_bounds__`: 1.29× at n = 4096** on the 64×64 kernel. Capping it at 64 registers lets 4 blocks fit per SM instead of 3, with no register spills.

5. **Doubling the K-tile depth (BK 8 → 16): 2.0× at n = 4096.** Each `__syncthreads()` and each tile load now covers twice as much work. The BK = 8 kernel slows down at large n (364 → 301), while BK = 16 does not.

6. **The fastest kernel has the lowest occupancy (33 %).** It wins because it reuses data from registers, not because it keeps more threads in flight. The trade-off is that a 128×128 tile gives few blocks:
   - At n = 256 there are only 4 blocks for 8 SMs, which is why it is slow there.
   - At n = 1024 it is also slightly behind the 64×64 BK16 kernel (548 vs 580). With only 64 blocks, each SM gets 8 large blocks in 4 rounds, so any delay in one round shows directly in the total.
   - **So the best tile size depends on n.**

7. **cuBLAS is 1.8× faster** than the project's best kernel at n = 4096, at **57 % of the fp32 peak**. It uses double-buffered loads (`cp.async`), larger K-tiles, carefully planned shared-memory layouts, and assembly tuned for this GPU. The project's best kernel reaches **31 % of peak**. (The project README quotes 809 GFLOPS. That number came from a separate tuning run; this run's best is 680.)

8. **The 6-core CPU reaches 20–25 GFLOPS.** The project's best kernel is **28× faster** at n = 1024, and cuBLAS is **57× faster**.

**Precision** (tiled 16×16 kernel):

| Precision | GFLOPS at 4096 | Max error at 1024 | Max error at 4096 |
|---|---:|---:|---:|
| fp64 | 28.2 | 0 | 0 |
| fp32 | 215.1 | 2.2e-5 | 1.4e-4 |
| fp16 inputs, fp32 accumulation | 216.9 | 9.1e-3 | 1.4e-2 |
| fp16 inputs, fp16 accumulation (`hfma`) | 238.3 | **0.32** | **1.68** |

- **fp64 is 7.6× slower** than fp32. At 28 GFLOPS it already runs at **~85 % of the fp64 peak**, so fp64 is limited by the hardware's fp64 units, not by the kernel.
- **fp16 is barely faster**, because these kernels do not use Tensor Cores.
- **fp16 accumulation is unusable at large n.** The error grows with the length of the dot product, reaching **1.68** at n = 4096 (on result values of order ±20). Keeping fp16 inputs but accumulating in fp32 keeps the error at 1e-2.

**Copies and streams** (64×64 BK8 kernel; the kernel alone runs at about 301 GFLOPS at 4096):

| | 512 | 4096 |
|---|---:|---:|
| Copy in + kernel + copy out | 277.5 | 291.0 |
| Same, in 8 chunks on separate streams | 294.8 | 293.1 |

Copy cost grows with n² and computation with n³, so copies matter less at large n: they take only 3 % of the time at 4096. Streams therefore help only at small n (1.06× at 512).

![Matmul hybrid](report_figures/matmul_hybrid.png)

**CPU+GPU hybrid** (64×64 BK8 kernel, about 300 GFLOPS). The CPU computes the last fraction of rows of C while the GPU does the rest:

| CPU share | n = 512 | n = 4096 |
|---|---:|---:|
| 0 % | 299 | 300 |
| 1–2 % | **349** | 299–300 |
| 5 % | 348 | **322** |
| 10 % | 226 | 176 |

- The ideal CPU share is about CPU speed ÷ total speed: **20 / (20 + 300) ≈ 6 %**, and the measured best is 1–5 %.
- At 10 % the CPU becomes the bottleneck: it needs ~0.1 × 137 GFLOP ÷ 20 GFLOPS ≈ 0.7 s at n = 4096.
- The best gain is only 1.07–1.17×, and it would disappear next to cuBLAS (1 150 GFLOPS, where the ideal CPU share is under 2 %).

### 6.5 Inverse

**What it does:** Gauss–Jordan elimination with partial pivoting on the augmented matrix [A | I]. For each of the n columns it launches **3 kernels in sequence**: find the pivot, swap and scale the pivot row, then eliminate in all other rows.

![Inverse and Jacobi vs CPU](report_figures/gpu_vs_cpu_crossover.png)

**Time in ms** (CPU uses OpenMP on 6 cores, fp64):

| n | CPU fp64 | GPU basic fp32 | GPU best fp32 | GPU basic fp64 | GPU best fp64 | Best fp32 vs CPU |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.91 | 2.18 | 0.94 (R4) | 1.04 | 1.04 | 1.0× |
| 128 | **1.75** | 1.98 | 1.98 | 2.49 | 2.49 | 0.9× (CPU wins) |
| 256 | 8.47 | 6.11 | 5.95 (R4) | 8.14 | 7.56 (R4, 128-thread pivot) | 1.4× |
| 512 | 77.8 | 30.1 | **22.2** (R4) | 56.2 | 54.1 (R1) | **3.5×** |
| 1024 | 668.6 | **269.8** | 269.8 (basic) | 393.9 | 393.9 (basic) | **2.5×** |
| 2048 | – | **2 084** | 2 084 (basic) | 3 013 | 2 937 (R1) | |
| 4096 | – | – | 22 862 (R4) | – | 27 593 (R4) | |

**What the numbers show:**

- **Launch overhead dominates up to n ≈ 200.** Inverting a 64×64 matrix needs 192 kernel launches, which takes about 1 ms on the GPU (~5 µs per launch). The 6-core CPU is just as fast or faster at n ≤ 128, and the GPU pulls ahead from n = 256.

- **The elimination is limited by memory bandwidth, not arithmetic.**
  - Each column step of the basic kernel reads and writes the whole n × 2n fp32 augmented matrix: 8 MB at n = 1024.
  - 1 024 steps × 2 × 8 MB ≈ 17 GB, done in 0.27 s, is about **64 GB/s**. That is the same limit addition reached.
  - This is why Gauss–Jordan peaks at 7–8 GFLOPS while matrix multiply reaches 680.
  - A **blocked LU factorisation**, which does most of its work as matrix multiplies, would be the way to go much faster.

- **The best elimination kernel depends on size:**

  | n | Best fp32 kernel | Basic fp32 |
  |---:|---|---:|
  | 512 | R4 (4 rows per thread, pivot row cached in shared memory): 22.2 ms | 30.1 ms (R4 is **1.36×** faster) |
  | 1024 | basic: 269.8 ms | (R4: 381 ms, 1.41× slower) |
  | 2048 | basic: 2 084 ms | (R4: 2 903 ms, 1.39× slower) |

  - At n ≥ 1024 the augmented matrix (8 MB or more) no longer fits in L2. The basic kernel has many short, independent threads, and so the most memory requests in flight, which hides DRAM latency best. The R-row kernels have 1/R as many threads.
  - In fp64 the basic or R1 kernels are always best, since fewer threads cannot hide the latency of fp64 arithmetic.

- **The pivot search's thread count (128, 256 or 1 024)** makes almost no difference in fp32. In fp64, 1 024 threads is slightly slower at small n.

- **fp64 costs only 1.2–1.5×** compared with fp32 (n ≥ 1024), because the bottleneck is memory, not fp64 arithmetic.

- **Newton–Schulz refinement:** one step, X ← X(2I − AX), costs two extra matrix multiplies. It reduces the fp32 residual by a factor of 4–8 for 5–11 % extra time:

  | n | Residual before | Residual after | Extra time |
  |---:|---:|---:|---:|
  | 512 | 3.5e-5 | 8.0e-6 | |
  | 1024 | 3.1e-4 | 6.9e-5 | |
  | 4096 | 2.8e-4 | 3.6e-5 | +5.6 % (24.1 vs 22.9 s) |

  This is cheaper than switching to fp64 for most accuracy needs: fp64 reaches 1e-12 but costs +21 % at 4096.

- **The fp64 residual stays below 1.4e-12** up to n = 4096.

### 6.6 Eigenvalues

**Two methods:**
- **Parallel Jacobi** finds *all* eigenvalues. Each sweep has n−1 rounds; each round applies n/2 independent rotations, scheduled round-robin.
- **Power iteration** finds only the *largest* eigenvalue, using one matrix–vector product per iteration.

**Jacobi, time in ms** (CPU Jacobi is single-threaded fp64 and only runs up to n = 256):

| n | CPU fp64 | GPU naive fp32 | GPU coalesced fp32 | Coalesced + SFU fp32 | GPU naive fp64 | GPU coalesced fp64 | Sweeps (fp32 / fp64) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 64 | **4.8** | 7.7 | 10.1 | 10.0 | 10.4 | 13.1 | 7 / 8 |
| 128 | 65.7 | 16.1 | 21.1 | 20.9 | 27.7 | 35.0 | 7 / 9 |
| 256 | 552.3 | **49.3** | 64.4 | 64.3 | 103.0 | 130.1 | 8 / 9 |
| 512 | – | **227.1** | 359.9 | 363.6 | 645.4 | 879.0 | 9 / 10 |
| 1024 | – | **3 061** | 3 287 | 3 612 | 5 869 | 6 464 | 9–10 / 10–11 |
| 2048 | – | 33 557 | **31 003** | 31 202 | – | 54 231 | 11 / 11 |

**What the numbers show:**

- **The GPU is 11× faster than the CPU at n = 256** (49 vs 552 ms). The CPU wins at n = 64, where 63 rounds × 3 launches per sweep is mostly launch overhead.

- **"Coalesced" vs "naive": which wins depends on L2.**
  - The coalesced version avoids strided column access by running rows → transpose → rows, but that adds a full transpose to every round.
  - While the matrix fits in L2 (n ≤ 512, ≤ 1 MB in fp32), strided column reads are cheap, and naive wins by up to **1.58×** (n = 512).
  - At n = 1024 the gap shrinks to 1.07×.
  - At **n = 2048 (16 MB) coalesced wins by 8 %**, because the strided column reads now go to DRAM.

- **Time grows faster than n³ once the matrix leaves L2.** Going from 1024 to 2048 is 11× (n³ alone would be 8×). There is also one more sweep (11 vs 10), and each round is a launch-heavy sequence with a convergence check after each sweep.

- **SFU math functions don't help Jacobi.**
  - In isolation, `__fdividef`/`rsqrtf` reach **102 Gop/s vs 69 Gop/s** for IEEE `/` and `sqrtf`, which is **1.49× faster**.
  - In Jacobi they make no difference (or are slightly slower), because the angle computation is only n/2 small calculations per round against n² rotation updates.
  - They roughly **double the eigenvalue error** (9.4e-4 vs 4.7e-4 at n = 256).

- **Convergence:**
  - fp32 stops at a relative off-diagonal norm of ~1e-6 after 7–11 sweeps.
  - fp64 reaches 1e-13 to 1e-15 after 8–11 sweeps.
  - The number of sweeps grows slowly with n (roughly log n), as theory predicts.

- **Accuracy:** fp32 eigenvalues are within 4e-4 to 9e-4 of the CPU's (relative to λ_max ≈ n/2, about 1e-6). fp64 agrees to ~1e-13.

**Power iteration** (20 iterations):

| n | CPU fp64, OpenMP (ms) | GPU fp32 (ms) | GPU fp32 GB/s | GPU fp64 GB/s | λ |
|---:|---:|---:|---:|---:|---:|
| 512 | 3.5 | 0.96 | 21.8 | 28.4 | 256.66 |
| 1024 | 26.4 | 1.82 | 46.0 | 55.1 | 512.40 |
| 2048 | 67.7 | 4.54 | 73.9 | 76.8 | 1025.13 |
| 4096 | 116.1 | 15.45 | 86.8 | 87.6 | 2047.55 |
| 8192 | – | 58.99 | **91.0** | 89.5 | 4096.61 |

- **Power iteration is the most bandwidth-efficient kernel in the project: 91 GB/s, about 89 % of the board's ~102 GB/s.** Each iteration streams the whole matrix once, with one warp per row and coalesced reads. At large n there is nothing else limiting it.
- **The GPU is 7.5× faster than the CPU** at n = 4096.
- **At n ≤ 256 every version takes ~0.85 ms whatever the size.** 20 iterations × 3 kernels = 60 launches at ~14 µs each.
- **The answer is correct.** λ agrees with the CPU to ~1e-8 in fp32 and ~1e-15 in fp64. It equals **n/2** almost exactly, which is the theoretical largest eigenvalue of a matrix with uniform [0, 1) entries (mean 0.5).

---

## 7. Conclusions across all six operations

1. **The memory limit is 60–90 GB/s in practice.**
   - Simple streaming kernels reach 62–64 GB/s: transpose, addition, and the elimination step of the inverse.
   - The cleanest access pattern, power iteration's warp-per-row matrix–vector product, reaches 91 GB/s.
   - These figures are what to compare memory-bound kernels against on this board.

2. **Each kernel launch costs 5–35 µs.** Algorithms that launch many short kernels in sequence lose to the 6-core CPU at small sizes:
   - trace up to n = 1024
   - inverse up to n = 128
   - Jacobi at n = 64
   - power iteration up to n = 256

   Fusing kernels, or recording the sequence as a CUDA Graph, would move these crossovers lower.

3. **On Jetson, don't copy the data.** CPU and GPU share one DRAM, so `cudaMemcpy` only duplicates data in the same memory. Zero-copy (mapped pinned memory) was:
   - **3.8×** faster than copying in and out for addition
   - **43×** faster for trace
   - within 1–30 % of the speed of device memory

   The catch: pinned memory is not cached for the CPU, so CPU code reading it is up to 2.4× slower.

4. **Compute speed comes from reusing data.** Matrix multiply goes from 190 GFLOPS (naive) to 206 (shared-memory tiles) to 600–680 (register tiles), with occupancy *dropping* from 100 % to 33 %. The remaining 1.8× gap to cuBLAS is in software techniques (asynchronous copies, double buffering, tuned instruction scheduling), not hardware.

5. **The best kernel depends on n.** The 128×128 matmul tile is best at n = 512 and 4096 but worst at n = 256. R4 Gauss–Jordan is best at 512 and worst at 2048. The coalesced Jacobi loses below 1024 and wins at 2048. Any tuning claim needs the size it applies to.

6. **Precision:**
   - fp64 is ~8× slower when arithmetic is the limit (matmul runs at 85 % of the fp64 peak), but only 1.3–1.5× slower when memory is the limit (inverse).
   - fp16 helps memory-bound kernels and does little for compute-bound ones without Tensor Cores.
   - Never accumulate in fp16: the error reached 1.68 at n = 4096.
   - For the fp32 inverse, one Newton–Schulz step is cheaper than fp64 and recovers most of the accuracy.

7. **Splitting work between CPU and GPU only helps in proportion to the CPU's share of total speed.**
   - It helps for compute-bound matmul (1.07–1.17×, with 1–5 % on the CPU).
   - It never helps memory-bound addition at large n, because CPU and GPU share the DRAM bandwidth.

---

## 8. Changes made to the project

**These changes are needed to build and run the project with CUDA 13:**

- **`common.h` CUDA 13 fix.** CUDA 13 removed `cudaDeviceProp::clockRate`, which `print_device_info()` used, so the project no longer compiled:
  ```
  common.h(144): error: class "cudaDeviceProp" has no member "clockRate"
  ```
  It now reads the clock with `cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev)` instead. This is the only source change; no kernel or benchmark code was modified.

- **`run_all.sh` (new).** `common.h` refers to this script, but it was missing from the repo. It does the following:
  - builds with `-Xcompiler -fopenmp`, so the CPU baselines really use all 6 cores
  - builds matmul with `-DUSE_CUBLAS -lcublas`, so the cuBLAS reference runs
  - runs `verify`, then the six benchmarks
  - collects the CSV

**A note on an earlier, discarded run.** The first version of `run_all.sh` built **without `-fopenmp`**. In that run, every "openmp" CPU baseline ran single-threaded, so the GPU speedups were overstated (by about 3.3× for matmul), and no cuBLAS numbers were produced. Those results were discarded. All numbers in this report come from the corrected build.

---

## 9. Caveats

- **Clocks.** `jetson_clocks` was not set. The run used the 25 W mode with a dynamic GPU clock (306 MHz at idle, 1 020 MHz maximum), so a few short measurements may include clock ramp-up time. For final published numbers, run `sudo jetson_clocks` first.

- **Run-to-run noise.** 5 repeats were used (1 for the slowest cases). Comparing this run with the quick test runs done in the same session:
  - large GPU kernels repeat within about 5 %
  - small (< 0.1 ms) and CPU-side measurements vary by **10–30 %**
  - OpenMP CPU timings at small n include thread start-up, and are occasionally off by up to 10× (for example `cpu_power` at n = 64 took 10 ms, against 2 ms at n = 256)

  Treat small differences as noise.

- **Memory pressure.** Only 2–3 GB of the 7.5 GB was free, so transpose and addition at n = 8192 were skipped. The `--max` probe for the largest size that fits was not run.

- **The L2 cache flatters some small-n results.** Matrices of 2 MB or less sit partly in L2, which helps strided-access kernels and pushes some "GB/s" figures above what DRAM alone can sustain.

- **Effective GB/s and GFLOPS come from formulas, not hardware counters.** For trace and small power iterations they mostly measure launch overhead.

- **CPU baselines are not equally strong.** Transpose, addition, matmul, inverse and power iteration use OpenMP on 6 cores. Trace and Jacobi are single-threaded. Quoted speedups are against the baseline actually measured.

---

## 10. How to reproduce

```bash
cd ESE566_P1
./run_all.sh                            # this run (~11 min)
./run_all.sh --quick                    # sizes ≤ 512, 2 repeats (~15 s)
./run_all.sh --sizes 1024,2048 --reps 5
ONLY="matmul inverse" ./run_all.sh
SKIP_VERIFY=1 NO_CUBLAS=1 ./run_all.sh
```

The charts in `report_figures/` were made from `results/20261211_164116/results.csv` with matplotlib.
