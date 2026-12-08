# CUDA matrix operations on the Jetson Orin Nano Super

ESE 566 project. Six matrix operations in CUDA C, plus the programs and scripts
used for every experiment in the report. Target: Jetson Orin Nano Super
(compute capability 8.7, `sm_87`), CUDA 12.6, power mode MAXN_SUPER.
N always means an N x N matrix.

## Programs

Each `.cu` file is a standalone program with its own kernels and `main`.
Allocation, transfers, launches, timing, and cleanup are all in `main`.

| File | Operation / experiment |
|---|---|
| `add.cu` | Matrix addition, grid-stride loop |
| `transpose.cu` | Transpose through padded shared-memory tiles (`-DNAIVE`: direct global-memory version) |
| `trace.cu` | Diagonal sum with block reduction (`-DTRACE_INTERLEAVED`, `-DTRACE_WARP`: alternative reductions) |
| `matmul.cu` | Shared-memory tiled multiplication (`-DUNROLL`: unrolled inner loop; `-DNAIVE`: no tiling) |
| `inverse.cu` | Gauss-Jordan elimination with partial pivoting |
| `eigen.cu` | Cyclic Jacobi eigenvalues of a real symmetric matrix |
| `overlap.cu` | Pageable vs. pinned memory, CUDA streams, zero-copy, managed memory, CPU work during GPU work |
| `hybrid.cu` | CPU (OpenMP) and GPU computing one multiplication together |
| `sfu.cu` | Special Function Units: precise vs. intrinsic math, accuracy, row softmax |
| `latency.cu` | Latency hiding: occupancy vs. independent loads per thread |
| `matmul_ilp.cu` | Register tiling (4x4 outputs per thread) and double buffering |
| `matmul_half.cu` | FP32 vs. FP16 vs. Tensor Core (WMMA) multiplication |
| `memory_probe.cu` | Allocates and touches an operation's buffers, for capacity searches |

The type `real` is `float` by default and `double` with `-DUSE_DOUBLE`.
`eigen.cu` accepts real symmetric matrices only; `inverse.cu` rejects singular
matrices and pivots below a threshold.

## Building

```bash
make all extra            # six operations + additional experiment programs
make matmul_unroll matmul_naive transpose_naive trace_warp trace_interleaved
make double               # *_double: double precision
make fast                 # *_fast: --use_fast_math
make -B matmul TILE=32    # configuration constants: TILE, THREADS, BLOCKS (0 = automatic), REPEATS
make -B matmul EXTRA_FLAGS='-Xptxas=-v --maxrregcount=32'
```

Use `make -B` after changing any configuration value. `hybrid` is built with
OpenMP (`-Xcompiler -fopenmp -lgomp`).

## Running one program

```bash
./matmul 1024                      # time only
./matmul 257 out                   # also write out_A.bin, out_B.bin, out_result.bin, out_meta.json
./inverse 3 checked input          # read input_A.bin instead of generating data
python3 verify_ops.py out          # compare with a NumPy float64 reference
```

Binary files are row-major, headerless, native-endian float32 (float64 for
`*_double`). Generated inputs use `srand(1)`; `inverse` and `eigen` generate
symmetric, strictly diagonally dominant matrices. `verify_ops.py` checks
`|actual - reference| <= atol + rtol * |reference|` (defaults 1e-4 for float32,
1e-10 for float64; transpose must match exactly). Inverses are checked through
`A X = I` and `X A = I`; eigenvalues against `numpy.linalg.eigvalsh`.
`--samples K` checks K sampled entries of large multiplications or inverses.

Each program prints, per measured run (default: one warm-up, three measured runs):

- `solve_wall_ms`: CPU wall time from launch until the GPU finishes, including the
  iterative solvers' host coordination; excludes allocation, input generation,
  the initial host-to-device copy, and verification.
- `device_timeline_ms`: CUDA-event interval over the same work.
- `solve_with_output_ms`: as `solve_wall_ms` plus copying the result back.

The additional programs (`overlap` ... `matmul_half`) sweep their own
configurations, check their outputs, and print `RESULT key=value | key=value`
lines; `summarize_extra.py` turns them into Markdown/CSV tables.

## Experiment scripts

All scripts write to a new results directory and refuse to overwrite a stage.
Each stage saves raw logs, a source snapshot, build output (with register
usage), and tegrastats output when available.

```bash
export ARCH=sm_87
export RUN_DIR="$PWD/results_$(date +%Y%m%d_%H%M%S)"

# Report sections 3-8
bash run_experiments.sh setup     "$RUN_DIR"   # build + correctness tests (smoke_test.py)
bash run_experiments.sh scale     "$RUN_DIR"   # increasing N
bash run_experiments.sh tiles     "$RUN_DIR"   # 8x8 / 16x16 / 32x32 tiles
bash run_experiments.sh threads   "$RUN_DIR"   # threads per block
bash run_experiments.sh grids     "$RUN_DIR"   # blocks per grid
bash run_experiments.sh shared    "$RUN_DIR"   # tiled vs. naive
bash run_experiments.sh unroll    "$RUN_DIR"   # rolled vs. unrolled inner loop
bash run_experiments.sh registers "$RUN_DIR"   # --maxrregcount 32/64/96
bash run_experiments.sh edges     "$RUN_DIR"   # non-aligned sizes
bash run_experiments.sh reduction "$RUN_DIR"   # interleaved / contiguous / warp-shuffle trace

# Report sections 9-12
bash run_extra.sh overlap   "$RUN_DIR"         # transfers, streams, zero-copy, managed
bash run_extra.sh hybrid    "$RUN_DIR"         # CPU+GPU multiplication
bash run_extra.sh sfu       "$RUN_DIR"         # SFU speed and accuracy
bash run_extra.sh sass      "$RUN_DIR"         # MUFU / HMMA / HFMA2 counts in the SASS
bash run_extra.sh latency   "$RUN_DIR"         # occupancy vs. ILP
bash run_extra.sh ilp       "$RUN_DIR"         # register tiling, double buffering
bash run_extra.sh half      "$RUN_DIR"         # FP16 and Tensor Cores
bash run_extra.sh precision "$RUN_DIR"         # float32 / float64 / fast math, condition number
```

`benchmark.py` (used by `run_experiments.sh`) rebuilds each configuration and
records every repetition in `timings.csv`. `precision_study.py` gives the float32,
float64, and fast-math builds identical inputs, including symmetric matrices with
condition numbers 1e2-1e6, and scores them against NumPy float64.

## Maximum matrix size (report section 4.1)

```bash
python3 find_max.py --op matmul    --start 12288 --max-size 16384 --step 256 \
    --confirm --confirm-timeout 2400 --output "$RUN_DIR/max"
python3 find_max.py --op add       --max-size 16384 --confirm --output "$RUN_DIR/max"
python3 find_max.py --op transpose --max-size 20480 --confirm --output "$RUN_DIR/max"
python3 find_max.py --op trace     --max-size 30720 --confirm --output "$RUN_DIR/max"
python3 find_max.py --op inverse --mode full --start 4096 --max-size 12288 --step 256 \
    --timeout 300 --output "$RUN_DIR/max"
python3 find_max.py --op eigen   --mode full --start 256  --max-size 4096  --step 128 \
    --timeout 300 --output "$RUN_DIR/max"
```

Memory mode (default) runs `memory_probe`, which allocates and writes the
operation's host and device buffers, grows N by 25% until allocation fails, and
bisects to `--step`; `--confirm` then runs one complete solve at the largest
passing size. Full mode runs complete solves (`*_capacity` builds: one solve, no
warm-up) under a per-size time budget, which is how the iterative solvers are
limited. Results are reported as observed brackets in `search.csv` and
`summary.json`, together with sampled available memory and swap activity.
Because CPU and GPU share physical memory, the boundary depends on the memory
free at run time. `capacity_probe.py` runs a single candidate size.

## Files

| File | Purpose |
|---|---|
| `Makefile` | Builds every program and variant |
| `run_experiments.sh`, `benchmark.py` | Stages for report sections 3-8 |
| `run_extra.sh`, `summarize_extra.py` | Stages for report sections 9-12 |
| `precision_study.py` | Precision and conditioning study |
| `sass_mufu.py` | Counts SFU (MUFU), Tensor Core (HMMA), and HFMA2 instructions per kernel |
| `find_max.py`, `capacity_probe.py` | Maximum-size searches |
| `smoke_test.py`, `verify_ops.py` | Correctness tests against NumPy float64 |
