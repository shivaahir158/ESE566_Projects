ESE 566 Project - CUDA Matrix Operations on the Jetson Orin Nano Super
Jing Jin (jing.jin.4@stonybrook.edu)

report/
  jetson_cuda_report.pdf   Final report
  jetson_cuda_report.tex   LaTeX source (compiles with pdflatex, no extra files)

code/nano_matrix_project/
  Six operations: add.cu, transpose.cu, trace.cu, matmul.cu, inverse.cu, eigen.cu
  Additional experiments: overlap.cu, hybrid.cu, sfu.cu, latency.cu,
                          matmul_ilp.cu, matmul_half.cu
  Build:      make all extra          (CUDA 12.6, -arch=sm_87; edit ARCH for other GPUs)
  Run:        bash run_experiments.sh STAGE RESULT_DIR   (sections 3-8)
              bash run_extra.sh STAGE RESULT_DIR         (sections 9-12)
              python3 find_max.py ...                    (section 4.1)
  Verify:     python3 smoke_test.py, python3 verify_ops.py PREFIX
  Details:    README.md

results/  Raw program output, per-run CSV files, build logs and tegrastats for every number in the report
  results_20261023_160950/        Sections 3-8 (setup tests, scaling, tiles, threads, grids, shared
                                  memory, unrolling, registers, edges, reductions, capacity runs)
  results_extra_20261023_172912/  Sections 9-12 (CPU-GPU parallelism, SFU, latency hiding, register
                                  tiling, FP16/Tensor Cores, precision); each stage has *.md tables
  results_max_20261023_173647/    Section 4.1 (maximum matrix sizes; see summary.json in each search)

Platform: Jetson Orin Nano Super, MAXN_SUPER (mode 2), CUDA 12.6, sm_87.
