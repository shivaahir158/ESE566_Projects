ESE 566 Project 2 - Feedforward Neural Network in CUDA C on the Jetson Orin Nano Super
Jing Jin (jing.jin.4@stonybrook.edu)

report/   ESE566_Project2_JingJin.pdf (report) and .tex (LaTeX source)
code/fnn_project/
          fnn.cu, ops_gpu.cuh, ops_cpu.h, data.h, common.h   network, kernels, data loaders
          Makefile        make  ->  ./fnn (GPU), fnn_double (float64), fnn_cpu (CPU baseline)
          get_data.sh     downloads CIFAR-10 and Fashion-MNIST into data/
          run_fnn.sh      experiment stages: setup baseline incremental latency sizes maxsize
                          params cpugpu sfu precision
          summarize.py    result tables from the logs
          README.md       design, options and usage
results/results_fnn_20261113/
          one folder per experiment stage: raw logs, summary.md / summary.csv tables,
          epochs.csv (learning curves), register usage, power mode, tegrastats

Platform: Jetson Orin Nano Super (lab board CAD04), 25 W power mode, CUDA 12.6, sm_87.
