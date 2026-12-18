Project 3

Use the Jetson Orin Nano with JetPack/CUDA (nvcc), make, a C++ compiler and Python 3.
The scripts use the Python standard library. Run these commands from this directory.

    python3 experiment.py smoke
    python3 experiment.py board

Smoke compares every CPU/GPU placement and both Project 2 baselines against CPU
logits on all 6,000 validation images. The board command builds for sm_87, trains
no new weights, profiles the operators and copies, runs simulated annealing, and
times the selected schedules on the board. Use the same power mode as Project 2
(MAXN_SUPER when available). Keep the board idle during timing. No sudo required.
If nvcc is elsewhere, set NVCC to its full path before running.

The completed run writes board_results/Project3.pdf and board_results/Project3_submission.zip.
Print that PDF and submit that ZIP. board.csv contains every scenario, including
realized settings. rounds.csv holds the individual timing rounds; profiles.csv
contains the primitive calibration measurements, occupancy and resource usage.
To preserve an earlier run use --out followed by a different output directory.

For x86 CPU measurements only: python3 experiment.py host
For the recorded Project 2 board comparisons: python3 replay.py
The original measurements and four Project 2 checkpoints are included. h64,
h128 and h256 are the incrementally updated models; long is native_replay_12.
Inputs are the original stratified validation split and official test split
from Fashion-MNIST (Xiao, Rasul and Vollgraf), in Project 2 binary format.

Optional: python3 repeat_cell.py
This repeats only the nominal B=8, 87.5% test on the Jetson for seven rounds.
It writes board_results/gemm_repeat.csv and regenerates the report and submission ZIP.
