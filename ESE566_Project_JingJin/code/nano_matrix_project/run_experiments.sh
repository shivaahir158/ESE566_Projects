#!/usr/bin/env bash
# Run one stage at a time, from any directory. Requires Bash, Python/NumPy, nvcc.
set -euo pipefail

stage=${1:-}
result_dir=${2:-}
case "$stage" in
    setup|scale|tiles|threads|grids|shared|unroll|registers|edges|reduction) ;;
    *) echo 'Usage: bash run_experiments.sh {setup|scale|tiles|threads|grids|shared|unroll|registers|edges|reduction} RESULT_DIR'; exit 2 ;;
esac
if [[ -z "$result_dir" ]]; then
    echo 'Supply a new results directory, or the same root used for other stages.'
    exit 2
fi
mkdir -p "$result_dir"
result_dir=$(cd "$result_dir" && pwd)
cd "$(dirname "$0")"
stage_dir="$result_dir/$stage"
mkdir "$stage_dir"  # Refuse to overwrite a previous stage.
exec > >(tee "$stage_dir/console.log") 2>&1

arch=${ARCH:-sm_87}
repeats=${REPEATS:-3}
time_limit=${TIMEOUT:-900}
export EXTRA_FLAGS=${EXTRA_FLAGS:--Xptxas=-v}
printf 'Stage: %s\nArchitecture: %s\nRepeats: %s\nExtra flags: %s\n' "$stage" "$arch" "$repeats" "$EXTRA_FLAGS"
date -Is

mkdir "$stage_dir/source_snapshot"
cp ./*.cu Makefile ./*.py ./*.sh ./*.md "$stage_dir/source_snapshot/"

stats_pid=''
if command -v tegrastats >/dev/null 2>&1; then
    tegrastats --interval 1000 > "$stage_dir/tegrastats.log" 2>&1 &
    stats_pid=$!
fi
cleanup() {
    if [[ -n "$stats_pid" ]]; then
        kill "$stats_pid" 2>/dev/null || true
        wait "$stats_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

bench() {
    local label=$1
    shift
    date -Is
    python3 benchmark.py --arch "$arch" --repeats "$repeats" \
        --timeout "$time_limit" --output "$stage_dir/$label" "$@"
    # benchmark.py logs individual failures but does not return nonzero for them.
    # Stop this stage on a failed configuration rather than silently continuing.
    python3 - "$stage_dir/$label/timings.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline='') as f:
    bad = [r for r in csv.DictReader(f) if r['status'] != 'OK']
if bad:
    print('STOP: check failed/timeout rows before continuing:', sys.argv[1])
    raise SystemExit(1)
PY
}

case "$stage" in
setup)
    {
        date -Is
        uname -a
        cat /proc/device-tree/model 2>/dev/null || true
        printf '\n'
        lscpu
        free -h
        nvcc --version
        nvpmodel -q 2>&1 || true
    } > "$stage_dir/hardware.txt"
    make -B all matmul_naive transpose_naive ARCH="$arch" REPEATS=1
    python3 smoke_test.py --baselines
    ;;
scale)
    for op in add transpose trace; do
        bench "$op" --op "$op" --sizes 256 512 1024 2048 4096 8192 \
            --tiles 16 --threads 256 --blocks 0
    done
    bench matmul --op matmul --sizes 128 256 512 1024 2048 4096 8192 --tiles 16
    for op in inverse eigen; do
        bench "$op" --op "$op" --sizes 16 32 64 128 256 --threads 256 --blocks 0
    done
    ;;
tiles)
    for op in matmul transpose; do
        bench "$op" --op "$op" --sizes 1024 4096 --tiles 8 16 32
    done
    ;;
threads)
    for op in add trace; do
        bench "$op" --op "$op" --sizes 1024 4096 --threads 64 128 256 512 --blocks 0
    done
    for op in inverse eigen; do
        bench "$op" --op "$op" --sizes 128 256 --threads 64 128 256 512 --blocks 0
    done
    ;;
grids)
    # Fix threads to isolate the grid change. Adjust THREADS after the thread sweep.
    for op in add trace; do
        bench "$op" --op "$op" --sizes 4096 --threads "${THREADS:-256}" --blocks 16 32 64 128 0
    done
    for op in inverse eigen; do
        bench "$op" --op "$op" --sizes 256 --threads "${THREADS:-256}" --blocks 16 32 64 128 0
    done
    ;;
shared)
    for op in matmul transpose; do
        bench "$op" --op "$op" --sizes 512 1024 2048 --tiles "${TILE:-16}" --include-naive
    done
    ;;
unroll)
    bench rolled --op matmul --sizes 1024 4096 --tiles "${TILE:-16}"
    bench unrolled --op matmul --sizes 1024 4096 --tiles "${TILE:-16}" --variant unroll
    ;;
registers)
    base_flags=$EXTRA_FLAGS
    bench default --op matmul --sizes 1024 4096 --tiles "${TILE:-16}" --variant unroll
    for limit in 32 64 96; do
        export EXTRA_FLAGS="$base_flags --maxrregcount=$limit"
        bench "cap_$limit" --op matmul --sizes 1024 4096 --tiles "${TILE:-16}" --variant unroll
    done
    ;;
edges)
    # Boundary overhead only: unequal sizes do NOT isolate warp divergence.
    for op in matmul transpose; do
        bench "$op" --op "$op" --sizes 1023 1024 1025 4095 4096 4097 --tiles "${TILE:-16}"
    done
    ;;
reduction)
    # Same input assignment, thread count, grid, and shared-memory allocation.
    # Different reduction orders still require independent numerical checks.
    for target in trace trace_interleaved trace_warp; do
        make -B "$target" ARCH="$arch" THREADS=256 BLOCKS=32 REPEATS=1
        for n in 1 33 257 1025; do
            prefix="$stage_dir/${target}_check$n"
            "./$target" "$n" "$prefix"
            python3 verify_ops.py "$prefix"
        done
    done
    for variant in interleaved default warp; do
        bench "$variant" --op trace --sizes 1024 4096 8192 --threads 256 --blocks 32 --variant "$variant"
    done
    ;;
esac
date -Is
printf 'Saved stage: %s\n' "$stage_dir"
