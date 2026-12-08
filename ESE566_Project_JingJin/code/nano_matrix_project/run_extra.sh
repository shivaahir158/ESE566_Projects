#!/usr/bin/env bash
# Additional stages for the assignment items not covered by run_experiments.sh:
#   overlap    (a) CPU/GPU parallelism: pinned memory, streams, zero-copy, managed, CPU work during GPU work
#   hybrid     (a) CPU and GPU split one matrix multiplication
#   sfu        (b) Special Function Units: intrinsic vs precise math, speed and accuracy
#   latency    (c) latency hiding: occupancy (TLP) vs independent loads per thread (ILP)
#   ilp        (c) latency hiding in matmul: register tiling and double buffering
#   half       precision tradeoff: FP32 vs FP16 vs Tensor Cores for matmul
#   precision  precision tradeoff: float32 vs float64 vs fast-math for add/trace/matmul/inverse/eigen
#   sass       static evidence: MUFU (SFU), HMMA, HFMA2 instruction counts per kernel
#   all        every stage above, in order
#
# Same conventions as run_experiments.sh: one fresh directory per stage, raw logs kept,
# source snapshot, tegrastats when available. Usage:
#   bash run_extra.sh STAGE RESULT_DIR
set -euo pipefail

stage=${1:-}
result_dir=${2:-}
stages="overlap hybrid sfu latency ilp half precision sass"
case "$stage" in
    overlap|hybrid|sfu|latency|ilp|half|precision|sass) ;;
    all)
        if [[ -z "$result_dir" ]]; then echo 'Supply RESULT_DIR'; exit 2; fi
        for s in $stages; do bash "$0" "$s" "$result_dir"; done
        exit 0 ;;
    *) echo "Usage: bash run_extra.sh {${stages// /|}|all} RESULT_DIR"; exit 2 ;;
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
printf 'Stage: %s\nArchitecture: %s\n' "$stage" "$arch"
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

# Build one program with register/shared-memory report, then run it and summarise.
run_prog() {
    local prog=$1
    shift
    make -B "$prog" ARCH="$arch" EXTRA_FLAGS="-Xptxas=-v ${EXTRA_FLAGS:-}" \
        > "$stage_dir/${prog}_build.log" 2>&1 || { cat "$stage_dir/${prog}_build.log"; exit 1; }
    local log="$stage_dir/${prog}_$(echo "$*" | tr ' ' '_').log"
    echo "./$prog $*"
    "./$prog" "$@" | tee "$log"
    python3 summarize_extra.py "$log" --csv "${log%.log}.csv" --md "${log%.log}.md" > /dev/null
    echo "Summary: ${log%.log}.md"
}

case "$stage" in
overlap)
    run_prog overlap 4096 16
    run_prog overlap 8192 16
    run_prog overlap 4096 64
    ;;
hybrid)
    run_prog hybrid 2048
    run_prog hybrid 4096
    ;;
sfu)
    run_prog sfu 4096
    ;;
latency)
    run_prog latency 4096
    run_prog latency 8192
    ;;
ilp)
    run_prog matmul_ilp 1024 2048 4095 4096 8192
    ;;
half)
    run_prog matmul_half 1024 2048 4096 8192
    ;;
precision)
    python3 precision_study.py --arch "$arch" --output "$stage_dir/runs"
    ;;
sass)
    make -B sfu matmul_half matmul_ilp eigen eigen_fast inverse inverse_fast ARCH="$arch" \
        > "$stage_dir/build.log" 2>&1
    python3 sass_mufu.py ./sfu ./matmul_half ./eigen ./eigen_fast ./inverse ./inverse_fast \
        | tee "$stage_dir/sass_counts.md"
    cuobjdump -sass ./eigen > "$stage_dir/eigen.sass" || true
    cuobjdump -sass ./eigen_fast > "$stage_dir/eigen_fast.sass" || true
    ;;
esac
date -Is
printf 'Saved stage: %s\n' "$stage_dir"
