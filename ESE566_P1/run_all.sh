#!/usr/bin/env bash
# Builds every program, checks the kernels with verify, runs the six benchmarks, and collects
# each RESULT line they print into a single CSV.
#
# Usage:
#   ./run_all.sh                         # full run at each program's default sizes
#   ./run_all.sh --quick                 # fast run, sizes up to 512 only
#   ./run_all.sh --sizes 512,1024 --reps 5
#   ONLY="matmul trace" ./run_all.sh     # run only some of the benchmarks
#   SKIP_VERIFY=1 ./run_all.sh           # skip the correctness check
#
# Every argument goes to each benchmark unchanged (--sizes, --reps, --cpu-max, --quick, --max).
# Output goes to results/<timestamp>/: results.csv, plus one .log file per program.

set -euo pipefail
cd "$(dirname "$0")"

NVCC=${NVCC:-nvcc}
ARCH=${ARCH:-}              # e.g. ARCH=sm_87; detected from the GPU when left empty
NVCCFLAGS=${NVCCFLAGS:-"-O3 -std=c++17 -Xcompiler -fopenmp"}   # -fopenmp: the CPU baselines use all cores
BENCHES=(transpose trace addition matmul inverse eigen)
[[ -n "${ONLY:-}" ]] && read -r -a BENCHES <<< "$ONLY"

if [[ -z "$ARCH" ]]; then
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .')
    ARCH=${cc:+sm_$cc}
    ARCH=${ARCH:-native}
fi

# ---------- build ----------
mkdir -p bin
build() {   # build <name> <deps...>: rebuild bin/<name> only when a source file is newer
    local name=$1; shift
    local out=bin/$name need=0
    [[ -x $out ]] || need=1
    for d in "$@"; do [[ $d -nt $out ]] && need=1; done
    if (( need )); then
        local libs=""
        [[ $name == matmul || $name == verify ]] && libs="-lcublas"
        [[ $name == matmul && -z "${NO_CUBLAS:-}" ]] && libs="-DUSE_CUBLAS $libs"   # adds the cuBLAS sgemm baseline
        echo "[build] $name ($ARCH)"
        # shellcheck disable=SC2086
        "$NVCC" $NVCCFLAGS -arch="$ARCH" "$name.cu" -o "$out" $libs
    fi
}
for b in "${BENCHES[@]}"; do
    [[ -f $b.cu ]] || { echo "unknown benchmark: $b" >&2; exit 1; }
    build "$b" "$b.cu" common.h kernels.cuh
done
[[ -z "${SKIP_VERIFY:-}" ]] && build verify verify.cu common.h kernels.cuh \
    transpose.cu trace.cu addition.cu matmul.cu inverse.cu eigen.cu

# ---------- output folder ----------
OUT=results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
CSV=$OUT/results.csv
echo "op,variant,precision,n,config,ms,metric,unit,err" > "$CSV"
echo "[info] args: ${*:-(none)}" | tee "$OUT/run_info.txt"
{ nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv 2>/dev/null || true
  "$NVCC" --version | tail -n1; } >> "$OUT/run_info.txt"

# ---------- correctness ----------
if [[ -z "${SKIP_VERIFY:-}" ]]; then
    echo "[verify] running"
    ./bin/verify > "$OUT/verify.log" 2>&1 || true
    summary=$(tail -n1 "$OUT/verify.log")
    echo "[verify] $summary"
    if ! grep -qE '^ *[0-9]+ PASS, 0 FAIL' <<< "$summary"; then
        echo "[verify] failures found, see $OUT/verify.log; stopping" >&2
        grep -E '^ *FAIL' "$OUT/verify.log" >&2 || true
        exit 1
    fi
fi

# ---------- benchmarks ----------
failed=()
for b in "${BENCHES[@]}"; do
    echo "[run] $b $*"
    start=$SECONDS
    if ./bin/"$b" "$@" > "$OUT/$b.log" 2>&1; then
        status=ok
    else
        status="exit $?"; failed+=("$b")
    fi
    rows=$(grep -c '^RESULT,' "$OUT/$b.log" || true)
    grep '^RESULT,' "$OUT/$b.log" | cut -d, -f2- >> "$CSV" || true
    echo "[run] $b: $status, $rows rows, $((SECONDS - start)) s"
done

echo
echo "[done] $(( $(wc -l < "$CSV") - 1 )) rows written to $CSV"
if (( ${#failed[@]} )); then
    echo "[done] failed: ${failed[*]} (see their .log files in $OUT)" >&2
    exit 1
fi
