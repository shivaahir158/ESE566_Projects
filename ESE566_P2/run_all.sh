#!/usr/bin/env bash
# Runs every Project 2 experiment in order and keeps the output in results/<timestamp>/.
#   1. fnn_verify      correctness checks
#   2. fnn_bench       kernel / training-step / pipeline benchmarks (RESULT lines)
#   3. fnn_train       final training runs on CIFAR-10, Fashion-MNIST and MNIST (+ saved models)
#   4. fnn_infer       real-time classification with the CIFAR-10 model
#   5. fnn_train       incremental retraining (new classes, new data)
#   6. fnn_train       CIFAR-10 settings study, 10 epochs per setting
#
# Needs the datasets in data/ (cifar-10-batches-bin/, fashion/, mnist/).
# Usage:  ./run_all.sh            everything
#         ONLY="train infer" ./run_all.sh
#         QUICK=1 ./run_all.sh    small sizes and few epochs, to check that it all works

set -uo pipefail
cd "$(dirname "$0")"

NVCC=${NVCC:-nvcc}
ARCH=${ARCH:-sm_87}
FLAGS="-O3 -std=c++17 -arch=$ARCH -Xcompiler -fopenmp"
STEPS=${ONLY:-"verify bench train infer incremental settings"}
QUICK=${QUICK:-}

mkdir -p bin models
for p in verify bench train infer; do
    if [[ ! -x bin/fnn_$p || $p.cu -nt bin/fnn_$p || common.h -nt bin/fnn_$p || fnn.h -nt bin/fnn_$p ]]; then
        echo "[build] fnn_$p"
        $NVCC $FLAGS $p.cu -o bin/fnn_$p -lpthread || exit 1
    fi
done

OUT=results/$(date +%Y%m%d_%H%M%S)
mkdir -p "$OUT"
{ nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv 2>/dev/null
  $NVCC --version | tail -n1; nvpmodel -q 2>/dev/null | head -n1; echo "QUICK=${QUICK:-0}"; } > "$OUT/run_info.txt"

run() {   # run <log name> <command...>: runs, times, and logs one command
    local name=$1; shift
    echo "[run] $name: $*"
    local t0=$SECONDS
    "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    echo "[run] $name: exit $rc, $((SECONDS - t0)) s"
    echo "$name,$rc,$((SECONDS - t0)),$*" >> "$OUT/commands.csv"
}

E() { if [[ -n $QUICK ]]; then echo 2; else echo "$1"; fi; }   # epochs (2 in quick mode)
Q=(); [[ -n $QUICK ]] && Q=(--quick)

for step in $STEPS; do case $step in
verify) run verify ./bin/fnn_verify ;;
bench)  run bench ./bin/fnn_bench "${Q[@]}" ;;
train)
    run train_cifar10 ./bin/fnn_train --data cifar10 --hidden 1024,512 --epochs "$(E 30)" --flip \
        --tag cifar10 --save models/cifar10.bin
    run train_fashion ./bin/fnn_train --data fashion --hidden 512,256 --epochs "$(E 20)" --flip \
        --tag fashion --save models/fashion.bin
    run train_mnist ./bin/fnn_train --data mnist --hidden 512,256 --epochs "$(E 15)" \
        --tag mnist --save models/mnist.bin ;;
infer)
    run infer_cifar10 ./bin/fnn_infer --model models/cifar10.bin "${Q[@]}"
    run infer_fashion ./bin/fnn_infer --model models/fashion.bin "${Q[@]}" ;;
incremental)
    run incr_classes ./bin/fnn_train --data cifar10 --hidden 1024,512 --epochs "$(E 15)" --flip --incremental classes
    run incr_data ./bin/fnn_train --data cifar10 --hidden 1024,512 --epochs "$(E 15)" --flip --incremental data ;;
settings)
    S=(./bin/fnn_train --data cifar10 --epochs "$(E 10)" --flip)
    run set_default    "${S[@]}" --hidden 1024,512 --tag default
    run set_fp64       "${S[@]}" --hidden 1024,512 --prec fp64 --tag fp64
    run set_h256       "${S[@]}" --hidden 256 --tag h256
    run set_h1024      "${S[@]}" --hidden 1024 --tag h1024
    run set_h2048_1024 "${S[@]}" --hidden 2048,1024 --tag h2048-1024
    run set_h2048_1024_512 "${S[@]}" --hidden 2048,1024,512 --tag h2048-1024-512
    run set_h4096_2048 "${S[@]}" --hidden 4096,2048 --tag h4096-2048
    run set_b32        "${S[@]}" --hidden 1024,512 --batch 32 --tag b32
    run set_b512       "${S[@]}" --hidden 1024,512 --batch 512 --tag b512
    run set_b2048      "${S[@]}" --hidden 1024,512 --batch 2048 --tag b2048
    run set_sigmoid    "${S[@]}" --hidden 1024,512 --act sigmoid --tag sigmoid
    run set_tanh       "${S[@]}" --hidden 1024,512 --act tanh --tag tanh
    run set_tanh_sfu   "${S[@]}" --hidden 1024,512 --act tanh --fast --tag tanh-sfu ;;
*) echo "unknown step $step" ;;
esac; done

# collect the machine-readable lines into one CSV per kind
for kind in RESULT FINAL EPOCH CLASSACC INCR KINFO; do
    grep -h "^$kind," "$OUT"/*.log > "$OUT/${kind,,}.csv" 2>/dev/null || true
    [[ -s "$OUT/${kind,,}.csv" ]] || rm -f "$OUT/${kind,,}.csv"
done
echo "[done] results in $OUT"; ls "$OUT"
