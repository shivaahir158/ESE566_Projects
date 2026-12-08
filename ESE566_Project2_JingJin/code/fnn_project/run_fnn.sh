#!/usr/bin/env bash
# Experiment stages for the FNN project. Usage:
#   bash run_fnn.sh STAGE RESULT_DIR          (one stage)
#   bash run_fnn.sh all RESULT_DIR            (every stage, about 1-1.5 hours)
#
# Stages (assignment item in brackets):
#   setup        build, GPU-vs-CPU kernel self-test, gradient checks                  [correctness]
#   baseline     train/validate/test on CIFAR-10 and Fashion-MNIST, time profile      [1-4]
#   incremental  retraining when new data arrives: fine-tune, replay, from scratch   [5]
#   latency      real-time inference latency, CUDA Graphs, fp32/fp16/int8             [real time, c]
#   sizes        increasing matrix sizes: width, batch, depth; accuracy vs size        [sizes, f]
#   maxsize      largest network / batch that fits on the Jetson                       [maximize size]
#   params       threads, blocks, tiles, registers, unrolling, fusion, divergence, syncs [parameters, d, e]
#   cpugpu       data on GPU vs host copies vs async double buffering vs zero-copy; CPU baseline [a]
#   sfu          SFU intrinsics vs precise math for relu/sigmoid/tanh                   [b]
#   precision    fp32 / mixed fp16 (Tensor Cores) / fp64 training; fp32/fp16/int8 inference [f]
#
# Conventions: a fresh directory per stage (never overwritten), raw logs, tegrastats,
# md5 of the sources, and summary tables (summary.md) built from the RESULT lines.
set -uo pipefail

stage=${1:-}
root=${2:-}
stages="setup baseline incremental latency sizes maxsize params cpugpu sfu precision"
if [[ -z "$stage" || -z "$root" ]]; then
    echo "Usage: bash run_fnn.sh {${stages// /|}|all} RESULT_DIR"; exit 2
fi
if [[ "$stage" == all ]]; then
    for s in $stages; do bash "$0" "$s" "$root" || echo "stage $s returned an error, continuing"; done
    exit 0
fi
[[ " $stages " == *" $stage "* ]] || { echo "unknown stage $stage"; exit 2; }

cd "$(dirname "$0")"
mkdir -p "$root"
root=$(cd "$root" && pwd)
dir="$root/$stage"
mkdir "$dir" || { echo "$dir exists; use a new RESULT_DIR or delete that stage folder"; exit 2; }
ck="$root/checkpoints"
mkdir -p "$ck"
exec > >(tee "$dir/console.log") 2>&1

ARCH=${ARCH:-sm_87}
CIFAR="--dataset cifar10 --data-dir data/cifar10"
FASHION="--dataset fashion --data-dir data/fashion"
echo "stage=$stage arch=$ARCH started=$(date -Is)"
md5sum fnn.cu common.h data.h ops_cpu.h ops_gpu.cuh Makefile > "$dir/sources.md5"
command -v nvpmodel >/dev/null && nvpmodel -q > "$dir/power_mode.txt" 2>&1 || true
stats_pid=''
if command -v tegrastats >/dev/null 2>&1; then
    tegrastats --interval 1000 > "$dir/tegrastats.log" 2>&1 & stats_pid=$!
fi
trap '[[ -n "$stats_pid" ]] && kill $stats_pid 2>/dev/null' EXIT

build() {   # build TARGET [make args...]
    local t=$1; shift
    make -B "$t" ARCH="$ARCH" "$@" > "$dir/build_${t}_$(echo "$*" | tr ' =/' '___').log" 2>&1 \
        || { echo "BUILD FAILED: $t $*"; tail -20 "$dir"/build_"${t}"*.log; exit 1; }
}
build_variant() {   # build_variant NAME [make args...]  -> ./NAME
    local n=$1; shift
    make -B fnn OUT="$n" ARCH="$ARCH" "$@" > "$dir/build_$n.log" 2>&1 \
        || { echo "BUILD FAILED: $n"; tail -20 "$dir/build_$n.log"; exit 1; }
}
run() {     # run LOGNAME command...   (continues on failure, records the exit code)
    local name=$1; shift
    echo "+ $*"
    "$@" 2>&1 | tee "$dir/$name.log"
    local rc=${PIPESTATUS[0]}
    echo "exit_code=$rc" >> "$dir/$name.log"
    [[ $rc -ne 0 ]] && echo "  (exit code $rc)"
    return 0
}
regs() {    # kernel name + registers/spills from a ptxas -v build log
    awk '/Compiling entry function/ {f=$0; sub(/.*function ./, "", f); sub(/. for .*/, "", f)}
         /Used [0-9]+ registers/ {sub(/.*Used/, "Used"); print f "  " $0}' "$1" | c++filt 2>/dev/null || true
}
need_data() {
    [[ -f data/cifar10/test_batch.bin ]] || { echo "CIFAR-10 missing: run  bash get_data.sh"; exit 1; }
}

case "$stage" in
setup)
    build fnn; build fnn_double; build fnn_cpu
    regs "$dir"/build_fnn_.log > "$dir/registers.txt"
    run selftest ./fnn --mode selftest
    run gradcheck_gpu_fp32 ./fnn --mode gradcheck
    run gradcheck_gpu_fp64 ./fnn_double --mode gradcheck
    run gradcheck_cpu ./fnn_cpu --mode gradcheck
    ;;
baseline)
    need_data; build fnn
    run cifar_main ./fnn $CIFAR --hidden 1024,1024 --batch 128 --epochs 30 --lr 0.01 --decay-every 10 \
        --save "$ck/cifar_main.ckpt" --exp main
    run cifar_profile ./fnn $CIFAR --hidden 1024,1024 --batch 128 --epochs 1 --profile 1 --confusion 0 --exp profile
    run cifar_infer ./fnn $CIFAR --mode eval --load "$ck/cifar_main.ckpt" --infer fp32,fp16,int8 --exp infer
    if [[ -f data/fashion/t10k-images-idx3-ubyte ]]; then
        run fashion_main ./fnn $FASHION --hidden 1024,1024 --batch 128 --epochs 15 --decay-every 5 \
            --save "$ck/fashion_main.ckpt" --exp main_fashion
        run fashion_infer ./fnn $FASHION --mode eval --load "$ck/fashion_main.ckpt" --infer fp32,fp16,int8 --exp infer_fashion
    fi
    ;;
incremental)
    need_data; build fnn
    C="$CIFAR --hidden 1024,1024 --batch 128 --confusion 1"
    # Initial model: the first 35k training images. New data: the next 10k.
    run inc_base ./fnn $C --train-range 0:35000 --epochs 20 --decay-every 10 --save "$ck/inc_base.ckpt" --exp inc_base
    run inc_finetune_new ./fnn $C --load "$ck/inc_base.ckpt" --train-range 35000:45000 --epochs 5 --lr 0.002 \
        --decay-every 100 --exp inc_finetune_new
    run inc_finetune_replay ./fnn $C --load "$ck/inc_base.ckpt" --train-range 35000:45000 --replay-range 0:35000 \
        --replay-count 10000 --epochs 5 --lr 0.002 --decay-every 100 --exp inc_finetune_replay
    run inc_scratch ./fnn $C --train-range 0:45000 --epochs 20 --decay-every 10 --exp inc_scratch
    # Class-skewed new data (only cats and dogs): forgetting, and replay as the remedy.
    run inc_skew_new ./fnn $C --load "$ck/inc_base.ckpt" --train-range 35000:45000 --classes 3,5 --epochs 5 \
        --lr 0.002 --decay-every 100 --exp inc_skew_new
    run inc_skew_replay ./fnn $C --load "$ck/inc_base.ckpt" --train-range 35000:45000 --classes 3,5 \
        --replay-range 0:35000 --replay-count 5000 --epochs 5 --lr 0.002 --decay-every 100 --exp inc_skew_replay
    ;;
latency)
    need_data; build fnn; build fnn_cpu
    [[ -f "$ck/cifar_main.ckpt" ]] || { echo "run the baseline stage first"; exit 1; }
    for gr in 0 1; do
        run latency_graph$gr ./fnn $CIFAR --mode latency --load "$ck/cifar_main.ckpt" --infer fp32,fp16,int8 \
            --graph $gr --batches 1,8,32,128,512 --iters 500 --exp latency
    done
    run latency_unfused ./fnn $CIFAR --mode latency --load "$ck/cifar_main.ckpt" --infer fp32 --fused 0 \
        --graph 0 --batches 1,32 --iters 500 --exp latency_unfused
    run latency_cpu ./fnn_cpu $CIFAR --mode latency --load "$ck/cifar_main.ckpt" --infer fp32 \
        --batches 1,32 --iters 100 --exp latency_cpu
    ;;
sizes)
    need_data; build fnn
    for h in 128 256 512 1024 2048 4096 8192; do
        run size_hidden_$h ./fnn --mode memory --hidden $h,$h --batch 128 --steps 10 --exp size_hidden
    done
    for b in 16 32 64 128 256 512 1024 2048 4096; do
        run size_batch_$b ./fnn --mode memory --hidden 1024,1024 --batch $b --steps 10 --exp size_batch
    done
    # Execution time vs accuracy: wider and deeper networks.
    for h in 128 256 512 1024 2048 4096; do
        run width_$h ./fnn $CIFAR --hidden $h,$h --epochs 15 --decay-every 5 --confusion 0 --exp width_accuracy
    done
    for depth in "1024" "1024,1024,1024" "1024,1024,1024,1024"; do
        run depth_${depth//,/x} ./fnn $CIFAR --hidden $depth --epochs 15 --decay-every 5 --confusion 0 --exp depth_accuracy
    done
    ;;
maxsize)
    build fnn
    # Grow the hidden width until allocation fails, then bisect to 256.
    search() {   # search LABEL PRECISION START STEP
        local label=$1 prec=$2 h=$3 step=$4 ok=0 bad=0
        while :; do
            ./fnn --mode memory --hidden $h,$h --batch 128 --steps 2 --precision $prec --exp maxsize_$label \
                > "$dir/${label}_h$h.log" 2>&1
            local rc=$?
            if [[ $rc -eq 0 ]]; then ok=$h; echo "$label hidden=$h OK $(grep -o 'step_ms=[0-9.]*' "$dir/${label}_h$h.log")"
                h=$((h + step))
            elif [[ $rc -eq 3 ]]; then bad=$h; echo "$label hidden=$h ALLOCATION FAILED"; break
            else echo "$label hidden=$h ERROR rc=$rc"; tail -3 "$dir/${label}_h$h.log"; bad=$h; break; fi
        done
        while (( bad - ok > 256 )); do
            local mid=$(( (ok + bad) / 2 / 256 * 256 ))
            (( mid <= ok )) && break
            ./fnn --mode memory --hidden $mid,$mid --batch 128 --steps 2 --precision $prec --exp maxsize_$label \
                > "$dir/${label}_h$mid.log" 2>&1
            if [[ $? -eq 0 ]]; then ok=$mid; echo "$label hidden=$mid OK"; else bad=$mid; echo "$label hidden=$mid FAILED"; fi
        done
        echo "MAXSIZE label=$label precision=$prec largest_ok_hidden=$ok first_failed_hidden=$bad" | tee -a "$dir/maxsize_summary.txt"
    }
    free -h > "$dir/free_before.txt"
    search fp32 fp32 4096 4096
    search mixed mixed 4096 4096
    # Largest batch at hidden 1024.
    b=4096 okb=0
    while (( b <= 1048576 )); do
        ./fnn --mode memory --hidden 1024,1024 --batch $b --steps 2 --exp maxsize_batch > "$dir/batch_b$b.log" 2>&1
        rc=$?
        if [[ $rc -eq 0 ]]; then okb=$b; echo "batch=$b OK"; b=$((b * 2)); else echo "batch=$b FAILED rc=$rc"; break; fi
    done
    echo "MAXSIZE label=batch hidden=1024 largest_ok_batch=$okb first_failed_batch=$b" | tee -a "$dir/maxsize_summary.txt"
    ;;
params)
    need_data
    build fnn
    build_variant fnn_t8 TILE=8; build_variant fnn_t16 TILE=16; build_variant fnn_t32 TILE=32
    build_variant fnn_u16 TILE=16 UNROLL=1
    build_variant fnn_r32 EXTRA_FLAGS=-maxrregcount=32
    build_variant fnn_r64 EXTRA_FLAGS=-maxrregcount=64
    build_variant fnn_r96 EXTRA_FLAGS=-maxrregcount=96
    for f in "$dir"/build_fnn*.log; do echo "== $(basename "$f")"; regs "$f"; done > "$dir/registers.txt"
    T="$CIFAR --hidden 1024,1024 --batch 128 --epochs 1 --max-steps 300 --confusion 0"
    run gemm_naive ./fnn $T --gemm naive --exp gemm
    run gemm_tiled8 ./fnn_t8 $T --gemm tiled --exp gemm
    run gemm_tiled16 ./fnn_t16 $T --gemm tiled --exp gemm
    run gemm_tiled32 ./fnn_t32 $T --gemm tiled --exp gemm
    run gemm_tiled16_unroll ./fnn_u16 $T --gemm tiled --exp gemm_unroll
    run gemm_reg ./fnn $T --gemm reg --exp gemm
    for r in 32 64 96; do run regs_$r ./fnn_r$r $T --exp registers; done
    for t in 32 64 128 256 512 1024; do run threads_$t ./fnn $T --threads $t --exp threads; done
    for b in 8 16 32 64 128 256 0; do run blocks_$b ./fnn $T --blocks $b --exp blocks; done
    for f in 1 0; do run fused_$f ./fnn $T --fused $f --profile 1 --exp fusion; done
    for s in warp thread; do run softmax_$s ./fnn $T --softmax $s --profile 1 --exp softmax; done
    for s in 0 1; do run sync_$s ./fnn $T --sync-every-step $s --exp sync; done
    for h in 1000 1024 1040; do run align_$h ./fnn $T --hidden $h,$h --exp alignment; done
    ;;
cpugpu)
    need_data; build fnn; build fnn_cpu
    for m in gpu host async zerocopy; do
        run data_$m ./fnn $CIFAR --hidden 1024,1024 --batch 128 --epochs 2 --data $m --confusion 0 --exp data_mode
    done
    run cpu_baseline ./fnn_cpu $CIFAR --hidden 1024,1024 --batch 128 --epochs 1 --max-steps 30 --confusion 0 --exp cpu_baseline
    run gpu_same_steps ./fnn $CIFAR --hidden 1024,1024 --batch 128 --epochs 1 --max-steps 30 --confusion 0 --exp cpu_baseline
    ;;
sfu)
    need_data; build fnn
    for a in relu sigmoid tanh; do
        for f in 0 1; do
            run sfu_${a}_fast$f ./fnn $CIFAR --hidden 1024,1024 --epochs 15 --decay-every 5 --act $a --fast-math $f \
                --confusion 0 --exp sfu
        done
        run sfu_${a}_profile ./fnn $CIFAR --hidden 1024,1024 --epochs 1 --max-steps 200 --act $a --profile 1 \
            --confusion 0 --exp sfu_profile
    done
    ;;
precision)
    need_data; build fnn; build fnn_double
    P="$CIFAR --hidden 1024,1024 --batch 128 --epochs 30 --decay-every 10 --confusion 0"
    run prec_fp32 ./fnn $P --precision fp32 --save "$ck/prec_fp32.ckpt" --exp precision
    run prec_mixed ./fnn $P --precision mixed --loss-scale 1024 --save "$ck/prec_mixed.ckpt" --exp precision
    run prec_mixed_noscale ./fnn $P --precision mixed --loss-scale 1 --exp precision_noscale
    run prec_fp32_profile ./fnn $CIFAR --hidden 1024,1024 --epochs 1 --max-steps 200 --profile 1 --confusion 0 --exp precision_profile
    run prec_mixed_profile ./fnn $CIFAR --hidden 1024,1024 --epochs 1 --max-steps 200 --precision mixed --profile 1 \
        --confusion 0 --exp precision_profile
    run prec_fp64 ./fnn_double $CIFAR --hidden 1024,1024 --batch 128 --epochs 5 --decay-every 10 --confusion 0 --exp precision_fp64
    run prec_fp32_5ep ./fnn $CIFAR --hidden 1024,1024 --batch 128 --epochs 5 --decay-every 10 --confusion 0 --exp precision_fp64
    run infer_fp32model ./fnn $CIFAR --mode eval --load "$ck/prec_fp32.ckpt" --infer fp32,fp16,int8 --exp infer_precision
    run infer_mixedmodel ./fnn $CIFAR --mode eval --load "$ck/prec_mixed.ckpt" --infer fp32,fp16,int8 --exp infer_precision
    ;;
esac

python3 summarize.py "$dir"/*.log --md "$dir/summary.md" --csv "$dir/summary.csv" --epochs "$dir/epochs.csv" \
    > /dev/null 2>&1 || true
echo "stage=$stage finished=$(date -Is)  summary: $dir/summary.md"
