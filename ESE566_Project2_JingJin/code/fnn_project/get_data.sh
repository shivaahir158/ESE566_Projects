#!/usr/bin/env bash
# Download the image benchmarks into ./data
#   data/cifar10/   CIFAR-10 binary version (32x32 colour, 10 classes)  - main benchmark
#   data/fashion/   Fashion-MNIST (28x28 grey, 10 clothing classes)    - second benchmark
#   data/mnist/     MNIST digits (optional: bash get_data.sh mnist)
# Usage: bash get_data.sh [cifar10] [fashion] [mnist]     (default: cifar10 fashion)
set -euo pipefail
cd "$(dirname "$0")"
sets=${*:-cifar10 fashion}

fetch() {   # url output
    if command -v wget >/dev/null 2>&1; then wget -q --show-progress -O "$2" "$1"
    else curl -fL --progress-bar -o "$2" "$1"; fi
}

for s in $sets; do
    case "$s" in
    cifar10)
        mkdir -p data/cifar10
        if [[ ! -f data/cifar10/test_batch.bin ]]; then
            echo "Downloading CIFAR-10 (binary version, ~170 MB)"
            fetch https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz data/cifar-10-binary.tar.gz
            tar xzf data/cifar-10-binary.tar.gz -C data/cifar10 --strip-components=1
            rm data/cifar-10-binary.tar.gz
        fi
        ls -l data/cifar10/*.bin ;;
    fashion|mnist)
        mkdir -p "data/$s"
        if [[ "$s" == fashion ]]; then base=https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion
        else base=https://ossci-datasets.s3.amazonaws.com/mnist; fi
        for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
            if [[ ! -f "data/$s/$f" ]]; then
                echo "Downloading $s/$f"
                fetch "$base/$f.gz" "data/$s/$f.gz"
                gunzip -f "data/$s/$f.gz"
            fi
        done
        ls -l "data/$s" ;;
    *) echo "unknown dataset $s"; exit 2 ;;
    esac
done
echo "Expected sizes: CIFAR-10 data_batch_*.bin and test_batch.bin are 30730000 bytes each;"
echo "                (Fashion-)MNIST train-images 47040016, t10k-images 7840016 bytes."
