#!/usr/bin/env bash
# Usage: ./run_all.sh [digits|mnist] [quick]
# Writes one text file per experiment to results/. MNIST needs data/mnist.npz or internet.
set -e
DS=${1:-digits}
MODE=${2:-full}
cd "$(dirname "$0")"
mkdir -p results
if [ "$MODE" = "quick" ]; then T=15; NT=40; EP=8; SD=1; else T=40; NT=100; EP=15; SD=3; fi
python experiments/exp1_capacity.py --trials $T | tee results/exp1_capacity.txt
python experiments/exp2_noise.py --trials $T | tee results/exp2_noise.txt
python experiments/exp3_equivalence_and_energy.py | tee results/exp3_equivalence_and_energy.txt
python experiments/exp4_correlated.py --trials $T | tee results/exp4_correlated.txt
python experiments/exp5_image_memory.py --dataset $DS --n-test $NT | tee results/exp5_image_memory_$DS.txt
python experiments/exp6_dense_classifier.py --dataset $DS --epochs $EP --seeds $SD | tee results/exp6_dense_classifier_$DS.txt
