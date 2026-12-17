#!/bin/bash
# Probabilistic forecaster (fair CRPS, two members per window) and its evaluations (Sec. 4.6, App. B).
source "$(dirname "$0")/common.sh"
export SW_SPLIT_MODE=time
$PB --latent-tag $L --tag-suffix qkn_phys                                   # training + evaluation (5 members)
# physics ablation of the probabilistic forecaster (without the bottleneck Transformer layers, both variants)
PB0="python -u prob_forecaster.py --gpu $GPU --seed 1 --epochs 150 --steps-per-epoch 500"
$PB0 --latent-tag $L --tag-suffix qkn_phys
$PB0 --latent-tag $L0 --tag-suffix qkn_l0
P="$PB --latent-tag $L --tag-suffix qkn_phys --skip-training"
for M in 2 32; do $P --protocols paper --members-test $M --eval-suffix _M$M; done
$P --protocols paper spacecast --members-test 10 --eval-suffix _M10
$P --protocols paper --save-ranks --eval-suffix _ranks                      # rank histograms
python -u calibration_uncertainty.py                                        # bootstrap uncertainty of the coverage
