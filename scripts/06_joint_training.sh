#!/bin/bash
# Joint training of autoencoder and forecaster with the two-phase scheme of Nellas et al. (Sec. 4.9):
# the original two updates per step, and a single update with the summed gradients. About 2.2 days each.
# Each run evaluates itself at the end (it needs the GPU memory of the training process to be released;
# if the evaluation fails, rerun the same command with --skip-training).
source "$(dirname "$0")/common.sh"
export SW_SPLIT_MODE=time
J="--dt 3 --epochs 150 --steps-per-epoch 500 --tf-ffn-mult 2 --qk-norm --phys-max-factor 1.0 $TF --seed 1 $JOINT_LOAD"
python -u joint_training.py --gpu $GPU $J --update-mode two
python -u joint_training.py --gpu $GPU $J --update-mode summed
