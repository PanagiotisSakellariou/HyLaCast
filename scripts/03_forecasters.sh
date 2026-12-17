#!/bin/bash
# Final deterministic forecaster (3 s step), the time-step sweep (Sec. 4.3) and the lambda = 0 ablation (Sec. 4.2).
# About 14 h each on one A100. Evaluation (protocols long, paper, spacecast) runs at the end of each training.
source "$(dirname "$0")/common.sh"
export SW_SPLIT_MODE=time
$FC --dt 3 --latent-tag $L --tag-suffix full_qkn_phys --protocols long paper spacecast           # final model
for DT in 1 2 5 10; do $FC --dt $DT --latent-tag $L --tag-suffix full_qkn_phys --protocols long paper; done
$FC --dt 3 --latent-tag $L0 --tag-suffix full_qkn_l0 --protocols long paper spacecast
