#!/bin/bash
# Generalization to unseen runs (Sec. 4.8): autoencoder and forecaster retrained without run 3 (interpolation)
# or run 4 (extrapolation), with and without physics losses.
source "$(dirname "$0")/common.sh"
export SW_SPLIT_MODE=run
for R in 3 4; do
  for V in phys l0; do
    [ $V = phys ] && P="$PHYS" && T=physramp || { P="$NOPHYS"; T=physnone; }
    SW_HELD_OUT_RUN=$R python -u reconstructor.py --gpu $GPU $AE_FLAGS $P --export
    SW_HELD_OUT_RUN=$R $FC --dt 3 --latent-tag HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_${T}_splitrun${R}_seed1 --tag-suffix full_qkn_$V
    # same 32 forecasts as the all-runs model (paper protocol, started every second during 740-800 s)
    SW_HELD_OUT_RUN=$R SW_TEST_T=740,801 SW_EVAL_SUFFIX=_t740 $FC --dt 3 --skip-training \
        --latent-tag HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_${T}_splitrun${R}_seed1 --tag-suffix full_qkn_$V --protocols paper
  done
  SW_SPLIT_MODE=time SW_EVAL_RUNS=$R SW_EVAL_SUFFIX=_run${R}only $FC --dt 3 --skip-training --latent-tag $L --tag-suffix full_qkn_phys --protocols paper
done
