#!/bin/bash
# Final hybrid autoencoder (exports its latent states for the forecasters), the two stand-alone branches
# (Sec. 4.1) and the lambda = 0 ablation (Sec. 4.2). About 46 h each on one A100.
source "$(dirname "$0")/common.sh"
export SW_SPLIT_MODE=time
python -u reconstructor.py --gpu $GPU $AE_FLAGS $PHYS --export                                  # final model
python -u reconstructor.py --gpu $GPU $AE_FLAGS $NOPHYS --export                                # physics ablation
python -u reconstructor.py --gpu $GPU --arch conv --no-derive-pressure --preload --tf-ffn-mult 2 --qk-norm --seed 1 $PHYS
python -u reconstructor.py --gpu $GPU --arch gnn --no-derive-pressure --preload --seed 1 $PHYS
python -u fusion_ablation.py --gpu $GPU --no-derive-pressure $PHYS --tf-ffn-mult 2 --qk-norm --seed 1    # decoder ablation
