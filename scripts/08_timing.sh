#!/bin/bash
# Inference and training cost (Sec. 4.7) on one GPU.
# HyLaCast: encode / latent step / decode times of the final model.
source "$(dirname "$0")/common.sh"
$FC --dt 3 --latent-tag $L --tag-suffix full_qkn_phys --speed-test
# Graph-FM / Graph-EFM: run from a clone of https://github.com/fmihpc/spacecast with its data prepared and the
# released checkpoints (https://huggingface.co/deinal/spacecast-models) in ../ckpt, e.g.
#   SPACECAST=/path/to/spacecast GPU=0 bash scripts/08_timing.sh
if [ -n "$SPACECAST" ]; then
  H=$PWD; cd "$SPACECAST"
  C="--config_path data/vlasiator_config.yaml --graph simple --hidden_dim 256 --decode_dim 128 --processor_layers 12 --devices 0 --num_nodes 1 --logger wandb --logger-project spacecast"
  for M in "graphcast --load ../ckpt/graph_fm_simple.ckpt" "graph_efm --load ../ckpt/graph_efm_simple.ckpt --ensemble_size 5"; do
    PYTHONPATH=$PWD WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$GPU python -u $H/timing/spacecast_timing.py --model $M $C \
        --batch_size 1 --eval test --ar_steps_eval 30 --n_example_pred 0 --num_workers 1 --precision 32
  done
  for B in 1 2; do for HD in "1 0" "2 0" "3 0" "4 0" "4 10"; do set -- $HD
    PYTHONPATH=$PWD WANDB_MODE=offline N_WARM=10 N_REP=60 CUDA_VISIBLE_DEVICES=$GPU python -u $H/timing/spacecast_train_timing.py \
        --model graphcast --load ../ckpt/graph_fm_simple.ckpt $C --batch_size $B --ar_steps_train $1 --div_weight $2 \
        --grad_checkpointing --num_workers 4 --precision bf16-mixed
  done; done
fi
