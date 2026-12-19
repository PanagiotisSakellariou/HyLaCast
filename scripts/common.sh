# Shared settings of the run scripts. Usage: GPU=0 bash scripts/<script>.sh
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
GPU=${GPU:-0}
# PRELOAD=1 (default): training snapshots are loaded into RAM once (~96 GB, fastest).
# PRELOAD=0: snapshots are read from the disk cache when needed (~32 GB RAM, slower on a slow disk).
PRELOAD=${PRELOAD:-1}
if [ "$PRELOAD" = 1 ]; then AE_LOAD=--preload; JOINT_LOAD=; else AE_LOAD=--no-preload; JOINT_LOAD=--no-preload; fi
AE_FLAGS="--arch hybrid --no-derive-pressure $AE_LOAD --tf-ffn-mult 2 --qk-norm --seed 1"
PHYS="--phys-schedule ramp --phys-max-factor 1.0"     # physics losses, lambda ramped to 1 at epoch 75
NOPHYS="--phys-schedule none"                         # ablation lambda = 0
L=HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physramp_seed1      # latents of the final autoencoder
L0=HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physnone_seed1     # latents of the lambda = 0 autoencoder
TF="--conv-tf-layers 2 --conv-tf-ffn-mult 2"          # two Transformer layers in the U-Net bottleneck
FC="python -u forecaster.py --gpu $GPU --arch hybrid --history 8 --epochs 150 --steps-per-epoch 500 --max-rollout 4 --data-on-cpu --seed 1 $TF"
PB="python -u prob_forecaster.py --gpu $GPU --seed 1 --epochs 150 --steps-per-epoch 500 $TF"
