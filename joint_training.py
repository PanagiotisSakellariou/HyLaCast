# ==================================================================================================
# SPACE WEATHER PROJECT - JOINT TRAINING OF THE AUTOENCODER AND THE FORECASTER (TWO PHASE)
# ==================================================================================================
#
# Two phase cooperative learning (Nellas et al. 2023, Pattern Recognition 144, 109871):
# every training step makes two updates,
#   phase 1 (generation) : encoder + decoder     <- reconstruction loss   X -> Z -> X_hat
#   phase 2 (forecast)   : encoder + forecaster  <- forecast loss on the DECODED fields
#                          X_{t-(N-1)dt..t} -> Z history -> forecaster rollout -> Z_hat_{t+j dt}
#                          -> decoder (weights fixed in this phase) -> X_hat_{t+j dt} vs true X_{t+j dt}
# UPDATE_MODE "two" follows Algorithm 1 of the paper (two updates). The authors' code
# (github.com/JohnNellas/TPSE-PyTorch) instead sums the two gradients and makes ONE Adam step over
# all parameters (= minimizing rec + forecast with weights 1:1): UPDATE_MODE "summed".
# Both losses are MSEs in the same normalized field space, so they have the same size and need
# no weighting (the point of the two phase scheme). The decoder only learns in phase 1 and the
# forecaster only in phase 2; the encoder learns from both, so Z has to be good for
# reconstruction AND easy to step forward in time. Everything starts from scratch.
#
#   autoencoder : HybridAE (models.py, conv + GNN branches, one Z on the 84 x 126 token grid),
#                 same settings as the best two-stage model (reconstructor.py --arch hybrid)
#   forecaster  : HybridForecaster (forecaster.py, conv U-Net + Graph-FM branches, history N)
#
# Differences from training the two parts separately:
#   - the forecaster sees Z normalized with running statistics (Z changes while it trains);
#     they are stored with the model and written as the forecaster's stats file for evaluation
#   - its loss is in field space (decoded), not in latent dZ-std units
#   - memory: the history is encoded with gradients only for its last ENC_GRAD_LAST states
#     (the older ones are encoded without gradients), and each decode in the rollout is
#     recomputed in the backward pass (CHECKPOINT_DECODE)
#
# The script runs top to bottom (see the <---- comments before you run):
#   1. Settings
#   2. Setup and data
#   3. Models
#   4. Helpers
#   5. Training function       : tqdm, CSV log, best + resumable checkpoints
#   6. Training plots
#   7. Test evaluation         : exports the latents of the trained encoder and evaluates the
#                                forecaster with forecaster.py (same protocols, metrics and
#                                figures as the two-stage models, every field)
#
# Command line examples:
#   python joint_training.py --gpu 0 --dt 3 --benchmark 20              (memory + time per step, no training)
#   python joint_training.py --gpu 0 --dt 3 --epochs 150 --steps-per-epoch 500
#   python joint_training.py --gpu 0 --dt 3 --epochs 150 --steps-per-epoch 500 --skip-training   (evaluation only)
#
# Outputs: outputs/joint_<TAG>/   checkpoints, training_log.csv, training_curves.png, config.json,
#                                 ae_best.pth (autoencoder part, reconstructor format)
#          <DATA_ROOT>/latents/Joint_<TAG>/run_N.npy   latents of the trained encoder
#          outputs/forecaster_hybrid_N.._joint_<TAG>/  test evaluation (written by forecaster.py)
# ==================================================================================================

import os
import sys
import csv
import json
import math
import time
import argparse
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data_loader as dl
from models import HybridAE
from physics_losses import PhysicsResiduals


# ==================================================================================================
# 1. SETTINGS
# ==================================================================================================

GPU_INDEX = 0                        # <---- GPU to use
RUN_TRAINING = True
RUN_EVALUATION = True                # <---- export latents + forecaster.py test evaluation of the best model

# autoencoder (as the best two-stage HybridAE)
CONV_CHANNELS = (32, 64, 128, 256)
TF_LAYERS = 4
TF_FFN_MULT = 4                      # Transformer feed-forward width (x channels); final recipe: 2
QK_NORM = False                      # QK normalization in the Transformer layers; final recipe: True
GNN_GRAPH = "simple"
GNN_HIDDEN = 128
GNN_LAYERS = 4
GNN_TF_LAYERS = 0
HYBRID_K = 4
HYBRID_AUX = 0.1
LATENT_DIM = 128

# forecaster
N_HISTORY = 8                        # <---- past states given to the forecaster
DT = 3                               # <---- forecast step [s]
ROLLOUT_SCHEDULE = [(0.0, 1), (0.25, 2), (0.5, 4)]   # (fraction of the epochs, rollout steps K)
FORECASTER_IMPORT_TAG = "HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physramp_seed1"   # only for the token-grid shape
CONV_TF_LAYERS = 0                   # forecaster: Transformer layers in the U-Net bottleneck (final recipe: 2)
CONV_TF_FFN_MULT = 4                 # their feed-forward width (final recipe: 2)
SEED = None                          # None = not seeded
PRELOAD = True                       # all snapshots in RAM (~96 GB); --no-preload: read them from the disk cache

# training
EPOCHS = 150                         # <---- number of epochs
STEPS_PER_EPOCH = 500                # <---- two phase steps per epoch
REC_BATCH = 2                        # phase 1: random training snapshots per step
FC_BATCH = 1                         # phase 2: forecast windows per step
ENC_GRAD_LAST = 2                    # phase 2: last history states encoded with gradients
CHECKPOINT_DECODE = True             # phase 2: recompute each rollout decode in the backward pass
LR_AE = 1e-3
LR_FC = 1e-3
UPDATE_MODE = "two"                  # <---- "two"   : two updates per step, one optimizer per phase (Algorithm 1 of the paper)
                                     #       "summed": both gradients summed, ONE update with one optimizer over all
                                     #                 parameters (what the authors' code TPSE-PyTorch does)
MIN_LR_FACTOR = 0.01
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
USE_BF16 = True                      # training only; validation and evaluation in float32
STATS_MOMENTUM = 0.99                # running statistics of Z for the forecaster

# physics (phase 1 only, as in reconstructor.py: ramp capped at 0.15)
PHYS_RAMP_START_FACTOR = 0.01
PHYS_RAMP_EPOCHS = None              # None = first half of the epochs
PHYS_MAX_FACTOR = 0.15
PHYS_WEIGHTS = {"gas": 0.01, "divB": 0.01, "ohm": 0.01}
PHYS_CALIBRATION_SNAPSHOTS = 16

# validation (every epoch)
VAL_STARTS = list(range(720, 725))   # first forecast second; history comes from before 720
VAL_ROLLOUT = 15                     # seconds

_parser = argparse.ArgumentParser()
_parser.add_argument("--gpu", type=int)
_parser.add_argument("--dt", type=int)
_parser.add_argument("--history", type=int)
_parser.add_argument("--epochs", type=int)
_parser.add_argument("--steps-per-epoch", type=int)
_parser.add_argument("--max-rollout", type=int)
_parser.add_argument("--fc-batch", type=int)
_parser.add_argument("--enc-grad-last", type=int)
_parser.add_argument("--tag-suffix", default="")
_parser.add_argument("--update-mode", choices=["two", "summed"])
_parser.add_argument("--skip-training", action="store_true")
_parser.add_argument("--no-eval", action="store_true")
_parser.add_argument("--benchmark", type=int, help="only time this many two phase steps (memory + speed), then exit")
_parser.add_argument("--tf-ffn-mult", type=int, help="autoencoder Transformer feed-forward width")
_parser.add_argument("--qk-norm", action="store_true", help="QK normalization in the autoencoder Transformer layers")
_parser.add_argument("--phys-max-factor", type=float, help="cap of the physics ramp (1.0 = uncapped)")
_parser.add_argument("--conv-tf-layers", type=int, help="forecaster: Transformer layers in the U-Net bottleneck")
_parser.add_argument("--conv-tf-ffn-mult", type=int, help="forecaster: their feed-forward width")
_parser.add_argument("--seed", type=int, help="seed of the initialization and data order (added to the TAG)")
_parser.add_argument("--no-preload", action="store_true", help="read snapshots from the disk cache instead of RAM")
_args = _parser.parse_args()
GPU_INDEX = GPU_INDEX if _args.gpu is None else _args.gpu
DT = _args.dt or DT
N_HISTORY = _args.history or N_HISTORY
EPOCHS = _args.epochs or EPOCHS
STEPS_PER_EPOCH = _args.steps_per_epoch or STEPS_PER_EPOCH
FC_BATCH = _args.fc_batch or FC_BATCH
ENC_GRAD_LAST = _args.enc_grad_last or ENC_GRAD_LAST
if _args.max_rollout:
    ROLLOUT_SCHEDULE = [(f, min(k, _args.max_rollout)) for f, k in ROLLOUT_SCHEDULE]
RUN_TRAINING = RUN_TRAINING and not _args.skip_training
RUN_EVALUATION = RUN_EVALUATION and not _args.no_eval
PHYS_RAMP_EPOCHS = PHYS_RAMP_EPOCHS or max(1, EPOCHS // 2)
K_MAX = max(k for _, k in ROLLOUT_SCHEDULE)
VAL_STEPS = max(1, VAL_ROLLOUT // DT)

UPDATE_MODE = _args.update_mode or UPDATE_MODE
TF_FFN_MULT = _args.tf_ffn_mult or TF_FFN_MULT
QK_NORM = QK_NORM or _args.qk_norm
PHYS_MAX_FACTOR = PHYS_MAX_FACTOR if _args.phys_max_factor is None else _args.phys_max_factor
CONV_TF_LAYERS = CONV_TF_LAYERS if _args.conv_tf_layers is None else _args.conv_tf_layers
CONV_TF_FFN_MULT = _args.conv_tf_ffn_mult or CONV_TF_FFN_MULT
SEED = _args.seed if _args.seed is not None else SEED
PRELOAD = PRELOAD and not _args.no_preload
TAG = f"hybrid_N{N_HISTORY}_dt{DT}_K{K_MAX}_e{EPOCHS}_s{STEPS_PER_EPOCH}" + ("_summed" if UPDATE_MODE == "summed" else "")
if TF_FFN_MULT != 4:
    TAG += f"_ffn{TF_FFN_MULT}"
if QK_NORM:
    TAG += "_qkn"
if PHYS_MAX_FACTOR != 0.15:
    TAG += f"_phys{PHYS_MAX_FACTOR:g}"
if CONV_TF_LAYERS:
    TAG += f"_ctf{CONV_TF_LAYERS}x{CONV_TF_FFN_MULT}"
if SEED is not None:
    TAG += f"_seed{SEED}"
if _args.tag_suffix:
    TAG += f"_{_args.tag_suffix}"
OUT_DIR = os.path.join(dl.OUTPUT_DIR, f"joint_{TAG}")
LAST_CKPT = os.path.join(OUT_DIR, "checkpoint_last.pth")
BEST_CKPT = os.path.join(OUT_DIR, "checkpoint_best.pth")
AE_CKPT = os.path.join(OUT_DIR, "ae_best.pth")
LOG_CSV = os.path.join(OUT_DIR, "training_log.csv")
LATENT_TAG = f"Joint_{TAG}"
LATENT_DIR = os.path.join(dl.DATA_ROOT, "latents", LATENT_TAG)
FC_SUFFIX = f"joint_{TAG}"                     # forecaster.py folder: forecaster_hybrid_N.._dtX_<FC_SUFFIX>

CONFIG = {k: v for k, v in globals().items()
          if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, dict))}


# ==================================================================================================
# 2. SETUP AND DATA
# ==================================================================================================

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device(f"cuda:{GPU_INDEX}" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print(f"Device: {device} | TAG = {TAG}")

grid = dl.Grid()
mean, std = dl.load_norm_stats()
normalizer = dl.Normalizer(mean, std).to(device)
LOG_MASK_T = torch.as_tensor(dl.LOG_MASK, device=device)


class SnapshotStore:
    """Snapshots of the given (run, t) pairs (physical units), in RAM or read from the disk cache."""

    def __init__(self, pairs):
        self.set = dl.SnapshotDataset(pairs, preload=PRELOAD)
        self.row = {p: i for i, p in enumerate(self.set.pairs)}
        self.times = {r: sorted(t for rr, t in self.set.pairs if rr == r) for r in dl.RUN_IDS}

    def get(self, run, times):
        """(len(times), cells, 12) float32 tensor on the GPU, physical units."""
        if self.set.data is not None:
            a = self.set.data[[self.row[(run, t)] for t in times]]
        else:                                        # memory-mapped cache: read only these snapshots
            a = np.ascontiguousarray(dl.open_cached_run(run)[np.asarray(times)])
        return torch.from_numpy(a).pin_memory().to(device, non_blocking=True)


def window_times(t_last, k):
    """History t_last-(N-1)DT .. t_last and k targets t_last+DT .. t_last+k DT."""
    return [t_last + j * DT for j in range(-(N_HISTORY - 1), k + 1)]


def train_windows(k_max, pairs):
    """(run, t_last) with the whole window inside the given (training) pairs."""
    have = set(pairs)
    return [(r, t) for r, t in pairs if all((r, s) in have for s in window_times(t, k_max))]


def make_physics():
    """Physics residuals with scales calibrated on training snapshots (as in reconstructor.py)."""
    physics = PhysicsResiduals(grid, dl.FEATURES).to(device)
    train_pairs = dl.get_split("train")
    calib = train_pairs[::len(train_pairs) // PHYS_CALIBRATION_SNAPSHOTS][:PHYS_CALIBRATION_SNAPSHOTS]
    physics.calibrate(torch.stack([torch.from_numpy(dl.read_cached_snapshot(r, t)) for r, t in calib]).to(device))
    return physics


# ==================================================================================================
# 3. MODELS
# ==================================================================================================

def ae_kwargs():
    """Same keys as reconstructor.py (load_decoder() of forecaster.py rebuilds the model from them)."""
    return {"arch": "hybrid", "latent": LATENT_DIM, "derive_pressure": False, "gas_offset": None,
            "channels": list(CONV_CHANNELS), "tf_layers": TF_LAYERS, "tf_ffn_mult": TF_FFN_MULT, "qk_norm": QK_NORM, "graph": GNN_GRAPH,
            "hidden": GNN_HIDDEN, "layers": GNN_LAYERS, "gnn_tf_layers": GNN_TF_LAYERS, "k": HYBRID_K}


def build_autoencoder():
    kw = ae_kwargs()
    return HybridAE(grid, dl.load_graph(kw["graph"]), grid.static_node_features(), n_features=dl.N_FEATURES,
                    channels=tuple(kw["channels"]), d_latent=kw["latent"], tf_layers=kw["tf_layers"], tf_ffn_mult=kw.get("tf_ffn_mult", 4),
                    qk_norm=kw.get("qk_norm", False), gnn_hidden=kw["hidden"], gnn_layers=kw["layers"], gnn_tf_layers=kw["gnn_tf_layers"],
                    k=kw["k"]).to(device)


def import_forecaster_module():
    """The forecaster classes live in forecaster.py, which reads its settings at import time.
    It is imported with the settings of this run (the token grid comes from an existing latent
    export of the same autoencoder shape, 84 x 126 x 128)."""
    argv = sys.argv
    sys.argv = ["forecaster.py", "--gpu", str(GPU_INDEX), "--arch", "hybrid", "--history", str(N_HISTORY),
                "--dt", str(DT), "--latent-tag", FORECASTER_IMPORT_TAG, "--tag-suffix", "joint_import_tmp"]
    if CONV_TF_LAYERS:
        sys.argv += ["--conv-tf-layers", str(CONV_TF_LAYERS), "--conv-tf-ffn-mult", str(CONV_TF_FFN_MULT)]
    import forecaster as fc
    sys.argv = argv
    try:
        os.rmdir(fc.OUT_DIR)                      # the empty folder made by the import
    except OSError:
        pass
    return fc


fc = import_forecaster_module()


class LatentStats(torch.nn.Module):
    """Running per-channel mean / std of Z and std of its DT-step change (normalized Z).
    The forecaster works on (Z - mean) / std and predicts the change in dstd units."""

    def __init__(self, c):
        super().__init__()
        self.register_buffer("mean", torch.zeros(c))
        self.register_buffer("std", torch.ones(c))
        self.register_buffer("dstd", torch.ones(c))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update(self, z_hist):
        """z_hist: (B, N, S, C) raw latents of one history, consecutive states DT apart."""
        z = z_hist.float()
        m, s = z.mean(dim=(0, 1, 2)), z.std(dim=(0, 1, 2)).clamp_min(1e-6)
        zn = (z - m) / s
        d = (zn[:, 1:] - zn[:, :-1]).std(dim=(0, 1, 2)).clamp_min(1e-6) if z.shape[1] > 1 else self.dstd
        if not bool(self.initialized):
            self.mean.copy_(m); self.std.copy_(s); self.dstd.copy_(d); self.initialized.fill_(True)
        else:
            a = STATS_MOMENTUM
            self.mean.mul_(a).add_((1 - a) * m); self.std.mul_(a).add_((1 - a) * s); self.dstd.mul_(a).add_((1 - a) * d)

    def norm(self, z):
        return (z - self.mean) / self.std

    def denorm(self, zn):
        return zn * self.std + self.mean


def sync_dstd(forecaster, stats):
    """All forecaster branches use the current dstd (their own copy is a buffer)."""
    for m in forecaster.modules():
        if isinstance(m, fc.ForecasterBase):
            m.dstd.copy_(stats.dstd)


# ==================================================================================================
# 4. HELPERS
# ==================================================================================================

def autocast(enabled=True):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled and USE_BF16 and device.type == "cuda")


def clamp_log(x_norm):
    return torch.where(LOG_MASK_T, x_norm.clamp(-30, 30), x_norm)


def rollout_length(epoch):
    k = ROLLOUT_SCHEDULE[0][1]
    for frac, kk in ROLLOUT_SCHEDULE:
        if epoch > frac * EPOCHS:
            k = kk
    return k


def phys_factor(epoch):
    progress = min(1.0, (epoch - 1) / max(1, PHYS_RAMP_EPOCHS - 1))
    return min(PHYS_MAX_FACTOR, PHYS_RAMP_START_FACTOR ** (1.0 - progress))


def make_scheduler(optimizer, total_steps):
    def factor(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        progress = min(1.0, (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return MIN_LR_FACTOR + (1 - MIN_LR_FACTOR) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def encode_history(ae, x_hist, grad_last, chunk=2):
    """x_hist (B, N, cells, 12) normalized -> Z (B, N, S, C); gradients only for the last grad_last states."""
    B, N = x_hist.shape[:2]
    flat = x_hist.reshape(B * N, *x_hist.shape[2:])
    with_grad = torch.zeros(B, N, dtype=torch.bool)
    with_grad[:, N - grad_last:] = True
    with_grad = with_grad.reshape(-1)
    out = [None] * (B * N)
    idx_ng, idx_g = torch.nonzero(~with_grad).ravel().tolist(), torch.nonzero(with_grad).ravel().tolist()
    with torch.no_grad():
        for c in range(0, len(idx_ng), chunk):
            ii = idx_ng[c:c + chunk]
            with autocast():
                z = ae.encode(flat[ii]).float()
            for j, i in enumerate(ii):
                out[i] = z[j]
    for c in range(0, len(idx_g), chunk):
        ii = idx_g[c:c + chunk]
        with autocast():
            z = ae.encode(flat[ii]).float()
        for j, i in enumerate(ii):
            out[i] = z[j]
    return torch.stack(out).reshape(B, N, *out[0].shape)


def decode(ae, z, use_checkpoint, bf16=True):
    def f(zz):
        with autocast(bf16):
            return ae.decode(zz).float()
    if use_checkpoint and torch.is_grad_enabled():
        return checkpoint(f, z, use_reentrant=False)
    return f(z)


def forecast_fields(ae, forecaster, stats, z_hist, k, use_checkpoint, bf16=True):
    """Rollout of k steps in latent space, every step decoded: (B, k, cells, 12) normalized fields."""
    hist = stats.norm(z_hist)
    outs = []
    for _ in range(k):
        with autocast(bf16):
            dz = forecaster(hist)
        z_next = hist[:, -1] + dz.float() * stats.dstd
        outs.append(decode(ae, stats.denorm(z_next), use_checkpoint, bf16))
        hist = torch.cat([hist[:, 1:], z_next[:, None]], dim=1)
    return torch.stack(outs, dim=1)


@torch.no_grad()
def validate(ae, forecaster, stats, val_store, hist_store):
    """Reconstruction MSE per field on the validation snapshots, and field-space forecast MSE per
    step (model and persistence) from VAL_STARTS of every run."""
    ae.eval(); forecaster.eval()
    se_rec, n_rec = torch.zeros(dl.N_FEATURES, device=device), 0
    for r in dl.RUN_IDS:
        ts = val_store.times[r]
        for c in range(0, len(ts), 2):
            x = normalizer(val_store.get(r, ts[c:c + 2]))
            x_hat = clamp_log(ae.decode(ae.encode(x)).float())
            se_rec += ((x_hat - x) ** 2).mean(dim=1).sum(dim=0); n_rec += x.shape[0]
    err_m = torch.zeros(VAL_STEPS, dl.N_FEATURES, device=device)
    err_p = torch.zeros(VAL_STEPS, device=device)
    n = 0
    for r in dl.RUN_IDS:
        for t0 in VAL_STARTS:
            times = window_times(t0 - 1, VAL_STEPS)
            x = torch.cat([hist_store.get(r, [t]) if t < 720 else val_store.get(r, [t]) for t in times])
            x = normalizer(x)[None]
            hist_x, target = x[:, :N_HISTORY], x[:, N_HISTORY:]
            z_hist = torch.stack([ae.encode(hist_x[:, i]).float() for i in range(N_HISTORY)], dim=1)
            pred = clamp_log(forecast_fields(ae, forecaster, stats, z_hist, VAL_STEPS, False, bf16=False))
            err_m += ((pred - target) ** 2).mean(dim=2)[0]
            err_p += ((hist_x[:, -1:] - target) ** 2).mean(dim=(2, 3))[0]
            n += 1
    ae.train(); forecaster.train()
    return (se_rec / n_rec).cpu().numpy(), (err_m / n).cpu().numpy(), (err_p / n).cpu().numpy()


# ==================================================================================================
# 5. TRAINING FUNCTION
# ==================================================================================================

def build_all():
    ae = build_autoencoder()
    stats = LatentStats(LATENT_DIM).to(device)
    forecaster = fc.HybridForecaster(stats.dstd).to(device)
    # Encoder = every parameter that encode() uses (conv and GNN encoders AND the fusion layer that
    # makes Z), found with one backward pass; the rest (decoders, mix weights) is the decoder.
    ae.zero_grad(set_to_none=True)
    x0 = torch.zeros(1, grid.n_nodes, dl.N_FEATURES, device=device)
    with autocast():
        ae.encode(x0).float().sum().backward()
    enc_params = [p for p in ae.parameters() if p.grad is not None]
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in ae.parameters() if id(p) not in enc_ids]
    ae.zero_grad(set_to_none=True)
    print(f"Encoder {sum(p.numel() for p in enc_params) / 1e6:.2f} M, decoder {sum(p.numel() for p in dec_params) / 1e6:.2f} M parameters")
    return ae, stats, forecaster, enc_params, dec_params


def make_optimizers(enc_params, dec_params, forecaster):
    """"two": one optimizer per phase (the encoder is in both, each keeps its own Adam statistics).
    "summed": one optimizer over everything (opt_fc = None)."""
    if UPDATE_MODE == "summed":
        return torch.optim.AdamW(enc_params + dec_params + list(forecaster.parameters()), lr=LR_AE, betas=BETAS,
                                 weight_decay=WEIGHT_DECAY), None
    return (torch.optim.AdamW(enc_params + dec_params, lr=LR_AE, betas=BETAS, weight_decay=WEIGHT_DECAY),
            torch.optim.AdamW(enc_params + list(forecaster.parameters()), lr=LR_FC, betas=BETAS, weight_decay=WEIGHT_DECAY))


def two_phase_step(ae, forecaster, stats, enc_params, dec_params, opt_ae, opt_fc, x_rec, x_win, k, physics, weights):
    """One training step = the two updates. Returns (rec loss, phys loss, forecast loss, persistence)."""
    # ---- phase 1: encoder + decoder <- reconstruction ----
    x = normalizer(x_rec)
    with autocast():
        x_hat, _ = ae(x)
    x_hat = x_hat.float()
    loss_rec = F.mse_loss(x_hat, x)
    loss = loss_rec
    if HYBRID_AUX > 0:
        x_c, x_g = ae.last_branches
        loss = loss + HYBRID_AUX * (F.mse_loss(x_c.float(), x) + F.mse_loss(x_g.float(), x))
    loss_phys = torch.zeros((), device=device)
    if weights:
        pl = physics.losses(normalizer.inverse(clamp_log(x_hat)), x_rec)
        loss_phys = sum(w * pl[kk] for kk, w in weights.items())
        loss = loss + loss_phys
    opt_ae.zero_grad(set_to_none=True)
    loss.backward()
    if opt_fc is not None:                                   # "two": first update now
        torch.nn.utils.clip_grad_norm_(enc_params + dec_params, GRAD_CLIP)
        opt_ae.step()
    del x, x_hat, loss

    # ---- phase 2: encoder + forecaster <- forecast loss on the decoded fields (decoder fixed) ----
    xw = normalizer(x_win)                                       # (B, N + k, cells, 12)
    hist_x, target = xw[:, :N_HISTORY], xw[:, N_HISTORY:]
    for p in dec_params:
        p.requires_grad_(False)
    z_hist = encode_history(ae, hist_x, ENC_GRAD_LAST)
    stats.update(z_hist.detach())
    sync_dstd(forecaster, stats)
    pred = forecast_fields(ae, forecaster, stats, z_hist, k, CHECKPOINT_DECODE)
    loss_fc = F.mse_loss(pred, target)
    if opt_fc is not None:                                   # "two": second update
        opt_fc.zero_grad(set_to_none=True)
        loss_fc.backward()
        torch.nn.utils.clip_grad_norm_(enc_params + list(forecaster.parameters()), GRAD_CLIP)
        opt_fc.step()
    else:                                                    # "summed": gradients add up, one update
        loss_fc.backward()
        torch.nn.utils.clip_grad_norm_(enc_params + dec_params + list(forecaster.parameters()), GRAD_CLIP)
        opt_ae.step()
    for p in dec_params:
        p.requires_grad_(True)
    with torch.no_grad():
        persist = F.mse_loss(hist_x[:, -1:].expand_as(target), target)
    return loss_rec.item(), loss_phys.item(), loss_fc.item(), persist.item()


def benchmark(n_steps):
    """Memory and time of the two phase step for every rollout length, on a few windows of run 1."""
    pairs = [(1, t) for t in range(0, (N_HISTORY + K_MAX) * DT + 8)]
    store = SnapshotStore(pairs)
    wins = train_windows(K_MAX, pairs)
    physics = make_physics()
    if SEED is not None:
        torch.manual_seed(SEED); print(f"Seed: {SEED}")
    ae, stats, forecaster, enc_params, dec_params = build_all()
    print(f"Autoencoder {sum(p.numel() for p in ae.parameters()) / 1e6:.2f} M, "
          f"forecaster {sum(p.numel() for p in forecaster.parameters()) / 1e6:.2f} M parameters")
    opt_ae, opt_fc = make_optimizers(enc_params, dec_params, forecaster)
    weights = {kk: PHYS_MAX_FACTOR * w for kk, w in PHYS_WEIGHTS.items()}
    rng = np.random.default_rng(0)
    rows = []
    for k in sorted({kk for _, kk in ROLLOUT_SCHEDULE}):
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        times = []
        for s in range(n_steps):
            t0 = time.time()
            x_rec = store.get(1, [int(t) for t in rng.choice(store.times[1], REC_BATCH, replace=False)])
            r, t_last = wins[rng.integers(len(wins))]
            x_win = torch.stack([store.get(r, window_times(t_last, k)) for _ in range(FC_BATCH)])
            two_phase_step(ae, forecaster, stats, enc_params, dec_params, opt_ae, opt_fc, x_rec, x_win, k, physics, weights)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        t_step = float(np.median(times[2:] if len(times) > 4 else times))
        mem = torch.cuda.max_memory_allocated() / 1e9
        rows.append((k, t_step, mem))
        print(f"  K={k}: {t_step:.2f} s per two phase step, peak memory {mem:.1f} GB", flush=True)
    print(f"\nEstimated wall time of {EPOCHS} epochs x {STEPS_PER_EPOCH} steps (rollout schedule {ROLLOUT_SCHEDULE}):")
    per_k = {k: t for k, t, _ in rows}
    total = sum(per_k[rollout_length(e)] * STEPS_PER_EPOCH for e in range(1, EPOCHS + 1))
    print(f"  training steps {total / 3600:.1f} h (+ validation each epoch, measured in the real run)")


def train_model():
    if os.path.exists(LAST_CKPT):
        done = torch.load(LAST_CKPT, map_location="cpu")["epoch"]
        if done >= EPOCHS:
            print(f"\nTraining already finished ({done}/{EPOCHS} epochs), skipping.")
            return
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({**CONFIG, "ae_kwargs": ae_kwargs()}, f, indent=2)

    train_pairs = dl.get_split("train")
    train_store = SnapshotStore(train_pairs)
    val_store = SnapshotStore(dl.get_split("val"))
    wins = train_windows(K_MAX, train_pairs)
    print(f"Training snapshots {len(train_pairs)}, forecast windows {len(wins)}, {STEPS_PER_EPOCH} steps per epoch")

    physics = make_physics()
    if SEED is not None:
        torch.manual_seed(SEED); print(f"Seed: {SEED}")
    ae, stats, forecaster, enc_params, dec_params = build_all()
    print(f"Autoencoder {sum(p.numel() for p in ae.parameters()) / 1e6:.2f} M, "
          f"forecaster {sum(p.numel() for p in forecaster.parameters()) / 1e6:.2f} M parameters")
    # One optimizer per phase, as in the two phase scheme (the encoder is in both).
    opt_ae, opt_fc = make_optimizers(enc_params, dec_params, forecaster)
    sched_ae = make_scheduler(opt_ae, EPOCHS * STEPS_PER_EPOCH)
    sched_fc = make_scheduler(opt_fc, EPOCHS * STEPS_PER_EPOCH) if opt_fc is not None else None

    start_epoch, best_val = 1, float("inf")
    if os.path.exists(LAST_CKPT):
        ck = torch.load(LAST_CKPT, map_location=device)
        ae.load_state_dict(ck["ae"]); forecaster.load_state_dict(ck["forecaster"]); stats.load_state_dict(ck["stats"])
        opt_ae.load_state_dict(ck["opt_ae"]); sched_ae.load_state_dict(ck["sched_ae"])
        if opt_fc is not None:
            opt_fc.load_state_dict(ck["opt_fc"]); sched_fc.load_state_dict(ck["sched_fc"])
        start_epoch, best_val = ck["epoch"] + 1, ck["best_val"]
        sync_dstd(forecaster, stats)
        print(f"Resumed from epoch {ck['epoch']} (best val {best_val:.5f})")
    elif os.path.exists(LOG_CSV):
        os.remove(LOG_CSV)
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "rollout_k", "phys_factor", "train_rec", "train_phys", "train_fc",
                                    "train_persist", "val_rec", "val_loss", "val_fc_first", "val_fc_last",
                                    "persist_first", "persist_last", "epoch_min"]
                                   + [f"val_rec_rmse_{f}" for f in dl.FEATURES]
                                   + [f"val_fc_last_rmse_{f}" for f in dl.FEATURES])

    rng = np.random.default_rng((1234 if SEED is None else SEED * 1000) + start_epoch)
    for epoch in range(start_epoch, EPOCHS + 1):
        t_ep = time.time()
        k = rollout_length(epoch)
        factor = phys_factor(epoch)
        weights = {kk: factor * w for kk, w in PHYS_WEIGHTS.items()}
        ae.train(); forecaster.train()
        tot = np.zeros(4); n = 0
        bar = tqdm(range(STEPS_PER_EPOCH), desc=f"Epoch {epoch}/{EPOCHS} (K={k})", dynamic_ncols=True, mininterval=10)
        for _ in bar:
            rec_idx = rng.choice(len(train_pairs), REC_BATCH, replace=False)
            x_rec = torch.cat([train_store.get(train_pairs[i][0], [train_pairs[i][1]]) for i in rec_idx])
            sel = [wins[i] for i in rng.integers(len(wins), size=FC_BATCH)]
            x_win = torch.stack([train_store.get(r, window_times(t_last, k)) for r, t_last in sel])
            out = two_phase_step(ae, forecaster, stats, enc_params, dec_params, opt_ae, opt_fc, x_rec, x_win, k, physics, weights)
            sched_ae.step()
            if sched_fc is not None:
                sched_fc.step()
            tot += out; n += 1
            bar.set_postfix(rec=f"{tot[0] / n:.5f}", fc=f"{tot[2] / n:.4f}", persist=f"{tot[3] / n:.4f}")

        sync_dstd(forecaster, stats)
        rec_mse, fc_mse, pers = validate(ae, forecaster, stats, val_store, train_store)
        val_rec = float(rec_mse.mean())
        val_loss = float(fc_mse.mean())                  # mean field MSE over all validation forecast steps
        minutes = (time.time() - t_ep) / 60
        print(f"Epoch {epoch}/{EPOCHS}  K={k}  phys x{factor:.4f}  train rec {tot[0] / n:.5f} fc {tot[2] / n:.4f}  "
              f"val rec {val_rec:.5f}  val fc {val_loss:.4f} (h{DT} {fc_mse[0].mean():.4f} vs persistence {pers[0]:.4f} | "
              f"h{VAL_STEPS * DT} {fc_mse[-1].mean():.4f} vs {pers[-1]:.4f})  {minutes:.1f} min", flush=True)
        with open(LOG_CSV, "a", newline="") as f:
            csv.writer(f).writerow([epoch, sched_ae.get_last_lr()[0], k, factor, tot[0] / n, tot[1] / n, tot[2] / n,
                                    tot[3] / n, val_rec, val_loss, fc_mse[0].mean(), fc_mse[-1].mean(), pers[0],
                                    pers[-1], minutes] + list(np.sqrt(rec_mse)) + list(np.sqrt(fc_mse[-1])))
        state = {"ae": ae.state_dict(), "forecaster": forecaster.state_dict(), "stats": stats.state_dict(),
                 "epoch": epoch, "val_loss": val_loss, "val_rec": val_rec, "ae_kwargs": ae_kwargs(), "config": CONFIG}
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, BEST_CKPT)
            print(f"  new best -> {BEST_CKPT}")
        torch.save({**state, "opt_ae": opt_ae.state_dict(), "sched_ae": sched_ae.state_dict(), "best_val": best_val,
                    "opt_fc": opt_fc.state_dict() if opt_fc is not None else None,
                    "sched_fc": sched_fc.state_dict() if sched_fc is not None else None}, LAST_CKPT)


# ==================================================================================================
# 6. TRAINING PLOTS
# ==================================================================================================

def plot_training_curves():
    if not os.path.exists(LOG_CSV):
        print("No training log, no training plots.")
        return
    log = np.atleast_1d(np.genfromtxt(LOG_CSV, delimiter=",", names=True))
    fig, ax = plt.subplots(1, 3, figsize=(19, 4.5))
    ax[0].semilogy(log["epoch"], log["train_rec"], label="train reconstruction")
    ax[0].semilogy(log["epoch"], log["val_rec"], label="val reconstruction")
    ax[0].set_ylabel("MSE (std units)"); ax[0].set_title(f"phase 1 - {TAG}", fontsize=9)
    ax[1].semilogy(log["epoch"], log["train_fc"], label="train forecast (K steps)")
    ax[1].semilogy(log["epoch"], log["val_fc_first"], label=f"val forecast {DT} s")
    ax[1].semilogy(log["epoch"], log["val_fc_last"], label=f"val forecast {VAL_STEPS * DT} s")
    ax[1].semilogy(log["epoch"], log["persist_first"], "k:", label=f"persistence {DT} s")
    ax[1].semilogy(log["epoch"], log["persist_last"], "k--", label=f"persistence {VAL_STEPS * DT} s")
    ax[1].set_ylabel("field MSE (std units)"); ax[1].set_title("phase 2 (decoded forecast)", fontsize=9)
    for f in dl.FEATURES:
        ax[2].semilogy(log["epoch"], log[f"val_fc_last_rmse_{f}"], label=f)
    ax[2].set_ylabel(f"val RMSE at {VAL_STEPS * DT} s (std units)"); ax[2].legend(ncol=3, fontsize=7)
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    ax[0].legend(); ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=100); plt.close()
    print(f"Training plots: {os.path.join(OUT_DIR, 'training_curves.png')}")


# ==================================================================================================
# 7. TEST EVALUATION (export latents -> forecaster.py)
# ==================================================================================================

@torch.no_grad()
def export_for_evaluation():
    """Writes everything forecaster.py needs to evaluate the jointly trained pair like any other:
    the autoencoder checkpoint (reconstructor format), the latents of every snapshot, the latent
    statistics the forecaster was trained with, and the forecaster checkpoint."""
    ck = torch.load(BEST_CKPT, map_location=device)
    ae = build_autoencoder(); ae.load_state_dict(ck["ae"]); ae.eval()
    stats = LatentStats(LATENT_DIM).to(device); stats.load_state_dict(ck["stats"])
    print(f"\nBest joint checkpoint: epoch {ck['epoch']}, val forecast {ck['val_loss']:.4f}, val reconstruction {ck['val_rec']:.5f}")
    torch.save({"model": ck["ae"], "model_kwargs": ck["ae_kwargs"], "epoch": ck["epoch"], "val_loss": ck["val_rec"]}, AE_CKPT)

    meta_file = os.path.join(LATENT_DIR, "metadata.json")
    if not (os.path.exists(meta_file) and json.load(open(meta_file)).get("checkpoint_epoch") == ck["epoch"]):
        os.makedirs(LATENT_DIR, exist_ok=True)
        split_of = {(r, t): s for s in ["train", "val", "test"] for r, t in dl.get_split(s)}
        se = {s: torch.zeros(dl.N_FEATURES, device=device) for s in ["train", "val", "test"]}
        cnt = {s: 0 for s in se}
        z_shape = None
        for r in dl.RUN_IDS:
            out = None
            for start in tqdm(range(0, dl.N_TIME, 2), desc=f"export run {r}", dynamic_ncols=True, mininterval=10):
                end = min(start + 2, dl.N_TIME)
                x = normalizer(torch.from_numpy(dl.read_cached_window(r, start, end)).to(device))
                z = ae.encode(x)
                x_hat = ae.decode(z)
                if out is None:
                    z_shape = tuple(z.shape[1:])
                    out = np.lib.format.open_memmap(os.path.join(LATENT_DIR, f"run_{r}.npy"), mode="w+",
                                                    dtype=np.float32, shape=(dl.N_TIME,) + z_shape)
                out[start:end] = z.float().cpu().numpy()
                err = ((x_hat.float() - x) ** 2).mean(dim=1)
                for j, t in enumerate(range(start, end)):
                    se[split_of[(r, t)]] += err[j]; cnt[split_of[(r, t)]] += 1
            out.flush(); del out
        rmse = {s: (se[s] / max(cnt[s], 1)).sqrt().cpu().numpy() for s in se}
        print("\nReconstruction RMSE per field (std units):")
        print(f"{'field':>6} " + " ".join(f"{s:>8}" for s in se))
        for i, f in enumerate(dl.FEATURES):
            print(f"{f:>6} " + " ".join(f"{rmse[s][i]:8.4f}" for s in se))
        json.dump({"tag": LATENT_TAG, "shape_per_run": [dl.N_TIME, *z_shape], "dtype": "float32",
                   "precision": "fp32 encode", "checkpoint": AE_CKPT, "checkpoint_epoch": ck["epoch"],
                   "model_kwargs": ck["ae_kwargs"], "norm_stats": dl.NORM_STATS_FILE, "split_mode": dl.SPLIT_MODE,
                   "token_grid": [ae.h, ae.w], "joint_training": TAG,
                   "reconstruction_rmse_std_units": {s: rmse[s].tolist() for s in rmse}}, open(meta_file, "w"), indent=2)
        print(f"Latents saved in {LATENT_DIR}")

    # the statistics the forecaster was trained with (forecaster.py loads this file if it exists)
    stats_file = os.path.join(dl.OUTPUT_DIR, f"forecaster_latent_stats_{LATENT_TAG}" + (f"_dt{DT}" if DT > 1 else "") + ".npz")
    np.savez(stats_file, mean=stats.mean.cpu().numpy(), std=stats.std.cpu().numpy(), dstd=stats.dstd.cpu().numpy())

    # forecaster checkpoint in forecaster.py format (its TAG: hybrid_N{N}_K{K}_e{E}_dt{DT}_<suffix>)
    fc_tag = (f"hybrid_N{N_HISTORY}_K{K_MAX}_e{EPOCHS}" + (f"_ctf{CONV_TF_LAYERS}x{CONV_TF_FFN_MULT}" if CONV_TF_LAYERS else "")
              + (f"_dt{DT}" if DT > 1 else "") + f"_{FC_SUFFIX}")
    fc_dir = os.path.join(dl.OUTPUT_DIR, f"forecaster_{fc_tag}")
    os.makedirs(fc_dir, exist_ok=True)
    fck = {"model": ck["forecaster"], "epoch": EPOCHS, "val_loss": ck["val_loss"], "arch": "hybrid",
           "config": {"DT": DT, "LATENT_TAG": LATENT_TAG, "N_HISTORY": N_HISTORY, "JOINT_TAG": TAG,
                      "JOINT_BEST_EPOCH": ck["epoch"]}}
    torch.save(fck, os.path.join(fc_dir, "checkpoint_best.pth"))
    torch.save({**fck, "best_val": ck["val_loss"]}, os.path.join(fc_dir, "checkpoint_last.pth"))
    return fc_tag


def evaluate():
    export_for_evaluation()
    cmd = [sys.executable, "-u", "forecaster.py", "--gpu", str(GPU_INDEX), "--arch", "hybrid",
           "--history", str(N_HISTORY), "--dt", str(DT), "--epochs", str(EPOCHS), "--max-rollout", str(K_MAX),
           "--latent-tag", LATENT_TAG, "--tag-suffix", FC_SUFFIX, "--skip-training"]
    if CONV_TF_LAYERS:
        cmd += ["--conv-tf-layers", str(CONV_TF_LAYERS), "--conv-tf-ffn-mult", str(CONV_TF_FFN_MULT)]
    print("\nTest evaluation with forecaster.py:\n  " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=os.path.dirname(os.path.abspath(__file__)))


# ==================================================================================================
# RUN: train -> training plots -> test evaluation
# ==================================================================================================

if __name__ == "__main__":
    if _args.benchmark:
        benchmark(_args.benchmark)
        raise SystemExit
    if RUN_TRAINING:
        train_model()
    plot_training_curves()
    if RUN_EVALUATION:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        evaluate()
