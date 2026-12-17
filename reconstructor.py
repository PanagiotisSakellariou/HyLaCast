# ==================================================================================================
# SPACE WEATHER PROJECT - PHASE 1: AUTOENCODER (RECONSTRUCTOR)
# ==================================================================================================
#
#   X_t (669,902 cells x 12 fields)  --encoder-->  Z_t  --decoder-->  X_hat_t
#
# The script runs top to bottom (see the <---- comments before you run):
#   1. Settings
#   2. Setup and data
#   3. Model
#   4. Helpers (losses, schedules, plots)
#   5. Training function       : tqdm, CSV log, best + resumable checkpoints
#   6. Training plots          : train / validation curves, per field, physics
#   7. Test evaluation         : best model on the TEST split, every field (JSON, CSV, figures)
#   8. Export latents          : Z for every snapshot, the dataset of Phase 2 (optional)
#
# Running it again on a finished model skips the training (the last checkpoint is at the final
# epoch), redraws the plots and evaluates on the test set.
#
# Model choice (compare_autoencoders.py + 150-epoch runs, Nov 2026):
#   ARCH = "conv": ConvTransformerAE, image downsampled x8 -> 84 x 126 tokens, Z = 128 per token
#                  (1.35 M numbers, 5.9x compression). Best on every field and on all physics checks.
#   ARCH = "gnn" : GraphAutoencoder on the Neural-LAM mesh (optionally with a mesh transformer).
#   ARCH = "hybrid": HybridAE (models.py), conv and GNN branches with one shared Z on the conv token
#                  grid; output = learned per-field mix of the two decoders. Each decoder also gets
#                  a small loss of its own (HYBRID_AUX). Two ways to train it:
#                    full : from scratch (both branches and Z learned together)
#                    cheap: --hybrid-init CONV_TAG GNN_TAG --freeze-encoders : start from the two
#                           trained autoencoders, keep their encoders fixed, learn the fusion layer
#                           and fine-tune both decoders
#
# DERIVE_PRESSURE
#   True : P from rho and T with the ideal gas law (log P = log rho + log T + offset).
#   False: P predicted as an independent field, like in the paper (chosen: reached a lower gas-law
#          error than the derived version once the physics losses were on).
#
# PHYSICS SCHEDULE (residual-matching losses from physics_losses.py: div B, Ohm's law with Hall
# term, and the gas law when P is not derived), weights PHYS_WEIGHTS times a factor:
#   "late" : factor 0 before PHYS_START_EPOCH, 1 from then on
#   "ramp" : factor grows geometrically from PHYS_RAMP_START_FACTOR over PHYS_RAMP_EPOCHS epochs,
#            capped at PHYS_MAX_FACTOR. With cap 1.0 the 150-epoch run became unstable once the
#            factor passed ~0.15 (best val 0.0033); with cap 0.15 it trained smoothly (0.0015).
#   "none" : no physics
#
# Command line examples:
#   python reconstructor.py --gpu 0 --preload --no-derive-pressure --phys-schedule ramp --phys-max-factor 0.15
#   python reconstructor.py --gpu 0 --arch gnn --gnn-tf-layers 4 --no-derive-pressure --phys-schedule ramp --phys-max-factor 0.15
#   python reconstructor.py ... --skip-training            (plots + test evaluation of a trained model)
#   python reconstructor.py ... --skip-training --export   (also write the latents for Phase 2)
#
# Outputs: outputs/reconstructor_<TAG>/   checkpoints, training_log.csv, figures, config.json,
#                                         test_metrics.json, test_metrics_per_field.csv, test_*.png
#          <DATA_ROOT>/latents/<TAG>/run_N.npy  (801, n_tokens, LATENT_DIM) float32
# ==================================================================================================

import os
import csv
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data_loader as dl
from models import GraphAutoencoder, ConvTransformerAE, HybridAE, PressureFromGasLaw
from physics_losses import PhysicsResiduals


# ==================================================================================================
# 1. SETTINGS
# ==================================================================================================

GPU_INDEX = 0                        # <---- GPU to use

RUN_TRAINING = True                  # <---- False: only plots + test evaluation of a trained model
RUN_EVALUATION = True                # <---- test-set evaluation of the best checkpoint
RUN_EXPORT = False                   # <---- write the latents for Phase 2 after the evaluation

ARCH = "conv"                        # <---- "conv", "gnn" or "hybrid"
DERIVE_PRESSURE = False              # <---- True: P from the gas law, False: P predicted

# ConvTransformerAE
CONV_CHANNELS = (32, 64, 128, 256)   # 3 downsamplings -> x8 -> 84 x 126 tokens
TF_LAYERS = 4
TF_FFN_MULT = 4                      # feed-forward width of the Transformer layers = TF_FFN_MULT x 256
# GraphAutoencoder
GNN_GRAPH = "simple"
GNN_HIDDEN = 128
GNN_LAYERS = 4
GNN_TF_LAYERS = 0                    # transformer layers over the mesh nodes (0 = message passing only)
# HybridAE
HYBRID_K = 4                         # nearest points of the token <-> mesh maps
HYBRID_AUX = 0.1                     # loss weight of each decoder on its own
HYBRID_INIT_FROM = None              # (conv TAG, gnn TAG): start from these trained autoencoders
HYBRID_FREEZE_ENCODERS = False       # keep both encoders fixed (cheap variant)
# Both
LATENT_DIM = 128

# Optimization
EPOCHS = 150                         # <---- number of epochs
BATCH_SIZE = 2
LR = 1e-3
MIN_LR_FACTOR = 0.01
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
USE_BF16 = True                      # training only; evaluation and export run in float32
NUM_WORKERS = 4                      # disk-reading workers (ignored with PRELOAD_TO_RAM)
# PRELOAD_TO_RAM: read the train + val snapshots into RAM once at the start (~96 GB) and train
# from RAM. The network disk is read once instead of once per epoch. Needs a big-memory machine;
# keep False on a 32 GB machine (snapshots are then read from the disk cache when needed).
PRELOAD_TO_RAM = False               # <---- True on the server (--preload)

# Physics schedule (see header)
PHYS_SCHEDULE = "ramp"               # <---- "late", "ramp" or "none"
PHYS_START_EPOCH = None              # "late": None = last quarter of the epochs
PHYS_RAMP_START_FACTOR = 0.01        # "ramp": first epoch uses 1% of PHYS_WEIGHTS
PHYS_RAMP_EPOCHS = None              # "ramp": None = first half of the epochs
PHYS_MAX_FACTOR = 0.15               # <---- "ramp": the factor stops growing here (1.0 = no cap)
PHYS_WEIGHTS = {"gas": 0.01, "divB": 0.01, "ohm": 0.01}   # "gas" is skipped when DERIVE_PRESSURE
PHYS_CALIBRATION_SNAPSHOTS = 16

# Monitoring during training
PLOT_EVERY = 5
PLOT_SNAPSHOT = (1, 730)             # a validation snapshot
PLOT_FIELDS = ["rho", "P", "T", "vx", "Bz", "By", "Ex"]

# Test evaluation
EVAL_SPLITS = ["val", "test"]        # val is evaluated the same way, for comparison
SCATTER_CELLS_PER_SNAPSHOT = 1000    # random cells per snapshot kept for the true-vs-predicted plots

# ---- command line overrides ----
_parser = argparse.ArgumentParser()
_parser.add_argument("--gpu", type=int)
_parser.add_argument("--arch")
_parser.add_argument("--epochs", type=int)
_parser.add_argument("--latent", type=int)
_parser.add_argument("--gnn-tf-layers", type=int)
_parser.add_argument("--tf-ffn-mult", type=int, help="feed-forward width of the Transformer layers (x channels), default 4")
_parser.add_argument("--derive-pressure", dest="derive_pressure", action="store_true", default=None)
_parser.add_argument("--no-derive-pressure", dest="derive_pressure", action="store_false")
_parser.add_argument("--phys-schedule", choices=["late", "ramp", "none"])
_parser.add_argument("--phys-max-factor", type=float)
_parser.add_argument("--preload", dest="preload", action="store_true", default=None)
_parser.add_argument("--no-preload", dest="preload", action="store_false")
_parser.add_argument("--skip-training", action="store_true")
_parser.add_argument("--no-eval", action="store_true")
_parser.add_argument("--export", action="store_true")
_parser.add_argument("--hybrid-init", nargs=2, metavar=("CONV_TAG", "GNN_TAG"))
_parser.add_argument("--freeze-encoders", action="store_true")
_parser.add_argument("--lr", type=float)
_parser.add_argument("--qk-norm", action="store_true", help="conv-branch Transformer with LayerNorm on queries/keys")
_parser.add_argument("--seed", type=int, help="seed of initialization and data order (also added to the TAG)")
_parser.add_argument("--grad-log", action="store_true", help="log loss and gradient norm (total + per module) of every step")
_args, _ = _parser.parse_known_args()
GPU_INDEX = GPU_INDEX if _args.gpu is None else _args.gpu
ARCH = _args.arch or ARCH
EPOCHS = _args.epochs or EPOCHS
LATENT_DIM = _args.latent or LATENT_DIM
GNN_TF_LAYERS = GNN_TF_LAYERS if _args.gnn_tf_layers is None else _args.gnn_tf_layers
TF_FFN_MULT = _args.tf_ffn_mult or TF_FFN_MULT
DERIVE_PRESSURE = DERIVE_PRESSURE if _args.derive_pressure is None else _args.derive_pressure
PHYS_SCHEDULE = _args.phys_schedule or PHYS_SCHEDULE
PHYS_MAX_FACTOR = PHYS_MAX_FACTOR if _args.phys_max_factor is None else _args.phys_max_factor
PRELOAD_TO_RAM = PRELOAD_TO_RAM if _args.preload is None else _args.preload
QK_NORM = bool(_args.qk_norm)
SEED = _args.seed                    # None = not seeded (all runs before 2026-11-25)
GRAD_LOG = bool(_args.grad_log)
RUN_TRAINING = RUN_TRAINING and not _args.skip_training
RUN_EVALUATION = RUN_EVALUATION and not _args.no_eval
RUN_EXPORT = RUN_EXPORT or _args.export
HYBRID_INIT_FROM = tuple(_args.hybrid_init) if _args.hybrid_init else HYBRID_INIT_FROM
HYBRID_FREEZE_ENCODERS = HYBRID_FREEZE_ENCODERS or _args.freeze_encoders
LR = _args.lr or LR
if PHYS_START_EPOCH is None:
    PHYS_START_EPOCH = int(0.75 * EPOCHS) + 1          # 40 epochs -> 31, 150 epochs -> 113
if PHYS_RAMP_EPOCHS is None:
    PHYS_RAMP_EPOCHS = EPOCHS // 2

if ARCH == "conv":
    TAG = f"ConvAE_x{2 ** (len(CONV_CHANNELS) - 1)}_z{LATENT_DIM}_tf{TF_LAYERS}"
elif ARCH == "hybrid":
    TAG = f"HybridAE_x{2 ** (len(CONV_CHANNELS) - 1)}_z{LATENT_DIM}_h{GNN_HIDDEN}"
    if HYBRID_INIT_FROM:
        TAG += "_ftfrozen" if HYBRID_FREEZE_ENCODERS else "_ft"
else:
    TAG = f"GraphAE_{GNN_GRAPH}_h{GNN_HIDDEN}_z{LATENT_DIM}" + (f"_tf{GNN_TF_LAYERS}" if GNN_TF_LAYERS else "")
if TF_FFN_MULT != 4:
    TAG += f"_ffn{TF_FFN_MULT}"
if QK_NORM and ARCH in ("conv", "hybrid"):
    TAG += "_qkn"
TAG += "_gasP" if DERIVE_PRESSURE else "_freeP"
TAG += f"_e{EPOCHS}_phys{PHYS_SCHEDULE}"
if PHYS_SCHEDULE == "ramp" and PHYS_MAX_FACTOR < 1.0:
    TAG += f"_max{PHYS_MAX_FACTOR:g}"
if dl.SPLIT_MODE != "time":                      # e.g. SW_SPLIT_MODE=run: run 3 held out
    TAG += f"_split{dl.SPLIT_MODE}{dl.HELD_OUT_RUN}"
if SEED is not None:
    TAG += f"_seed{SEED}"

OUT_DIR = os.path.join(dl.OUTPUT_DIR, f"reconstructor_{TAG}")
LAST_CKPT = os.path.join(OUT_DIR, "checkpoint_last.pth")
BEST_CKPT = os.path.join(OUT_DIR, "checkpoint_best.pth")
# SW_EVAL_BF16=1: encode + decode in bfloat16 autocast during evaluation (inference-precision check);
# results go to OUT_DIR/eval_bf16 so the float32 results are not overwritten
EVAL_BF16 = os.environ.get("SW_EVAL_BF16", "0") == "1"
LOG_CSV = os.path.join(OUT_DIR, "training_log.csv")
GRAD_CSV = os.path.join(OUT_DIR, "grad_log.csv")
LATENT_DIR = os.path.join(dl.DATA_ROOT, "latents", TAG)
GAS_OFFSET_FILE = os.path.join(dl.OUTPUT_DIR, "gas_offset.json")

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
print(f"Training: {RUN_TRAINING} | Evaluation: {RUN_EVALUATION} | Export: {RUN_EXPORT}")

grid = dl.Grid()
mean, std = dl.load_norm_stats()
normalizer = dl.Normalizer(mean, std).to(device)


def gas_offset():
    """log10(P / (rho T)) from the training split, computed once and stored."""
    if os.path.exists(GAS_OFFSET_FILE):
        return json.load(open(GAS_OFFSET_FILE))["offset"]
    pairs = dl.get_split("train")[::72]
    i = {f: dl.FEATURES.index(f) for f in ("rho", "P", "T")}
    vals = []
    for r, t in pairs:
        x = dl.read_cached_snapshot(r, t).astype(np.float64)
        vals.append(np.log10(x[:, i["P"]]) - np.log10(x[:, i["rho"]]) - np.log10(x[:, i["T"]]))
    offset = float(np.median(np.concatenate(vals)))
    json.dump({"offset": offset, "n_snapshots": len(pairs), "split_mode": dl.SPLIT_MODE},
              open(GAS_OFFSET_FILE, "w"), indent=2)
    return offset


def make_physics():
    """Physics residuals with scales calibrated on training snapshots (std of the true residuals)."""
    physics = PhysicsResiduals(grid, dl.FEATURES).to(device)
    train_pairs = dl.get_split("train")
    calib = train_pairs[::len(train_pairs) // PHYS_CALIBRATION_SNAPSHOTS][:PHYS_CALIBRATION_SNAPSHOTS]
    physics.calibrate(torch.stack([torch.from_numpy(dl.read_cached_snapshot(r, t)) for r, t in calib]).to(device))
    return physics


# ==================================================================================================
# 3. MODEL
# ==================================================================================================

def model_kwargs():
    """Everything needed to rebuild the model (stored in every checkpoint)."""
    common = {"arch": ARCH, "latent": LATENT_DIM, "derive_pressure": DERIVE_PRESSURE,
              "gas_offset": gas_offset() if DERIVE_PRESSURE else None}
    if ARCH == "conv":
        return {**common, "channels": list(CONV_CHANNELS), "tf_layers": TF_LAYERS, "tf_ffn_mult": TF_FFN_MULT, "qk_norm": QK_NORM}
    if ARCH == "hybrid":
        return {**common, "channels": list(CONV_CHANNELS), "tf_layers": TF_LAYERS, "tf_ffn_mult": TF_FFN_MULT, "qk_norm": QK_NORM, "graph": GNN_GRAPH,
                "hidden": GNN_HIDDEN, "layers": GNN_LAYERS, "gnn_tf_layers": GNN_TF_LAYERS, "k": HYBRID_K}
    return {**common, "graph": GNN_GRAPH, "hidden": GNN_HIDDEN, "layers": GNN_LAYERS, "tf_layers": GNN_TF_LAYERS}


def build_model(kw):
    law = PressureFromGasLaw(dl.FEATURES, mean, std, kw["gas_offset"]) if kw["derive_pressure"] else None
    if kw["arch"] == "conv":
        model = ConvTransformerAE(grid, n_features=dl.N_FEATURES, channels=tuple(kw["channels"]),
                                  d_latent=kw["latent"], tf_layers=kw["tf_layers"], pressure_law=law,
                                  tf_ffn_mult=kw.get("tf_ffn_mult", 4), qk_norm=kw.get("qk_norm", False))
    elif kw["arch"] == "hybrid":
        if law is not None:
            raise NotImplementedError("derive_pressure is not implemented for the hybrid model")
        model = HybridAE(grid, dl.load_graph(kw["graph"]), grid.static_node_features(), n_features=dl.N_FEATURES,
                         channels=tuple(kw["channels"]), d_latent=kw["latent"], tf_layers=kw["tf_layers"],
                         tf_ffn_mult=kw.get("tf_ffn_mult", 4), qk_norm=kw.get("qk_norm", False),
                         gnn_hidden=kw["hidden"], gnn_layers=kw["layers"], gnn_tf_layers=kw["gnn_tf_layers"],
                         k=kw["k"])
    else:
        if law is not None:
            raise NotImplementedError("derive_pressure is implemented for the conv model only")
        model = GraphAutoencoder(dl.load_graph(kw["graph"]), grid.static_node_features(),
                                 n_features=dl.N_FEATURES, d_hidden=kw["hidden"], d_latent=kw["latent"],
                                 n_enc_layers=kw["layers"], n_dec_layers=kw["layers"],
                                 tf_layers=kw.get("tf_layers", 0))
    return model.to(device)


def load_best_model():
    if not os.path.exists(BEST_CKPT):
        raise FileNotFoundError(f"{BEST_CKPT} not found. Train first.")
    ck = torch.load(BEST_CKPT, map_location=device)
    model = build_model(ck["model_kwargs"])
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"\nLoaded best checkpoint: epoch {ck['epoch']}, val loss {ck['val_loss']:.5f}")
    return model, ck


# ==================================================================================================
# 4. HELPERS
# ==================================================================================================

LOG_MASK_T = torch.as_tensor(dl.LOG_MASK, device=device)


def clamp_log(x_norm):
    """Limit only rho, P, T (log fields) to +-30 std before 10**x, so the inverse cannot overflow.
    Linear fields are not limited: the true Ex reaches 60+ std in thin layers at the bow shock."""
    return torch.where(LOG_MASK_T, x_norm.clamp(-30, 30), x_norm)


def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_BF16 and device.type == "cuda")


def active_phys_weights():
    return {k: w for k, w in PHYS_WEIGHTS.items() if w > 0 and not (k == "gas" and DERIVE_PRESSURE)}


def phys_factor(epoch):
    """Multiplier on PHYS_WEIGHTS in this epoch (see PHYSICS SCHEDULE)."""
    if PHYS_SCHEDULE == "none":
        return 0.0
    if PHYS_SCHEDULE == "late":
        return 1.0 if epoch >= PHYS_START_EPOCH else 0.0
    if PHYS_SCHEDULE == "ramp":
        progress = min(1.0, (epoch - 1) / max(1, PHYS_RAMP_EPOCHS - 1))
        return min(PHYS_MAX_FACTOR, PHYS_RAMP_START_FACTOR ** (1.0 - progress))
    raise ValueError(PHYS_SCHEDULE)


def make_scheduler(optimizer, total_steps):
    def factor(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        progress = min(1.0, (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return MIN_LR_FACTOR + (1 - MIN_LR_FACTOR) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def plot_reconstruction(x_phys, x_hat_norm, title, path):
    """True / reconstructed / error for a few fields of one snapshot."""
    x_hat = normalizer.inverse(clamp_log(x_hat_norm.float())).cpu().numpy()
    x_true = x_phys.cpu().numpy()
    fig, axes = plt.subplots(len(PLOT_FIELDS), 3, figsize=(15, 3.6 * len(PLOT_FIELDS)))
    for row, f in enumerate(PLOT_FIELDS):
        i = dl.FEATURES.index(f)
        a, b = grid.flat_to_image(x_true[:, i]), grid.flat_to_image(x_hat[:, i])
        if dl.LOG_MASK[i]:
            a, b, label = np.log10(a), np.log10(b), f"log10 {f}"
            kw = dict(cmap="viridis", vmin=np.nanpercentile(a, 0.5), vmax=np.nanpercentile(a, 99.5))
        else:
            lim = np.nanpercentile(np.abs(a), 99)
            label, kw = f, dict(cmap="RdBu_r", vmin=-lim, vmax=lim)
        err = b - a
        elim = np.nanpercentile(np.abs(err), 99)
        for col, (data, name, k) in enumerate([(a, "true", kw), (b, "reconstructed", kw),
                                               (err, "error", dict(cmap="RdBu_r", vmin=-elim, vmax=elim))]):
            ax = axes[row, col]
            im = ax.pcolormesh(grid.x, grid.z, data, shading="auto", **k)
            ax.set_aspect("equal")
            ax.set_title(f"{label} [{dl.UNITS[i]}] {name}", fontsize=10)
            plt.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()


def print_field_table(rmse_norm, rmse_phys, header):
    print(header)
    print(f"{'field':>6} {'RMSE (std units)':>17} {'RMSE (physical)':>16}")
    for f, rn, rp, u in zip(dl.FEATURES, rmse_norm, rmse_phys, dl.UNITS):
        print(f"{f:>6} {rn:17.4f} {rp:12.4g} {u}")


@torch.no_grad()
def validate(model, loader, physics, n_items):
    """Per-field RMSE (normalized + physical) and physics residual-matching errors, during training."""
    model.eval()
    se_n = torch.zeros(dl.N_FEATURES, device=device)
    se_p = torch.zeros(dl.N_FEATURES, device=device)
    phys = {"gas": 0.0, "divB": 0.0, "ohm": 0.0}
    for batch in loader:
        x_phys = batch["x"].to(device, non_blocking=True)
        x = normalizer(x_phys)
        with autocast():
            x_hat, _ = model(x)
        x_hat = clamp_log(x_hat.float())
        x_hat_phys = normalizer.inverse(x_hat)
        se_n += ((x_hat - x) ** 2).mean(dim=1).sum(dim=0)
        se_p += ((x_hat_phys - x_phys) ** 2).mean(dim=1).sum(dim=0)
        for k, v in physics.losses(x_hat_phys, x_phys).items():
            phys[k] += v.item() * x.shape[0]
    model.train()
    return ((se_n / n_items).sqrt().cpu().numpy(), (se_p / n_items).sqrt().cpu().numpy(),
            {k: v / n_items for k, v in phys.items()})


# ==================================================================================================
# 5. TRAINING FUNCTION
# ==================================================================================================

def numpy_rng_state():
    """NumPy random state as tensors/numbers (loadable with torch.load(weights_only=True))."""
    _, key, pos, has_gauss, gauss = np.random.get_state()
    return [torch.from_numpy(key.astype(np.int64)), pos, has_gauss, gauss]


def train_model():
    if not dl.cache_is_complete():
        raise RuntimeError("Float32 cache is not complete. Run build_dataset.py first.")
    kw = model_kwargs()

    # A finished run is not reloaded (saves the 30-min data preload).
    if os.path.exists(LAST_CKPT):
        done = torch.load(LAST_CKPT, map_location="cpu")["epoch"]
        if done >= EPOCHS:
            print(f"\nTraining already finished ({done}/{EPOCHS} epochs), skipping.")
            return
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump({**CONFIG, "model_kwargs": kw}, f, indent=2)

    if SEED is not None:                 # initialization and data order; GPU scatter/atomics stay non-deterministic
        import random
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        print(f"Seed: {SEED}")
    train_set = dl.SnapshotDataset(dl.get_split("train"), preload=PRELOAD_TO_RAM)
    val_set = dl.SnapshotDataset(dl.get_split("val"), preload=PRELOAD_TO_RAM)
    workers = 0 if PRELOAD_TO_RAM else NUM_WORKERS      # from RAM: no disk reads to overlap
    loader_kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
    print(f"Train snapshots: {len(train_set)}, val snapshots: {len(val_set)}")

    physics = make_physics()
    sched_txt = {"late": f"from epoch {PHYS_START_EPOCH}",
                 "ramp": f"ramp x{PHYS_RAMP_START_FACTOR:g} -> x1 over {PHYS_RAMP_EPOCHS} epochs, "
                         f"capped at x{PHYS_MAX_FACTOR:g}",
                 "none": "off"}[PHYS_SCHEDULE]
    print(f"Physics: {sched_txt}, weights {active_phys_weights()}")

    model = build_model(kw)
    if ARCH == "hybrid":
        if HYBRID_INIT_FROM and not os.path.exists(LAST_CKPT):        # start from the trained autoencoders
            for branch, tag in zip((model.conv, model.gnn), HYBRID_INIT_FROM):
                ck0 = torch.load(os.path.join(dl.OUTPUT_DIR, f"reconstructor_{tag}", "checkpoint_best.pth"), map_location=device)
                branch.load_state_dict(ck0["model"])
                print(f"  branch initialized from {tag} (epoch {ck0['epoch']})")
        if HYBRID_FREEZE_ENCODERS:
            model.freeze_encoders()
            print("  both encoders frozen")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M ({n_train / 1e6:.2f} M trained)")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, betas=BETAS,
                            weight_decay=WEIGHT_DECAY)
    sched = make_scheduler(opt, EPOCHS * len(train_loader))

    start_epoch, best_val = 1, float("inf")
    if os.path.exists(LAST_CKPT):
        ck = torch.load(LAST_CKPT, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best_val = ck["epoch"] + 1, ck["best_val"]
        if "rng" in ck:                   # same random stream after a restart
            torch.set_rng_state(ck["rng"]["torch"].cpu()); torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu(), device)
            st = ck["rng"]["numpy"]
            np.random.set_state(("MT19937", st[0].cpu().numpy().astype(np.uint32), int(st[1]), int(st[2]), float(st[3])))
        print(f"Resumed from epoch {ck['epoch']} (best val {best_val:.5f})")
    else:
        for path in (LOG_CSV, GRAD_CSV):
            if os.path.exists(path):
                os.remove(path)

    grad_groups = None
    if GRAD_LOG:                         # per-module gradient norms: first two levels of the parameter name
        named = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
        names = sorted({".".join(n.split(".")[:2]) for n, _ in named})
        gidx = torch.tensor([names.index(".".join(n.split(".")[:2])) for n, _ in named], device=device)
        grad_groups = (named, names, gidx)
        if not os.path.exists(GRAD_CSV):
            with open(GRAD_CSV, "w", newline="") as f:
                csv.writer(f).writerow(["epoch", "step", "lr", "loss_rec", "loss_phys", "grad_norm"] + [f"g_{m}" for m in names])

    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "phys_factor", "train_rec", "train_phys", "val_loss", "epoch_min",
                                    "val_phys_gas", "val_phys_divB", "val_phys_ohm"]
                                   + [f"val_rmse_{n}" for n in dl.FEATURES])

    plot_x = torch.from_numpy(dl.read_cached_snapshot(*PLOT_SNAPSHOT)).to(device)[None]

    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()
        factor = phys_factor(epoch)
        weights = {k: factor * w for k, w in active_phys_weights().items()} if factor > 0 else {}
        # "late": when the physics stage starts, the best checkpoint so far is kept as
        # checkpoint_before_physics.pth and "best" is reset (chosen among physics epochs only).
        if PHYS_SCHEDULE == "late" and epoch == PHYS_START_EPOCH and weights:
            if os.path.exists(BEST_CKPT):
                torch.save(torch.load(BEST_CKPT, map_location="cpu"), os.path.join(OUT_DIR, "checkpoint_before_physics.pth"))
            best_val = float("inf")
            print(f"--- physics stage starts: {weights} ---")

        model.train()
        tot_rec, tot_phys, n = 0.0, 0.0, 0
        grad_rows = []
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", dynamic_ncols=True, mininterval=10)
        for batch in progress_bar:
            x_phys = batch["x"].to(device, non_blocking=True)
            x = normalizer(x_phys)
            with autocast():
                x_hat, _ = model(x)
            x_hat = x_hat.float()
            loss_rec = F.mse_loss(x_hat, x)
            loss = loss_rec
            if ARCH == "hybrid" and HYBRID_AUX > 0:      # each decoder also has to work on its own
                x_c, x_g = model.last_branches
                loss = loss + HYBRID_AUX * (F.mse_loss(x_c.float(), x) + F.mse_loss(x_g.float(), x))
            loss_phys = torch.zeros((), device=device)
            if weights:
                pl = physics.losses(normalizer.inverse(clamp_log(x_hat)), x_phys)
                loss_phys = sum(w * pl[k] for k, w in weights.items())
                loss = loss + loss_phys
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_groups is not None:
                named, names, gidx = grad_groups
                gn = torch.stack(torch._foreach_norm([q.grad if q.grad is not None else torch.zeros(1, device=device)
                                                      for _, q in named])).float()
                per_mod = torch.zeros(len(names), device=device).index_add_(0, gidx, gn ** 2).sqrt()
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            lr_now = sched.get_last_lr()[0]
            opt.step()
            sched.step()
            if grad_groups is not None:
                grad_rows.append([epoch, n + 1, lr_now, loss_rec.item(), loss_phys.item(), total_norm.item()]
                                 + per_mod.tolist())
            tot_rec += loss_rec.item()
            tot_phys += loss_phys.item()
            n += 1
            progress_bar.set_postfix(rec=f"{tot_rec / n:.5f}", phys=f"{tot_phys / n:.5f}")

        if grad_rows:
            with open(GRAD_CSV, "a", newline="") as f:
                csv.writer(f).writerows(grad_rows)
        rmse_n, rmse_p, val_phys = validate(model, val_loader, physics, len(val_set))
        val_loss = float((rmse_n ** 2).mean())
        minutes = (time.time() - t0) / 60
        print(f"Epoch {epoch}/{EPOCHS}  phys x{factor:.4f}  train {tot_rec / n:.5f}  val {val_loss:.5f}  "
              f"val phys gas/divB/ohm {val_phys['gas']:.3f}/{val_phys['divB']:.3f}/{val_phys['ohm']:.3f}  "
              f"lr {sched.get_last_lr()[0]:.2e}  {minutes:.1f} min", flush=True)
        if ARCH == "hybrid":
            print("  conv weight per field: " + " ".join(f"{f}:{w:.2f}" for f, w in zip(dl.FEATURES, model.mix().tolist())))
        with open(LOG_CSV, "a", newline="") as f:
            csv.writer(f).writerow([epoch, sched.get_last_lr()[0], factor, tot_rec / n, tot_phys / n, val_loss, minutes,
                                    val_phys["gas"], val_phys["divB"], val_phys["ohm"]] + list(rmse_n))

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss,
                        "model_kwargs": kw, "config": CONFIG}, BEST_CKPT)
            print(f"  new best -> {BEST_CKPT}")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": epoch, "best_val": best_val, "model_kwargs": kw, "config": CONFIG,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device),
                            "numpy": numpy_rng_state()}}, LAST_CKPT)

        if epoch % PLOT_EVERY == 0 or epoch == EPOCHS:
            print_field_table(rmse_n, rmse_p, "  validation RMSE per field:")
            model.eval()
            with torch.no_grad(), autocast():
                x_hat, _ = model(normalizer(plot_x))
            model.train()
            plot_reconstruction(plot_x[0], x_hat[0], f"epoch {epoch}, run {PLOT_SNAPSHOT[0]} t={PLOT_SNAPSHOT[1]} "
                                f"(validation)", os.path.join(OUT_DIR, f"reconstruction_epoch{epoch:03d}.png"))


# ==================================================================================================
# 6. TRAINING PLOTS
# ==================================================================================================

def plot_training_curves():
    if not os.path.exists(LOG_CSV):
        print("No training log, no training plots.")
        return
    log = np.atleast_1d(np.genfromtxt(LOG_CSV, delimiter=",", names=True))
    fig, axes = plt.subplots(1, 3, figsize=(19, 4.5))
    axes[0].semilogy(log["epoch"], log["train_rec"], label="train")
    axes[0].semilogy(log["epoch"], log["val_loss"], label="validation")
    if PHYS_SCHEDULE == "late":
        axes[0].axvline(PHYS_START_EPOCH - 0.5, color="k", ls=":", label="physics stage")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("MSE (normalized)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title(TAG, fontsize=9)
    for f in dl.FEATURES:
        axes[1].semilogy(log["epoch"], log[f"val_rmse_{f}"], label=f)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation RMSE (std units)")
    axes[1].legend(ncol=3, fontsize=8); axes[1].grid(alpha=0.3)
    for k in ("gas", "divB", "ohm"):
        axes[2].semilogy(log["epoch"], log[f"val_phys_{k}"], label=k)
    if PHYS_SCHEDULE == "late":
        axes[2].axvline(PHYS_START_EPOCH - 0.5, color="k", ls=":")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("validation physics error"); axes[2].legend(); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=100)
    plt.close()
    print(f"Training plots: {os.path.join(OUT_DIR, 'training_curves.png')}")


# ==================================================================================================
# 7. TEST EVALUATION
# ==================================================================================================
#
# Best checkpoint, full float32 (no bf16, no TF32). For every split in EVAL_SPLITS and every field:
#   rmse_std      RMSE in normalized units (log10 for rho, P, T) - the number used during training
#   mae, rmse     in physical units
#   nrmse         rmse / std of the true field over the split (physical units)
#   r2            coefficient of determination in physical units
#   r2_model      coefficient of determination in normalized units (log space for rho, P, T)
#   mean/median relative error [%]   only for the positive fields rho, P, T
# Plus the physics residual-matching errors, the error of every snapshot (CSV + error-vs-time plot),
# true-vs-predicted density plots and maps of the best / median / worst test snapshot.

@torch.no_grad()
def evaluate_model(model, physics, split):
    print(f"\nEvaluating on the {split} split...")
    pairs = dl.get_split(split)
    loader = DataLoader(dl.SnapshotDataset(pairs), batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
    nf = dl.N_FEATURES
    acc = {k: torch.zeros(nf, dtype=torch.float64, device=device)
           for k in ("se_n", "ae_p", "se_p", "sum_p", "sum2_p", "sum_n", "sum2_n", "rel")}
    n_cells = 0
    phys = {"gas": 0.0, "divB": 0.0, "ohm": 0.0}
    rows, rel_samples, scatter_true, scatter_pred = [], [], [], []
    gen = torch.Generator(device="cpu").manual_seed(0)
    pos = torch.as_tensor(dl.LOG_MASK, device=device)

    for batch in tqdm(loader, desc=f"{split}", dynamic_ncols=True, mininterval=10):
        x_phys = batch["x"].to(device, non_blocking=True)
        x = normalizer(x_phys)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=EVAL_BF16 and device.type == "cuda"):
            x_hat = model(x)[0]
        x_hat = clamp_log(x_hat.float())
        x_hat_phys = normalizer.inverse(x_hat)
        d_n, d_p = (x_hat - x).double(), (x_hat_phys - x_phys).double()
        acc["se_n"] += (d_n ** 2).sum(dim=(0, 1))
        acc["ae_p"] += d_p.abs().sum(dim=(0, 1))
        acc["se_p"] += (d_p ** 2).sum(dim=(0, 1))
        acc["sum_p"] += x_phys.double().sum(dim=(0, 1))
        acc["sum2_p"] += (x_phys.double() ** 2).sum(dim=(0, 1))
        acc["sum_n"] += x.double().sum(dim=(0, 1))
        acc["sum2_n"] += (x.double() ** 2).sum(dim=(0, 1))
        rel = (d_p.abs() / x_phys.double().abs().clamp_min(1e-30)) * pos
        acc["rel"] += rel.sum(dim=(0, 1))
        n_cells += x.shape[0] * x.shape[1]
        for k, v in physics.losses(x_hat_phys, x_phys).items():
            phys[k] += v.item() * x.shape[0]

        snap_rmse = (d_n ** 2).mean(dim=1).sqrt().cpu().numpy()            # (B, 12)
        for b in range(x.shape[0]):
            rows.append([int(batch["run"][b]), int(batch["t"][b]), float((snap_rmse[b] ** 2).mean())] + snap_rmse[b].tolist())
        idx = torch.randint(x.shape[1], (SCATTER_CELLS_PER_SNAPSHOT,), generator=gen).to(device)
        scatter_true.append(x_phys[:, idx].reshape(-1, nf).cpu().numpy())
        scatter_pred.append(x_hat_phys[:, idx].reshape(-1, nf).cpu().numpy())
        rel_samples.append(rel[:, idx].reshape(-1, nf).cpu().numpy())

    n_snap = len(pairs)
    acc = {k: v.cpu().numpy() for k, v in acc.items()}
    var_p = acc["sum2_p"] / n_cells - (acc["sum_p"] / n_cells) ** 2
    var_n = acc["sum2_n"] / n_cells - (acc["sum_n"] / n_cells) ** 2
    rel_samples = np.concatenate(rel_samples)
    per_field = {}
    for i, f in enumerate(dl.FEATURES):
        m = {"unit": dl.UNITS[i],
             "rmse_std": float(np.sqrt(acc["se_n"][i] / n_cells)),
             "mae": float(acc["ae_p"][i] / n_cells),
             "rmse": float(np.sqrt(acc["se_p"][i] / n_cells)),
             "nrmse": float(np.sqrt(acc["se_p"][i] / n_cells) / np.sqrt(var_p[i])),
             "r2": float(1 - (acc["se_p"][i] / n_cells) / var_p[i]),
             "r2_model": float(1 - (acc["se_n"][i] / n_cells) / var_n[i])}
        if dl.LOG_MASK[i]:
            m["mean_rel_err_pct"] = float(100 * acc["rel"][i] / n_cells)
            m["median_rel_err_pct"] = float(100 * np.median(rel_samples[:, i]))
        per_field[f] = m

    metrics = {"model": TAG, "split": split, "n_snapshots": n_snap, "n_cells_per_snapshot": grid.n_nodes,
               "mse_std": float(np.mean([per_field[f]["rmse_std"] ** 2 for f in dl.FEATURES])),
               "physics": {k: v / n_snap for k, v in phys.items()},
               "per_field": per_field}

    # ---- print ----
    print(f"Model: {TAG} | {split}: {n_snap} snapshots | MSE (std units) {metrics['mse_std']:.5f}")
    print(f"{'field':>6} {'RMSE std':>9} {'MAE':>10} {'RMSE':>10} {'unit':>7} {'NRMSE':>7} {'R2':>8} {'R2 model':>9} {'rel% mean/med':>14}")
    for f, m in per_field.items():
        relt = f"{m['mean_rel_err_pct']:.2f}/{m['median_rel_err_pct']:.2f}" if "mean_rel_err_pct" in m else ""
        print(f"{f:>6} {m['rmse_std']:9.4f} {m['mae']:10.4g} {m['rmse']:10.4g} {m['unit']:>7} {m['nrmse']:7.4f} "
              f"{m['r2']:8.5f} {m['r2_model']:9.5f} {relt:>14}")
    print("Physics (residual matching): " + ", ".join(f"{k} {v:.4f}" for k, v in metrics["physics"].items()))

    # ---- save ----
    with open(os.path.join(OUT_DIR, f"{split}_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(OUT_DIR, f"{split}_metrics_per_field.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        keys = ["unit", "rmse_std", "mae", "rmse", "nrmse", "r2", "r2_model", "mean_rel_err_pct", "median_rel_err_pct"]
        w.writerow(["field"] + keys)
        for f, m in per_field.items():
            w.writerow([f] + [m.get(k, "") for k in keys])
    with open(os.path.join(OUT_DIR, f"{split}_per_snapshot.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "t", "mse_std"] + [f"rmse_std_{f}" for f in dl.FEATURES])
        w.writerows(rows)

    metrics["_rows"] = np.array(rows)
    metrics["_scatter"] = (np.concatenate(scatter_true), np.concatenate(scatter_pred))
    return metrics


def plot_evaluation(model, results):
    """Figures of the test evaluation (val is drawn next to test where it helps)."""
    test = results["test"]
    rows = test["_rows"]

    # Per-field RMSE (std units), every evaluated split
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / len(results)
    for k, (split, m) in enumerate(results.items()):
        vals = [m["per_field"][f]["rmse_std"] for f in dl.FEATURES]
        ax.bar(np.arange(dl.N_FEATURES) + k * width, vals, width, label=f"{split} (MSE {m['mse_std']:.5f})")
    ax.set_xticks(np.arange(dl.N_FEATURES) + width * (len(results) - 1) / 2, dl.FEATURES)
    ax.set_ylabel("RMSE (std units)"); ax.set_title(f"{TAG}: reconstruction error per field"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "test_rmse_per_field.png"), dpi=100); plt.close()

    # Error vs time, every field, one line per run
    fig, axes = plt.subplots(3, 4, figsize=(18, 10), sharex=True)
    for i, (f, ax) in enumerate(zip(dl.FEATURES, axes.flat)):
        for r in dl.RUN_IDS:
            sel = rows[:, 0] == r
            ax.plot(rows[sel, 1], rows[sel, 3 + i], label=f"run {r}")
        ax.set_title(f); ax.grid(alpha=0.3)
        if i % 4 == 0:
            ax.set_ylabel("RMSE (std units)")
        if i >= 8:
            ax.set_xlabel("t [s]")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{TAG}: test error of every snapshot")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "test_error_vs_time.png"), dpi=90); plt.close()

    # True vs predicted (density), every field
    y_true, y_pred = test["_scatter"]
    fig, axes = plt.subplots(3, 4, figsize=(18, 13))
    for i, (f, ax) in enumerate(zip(dl.FEATURES, axes.flat)):
        a, b = y_true[:, i], y_pred[:, i]
        label = f"{f} [{dl.UNITS[i]}]"
        if dl.LOG_MASK[i]:
            a, b, label = np.log10(a), np.log10(np.clip(b, 1e-30, None)), f"log10 {label}"
        lo, hi = np.percentile(a, [0.1, 99.9])
        ax.hexbin(a, b, gridsize=120, extent=(lo, hi, lo, hi), bins="log", cmap="viridis", mincnt=1)
        ax.plot([lo, hi], [lo, hi], "r-", lw=0.8)
        ax.set_title(f"{label}  R2={test['per_field'][f]['r2']:.4f}", fontsize=10)
        ax.set_xlabel("true"); ax.set_ylabel("reconstructed")
    fig.suptitle(f"{TAG}: test, true vs reconstructed ({len(a)} random cells)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "test_true_vs_pred.png"), dpi=80); plt.close()

    # Maps of the best, median and worst test snapshot
    order = np.argsort(rows[:, 2])
    for name, k in [("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])]:
        r, t = int(rows[k, 0]), int(rows[k, 1])
        x_phys = torch.from_numpy(dl.read_cached_snapshot(r, t)).to(device)[None]
        with torch.no_grad():
            x_hat = model(normalizer(x_phys))[0]
        plot_reconstruction(x_phys[0], x_hat[0], f"{TAG}\ntest {name}: run {r} t={t} s (MSE {rows[k, 2]:.5f})",
                            os.path.join(OUT_DIR, f"test_reconstruction_{name}.png"))
    print(f"Evaluation figures: {OUT_DIR}/test_*.png")


# ==================================================================================================
# 8. EXPORT LATENTS
# ==================================================================================================

def export_latents(model, ck):
    """Encode every snapshot of every run in float32 and save Z for Phase 2."""
    kw = ck["model_kwargs"]
    with torch.no_grad():
        z_shape = tuple(model.encode(normalizer(torch.from_numpy(dl.read_cached_snapshot(1, 0)).to(device)[None])).shape[1:])
    os.makedirs(LATENT_DIR, exist_ok=True)
    split_of = {(r, t): name for name in ["train", "val", "test"] for r, t in dl.get_split(name)}
    se = {name: torch.zeros(dl.N_FEATURES, device=device) for name in ["train", "val", "test"]}
    count = {name: 0 for name in se}

    for r in dl.RUN_IDS:
        out = np.lib.format.open_memmap(os.path.join(LATENT_DIR, f"run_{r}.npy"), mode="w+",
                                        dtype=np.float32, shape=(dl.N_TIME,) + z_shape)
        for start in tqdm(range(0, dl.N_TIME, BATCH_SIZE), desc=f"export run {r}", dynamic_ncols=True, mininterval=10):
            end = min(start + BATCH_SIZE, dl.N_TIME)
            x = normalizer(torch.from_numpy(dl.read_cached_window(r, start, end)).to(device))
            # Full float32: Phase 2 learns the small change between consecutive latents, so the
            # latents must not carry bf16 rounding noise.
            with torch.no_grad():
                z = model.encode(x)
                x_hat = model.decode(z)
            out[start:end] = z.float().cpu().numpy()
            err = ((x_hat.float() - x) ** 2).mean(dim=1)
            for k, t in enumerate(range(start, end)):
                se[split_of[(r, t)]] += err[k]
                count[split_of[(r, t)]] += 1
        out.flush()
        del out

    rmse = {s: (se[s] / max(count[s], 1)).sqrt().cpu().numpy() for s in se}
    print("\nReconstruction RMSE per field (std units):")
    print(f"{'field':>6} " + " ".join(f"{s:>8}" for s in se))
    for i, f in enumerate(dl.FEATURES):
        print(f"{f:>6} " + " ".join(f"{rmse[s][i]:8.4f}" for s in se))

    meta = {"tag": TAG, "shape_per_run": [dl.N_TIME, *z_shape], "dtype": "float32", "precision": "fp32 encode",
            "checkpoint": BEST_CKPT, "checkpoint_epoch": ck["epoch"], "model_kwargs": kw,
            "norm_stats": dl.NORM_STATS_FILE, "split_mode": dl.SPLIT_MODE,
            "reconstruction_rmse_std_units": {s: rmse[s].tolist() for s in rmse}}
    if kw["arch"] in ("conv", "hybrid"):
        meta["token_grid"] = [model.h, model.w]          # tokens are stored row-major (z, x)
    with open(os.path.join(LATENT_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nLatents saved in {LATENT_DIR}")


# ==================================================================================================
# RUN: train -> training plots -> test evaluation -> export
# ==================================================================================================

if __name__ == "__main__":
    if RUN_TRAINING:
        train_model()
    plot_training_curves()

    if RUN_EVALUATION or RUN_EXPORT:
        # Evaluation and export in full float32 precision
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, ck = load_best_model()

    if RUN_EVALUATION:
        if EVAL_BF16:
            OUT_DIR = os.path.join(OUT_DIR, "eval_bf16"); os.makedirs(OUT_DIR, exist_ok=True)
            print(f"bfloat16 evaluation -> {OUT_DIR}")
        physics = make_physics()
        results = {split: evaluate_model(model, physics, split) for split in EVAL_SPLITS}
        plot_evaluation(model, results)

    if RUN_EXPORT:
        export_latents(model, ck)
