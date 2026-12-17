# ==================================================================================================
# SPACE WEATHER PROJECT - PHASE 2: LATENT FORECASTER
# ==================================================================================================
#
#   Z_{t-N}, ..., Z_{t-1}  --model-->  dZ  -->  Z_t = Z_{t-1} + dZ  --repeat-->  Z_{t+1}, ...
#   every forecast Z is decoded with the (frozen) Phase 1 decoder for the evaluation in field space.
#
# The script runs top to bottom (see the <---- comments before you run):
#   1. Settings
#   2. Setup and data          : the exported latents (latents/<LATENT_TAG>/run_N.npy) in RAM or on the GPU
#   3. Models                  : four architectures, chosen with ARCH
#   4. Helpers
#   5. Training function       : multi-step rollouts with a curriculum, tqdm, CSV log, checkpoints
#   6. Training plots
#   7. Test evaluation         : forecasts from many start times in the test split, decoded to the
#                                12 fields, every field at every horizon, against persistence and
#                                the autoencoder floor (JSON, CSV, figures)
#
# ARCH
#   "gnn_tf"     : the original design. Spatial GNN on the token grid (8 neighbours) at every past
#                  step -> temporal positional encoding + Transformer per token -> attention pooling
#                  over time -> dZ -> Z_{t-1} + dZ -> GNN refinement.
#   "factorized" : alternating space and time blocks (conv + spatial attention over all tokens /
#                  temporal Transformer per token) -> attention pooling over time -> dZ.
#   "conv"       : U-Net on the token grid, the history stacked as channels (simple baseline).
#   "spatial_tf" : no history, only the last step (and its last change): spatial Transformer -> dZ.
#                  Shows how much the history helps.
#   "graph_fm"   : the processor of Graph-FM (Holmberg et al.) in latent space: the last two states +
#                  node positions -> MLP -> 12 message-passing layers (width 256) on the graph ->
#                  MLP -> dZ. Run it with --history 2 (it uses only the last two states).
#   "hybrid"     : "conv" + "graph_fm" side by side on the same history, dZ = dZ_conv + dZ_graph
#                  (conv was best up to ~5 s, graph_fm at long horizons in the benchmark).
#
# ENSEMBLE (evaluation only, --ensemble TAG1 TAG2 ...): trained forecasters run together and their
# dZ is averaged at every step; the result is evaluated like a single model.
#
# UNITS
#   Z is normalized per channel (mean/std of the training split). The change dZ between two seconds
#   is much smaller than Z, so it is measured in units of its own per-channel std ("dZ-std").
#   Every model predicts dZ in dZ-std units; its last layer starts at zero, so an untrained model
#   is exactly persistence (Z_t = Z_{t-1}).
#
# TRAINING
#   Each sample: N_HISTORY true latents, then the model is rolled out K steps on its own predictions
#   and the error of every step counts (curriculum: K grows during training, ROLLOUT_SCHEDULE).
#   DT > 1: history and forecasts every DT seconds (fewer steps to reach a lead time; Holmberg et al.
#   found less error growth with 2-3 s). INPUT_NOISE > 0: Gaussian noise on the history during
#   training, so the model learns to correct imperfect inputs like its own forecasts.
#
# Command line examples:
#   python forecaster.py --gpu 0 --arch factorized
#   python forecaster.py --gpu 0 --arch gnn_tf --epochs 6 --steps-per-epoch 500 --tag-suffix bench
#   python forecaster.py ... --skip-training          (plots + test evaluation of a trained model)
#
# Outputs: outputs/forecaster_<TAG>/  checkpoints, training_log.csv, figures, config.json,
#                                     test_metrics.json, test_rmse_vs_horizon.csv, test_*.png
# ==================================================================================================

import os
import csv
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data_loader as dl
from models import (ConvTransformerAE, GraphAutoencoder, HybridAE, PressureFromGasLaw, InteractionNet, MLP, ResBlock2d,
                    sincos_2d, _normalize_edge_features)
from physics_losses import PhysicsResiduals


# ==================================================================================================
# 1. SETTINGS
# ==================================================================================================

GPU_INDEX = 0                                                   # <---- GPU to use
RUN_TRAINING = True                                             # <---- False: only plots + evaluation
RUN_EVALUATION = True

LATENT_TAG = "HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physramp_seed1"   # <---- which exported latents
ARCH = "factorized"                                             # <---- "gnn_tf", "factorized", "conv", "spatial_tf", "graph_fm", "hybrid"

N_HISTORY = 8                        # <---- past states given to the model
DT = 1                               # <---- forecast step [s]: history and forecasts every DT seconds
INPUT_NOISE = 0.0                    # <---- training only: noise added to the history (dZ-std units)
FACT_CHECKPOINT = True               # factorized: recompute blocks in the backward pass (long histories fit)
D_MODEL = 128                        # width inside the forecaster
N_HEADS = 8
TEMPORAL_LAYERS = 2                  # gnn_tf: temporal Transformer layers
GNN_PRE_LAYERS = 2                   # gnn_tf: spatial GNN layers at every past step
GNN_POST_LAYERS = 2                  # gnn_tf: refinement GNN layers after Z_{t-1} + dZ
FACT_BLOCKS = 2                      # factorized: number of (space, time) block pairs
CONV_WIDTH = 256                     # conv: channels of the U-Net
SPATIAL_LAYERS = 4                   # spatial_tf: Transformer layers over the tokens
GRAPHFM_LAYERS = 12                  # graph_fm: processor layers (as in Holmberg et al.)
GRAPHFM_WIDTH = 256                  # graph_fm: width (their d_z = 256)
CONV_TF_LAYERS = 0                   # conv / hybrid: Transformer layers in the U-Net bottleneck (0 = none)
CONV_TF_FFN_MULT = 4                 # their feed-forward width (x CONV_WIDTH)
CONV_TF_LR = None                    # own peak learning rate of those layers (None = LR); their norms/biases: no decay

# Optimization
EPOCHS = 40                          # <---- number of epochs
STEPS_PER_EPOCH = None               # None = one pass over all training start times
BATCH_SIZE = 2
LR = 1e-3
MIN_LR_FACTOR = 0.01
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
USE_BF16 = True                      # training only; validation and evaluation run in float32
# Rollout curriculum: (fraction of the epochs, rollout length K from then on)
ROLLOUT_SCHEDULE = [(0.0, 1), (0.25, 2), (0.5, 4), (0.75, 8)]   # <----
DATA_ON_GPU = True                   # <---- all latents on the GPU (17.4 GB); False: pinned RAM

# Validation (latent space, cheap): rollouts from these start times in every run
VAL_STARTS = list(range(720, 725))
VAL_ROLLOUT = 16                     # seconds

# Test evaluation (decoded to the 12 fields)
# protocol: (start every [s], longest horizon [s] or None = to the end of the test split)
EVAL_PROTOCOLS = {"long": (5, None), "paper": (1, 30), "spacecast": (1, 30)}
# "spacecast": exactly the test windows of the SpaceCast code (neural-lam): two initial states at
# t0-2, t0-1 inside the test period, first target t0 = 742 ... 770 (29 forecasts per run, all 30 leads)
EVAL_FIRST_TARGET = {"spacecast": 742}
EVAL_PROTOCOL_LIST = ["long", "paper"]   # <---- which protocols to run
EVAL_HORIZONS = [1, 2, 5, 10, 20, 30, 45, 60]
EVAL_MAP_START = (1, 740)            # maps of this forecast ...
EVAL_MAP_HORIZONS = [1, 10, 30, 60]  # ... at these horizons
EVAL_MAP_FIELDS = ["rho", "T", "vx", "Bz", "By", "Ex"]

# ---- command line overrides ----
_parser = argparse.ArgumentParser()
_parser.add_argument("--gpu", type=int)
_parser.add_argument("--arch")
_parser.add_argument("--latent-tag")
_parser.add_argument("--history", type=int)
_parser.add_argument("--dt", type=int)
_parser.add_argument("--input-noise", type=float)
_parser.add_argument("--epochs", type=int)
_parser.add_argument("--steps-per-epoch", type=int)
_parser.add_argument("--batch-size", type=int)
_parser.add_argument("--max-rollout", type=int, help="cap the rollout length K of the curriculum")
_parser.add_argument("--tag-suffix", default="")
_parser.add_argument("--skip-training", action="store_true")
_parser.add_argument("--no-eval", action="store_true")
_parser.add_argument("--data-on-cpu", action="store_true")
_parser.add_argument("--protocols", nargs="+", choices=["long", "paper", "spacecast"])
_parser.add_argument("--ensemble", nargs="+", help="forecaster TAGs to average (evaluation only)")
_parser.add_argument("--speed-test", action="store_true", help="only time encode / forecast step / decode, then exit")
_parser.add_argument("--conv-tf-layers", type=int, help="Transformer layers in the conv U-Net bottleneck")
_parser.add_argument("--conv-tf-ffn-mult", type=int, help="feed-forward width of those layers (x CONV_WIDTH)")
_parser.add_argument("--conv-tf-lr", type=float, help="peak learning rate of the bottleneck Transformer layers")
_parser.add_argument("--seed", type=int, help="seed of the initialization and data order (also added to the TAG)")
_parser.add_argument("--lr", type=float, help="peak learning rate (default LR)")
_parser.add_argument("--warmup-steps", type=int, help="linear warm-up steps (default WARMUP_STEPS)")
_args, _ = _parser.parse_known_args()
CONV_TF_LR = _args.conv_tf_lr or CONV_TF_LR
CONV_TF_LAYERS = CONV_TF_LAYERS if _args.conv_tf_layers is None else _args.conv_tf_layers
CONV_TF_FFN_MULT = _args.conv_tf_ffn_mult or CONV_TF_FFN_MULT
GPU_INDEX = GPU_INDEX if _args.gpu is None else _args.gpu
ARCH = _args.arch or ARCH
LATENT_TAG = _args.latent_tag or LATENT_TAG
N_HISTORY = _args.history or N_HISTORY
DT = _args.dt or DT
INPUT_NOISE = INPUT_NOISE if _args.input_noise is None else _args.input_noise
VAL_STEPS = max(1, VAL_ROLLOUT // DT)                  # validation forecast steps
VAL_LAST = VAL_STEPS * DT                              # lead time of the last validation step [s]
EPOCHS = _args.epochs or EPOCHS
STEPS_PER_EPOCH = _args.steps_per_epoch or STEPS_PER_EPOCH
BATCH_SIZE = _args.batch_size or BATCH_SIZE
LR = _args.lr or LR
WARMUP_STEPS = _args.warmup_steps or WARMUP_STEPS
if _args.max_rollout:
    ROLLOUT_SCHEDULE = [(f, min(k, _args.max_rollout)) for f, k in ROLLOUT_SCHEDULE]
RUN_TRAINING = RUN_TRAINING and not _args.skip_training
RUN_EVALUATION = RUN_EVALUATION and not _args.no_eval
DATA_ON_GPU = DATA_ON_GPU and not _args.data_on_cpu
EVAL_PROTOCOL_LIST = _args.protocols or EVAL_PROTOCOL_LIST
ENSEMBLE = _args.ensemble or []
SEED = _args.seed                    # None = not seeded (all forecasters before 2026-11-29)
if ENSEMBLE:                          # evaluation of an ensemble: no training, own output folder
    RUN_TRAINING = False

TAG = f"{ARCH}_N{N_HISTORY}_K{max(k for _, k in ROLLOUT_SCHEDULE)}_e{EPOCHS}"
if CONV_TF_LAYERS and ARCH in ("conv", "hybrid"):
    TAG += f"_ctf{CONV_TF_LAYERS}x{CONV_TF_FFN_MULT}"
    if CONV_TF_LR:
        TAG += f"_lr{CONV_TF_LR:g}"
if ENSEMBLE:
    TAG = "ensemble_" + "+".join(t.split("_")[0] for t in ENSEMBLE) + f"_N{N_HISTORY}"
if DT > 1:
    TAG += f"_dt{DT}"
if INPUT_NOISE > 0:
    TAG += f"_noise{INPUT_NOISE:g}"
if SEED is not None:
    TAG += f"_seed{SEED}"
if _args.tag_suffix:
    TAG += f"_{_args.tag_suffix}"
OUT_DIR = os.path.join(dl.OUTPUT_DIR, f"forecaster_{TAG}")
LAST_CKPT = os.path.join(OUT_DIR, "checkpoint_last.pth")
BEST_CKPT = os.path.join(OUT_DIR, "checkpoint_best.pth")
LOG_CSV = os.path.join(OUT_DIR, "training_log.csv")
LATENT_DIR = os.path.join(dl.DATA_ROOT, "latents", LATENT_TAG)
STATS_FILE = os.path.join(dl.OUTPUT_DIR, f"forecaster_latent_stats_{LATENT_TAG}" + (f"_dt{DT}" if DT > 1 else "") + ".npz")

TRAIN_T = dl.TIME_SPLIT["train"]     # (0, 720)
TEST_T = dl.TIME_SPLIT["test"]       # (740, 801)
# SW_SPLIT_MODE=run (data_loader): run 3 held out. Train and validate on runs 1, 2, 4 (train 0-720 s,
# validation starts at 722-726 s), test on the whole of run 3 (every start with a full history);
# the "long" protocol then rolls out to the end of the run.
SPLIT_RUN = dl.SPLIT_MODE == "run"
TRAIN_RUN_IDX = [i for i, r in enumerate(dl.RUN_IDS) if not (SPLIT_RUN and r == dl.HELD_OUT_RUN)]
TEST_RUN_IDX = [dl.RUN_IDS.index(dl.HELD_OUT_RUN)] if SPLIT_RUN else list(range(len(dl.RUN_IDS)))
# Evaluation-only overrides (environment variables), e.g. to compare two models on exactly the same
# forecasts: SW_EVAL_RUNS="3" (test runs), SW_TEST_T="740,801" (test window), SW_EVAL_SUFFIX="_x" (output names)
EVAL_SUFFIX = os.environ.get("SW_EVAL_SUFFIX", "")
# SW_EVAL_BF16=1: evaluation rollout and decoding in bfloat16 autocast (inference-precision check; default float32)
EVAL_BF16 = os.environ.get("SW_EVAL_BF16", "0") == "1"
if SPLIT_RUN:
    _tr = dl.get_split("train")
    TRAIN_T = (min(t for _, t in _tr), max(t for _, t in _tr) + 1)          # (0, 721)
    TEST_T = ((N_HISTORY - 1) * DT + 1, dl.N_TIME)
    VAL_STARTS = list(range(TRAIN_T[1] + 1, TRAIN_T[1] + 6))
    EVAL_MAP_START = (dl.HELD_OUT_RUN, TEST_T[0] + 5 * ((400 - TEST_T[0]) // 5))
    TAG += f"_split{dl.SPLIT_MODE}{dl.HELD_OUT_RUN}"
    OUT_DIR = os.path.join(dl.OUTPUT_DIR, f"forecaster_{TAG}")
    LAST_CKPT = os.path.join(OUT_DIR, "checkpoint_last.pth")
    BEST_CKPT = os.path.join(OUT_DIR, "checkpoint_best.pth")
    LOG_CSV = os.path.join(OUT_DIR, "training_log.csv")
if os.environ.get("SW_EVAL_RUNS"):
    TEST_RUN_IDX = [dl.RUN_IDS.index(int(r)) for r in os.environ["SW_EVAL_RUNS"].split(",")]
if os.environ.get("SW_TEST_T"):
    TEST_T = tuple(int(x) for x in os.environ["SW_TEST_T"].split(","))

CONFIG = {k: v for k, v in globals().items()
          if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, dict))}


# ==================================================================================================
# 2. SETUP AND DATA
# ==================================================================================================

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device(f"cuda:{GPU_INDEX}" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
LATENT_META = json.load(open(os.path.join(LATENT_DIR, "metadata.json")))
# Conv autoencoder: Z on a regular token grid (84 x 126, row-major (z, x)).
# GNN autoencoder : Z on the Neural-LAM mesh nodes; only ARCH = "gnn_tf" works there (mesh graph).
MESH_LATENTS = "token_grid" not in LATENT_META
H_TOK, W_TOK = (None, None) if MESH_LATENTS else LATENT_META["token_grid"]
N_NODES = LATENT_META["shape_per_run"][1]             # 10,584 tokens or 15,496 mesh nodes
C_LAT = LATENT_META["shape_per_run"][2]               # 128
DECODE_CHUNK = 2 if MESH_LATENTS or LATENT_META["model_kwargs"]["arch"] == "hybrid" else 4   # decoded at once in the evaluation
print(f"Device: {device} | TAG = {TAG} | latents {LATENT_TAG} "
      f"({'mesh' if MESH_LATENTS else f'{H_TOK} x {W_TOK} token grid'}: {N_NODES} nodes x {C_LAT})")
print(f"Training: {RUN_TRAINING} | Evaluation: {RUN_EVALUATION}")


class LatentStore:
    """
    All latents of all runs, normalized per channel: self.z[run_index] = (801, n_tokens, C) float32.
    Normalization statistics come from the training split only and are stored in STATS_FILE:
      mean, std : per channel of Z
      dstd      : per channel std of the change between consecutive seconds (normalized Z)
    """

    def __init__(self, on_gpu):
        target = device if on_gpu else torch.device("cpu")
        raw = []
        for r in dl.RUN_IDS:
            t0 = time.time()
            arr = np.load(os.path.join(LATENT_DIR, f"run_{r}.npy"))
            raw.append(torch.from_numpy(arr))
            print(f"  latents run {r}: {arr.nbytes / 1e9:.1f} GB in {time.time() - t0:.0f} s", flush=True)
        self.mean, self.std, self.dstd = self._stats(raw)
        self.z = []
        for a in raw:
            zn = ((a - self.mean) / self.std).to(target)
            self.z.append(zn.pin_memory() if target.type == "cpu" and torch.cuda.is_available() else zn)
        del raw
        self.mean, self.std, self.dstd = (v.to(device) for v in (self.mean, self.std, self.dstd))

    @staticmethod
    def _stats(raw):
        if os.path.exists(STATS_FILE):
            s = np.load(STATS_FILE)
            return torch.from_numpy(s["mean"]), torch.from_numpy(s["std"]), torch.from_numpy(s["dstd"])
        a, b = TRAIN_T
        chunk = 40                                                   # seconds per chunk (limits RAM)
        s1 = s2 = 0.0
        n = 0
        for x in [raw[i] for i in TRAIN_RUN_IDX]:
            for c in range(a, b, chunk):
                xs = x[c:min(c + chunk, b)].double()
                s1 = s1 + xs.sum(dim=(0, 1)); s2 = s2 + (xs ** 2).sum(dim=(0, 1)); n += xs.shape[0] * xs.shape[1]
        mean = s1 / n
        std = (s2 / n - mean ** 2).clamp_min(1e-12).sqrt()
        d2, nd = 0.0, 0
        for x in [raw[i] for i in TRAIN_RUN_IDX]:                     # change over DT seconds
            for c in range(a, b - DT, chunk):
                e = min(c + chunk, b - DT)
                d = (x[c + DT:e + DT].double() - x[c:e].double()) / std
                d2 = d2 + (d ** 2).sum(dim=(0, 1)); nd += d.shape[0] * d.shape[1]
        dstd = (d2 / nd).sqrt().clamp_min(1e-6)
        mean, std, dstd = mean.float(), std.float(), dstd.float()
        np.savez(STATS_FILE, mean=mean.numpy(), std=std.numpy(), dstd=dstd.numpy())
        print(f"  latent stats saved: {STATS_FILE}")
        return mean, std, dstd

    def window(self, run_index, t_start, t_end):
        """(t_end - t_start, n_tokens, C) on the GPU."""
        return self.z[run_index][t_start:t_end].to(device, non_blocking=True)

    def sequence(self, run_index, t_last, k):
        """History of N_HISTORY states ending at t_last and k targets after it, all DT seconds apart:
        (N_HISTORY + k, n_tokens, C) on the GPU. Target j (0-based) is at t_last + (j + 1) * DT."""
        t_first = t_last - (N_HISTORY - 1) * DT
        return self.z[run_index][t_first:t_last + k * DT + 1:DT].to(device, non_blocking=True)


def train_starts(k_max):
    """(run_index, t_last): last known second; history and targets inside the training split."""
    a, b = TRAIN_T
    return [(ri, t) for ri in TRAIN_RUN_IDX
            for t in range(a + (N_HISTORY - 1) * DT, b - 1 - k_max * DT + 1)]


# ==================================================================================================
# 3. MODELS
# ==================================================================================================

def sincos_1d(n, d):
    """Sinusoidal encoding of the history position (age), (n, d)."""
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    omega = 1.0 / (10000 ** (torch.arange(d // 2, dtype=torch.float32) / (d // 2)))
    return torch.cat([(pos * omega).sin(), (pos * omega).cos()], dim=1)


def sincos_2d(h, w, d):
    """2-D sinusoidal position of every token of an (h, w) grid, (h*w, d): half the channels for each axis."""
    ey, ex = sincos_1d(h, d // 2), sincos_1d(w, d // 2)
    return torch.cat([ey[:, None].expand(h, w, -1), ex[None].expand(h, w, -1)], dim=-1).reshape(h * w, d)


def tf_layer(d, heads, ffn_mult=4):
    return nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=ffn_mult * d, dropout=0.0,
                                      activation="gelu", batch_first=True, norm_first=True)


def zero_linear(d_in, d_out):
    """Last layer starting at zero: an untrained model predicts dZ = 0 (persistence)."""
    layer = nn.Linear(d_in, d_out)
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    return layer


class AttentionPooling(nn.Module):
    """Learned-query attention pooling over time: (S, T, d) -> (S, d). Keeps the mean weights."""

    def __init__(self, d):
        super().__init__()
        self.query = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.last_weights = None

    def forward(self, x):
        w = torch.softmax(torch.einsum("std,d->st", x, self.query.to(x.dtype)) / math.sqrt(x.shape[-1]), dim=1)
        self.last_weights = w.detach().float().mean(dim=0)            # (T,) mean over tokens
        return (x * w.unsqueeze(-1)).sum(dim=1)


class ForecasterBase(nn.Module):
    """
    Common input: history (B, N, n_tokens, C) of normalized Z.
    Each step is given as [Z, change from the previous step in dZ-std units] -> 2C features.
    forward() returns dZ in dZ-std units, (B, n_tokens, C).
    """

    def __init__(self, dstd):
        super().__init__()
        self.register_buffer("dstd", dstd.clone(), persistent=False)

    def features(self, hist):
        diff = torch.zeros_like(hist)
        diff[:, 1:] = (hist[:, 1:] - hist[:, :-1]) / self.dstd
        return torch.cat([hist, diff], dim=-1)


def token_grid_graph(h, w):
    """8-neighbour graph of the token grid: edge_index (2, E) sender->receiver, edge features (E, 3)."""
    idx = np.arange(h * w).reshape(h, w)
    snd, rcv, feat = [], [], []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            r = idx[max(0, -di):h - max(0, di), max(0, -dj):w - max(0, dj)]
            s = idx[max(0, -di) + di:h - max(0, di) + di, max(0, -dj) + dj:w - max(0, dj) + dj]
            snd.append(s.ravel()); rcv.append(r.ravel())
            feat.append(np.tile([dj / math.sqrt(2), di / math.sqrt(2), math.hypot(di, dj) / math.sqrt(2)], (r.size, 1)))
    ei = torch.as_tensor(np.stack([np.concatenate(snd), np.concatenate(rcv)]), dtype=torch.long)
    return ei, torch.as_tensor(np.concatenate(feat), dtype=torch.float32)


class GNNTemporalForecaster(ForecasterBase):
    """ARCH = "gnn_tf": the original design (spatial GNN -> temporal Transformer -> pooling -> dZ -> GNN refine)."""

    def __init__(self, dstd, d=D_MODEL, heads=N_HEADS):
        super().__init__(dstd)
        if MESH_LATENTS:                                   # the mesh graph of the GNN autoencoder
            g = dl.load_graph(LATENT_META["model_kwargs"]["graph"])
            ei, ef = g["m2m_edge_index"][0].long(), _normalize_edge_features(g["m2m_features"][0].float())
        else:                                              # 8-neighbour graph of the token grid
            ei, ef = token_grid_graph(H_TOK, W_TOK)
        self.register_buffer("edge_index", ei, persistent=False)
        self.register_buffer("edge_feat", ef, persistent=False)
        self.register_buffer("counts", torch.bincount(ei[1], minlength=N_NODES).float(), persistent=False)
        self.register_buffer("time_pe", sincos_1d(N_HISTORY, d), persistent=False)
        self.embed = nn.Linear(2 * C_LAT, d)
        self.pre_edge = MLP(ef.shape[1], d)
        self.pre_gnn = nn.ModuleList([InteractionNet(d) for _ in range(GNN_PRE_LAYERS)])
        self.temporal = nn.Sequential(*[tf_layer(d, heads) for _ in range(TEMPORAL_LAYERS)], nn.LayerNorm(d))
        self.pool = AttentionPooling(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), zero_linear(d, C_LAT))
        # Refinement of Z_{t-1} + dZ with GNN layers (residual, starts as identity)
        self.ref_in = nn.Linear(C_LAT, d)
        self.post_edge = MLP(ef.shape[1], d)
        self.post_gnn = nn.ModuleList([InteractionNet(d) for _ in range(GNN_POST_LAYERS)])
        self.ref_out = zero_linear(d, C_LAT)

    def _gnn(self, layers, edge_mlp, h):
        e = edge_mlp(self.edge_feat)[None]
        for layer in layers:
            h, e = layer(h, h, e, self.edge_index, self.counts)
        return h

    def forward(self, hist):
        B, N, S, C = hist.shape
        h = self.embed(self.features(hist)).reshape(B * N, S, -1)
        h = self._gnn(self.pre_gnn, self.pre_edge, h)                                    # space, every step
        h = h.reshape(B, N, S, -1).permute(0, 2, 1, 3).reshape(B * S, N, -1)
        h = self.temporal(h + self.time_pe[None].to(h.dtype))                            # time, every token
        dz = self.head(self.pool(h)).reshape(B, S, C)
        z_pred = hist[:, -1] + dz * self.dstd                                            # Z_{t-1} + dZ
        r = self._gnn(self.post_gnn, self.post_edge, self.ref_in(z_pred))
        return dz + self.ref_out(r)                                                      # refined dZ


class FactorizedForecaster(ForecasterBase):
    """ARCH = "factorized": (space: conv + spatial attention | time: temporal attention) x FACT_BLOCKS."""

    def __init__(self, dstd, d=D_MODEL, heads=N_HEADS):
        super().__init__(dstd)
        self.register_buffer("space_pe", sincos_2d(H_TOK, W_TOK, d), persistent=False)
        self.register_buffer("time_pe", sincos_1d(N_HISTORY, d), persistent=False)
        self.embed = nn.Linear(2 * C_LAT, d)
        self.space_conv = nn.ModuleList([ResBlock2d(d, d) for _ in range(FACT_BLOCKS)])
        self.space_attn = nn.ModuleList([tf_layer(d, heads) for _ in range(FACT_BLOCKS)])
        self.time_attn = nn.ModuleList([tf_layer(d, heads) for _ in range(FACT_BLOCKS)])
        self.norm = nn.LayerNorm(d)
        self.pool = AttentionPooling(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), zero_linear(d, C_LAT))

    def forward(self, hist):
        B, N, S, C = hist.shape
        h = self.embed(self.features(hist)) + self.space_pe[None, None].to(hist.dtype) \
            + self.time_pe[None, :, None].to(hist.dtype)                                 # (B, N, S, d)
        d = h.shape[-1]
        for i in range(len(self.space_conv)):
            if self.training and FACT_CHECKPOINT:
                h = torch.utils.checkpoint.checkpoint(self._block, h, i, use_reentrant=False)
            else:
                h = self._block(h, i)
        h = self.norm(h).permute(0, 2, 1, 3).reshape(B * S, N, d)
        return self.head(self.pool(h)).reshape(B, S, C)


FactorizedForecaster._block = None   # defined below (kept next to the class for readability)


def _factorized_block(self, h, i):
    """One (space, time) block: conv + spatial attention for every step, temporal attention for every token."""
    B, N, S, d = h.shape
    x = h.reshape(B * N, H_TOK, W_TOK, d).permute(0, 3, 1, 2)                         # space
    x = self.space_conv[i](x).permute(0, 2, 3, 1).reshape(B * N, S, d)
    x = self.space_attn[i](x)
    x = x.reshape(B, N, S, d).permute(0, 2, 1, 3).reshape(B * S, N, d)                # time
    x = self.time_attn[i](x)
    return x.reshape(B, S, N, d).permute(0, 2, 1, 3)


FactorizedForecaster._block = _factorized_block


class ConvForecaster(ForecasterBase):
    """ARCH = "conv": two-level U-Net on the token grid, history stacked as channels."""

    def __init__(self, dstd, w=CONV_WIDTH):
        super().__init__(dstd)
        self.inp = nn.Conv2d(N_HISTORY * 2 * C_LAT, w, 1)
        self.e1 = nn.Sequential(ResBlock2d(w, w), ResBlock2d(w, w))
        self.down = nn.Conv2d(w, w, 3, stride=2, padding=1)
        self.mid = nn.Sequential(ResBlock2d(w, w), ResBlock2d(w, w), ResBlock2d(w, w))
        self.mid_tf = None
        if CONV_TF_LAYERS:              # global attention over the coarse tokens, starts as the identity
            hm, wm = (H_TOK + 1) // 2, (W_TOK + 1) // 2
            self.mid_tf = nn.ModuleList([tf_layer(w, N_HEADS, CONV_TF_FFN_MULT) for _ in range(CONV_TF_LAYERS)])
            for layer in self.mid_tf:
                for lin in (layer.self_attn.out_proj, layer.linear2):
                    nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
            self.register_buffer("mid_pos", sincos_2d(hm, wm, w), persistent=False)
        self.up = nn.Conv2d(w, w, 3, padding=1)
        self.d1 = nn.Sequential(ResBlock2d(2 * w, w), ResBlock2d(w, w))
        self.out = nn.Conv2d(w, C_LAT, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, hist):
        B, N, S, C = hist.shape
        x = self.features(hist).reshape(B, N, H_TOK, W_TOK, 2 * C).permute(0, 1, 4, 2, 3).reshape(B, -1, H_TOK, W_TOK)
        e = self.e1(self.inp(x))
        m = self.mid(self.down(e))
        if self.mid_tf is not None:
            Bm, Cm, Hm, Wm = m.shape
            t = m.flatten(2).transpose(1, 2) + self.mid_pos
            for layer in self.mid_tf:
                t = layer(t)
            m = (t - self.mid_pos).transpose(1, 2).reshape(Bm, Cm, Hm, Wm)
        u = self.up(F.interpolate(m, size=(H_TOK, W_TOK), mode="nearest"))
        y = self.out(self.d1(torch.cat([u, e], dim=1)))
        return y.permute(0, 2, 3, 1).reshape(B, S, C)


class SpatialTFForecaster(ForecasterBase):
    """ARCH = "spatial_tf": only the last step (Z and its last change), Transformer over the tokens."""

    def __init__(self, dstd, d=D_MODEL, heads=N_HEADS):
        super().__init__(dstd)
        self.register_buffer("space_pe", sincos_2d(H_TOK, W_TOK, d), persistent=False)
        self.embed = nn.Linear(2 * C_LAT, d)
        self.tf = nn.Sequential(*[tf_layer(d, heads) for _ in range(SPATIAL_LAYERS)], nn.LayerNorm(d))
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), zero_linear(d, C_LAT))

    def forward(self, hist):
        h = self.embed(self.features(hist)[:, -1]) + self.space_pe[None].to(hist.dtype)
        return self.head(self.tf(h))


class GraphFMForecaster(ForecasterBase):
    """ARCH = "graph_fm": Graph-FM processor (12 InteractionNet layers) on the latent graph, last two states."""

    def __init__(self, dstd, d=GRAPHFM_WIDTH):
        super().__init__(dstd)
        if MESH_LATENTS:
            g = dl.load_graph(LATENT_META["model_kwargs"]["graph"])
            ei, ef = g["m2m_edge_index"][0].long(), _normalize_edge_features(g["m2m_features"][0].float())
            pos = g["mesh_features"][0].float()                                  # mesh node (x, z)
        else:
            ei, ef = token_grid_graph(H_TOK, W_TOK)
            zz, xx = torch.meshgrid(torch.linspace(-1, 1, H_TOK), torch.linspace(-1, 1, W_TOK), indexing="ij")
            pos = torch.stack([xx.ravel(), zz.ravel()], dim=1)                   # token (x, z)
        self.register_buffer("edge_index", ei, persistent=False)
        self.register_buffer("edge_feat", ef, persistent=False)
        self.register_buffer("counts", torch.bincount(ei[1], minlength=N_NODES).float(), persistent=False)
        self.register_buffer("pos", pos, persistent=False)
        self.node_enc = MLP(2 * C_LAT + pos.shape[1], d)
        self.edge_enc = MLP(ef.shape[1], d)
        self.layers = nn.ModuleList([InteractionNet(d) for _ in range(GRAPHFM_LAYERS)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), zero_linear(d, C_LAT))

    def forward(self, hist):
        B, N, S, C = hist.shape
        x = torch.cat([hist[:, -1], hist[:, -2 if N > 1 else -1], self.pos[None].expand(B, -1, -1).to(hist.dtype)], dim=-1)
        h = self.node_enc(x)
        e = self.edge_enc(self.edge_feat)[None]
        for layer in self.layers:
            if self.training:      # recompute in the backward pass: 12 layers x rollout would not fit
                h, e = torch.utils.checkpoint.checkpoint(layer, h, h, e, self.edge_index, self.counts, use_reentrant=False)
            else:
                h, e = layer(h, h, e, self.edge_index, self.counts)
        return self.head(h)


class HybridForecaster(ForecasterBase):
    """ARCH = "hybrid": conv U-Net branch + Graph-FM branch, their dZ added (both start at zero)."""

    def __init__(self, dstd):
        super().__init__(dstd)
        self.conv = ConvForecaster(dstd)
        self.graph = GraphFMForecaster(dstd)

    def forward(self, hist):
        return self.conv(hist) + self.graph(hist)


class EnsembleForecaster(nn.Module):
    """Several trained forecasters; dZ averaged at every step (evaluation only)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.pool = None

    def forward(self, hist):
        return torch.stack([m(hist[:, -m.n_hist:]) for m in self.members]).mean(dim=0)


ARCHS = {"gnn_tf": GNNTemporalForecaster, "factorized": FactorizedForecaster,
         "conv": ConvForecaster, "spatial_tf": SpatialTFForecaster, "graph_fm": GraphFMForecaster,
         "hybrid": HybridForecaster}


def build_model(arch, dstd):
    if MESH_LATENTS and arch not in ("gnn_tf", "graph_fm"):     # hybrid needs the token grid (conv branch)
        raise ValueError(f"ARCH {arch} needs the token grid of the conv autoencoder; mesh latents: gnn_tf or graph_fm")
    return ARCHS[arch](dstd).to(device)


# ==================================================================================================
# 4. HELPERS
# ==================================================================================================

def autocast(enabled=True):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=enabled and USE_BF16 and device.type == "cuda")


def rollout_length(epoch):
    k = ROLLOUT_SCHEDULE[0][1]
    for frac, kk in ROLLOUT_SCHEDULE:
        if epoch > frac * EPOCHS:
            k = kk
    return k


def make_scheduler(optimizer, total_steps):
    def factor(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        progress = min(1.0, (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return MIN_LR_FACTOR + (1 - MIN_LR_FACTOR) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def rollout(model, hist, k, dstd, bf16=True):
    """Roll the model out k steps from the history (B, N, S, C). Returns (B, k, S, C) normalized Z."""
    preds = []
    for _ in range(k):
        with autocast(bf16):
            dz = model(hist)
        z_next = hist[:, -1] + dz.float() * dstd
        preds.append(z_next)
        hist = torch.cat([hist[:, 1:], z_next[:, None]], dim=1)
    return torch.stack(preds, dim=1)


@torch.no_grad()
def validate(model, store):
    """Latent-space rollout error (dZ-std units) per horizon, model and persistence, VAL_STARTS of every run."""
    model.eval()
    err_m = torch.zeros(VAL_STEPS, device=device)
    err_p = torch.zeros(VAL_STEPS, device=device)
    n = 0
    for ri in TRAIN_RUN_IDX:                                      # validation runs = training runs
        for t0 in VAL_STARTS:                                     # t0 = first forecast second
            w = store.sequence(ri, t0 - 1, VAL_STEPS)[None]
            hist, target = w[:, :N_HISTORY], w[:, N_HISTORY:]
            pred = rollout(model, hist, VAL_STEPS, store.dstd, bf16=False)
            err_m += (((pred - target) / store.dstd) ** 2).mean(dim=(0, 2, 3))
            err_p += (((hist[:, -1:] - target) / store.dstd) ** 2).mean(dim=(0, 2, 3))
            n += 1
    model.train()
    return (err_m / n).cpu().numpy(), (err_p / n).cpu().numpy()


# ==================================================================================================
# 5. TRAINING FUNCTION
# ==================================================================================================

def train_model(store):
    if os.path.exists(LAST_CKPT):
        done = torch.load(LAST_CKPT, map_location="cpu")["epoch"]
        if done >= EPOCHS:
            print(f"\nTraining already finished ({done}/{EPOCHS} epochs), skipping.")
            return
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)

    if SEED is not None:                 # initialization and data order
        torch.manual_seed(SEED)
        print(f"Seed: {SEED}")
    model = build_model(ARCH, store.dstd)
    print(f"\nModel {ARCH}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    k_max = max(k for _, k in ROLLOUT_SCHEDULE)
    starts = train_starts(k_max)
    steps_per_epoch = STEPS_PER_EPOCH or len(starts) // BATCH_SIZE
    print(f"Training start times: {len(starts)} | {steps_per_epoch} steps per epoch | rollout schedule {ROLLOUT_SCHEDULE}")

    if CONV_TF_LR and CONV_TF_LAYERS:     # own group for the bottleneck Transformer layers
        tf_named = [(n, q) for n, q in model.named_parameters() if ".mid_tf." in n]
        tf_ids = {id(q) for _, q in tf_named}
        groups = [{"params": [q for q in model.parameters() if id(q) not in tf_ids], "lr": LR},
                  {"params": [q for n, q in tf_named if q.ndim > 1], "lr": CONV_TF_LR},
                  {"params": [q for n, q in tf_named if q.ndim <= 1], "lr": CONV_TF_LR, "weight_decay": 0.0}]
        print(f"Optimizer groups: rest {len(groups[0]['params'])} @ {LR:g} | TF weights {len(groups[1]['params'])} "
              f"and TF norms/biases {len(groups[2]['params'])} (no decay) @ {CONV_TF_LR:g}")
        opt = torch.optim.AdamW(groups, lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    sched = make_scheduler(opt, EPOCHS * steps_per_epoch)
    start_epoch, best_val = 1, float("inf")
    if os.path.exists(LAST_CKPT):
        ck = torch.load(LAST_CKPT, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        start_epoch, best_val = ck["epoch"] + 1, ck["best_val"]
        print(f"Resumed from epoch {ck['epoch']} (best val {best_val:.4f})")
    elif os.path.exists(LOG_CSV):
        os.remove(LOG_CSV)
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "rollout_k", "train_loss", "val_loss", "val_h1", f"val_h{VAL_LAST}",
                                    "persist_h1", f"persist_h{VAL_LAST}", "epoch_min"])

    rng = np.random.default_rng(1234 if SEED is None else SEED)
    if SEED is not None:                 # same data order after a restart
        for _ in range(start_epoch - 1):
            rng.permutation(len(starts))
    for epoch in range(start_epoch, EPOCHS + 1):
        t_ep = time.time()
        k = rollout_length(epoch)
        model.train()
        order = rng.permutation(len(starts))
        tot, n = 0.0, 0
        progress_bar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch}/{EPOCHS} (K={k})", dynamic_ncols=True, mininterval=10)
        for step in progress_bar:
            sel = [starts[order[(step * BATCH_SIZE + b) % len(starts)]] for b in range(BATCH_SIZE)]
            w = torch.stack([store.sequence(ri, t_last, k) for ri, t_last in sel])   # (B, N+k, S, C)
            hist, target = w[:, :N_HISTORY], w[:, N_HISTORY:]
            if INPUT_NOISE > 0:
                hist = hist + INPUT_NOISE * store.dstd * torch.randn_like(hist)
            pred = rollout(model, hist, k, store.dstd)
            loss = (((pred - target) / store.dstd) ** 2).mean()        # every rollout step, dZ-std units
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step(); sched.step()
            tot += loss.item(); n += 1
            progress_bar.set_postfix(loss=f"{tot / n:.4f}")

        val_m, val_p = validate(model, store)
        val_loss = float(val_m.mean())
        minutes = (time.time() - t_ep) / 60
        print(f"Epoch {epoch}/{EPOCHS}  K={k}  train {tot / n:.4f}  val {val_loss:.4f}  "
              f"(h{DT} {val_m[0]:.4f} vs persistence {val_p[0]:.4f} | h{VAL_LAST} {val_m[-1]:.4f} vs {val_p[-1]:.4f})  "
              f"lr {sched.get_last_lr()[0]:.2e}  {minutes:.1f} min", flush=True)
        with open(LOG_CSV, "a", newline="") as f:
            csv.writer(f).writerow([epoch, sched.get_last_lr()[0], k, tot / n, val_loss, val_m[0], val_m[-1],
                                    val_p[0], val_p[-1], minutes])
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss, "arch": ARCH,
                        "config": CONFIG, "val_curve": val_m.tolist(), "persist_curve": val_p.tolist()}, BEST_CKPT)
            print(f"  new best -> {BEST_CKPT}")
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": epoch, "best_val": best_val, "arch": ARCH, "config": CONFIG}, LAST_CKPT)


# ==================================================================================================
# 6. TRAINING PLOTS
# ==================================================================================================

def plot_training_curves():
    if not os.path.exists(LOG_CSV):
        print("No training log, no training plots.")
        return
    log = np.atleast_1d(np.genfromtxt(LOG_CSV, delimiter=",", names=True))
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    ax[0].semilogy(log["epoch"], log["train_loss"], label="train (rollout, K steps)")
    ax[0].semilogy(log["epoch"], log["val_loss"], label=f"val (mean over {VAL_STEPS} steps)")
    ax[0].set_title(TAG, fontsize=9)
    ax[1].semilogy(log["epoch"], log["val_h1"], "C0", label="model, 1 s")
    ax[1].semilogy(log["epoch"], log["persist_h1"], "C0--", label="persistence, 1 s")
    ax[1].semilogy(log["epoch"], log[f"val_h{VAL_LAST}"], "C1", label=f"model, {VAL_LAST} s")
    ax[1].semilogy(log["epoch"], log[f"persist_h{VAL_LAST}"], "C1--", label=f"persistence, {VAL_LAST} s")
    ax[1].set_title("validation error vs persistence")
    ax[2].plot(log["epoch"], log["rollout_k"]); ax[2].set_title("rollout length K")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    ax[0].set_ylabel("MSE (dZ-std units)"); ax[0].legend(); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=100); plt.close()
    print(f"Training plots: {os.path.join(OUT_DIR, 'training_curves.png')}")


# ==================================================================================================
# 7. TEST EVALUATION
# ==================================================================================================
#
# Two protocols (EVAL_PROTOCOLS), both on the test split (740-800 s) of every run:
#   "long"  : forecasts start every 5 s (740, 745, ...) and run to 800 s -> horizons up to 61 s.
#             Files: test_metrics.json, test_rmse_vs_horizon.csv, test_*.png
#   "paper" : like Holmberg et al. (Graph-FM): forecasts start every second and run 30 s.
#             Files: test_paper_metrics.json, test_paper_rmse_vs_horizon.csv, test_paper_*.png
#   (Our history may reach back before 740 s, theirs stays inside the test split.)
# The model gets the true latents of the N_HISTORY seconds before the start t0. Horizon h = 1 is t0.
# Every forecast latent is decoded to the 12 fields in two ways:
#   plain    : decode(Z_forecast)
#   anchored : true field at t0-1 + [decode(Z_forecast) - decode(Z_true at t0-1)]   (normalized space)
#              The autoencoder error is mostly systematic (almost the same in consecutive seconds),
#              so it cancels; the true current state is used like in the paper's residual models.
# Per horizon and field: RMSE (std units), MAE, RMSE, R2 (physical units), relative error (rho, P, T),
# the latent error and the physics residual-matching errors. References:
#   persistence : the true field of t0 - 1 kept constant
#   autoencoder : decoding the TRUE latent (floor of the plain decoding)

def load_decoder():
    ck = torch.load(LATENT_META["checkpoint"], map_location=device)
    kw = ck["model_kwargs"]
    grid = dl.Grid()
    mean, std = dl.load_norm_stats()
    if kw["arch"] == "conv":
        law = PressureFromGasLaw(dl.FEATURES, mean, std, kw["gas_offset"]) if kw["derive_pressure"] else None
        ae = ConvTransformerAE(grid, n_features=dl.N_FEATURES, channels=tuple(kw["channels"]), d_latent=kw["latent"],
                               tf_layers=kw["tf_layers"], pressure_law=law, tf_ffn_mult=kw.get("tf_ffn_mult", 4),
                               qk_norm=kw.get("qk_norm", False)).to(device)
    elif kw["arch"] == "hybrid":
        ae = HybridAE(grid, dl.load_graph(kw["graph"]), grid.static_node_features(), n_features=dl.N_FEATURES,
                      channels=tuple(kw["channels"]), d_latent=kw["latent"], tf_layers=kw["tf_layers"], tf_ffn_mult=kw.get("tf_ffn_mult", 4),
                      qk_norm=kw.get("qk_norm", False),
                      gnn_hidden=kw["hidden"], gnn_layers=kw["layers"], gnn_tf_layers=kw["gnn_tf_layers"],
                      k=kw["k"]).to(device)
    else:
        ae = GraphAutoencoder(dl.load_graph(kw["graph"]), grid.static_node_features(), n_features=dl.N_FEATURES,
                              d_hidden=kw["hidden"], d_latent=kw["latent"], n_enc_layers=kw["layers"],
                              n_dec_layers=kw["layers"], tf_layers=kw.get("tf_layers", 0)).to(device)
    ae.load_state_dict(ck["model"]); ae.eval()
    return ae, grid, dl.Normalizer(mean, std).to(device)


LOG_MASK_T = torch.as_tensor(dl.LOG_MASK, device=device)


def clamp_log(x_norm):
    """Limit only rho, P, T (log fields) to +-30 std before 10**x; linear fields are left alone."""
    return torch.where(LOG_MASK_T, x_norm.clamp(-30, 30), x_norm)


class FieldAccumulator:
    """Running sums for per-field metrics at every horizon: arrays (n_horizons, 12)."""

    def __init__(self, n_h):
        z = lambda: torch.zeros(n_h, dl.N_FEATURES, dtype=torch.float64, device=device)
        self.se_n, self.ae_p, self.se_p, self.sum_p, self.sum2_p, self.rel = z(), z(), z(), z(), z(), z()
        self.cells = torch.zeros(n_h, dtype=torch.float64, device=device)
        self.snaps = torch.zeros(n_h, dtype=torch.float64, device=device)
        self.phys = {k: torch.zeros(n_h, dtype=torch.float64, device=device) for k in ("gas", "divB", "ohm")}
        self.pos = torch.as_tensor(dl.LOG_MASK, device=device)

    def add(self, h, x_hat_n, x_n, x_hat_p, x_p, physics=None):
        """h: (B,) horizon indices; tensors (B, cells, 12)."""
        d_n, d_p = (x_hat_n - x_n).double(), (x_hat_p - x_p).double()
        for b in range(x_n.shape[0]):
            i = int(h[b])
            self.se_n[i] += (d_n[b] ** 2).sum(0); self.ae_p[i] += d_p[b].abs().sum(0); self.se_p[i] += (d_p[b] ** 2).sum(0)
            self.sum_p[i] += x_p[b].double().sum(0); self.sum2_p[i] += (x_p[b].double() ** 2).sum(0)
            self.rel[i] += (d_p[b].abs() / x_p[b].double().abs().clamp_min(1e-30) * self.pos).sum(0)
            self.cells[i] += x_n.shape[1]; self.snaps[i] += 1
            if physics is not None:
                for k, v in physics.losses(x_hat_p[b:b + 1], x_p[b:b + 1]).items():
                    self.phys[k][i] += v.item()

    def result(self):
        c = self.cells.clamp_min(1)[:, None]
        var = self.sum2_p / c - (self.sum_p / c) ** 2
        out = {"rmse_std": (self.se_n / c).sqrt(), "mae": self.ae_p / c, "rmse": (self.se_p / c).sqrt(),
               "r2": 1 - (self.se_p / c) / var, "rel_err_pct": 100 * self.rel / c}
        out = {k: v.cpu().numpy() for k, v in out.items()}
        out["phys"] = {k: (v / self.snaps.clamp_min(1)).cpu().numpy() for k, v in self.phys.items()}
        out["n_snapshots"] = self.snaps.cpu().numpy()
        return out


@torch.no_grad()
def prepare_evaluation(store):
    """Decoder, physics, the true test fields (RAM) and the autoencoder floor - shared by all protocols."""
    ae, grid, normalizer = load_decoder()
    physics = PhysicsResiduals(grid, dl.FEATURES).to(device)
    tr = dl.get_split("train")
    calib = tr[::len(tr) // 16][:16]
    physics.calibrate(torch.stack([torch.from_numpy(dl.read_cached_snapshot(r, t)) for r, t in calib]).to(device))
    a, b = TEST_T
    truth = {}
    for r in [dl.RUN_IDS[i] for i in TEST_RUN_IDX]:
        for t in tqdm(range(a - 1, b), desc=f"read test fields run {r}", dynamic_ncols=True, mininterval=10):
            truth[(r, t)] = torch.from_numpy(dl.read_cached_snapshot(r, t))
    acc_ae = FieldAccumulator(1)
    for ri, r in [(i, dl.RUN_IDS[i]) for i in TEST_RUN_IDX]:
        for t in range(a, b, DECODE_CHUNK):
            ts = list(range(t, min(t + DECODE_CHUNK, b)))
            with autocast(EVAL_BF16):
                x_hat_n = ae.decode(store.window(ri, ts[0], ts[-1] + 1) * store.std + store.mean).float()
            x_p = torch.stack([truth[(r, tt)] for tt in ts]).to(device)
            acc_ae.add(np.zeros(len(ts), int), x_hat_n, normalizer(x_p), normalizer.inverse(clamp_log(x_hat_n)), x_p)
    return {"ae": ae, "grid": grid, "normalizer": normalizer, "physics": physics, "truth": truth,
            "floor": acc_ae.result()}


@torch.no_grad()
def evaluate_model(model, store, shared, protocol):
    every, max_h = EVAL_PROTOCOLS[protocol]
    prefix = ("test" if protocol == "long" else f"test_{protocol}") + EVAL_SUFFIX
    print(f"\nTest evaluation, protocol '{protocol}': starts every {every} s, horizons up to {max_h or 'the end'}")
    ae, normalizer, physics, truth = shared["ae"], shared["normalizer"], shared["physics"], shared["truth"]
    a, b = TEST_T
    n_h = max_h or (b - a)
    starts = list(range(a, b - (max_h or 1) + 1, every))
    if protocol in EVAL_FIRST_TARGET:                     # SpaceCast windows: 29 forecasts (their dataset length)
        starts = list(range(EVAL_FIRST_TARGET[protocol], EVAL_FIRST_TARGET[protocol] + 29))
    acc_m, acc_a, acc_p = FieldAccumulator(n_h), FieldAccumulator(n_h), FieldAccumulator(n_h)
    lat_err = torch.zeros(n_h, dtype=torch.float64, device=device)
    lat_n = torch.zeros(n_h, dtype=torch.float64, device=device)
    maps = {}
    for ri, r in [(i, dl.RUN_IDS[i]) for i in TEST_RUN_IDX]:
        for t0 in tqdm(starts, desc=f"{protocol} forecasts run {r}", dynamic_ncols=True, mininterval=10):
            k = min(n_h, b - t0) // DT                                              # forecast steps
            if k == 0:
                continue
            w = store.sequence(ri, t0 - 1, k)
            hist, target = w[None, :N_HISTORY], w[N_HISTORY:]
            pred = rollout(model, hist, k, store.dstd, bf16=EVAL_BF16)[0].float()   # (k, S, C) normalized Z
            lead_idx = torch.arange(1, k + 1, device=device) * DT - 1                # horizon index of each step
            lat_err[lead_idx] += (((pred - target) / store.dstd) ** 2).mean(dim=(1, 2)).double(); lat_n[lead_idx] += 1
            x_prev_p = truth[(r, t0 - 1)].to(device)[None]
            x_prev_n = normalizer(x_prev_p)
            with autocast(EVAL_BF16):
                dec_prev_n = ae.decode(hist[:, -1] * store.std + store.mean).float()  # decode(Z_true(t0-1))
            for c0 in range(0, k, DECODE_CHUNK):
                steps = np.arange(c0, min(c0 + DECODE_CHUNK, k))
                hs = (steps + 1) * DT - 1                                            # horizon indices (lead - 1)
                x_p = torch.stack([truth[(r, t0 + int(h))] for h in hs]).to(device)
                x_n = normalizer(x_p)
                with autocast(EVAL_BF16):
                    x_hat_n = ae.decode(pred[steps] * store.std + store.mean).float()
                x_hat_p = normalizer.inverse(clamp_log(x_hat_n))
                acc_m.add(hs, x_hat_n, x_n, x_hat_p, x_p, physics)
                x_anc_n = x_prev_n + (x_hat_n - dec_prev_n)
                x_anc_p = normalizer.inverse(clamp_log(x_anc_n))
                acc_a.add(hs, x_anc_n, x_n, x_anc_p, x_p, physics)
                acc_p.add(hs, x_prev_n.expand(len(hs), -1, -1), x_n, x_prev_p.expand(len(hs), -1, -1), x_p)
                if protocol == "long" and (r, t0) == EVAL_MAP_START:
                    for j, h in enumerate(hs):
                        if int(h) + 1 in EVAL_MAP_HORIZONS:
                            maps[int(h) + 1] = (x_p[j].cpu(), x_hat_p[j].cpu(), x_anc_p[j].cpu())

    m, an, p, f = acc_m.result(), acc_a.result(), acc_p.result(), shared["floor"]
    lat = (lat_err / lat_n.clamp_min(1)).cpu().numpy()
    metrics = {"model": TAG, "arch": ARCH, "latents": LATENT_TAG, "protocol": protocol, "starts": starts,
               "n_history": N_HISTORY,
               "autoencoder_floor": {fld: {"rmse_std": float(f["rmse_std"][0, i]), "rmse": float(f["rmse"][0, i]),
                                           "r2": float(f["r2"][0, i])} for i, fld in enumerate(dl.FEATURES)},
               "horizons": {}}
    for h in sorted(set(EVAL_HORIZONS + [DT, n_h])):
        i = h - 1
        if i >= n_h or m["n_snapshots"][i] == 0:
            continue
        per_field = {}
        for j, fld in enumerate(dl.FEATURES):
            e = {"unit": dl.UNITS[j],
                 "rmse_std": float(m["rmse_std"][i, j]), "mae": float(m["mae"][i, j]), "rmse": float(m["rmse"][i, j]),
                 "r2": float(m["r2"][i, j]),
                 "anchored_rmse_std": float(an["rmse_std"][i, j]), "anchored_mae": float(an["mae"][i, j]),
                 "anchored_rmse": float(an["rmse"][i, j]), "anchored_r2": float(an["r2"][i, j]),
                 "persistence_rmse_std": float(p["rmse_std"][i, j]), "persistence_rmse": float(p["rmse"][i, j]),
                 "persistence_r2": float(p["r2"][i, j])}
            if dl.LOG_MASK[j]:
                e["rel_err_pct"] = float(m["rel_err_pct"][i, j])
                e["anchored_rel_err_pct"] = float(an["rel_err_pct"][i, j])
            per_field[fld] = e
        metrics["horizons"][h] = {"n_forecasts": int(m["n_snapshots"][i]),
                                  "mse_std": float((m["rmse_std"][i] ** 2).mean()),
                                  "anchored_mse_std": float((an["rmse_std"][i] ** 2).mean()),
                                  "persistence_mse_std": float((p["rmse_std"][i] ** 2).mean()),
                                  "latent_mse": float(lat[i]),
                                  "physics": {k: float(v[i]) for k, v in m["phys"].items()},
                                  "anchored_physics": {k: float(v[i]) for k, v in an["phys"].items()},
                                  "per_field": per_field}

    # ---- print ----
    print(f"\nModel: {TAG} | protocol {protocol} | autoencoder floor MSE (std units) {np.mean(f['rmse_std'][0] ** 2):.5f}")
    print(f"{'h [s]':>6} {'n':>4} {'MSE plain':>10} {'anchored':>10} {'persist':>10} {'skill plain':>12} {'skill anch.':>12}")
    for h, e in metrics["horizons"].items():
        print(f"{h:>6} {e['n_forecasts']:>4} {e['mse_std']:10.5f} {e['anchored_mse_std']:10.5f} {e['persistence_mse_std']:10.5f} "
              f"{1 - e['mse_std'] / e['persistence_mse_std']:12.3f} {1 - e['anchored_mse_std'] / e['persistence_mse_std']:12.3f}")
    print("(MSE in std units, mean of 12 fields; skill = 1 - MSE / MSE persistence)")
    print("RMSE in physical units (plain / anchored / persistence):")
    for h in [hh for hh in (1, DT, 10, 30, 60) if hh in metrics["horizons"]]:
        pf = metrics["horizons"][h]["per_field"]
        print(f"  h={h:>2} s: " + "  ".join(f"{x} {pf[x]['rmse']:.3g}/{pf[x]['anchored_rmse']:.3g}/{pf[x]['persistence_rmse']:.3g}"
                                       for x in dl.FEATURES))

    # ---- save ----
    with open(os.path.join(OUT_DIR, f"{prefix}_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    with open(os.path.join(OUT_DIR, f"{prefix}_rmse_vs_horizon.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["h", "n", "latent_mse", "mse_std", "anchored_mse_std", "persistence_mse_std"]
                   + [f"rmse_std_{x}" for x in dl.FEATURES] + [f"anchored_rmse_std_{x}" for x in dl.FEATURES]
                   + [f"persistence_rmse_std_{x}" for x in dl.FEATURES]
                   + [f"rmse_{x}" for x in dl.FEATURES] + [f"anchored_rmse_{x}" for x in dl.FEATURES]
                   + [f"persistence_rmse_{x}" for x in dl.FEATURES]
                   + ["phys_gas", "phys_divB", "phys_ohm", "anchored_phys_gas", "anchored_phys_divB", "anchored_phys_ohm"])
        for i in range(n_h):
            if m["n_snapshots"][i] == 0:
                continue
            w.writerow([i + 1, int(m["n_snapshots"][i]), lat[i], (m["rmse_std"][i] ** 2).mean(),
                        (an["rmse_std"][i] ** 2).mean(), (p["rmse_std"][i] ** 2).mean()]
                       + list(m["rmse_std"][i]) + list(an["rmse_std"][i]) + list(p["rmse_std"][i])
                       + list(m["rmse"][i]) + list(an["rmse"][i]) + list(p["rmse"][i])
                       + [m["phys"][k][i] for k in ("gas", "divB", "ohm")] + [an["phys"][k][i] for k in ("gas", "divB", "ohm")])
    return {"m": m, "a": an, "p": p, "f": f, "lat": lat, "maps": maps, "grid": shared["grid"], "prefix": prefix}


def plot_evaluation(model, ev):
    m, an, p, f, grid, prefix = ev["m"], ev["a"], ev["p"], ev["f"], ev["grid"], ev["prefix"]
    have = m["n_snapshots"] > 0                                   # DT > 1: only every DT-th second
    hs = np.arange(1, m["rmse_std"].shape[0] + 1)[have]
    m = {k: (v[have] if isinstance(v, np.ndarray) and v.shape[:1] == have.shape else v) for k, v in m.items()}
    an = {k: (v[have] if isinstance(v, np.ndarray) and v.shape[:1] == have.shape else v) for k, v in an.items()}
    p = {k: (v[have] if isinstance(v, np.ndarray) and v.shape[:1] == have.shape else v) for k, v in p.items()}
    ev = dict(ev, lat=ev["lat"][have])

    # RMSE vs horizon, every field (physical units)
    fig, axes = plt.subplots(3, 4, figsize=(18, 11), sharex=True)
    for j, (fld, ax) in enumerate(zip(dl.FEATURES, axes.flat)):
        ax.plot(hs, m["rmse"][:, j], "C0", label=f"{ARCH} (plain)")
        ax.plot(hs, an["rmse"][:, j], "C1", label=f"{ARCH} (anchored)")
        ax.plot(hs, p["rmse"][:, j], "k--", label="persistence")
        ax.axhline(f["rmse"][0, j], color="gray", ls=":", label="autoencoder floor")
        ax.set_title(f"{fld} [{dl.UNITS[j]}]"); ax.grid(alpha=0.3)
        if j % 4 == 0:
            ax.set_ylabel("RMSE")
        if j >= 8:
            ax.set_xlabel("forecast horizon [s]")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{TAG}: test RMSE vs forecast horizon ({prefix})")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"{prefix}_rmse_vs_horizon.png"), dpi=90); plt.close()

    # Mean over fields + latent error
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].semilogy(hs, (m["rmse_std"] ** 2).mean(1), "C0", label=f"{ARCH} (plain)")
    ax[0].semilogy(hs, (an["rmse_std"] ** 2).mean(1), "C1", label=f"{ARCH} (anchored)")
    ax[0].semilogy(hs, (p["rmse_std"] ** 2).mean(1), "k--", label="persistence")
    ax[0].axhline((f["rmse_std"][0] ** 2).mean(), color="gray", ls=":", label="autoencoder floor")
    ax[0].set_ylabel("MSE (std units), mean of 12 fields")
    ax[1].semilogy(hs, ev["lat"]); ax[1].set_ylabel("latent MSE (dZ-std units)")
    for a_ in ax:
        a_.set_xlabel("forecast horizon [s]"); a_.grid(alpha=0.3)
    ax[0].legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"{prefix}_mse_vs_horizon.png"), dpi=100); plt.close()

    # Maps of one forecast at a few horizons: true / plain / anchored
    if ev["maps"]:
        hsel = sorted(ev["maps"])
        nc = 3 * len(hsel)
        fig, axes = plt.subplots(len(EVAL_MAP_FIELDS), nc, figsize=(3.2 * nc, 2.4 * len(EVAL_MAP_FIELDS)))
        for row, fld in enumerate(EVAL_MAP_FIELDS):
            i = dl.FEATURES.index(fld)
            ref = ev["maps"][hsel[0]][0][:, i].numpy()
            tr = np.log10(ref) if dl.LOG_MASK[i] else ref
            lim = None if dl.LOG_MASK[i] else np.nanpercentile(np.abs(tr), 99)
            for c, h in enumerate(hsel):
                for k, (data, name) in enumerate(zip(ev["maps"][h], ["true", f"plain +{h}s", f"anchored +{h}s"])):
                    data = data[:, i].numpy()
                    img = grid.flat_to_image(np.log10(np.clip(data, 1e-30, None)) if dl.LOG_MASK[i] else data)
                    kw = (dict(cmap="viridis", vmin=np.nanpercentile(tr, 0.5), vmax=np.nanpercentile(tr, 99.5))
                          if dl.LOG_MASK[i] else dict(cmap="RdBu_r", vmin=-lim, vmax=lim))
                    ax = axes[row, 3 * c + k]
                    ax.pcolormesh(grid.x, grid.z, img, shading="auto", **kw)
                    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
                    ax.set_title(f"{'log10 ' if dl.LOG_MASK[i] else ''}{fld} {name}", fontsize=8)
        fig.suptitle(f"{TAG}: forecast from run {EVAL_MAP_START[0]} t0={EVAL_MAP_START[1]} s (history up to t0-1)")
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"{prefix}_forecast_maps.png"), dpi=60); plt.close()

    # Attention-pooling weights over the history (which past seconds the model uses)
    pool = getattr(model, "pool", None)
    if pool is not None and pool.last_weights is not None:
        w = pool.last_weights.cpu().numpy()
        plt.figure(figsize=(6, 3.5))
        plt.bar(np.arange(-len(w), 0), w)
        plt.xlabel("history step relative to the forecast [s]"); plt.ylabel("mean pooling weight")
        plt.title(f"{TAG}: attention pooling over time", fontsize=9); plt.grid(axis="y", alpha=0.3)
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, f"{prefix}_pooling_weights.png"), dpi=100); plt.close()
    print(f"Evaluation figures: {OUT_DIR}/{prefix}_*.png")


# ==================================================================================================
# RUN: train -> training plots -> test evaluation
# ==================================================================================================


# ==================================================================================================
# SPEED TEST (--speed-test): wall time of encode, one forecast step and decode on one GPU
# ==================================================================================================
# Comparable to Table 4 of Holmberg et al.: "the time it takes to complete one next-step prediction"
# (Graph-FM 1.67 s, Graph-EFM 2.46 s per member, one AMD MI250X). Random inputs of the right shapes;
# the latents are not loaded (only the normalization stats).

def speed_test(n_warm=3, n_rep=10):
    s = np.load(STATS_FILE)
    dstd = torch.from_numpy(s["dstd"]).to(device)
    ck = torch.load(BEST_CKPT, map_location=device)
    model = build_model(ck["arch"], dstd)
    model.load_state_dict(ck["model"]); model.eval()
    ae, grid, _ = load_decoder()
    n_cells = grid.n_nodes

    def timed(fn):
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(n_rep):
            fn()
        torch.cuda.synchronize()
        return (time.time() - t0) / n_rep

    rows = []
    with torch.no_grad():
        for precision, bf16 in (("fp32", False), ("bf16", True)):
            torch.backends.cuda.matmul.allow_tf32 = bf16
            torch.backends.cudnn.allow_tf32 = bf16
            for B in (1, 2, 4, 8):
                hist = torch.randn(B, N_HISTORY, N_NODES, C_LAT, device=device)
                z = torch.randn(B, N_NODES, C_LAT, device=device)
                x = torch.randn(B, n_cells, dl.N_FEATURES, device=device)
                torch.cuda.reset_peak_memory_stats()
                try:
                    def step():
                        with autocast(bf16):
                            model(hist)
                    def dec():
                        with autocast(bf16):
                            ae.decode(z)
                    def enc():
                        with autocast(bf16):
                            ae.encode(x)
                    t_step, t_dec, t_enc = timed(step), timed(dec), timed(enc)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); print(f"  {precision} B={B}: out of memory"); continue
                mem = torch.cuda.max_memory_allocated() / 1e9
                rows.append([precision, B, t_step / B, t_dec / B, t_enc / B, (t_step + t_dec) / B, mem])
                print(f"  {precision} B={B}: per sample  step {t_step / B * 1e3:7.1f} ms | decode {t_dec / B * 1e3:7.1f} ms | "
                      f"encode {t_enc / B * 1e3:7.1f} ms | step+decode {(t_step + t_dec) / B * 1e3:7.1f} ms | peak {mem:.1f} GB", flush=True)
                del hist, z, x
                torch.cuda.empty_cache()
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "speed_test.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["precision", "batch", "step_s", "decode_s", "encode_s", "step_plus_decode_s", "peak_mem_gb"])
        w.writerows(rows)
    best = {p: min((r for r in rows if r[0] == p), key=lambda r: r[5]) for p in ("fp32", "bf16") if any(r[0] == p for r in rows)}
    print(f"\nGPU: {torch.cuda.get_device_name(device)} | forecaster {ck['arch']} N{N_HISTORY} dt {DT} | {n_cells} cells")
    for p, r in best.items():
        n30 = math.ceil(30 / DT)
        print(f"{p} (best batch {r[1]}): one {DT} s step with decoded fields {r[5]:.3f} s "
              f"({r[5] / DT:.3f} s per simulated second); 30 s forecast = {N_HISTORY} encodes + {n30} steps + 1 decode "
              f"= {N_HISTORY * r[4] + n30 * r[2] + r[3]:.2f} s, every step decoded = {N_HISTORY * r[4] + n30 * r[5]:.2f} s")
    print("Paper (MI250X): Graph-FM 1.67 s per 1 s step, Graph-EFM 2.46 s per member; Vlasiator ~4-5 min per simulated second on 100 CPUs")
    print(out)

def _lock_holder(lock):
    """PID of a live process holding the training lock of this TAG, else None."""
    try:
        pid = int(open(lock).read().split()[0])
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError, IndexError):
        return None


if __name__ == "__main__":
    if _args.speed_test:
        speed_test()
        raise SystemExit
    # Training lock: two queues must never train the same TAG at the same time (same checkpoint files).
    LOCK = os.path.join(OUT_DIR, "training.lock")
    if RUN_TRAINING:
        holder = _lock_holder(LOCK)
        if holder is not None and holder != os.getpid():
            print(f"{TAG} is being trained by process {holder}; this run exits.")
            raise SystemExit
        with open(LOCK, "w") as fh:
            fh.write(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        import atexit
        atexit.register(lambda: os.path.exists(LOCK) and _lock_holder(LOCK) == os.getpid() and os.remove(LOCK))
    print("Loading latents...")
    store = LatentStore(on_gpu=DATA_ON_GPU)
    if RUN_TRAINING:
        train_model(store)
    plot_training_curves()

    if RUN_EVALUATION:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if ENSEMBLE:
            members = []
            for t in ENSEMBLE:
                ckm = torch.load(os.path.join(dl.OUTPUT_DIR, f"forecaster_{t}", "checkpoint_best.pth"), map_location=device)
                if ckm["config"].get("DT", 1) != DT or ckm["config"]["LATENT_TAG"] != LATENT_TAG:
                    raise ValueError(f"{t}: ensemble members need the same DT and latents")
                mm = build_model(ckm["arch"], store.dstd)
                mm.load_state_dict(ckm["model"]); mm.eval()
                mm.n_hist = ckm["config"]["N_HISTORY"]
                if mm.n_hist > N_HISTORY:
                    raise ValueError(f"{t} needs --history >= {mm.n_hist}")
                members.append(mm)
                print(f"Ensemble member {t}: epoch {ckm['epoch']}, val loss {ckm['val_loss']:.4f}")
            model = EnsembleForecaster(members).eval()
        else:
            ck = torch.load(BEST_CKPT, map_location=device)
            model = build_model(ck["arch"], store.dstd)
            model.load_state_dict(ck["model"]); model.eval()
            print(f"\nLoaded best checkpoint: epoch {ck['epoch']}, val loss {ck['val_loss']:.4f}")
        shared = prepare_evaluation(store)
        for protocol in EVAL_PROTOCOL_LIST:
            ev = evaluate_model(model, store, shared, protocol)
            plot_evaluation(model, ev)
