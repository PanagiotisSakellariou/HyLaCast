# ==================================================================================================
# SPACE WEATHER PROJECT - PROBABILISTIC LATENT FORECASTER (HyLaCast ensemble)
# ==================================================================================================
#
# The deterministic hybrid forecaster (forecaster.py, ARCH = "hybrid") with random noise injected
# into both branches. Every noise draw gives one ensemble member:
#
#   z_{t+dt} = z_t + sigma_dz * F_theta(z_{t-7dt..t}, eps),   eps ~ smooth Gaussian noise field
#
#   eps : NOISE_DIM channels sampled on a grid NOISE_COARSE times coarser than the 84 x 126 tokens and
#         interpolated (spatially coherent perturbations); a new eps is drawn at every step
#   it enters the conv U-Net after its input layer and the Graph-FM processor after its node encoder,
#   through layers initialized with a small scale (the model starts almost deterministic)
#
# Training: fair CRPS of M_TRAIN members per window, in latent dZ-std units, over the rollout (same
# curriculum as the deterministic forecaster). The autoencoder is frozen (its latents are the data).
#
# Validation (every epoch), as in prob_model_training_crps_cal_v3.py of the GW project, on the
# DECODED fields (standard units), 20 forecasts from the validation period, lead times 3 and 15 s:
#   CRPS, ensemble-mean RMSE, spread-skill ratio, PIT -> coverage at credible levels 50/70/90/95 %,
#   calibration error (mean over fields and worst field), PIT bias, sharpness (ensemble spread).
#   Every metric twice: plain decoding and with the autoencoder's reconstruction error added as noise
#   ("+recon"), since the latent ensemble cannot represent what the autoencoder loses.
#   Checkpoints: best CRPS, best calibration (fallback), best CRPS among calibrated epochs
#   (mean calibration error <= CALIB_THRESHOLD and worst field <= FIELD_CALIB_THRESHOLD).
#
# Test evaluation: the two protocols of forecaster.py ("paper": starts every 1 s, lead times up to
# 30 s, as Holmberg et al. 2026; "long": starts every 5 s, up to 60 s), per field and lead time:
#   ensemble-mean RMSE (physical units), CRPS (physical), spread, spread-skill ratio (bias-corrected,
#   as in Holmberg et al.), rank histograms; plain and +recon.
#
# Command line examples:
#   python prob_forecaster.py --gpu 0 --benchmark 6                       (memory + time per step)
#   python prob_forecaster.py --gpu 0 --epochs 150 --steps-per-epoch 500
#   python prob_forecaster.py --gpu 0 --epochs 150 --steps-per-epoch 500 --skip-training   (evaluation only)
#
# Outputs: outputs/probforecaster_<TAG>/  checkpoints, training_log.csv, training_curves.png, config.json,
#          test[_paper]_prob_metrics.json, test[_paper]_prob_vs_horizon.csv, rank histograms, figures
# ==================================================================================================

import os
import sys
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


# ==================================================================================================
# 1. SETTINGS
# ==================================================================================================

GPU_INDEX = 0                        # <---- GPU to use
RUN_TRAINING = True
RUN_EVALUATION = True

LATENT_TAG = "HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physramp_seed1"   # <---- latents of the frozen autoencoder
N_HISTORY = 8
DT = 3
NOISE_DIM = 16                       # channels of the noise field
NOISE_COARSE = 4                     # noise sampled on a 4x coarser grid (21 x 32) and interpolated
NOISE_INIT_STD = 1e-3                # initial weights of the noise layers (almost deterministic start)
INIT_FROM = None                     # <---- deterministic forecaster TAG to start from (None = from scratch)

M_TRAIN = 2                          # <---- members per window in training (fair CRPS)
M_VAL = 8                            # members in validation
M_TEST = 5                           # <---- members in the test evaluation (Graph-EFM: 5)

EPOCHS = 150                         # <---- number of epochs
STEPS_PER_EPOCH = 500
BATCH_SIZE = 2
LR = 1e-3
MIN_LR_FACTOR = 0.01
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0
ROLLOUT_SCHEDULE = [(0.0, 1), (0.25, 2), (0.5, 4)]
DATA_ON_GPU = False                  # latents in pinned RAM (leaves GPU memory for other jobs)

VAL_STARTS = list(range(720, 725))   # first forecast second; 4 runs x 5 = 20 forecasts
VAL_STEPS = 5                        # 15 s rollout
VAL_EVAL_STEPS = [1, 5]              # lead times 3 and 15 s are decoded
VAL_PIT_CELLS = 20000                # random cells per snapshot for PIT / coverage
CREDIBLE_LEVELS = [0.5, 0.7, 0.9, 0.95]
CALIB_THRESHOLD = 0.04               # as in the GW project
FIELD_CALIB_THRESHOLD = 0.05

EVAL_PROTOCOLS = {"long": (5, 60), "paper": (1, 30), "spacecast": (1, 30)}
# "spacecast": the test windows of the SpaceCast code: last known state t_last = 741 ... 769, all 30 s of leads     # (start every, max lead) [s]
DECODE_CHUNK = 2

_p = argparse.ArgumentParser()
_p.add_argument("--gpu", type=int)
_p.add_argument("--latent-tag", help="latents of the frozen autoencoder (folder latents/<TAG>)")
_p.add_argument("--conv-tf-layers", type=int, help="Transformer layers in the conv U-Net bottleneck (as forecaster.py)")
_p.add_argument("--conv-tf-ffn-mult", type=int, help="feed-forward width of those layers (x CONV_WIDTH)")
_p.add_argument("--seed", type=int, help="seed of the initialization, data order and noise (also added to the TAG)")
_p.add_argument("--epochs", type=int)
_p.add_argument("--steps-per-epoch", type=int)
_p.add_argument("--batch-size", type=int)
_p.add_argument("--members-train", type=int)
_p.add_argument("--members-test", type=int)
_p.add_argument("--max-rollout", type=int)
_p.add_argument("--init-from", help="deterministic forecaster TAG (folder forecaster_<TAG>) to start from")
_p.add_argument("--tag-suffix", default="")
_p.add_argument("--skip-training", action="store_true")
_p.add_argument("--no-eval", action="store_true")
_p.add_argument("--protocols", nargs="+", choices=["long", "paper", "spacecast"])
_p.add_argument("--data-on-gpu", action="store_true")
_p.add_argument("--benchmark", type=int, help="only time this many steps per rollout length, then exit")
_p.add_argument("--save-ranks", action="store_true", help="also save the rank histogram of every single forecast (npz)")
_p.add_argument("--eval-suffix", default="", help="appended to the names of the test output files (e.g. _M10)")
_args = _p.parse_args()
GPU_INDEX = GPU_INDEX if _args.gpu is None else _args.gpu
LATENT_TAG = _args.latent_tag or LATENT_TAG
CONV_TF_LAYERS = _args.conv_tf_layers or 0
CONV_TF_FFN_MULT = _args.conv_tf_ffn_mult or 4
SEED = _args.seed                    # None = not seeded (all runs before 2026-11-29)
EPOCHS = _args.epochs or EPOCHS
STEPS_PER_EPOCH = _args.steps_per_epoch or STEPS_PER_EPOCH
BATCH_SIZE = _args.batch_size or BATCH_SIZE
M_TRAIN = _args.members_train or M_TRAIN
M_TEST = _args.members_test or M_TEST
INIT_FROM = _args.init_from or INIT_FROM
DATA_ON_GPU = DATA_ON_GPU or _args.data_on_gpu
if _args.max_rollout:
    ROLLOUT_SCHEDULE = [(f, min(k, _args.max_rollout)) for f, k in ROLLOUT_SCHEDULE]
K_MAX = max(k for _, k in ROLLOUT_SCHEDULE)
RUN_TRAINING = RUN_TRAINING and not _args.skip_training
RUN_EVALUATION = RUN_EVALUATION and not _args.no_eval
PROTOCOLS = _args.protocols or ["long", "paper"]

TAG = f"hybrid_N{N_HISTORY}_dt{DT}_M{M_TRAIN}_K{K_MAX}_e{EPOCHS}" + ("_warm" if INIT_FROM else "")
if CONV_TF_LAYERS:
    TAG += f"_ctf{CONV_TF_LAYERS}x{CONV_TF_FFN_MULT}"
if SEED is not None:
    TAG += f"_seed{SEED}"
if _args.tag_suffix:
    TAG += f"_{_args.tag_suffix}"
OUT_DIR = os.path.join(dl.OUTPUT_DIR, f"probforecaster_{TAG}")
LAST_CKPT = os.path.join(OUT_DIR, "checkpoint_last.pth")
BEST_CKPT = os.path.join(OUT_DIR, "checkpoint_best_calibrated.pth")
BEST_CRPS_CKPT = os.path.join(OUT_DIR, "checkpoint_best_crps.pth")
BEST_CAL_CKPT = os.path.join(OUT_DIR, "checkpoint_best_calibration.pth")
LOG_CSV = os.path.join(OUT_DIR, "training_log.csv")
CONFIG = {k: v for k, v in globals().items()
          if k.isupper() and isinstance(v, (int, float, str, bool, list, tuple, dict, type(None)))}


# ==================================================================================================
# 2. SETUP AND DATA
# ==================================================================================================

def import_forecaster_module():
    """Model classes, latent store and decoder of forecaster.py, imported with this run's settings."""
    argv = sys.argv
    sys.argv = ["forecaster.py", "--gpu", str(GPU_INDEX), "--arch", "hybrid", "--history", str(N_HISTORY),
                "--dt", str(DT), "--latent-tag", LATENT_TAG, "--tag-suffix", "prob_import_tmp"]
    if CONV_TF_LAYERS:
        sys.argv += ["--conv-tf-layers", str(CONV_TF_LAYERS), "--conv-tf-ffn-mult", str(CONV_TF_FFN_MULT)]
    import forecaster as fc
    sys.argv = argv
    try:
        os.rmdir(fc.OUT_DIR)
    except OSError:
        pass
    return fc


os.makedirs(OUT_DIR, exist_ok=True)
fc = import_forecaster_module()
device = fc.device
print(f"Device: {device} | TAG = {TAG}")
LOG_MASK_T = torch.as_tensor(dl.LOG_MASK, device=device)
LATENT_META = json.load(open(os.path.join(dl.DATA_ROOT, "latents", LATENT_TAG, "metadata.json")))
# per-field reconstruction error of the autoencoder on the validation split (standard units)
RECON_SIGMA = torch.tensor(LATENT_META["reconstruction_rmse_std_units"]["val"], device=device)


# ==================================================================================================
# 3. MODEL
# ==================================================================================================

class ProbHybridForecaster(nn.Module):
    """HybridForecaster of forecaster.py with a noise field added in both branches."""

    def __init__(self, dstd):
        super().__init__()
        self.base = fc.HybridForecaster(dstd)
        self.h, self.w = fc.H_TOK, fc.W_TOK
        self.noise_conv = nn.Conv2d(NOISE_DIM, fc.CONV_WIDTH, 1)
        self.noise_graph = nn.Linear(NOISE_DIM, fc.GRAPHFM_WIDTH)
        for m in (self.noise_conv, self.noise_graph):
            nn.init.normal_(m.weight, std=NOISE_INIT_STD)
            nn.init.zeros_(m.bias)

    def sample_noise(self, B):
        hc, wc = math.ceil(self.h / NOISE_COARSE), math.ceil(self.w / NOISE_COARSE)
        e = torch.randn(B, NOISE_DIM, hc, wc, device=device)
        e = F.interpolate(e, size=(self.h, self.w), mode="bilinear", align_corners=False)
        return e / e.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)            # unit variance per channel

    def forward(self, hist, eps):
        """hist (B, N, S, C) normalized latents, eps (B, NOISE_DIM, h, w) -> dZ in dZ-std units (B, S, C)."""
        conv, g = self.base.conv, self.base.graph
        B, N, S, C = hist.shape
        x = conv.features(hist).reshape(B, N, self.h, self.w, 2 * C).permute(0, 1, 4, 2, 3).reshape(B, -1, self.h, self.w)
        e = conv.e1(conv.inp(x) + self.noise_conv(eps.to(x.dtype)))
        m = conv.mid(conv.down(e))
        if getattr(conv, "mid_tf", None) is not None:        # Transformer layers in the U-Net bottleneck (as forecaster.py)
            Bm, Cm, Hm, Wm = m.shape
            t = m.flatten(2).transpose(1, 2) + conv.mid_pos
            for layer in conv.mid_tf:
                t = layer(t)
            m = (t - conv.mid_pos).transpose(1, 2).reshape(Bm, Cm, Hm, Wm)
        u = conv.up(F.interpolate(m, size=(self.h, self.w), mode="nearest"))
        y_conv = conv.out(conv.d1(torch.cat([u, e], dim=1))).permute(0, 2, 3, 1).reshape(B, S, C)

        xg = torch.cat([hist[:, -1], hist[:, -2 if N > 1 else -1], g.pos[None].expand(B, -1, -1).to(hist.dtype)], dim=-1)
        h = g.node_enc(xg) + self.noise_graph(eps.flatten(2).transpose(1, 2).to(xg.dtype))   # tokens row-major (z, x)
        ee = g.edge_enc(g.edge_feat)[None]
        for layer in g.layers:
            if self.training:
                h, ee = torch.utils.checkpoint.checkpoint(layer, h, h, ee, g.edge_index, g.counts, use_reentrant=False)
            else:
                h, ee = layer(h, h, ee, g.edge_index, g.counts)
        return y_conv + g.head(h)


def build_model(dstd):
    model = ProbHybridForecaster(dstd).to(device)
    if INIT_FROM:
        ck = torch.load(os.path.join(dl.OUTPUT_DIR, f"forecaster_{INIT_FROM}", "checkpoint_best.pth"), map_location=device)
        model.base.load_state_dict(ck["model"])
        print(f"Deterministic part initialized from {INIT_FROM} (epoch {ck['epoch']})")
    return model


# ==================================================================================================
# 4. HELPERS
# ==================================================================================================

def rollout_length(epoch):
    k = ROLLOUT_SCHEDULE[0][1]
    for frac, kk in ROLLOUT_SCHEDULE:
        if epoch > frac * EPOCHS:
            k = kk
    return k


def rollout_ensemble(model, hist, k, dstd, M, bf16=True):
    """M members per history, new noise at every step: (B, M, k, S, C) normalized latents."""
    B = hist.shape[0]
    h = hist.repeat_interleave(M, dim=0)
    preds = []
    for _ in range(k):
        eps = model.sample_noise(h.shape[0])
        with fc.autocast(bf16):
            dz = model(h, eps)
        z = h[:, -1] + dz.float() * dstd
        preds.append(z)
        h = torch.cat([h[:, 1:], z[:, None]], dim=1)
    return torch.stack(preds, dim=1).view(B, M, k, *preds[0].shape[1:])


def fair_crps(ens, y):
    """Fair CRPS estimator. ens (B, M, ...), y (B, ...) -> mean over everything.
    E|X - y| - sum_{i != j} |x_i - x_j| / (2 M (M - 1)), computed with sorted members."""
    M = ens.shape[1]
    t1 = (ens - y[:, None]).abs().mean(dim=1)
    s, _ = torch.sort(ens, dim=1)
    w = (2 * torch.arange(M, device=ens.device, dtype=ens.dtype) - M + 1).view(1, M, *([1] * (ens.dim() - 2)))
    t2 = (s * w).sum(dim=1) / (M * (M - 1))
    return (t1 - t2).mean()


def crps_per_element(ens, y):
    """Fair CRPS per element: ens (M, ...), y (...) -> (...)."""
    M = ens.shape[0]
    t1 = (ens - y[None]).abs().mean(dim=0)
    s, _ = torch.sort(ens, dim=0)
    w = (2 * torch.arange(M, device=ens.device, dtype=ens.dtype) - M + 1).view(M, *([1] * (ens.dim() - 1)))
    return t1 - (s * w).sum(dim=0) / (M * (M - 1))


def make_scheduler(optimizer, total_steps):
    def factor(step):
        if step < WARMUP_STEPS:
            return (step + 1) / WARMUP_STEPS
        progress = min(1.0, (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS))
        return MIN_LR_FACTOR + (1 - MIN_LR_FACTOR) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def clamp_log(x_norm):
    return torch.where(LOG_MASK_T, x_norm.clamp(-30, 30), x_norm)


@torch.no_grad()
def decode_members(ae, z_members, store):
    """z_members (M, S, C) normalized latents -> (M, cells, 12) normalized fields."""
    out = []
    for c in range(0, z_members.shape[0], DECODE_CHUNK):
        out.append(ae.decode(z_members[c:c + DECODE_CHUNK] * store.std + store.mean).float())
    return torch.cat(out)


def add_recon_noise(x_norm):
    """Reconstruction error of the autoencoder as independent Gaussian noise per cell and field."""
    return x_norm + torch.randn_like(x_norm) * RECON_SIGMA


# ==================================================================================================
# 5. VALIDATION (decoded fields, standard units)
# ==================================================================================================

@torch.no_grad()
def validate(model, store, ae, val_truth):
    """Returns dict of metrics (per variant 'plain' and 'recon') averaged over the validation forecasts."""
    model.eval()
    rng = torch.Generator(device="cpu").manual_seed(0)
    n_cells = next(iter(val_truth.values())).shape[1]
    pit_idx = torch.randperm(n_cells, generator=rng)[:VAL_PIT_CELLS].to(device)
    acc = {v: {"crps": [], "mse": [], "var": [], "pit": []} for v in ("plain", "recon")}
    for ri, r in enumerate(dl.RUN_IDS):
        for t0 in VAL_STARTS:
            w = store.sequence(ri, t0 - 1, VAL_STEPS)[None]
            ens = rollout_ensemble(model, w[:, :N_HISTORY], VAL_STEPS, store.dstd, M_VAL, bf16=False)[0]   # (M, k, S, C)
            for j in VAL_EVAL_STEPS:
                t = t0 - 1 + j * DT
                y = val_truth[(r, t)]
                x = decode_members(ae, ens[:, j - 1], store)                                     # (M, cells, 12)
                for v, xx in (("plain", clamp_log(x)), ("recon", clamp_log(add_recon_noise(x)))):
                    acc[v]["crps"].append(crps_per_element(xx, y).mean(dim=0))                   # (12,)
                    acc[v]["mse"].append(((xx.mean(dim=0) - y) ** 2).mean(dim=0))
                    acc[v]["var"].append(xx.var(dim=0, unbiased=True).mean(dim=0))
                    # randomized PIT (uniform for a calibrated ensemble whatever the number of members):
                    # (number of members below the truth + U(0,1)) / (M + 1)
                    below = (xx[:, pit_idx] < y[pit_idx][None]).float().sum(dim=0)
                    acc[v]["pit"].append((below + torch.rand_like(below)) / (xx.shape[0] + 1))       # (cells, 12)
    model.train()
    out = {}
    for v, a in acc.items():
        crps = torch.stack(a["crps"]).mean(dim=0)
        mse = torch.stack(a["mse"]).mean(dim=0)
        var = torch.stack(a["var"]).mean(dim=0)
        ssr = math.sqrt((M_VAL + 1) / M_VAL) * var.sqrt() / mse.sqrt()
        pit = torch.cat(a["pit"]).cpu().numpy()                                                   # (N, 12)
        cal = []
        for f in range(pit.shape[1]):
            cov = [((pit[:, f] >= (1 - cl) / 2) & (pit[:, f] <= 1 - (1 - cl) / 2)).mean() for cl in CREDIBLE_LEVELS]
            cal.append(np.abs(np.array(cov) - np.array(CREDIBLE_LEVELS)).mean())
        out[v] = {"crps": float(crps.mean()), "crps_field": crps.cpu().numpy(), "rmse": float(mse.mean().sqrt()),
                  "ssr": float(ssr.mean()), "ssr_field": ssr.cpu().numpy(), "sharpness": float(var.sqrt().mean()),
                  "calib_err": float(np.mean(cal)), "calib_err_max": float(np.max(cal)),
                  "pit_bias": float(abs(pit.mean() - 0.5))}
    return out


def load_val_truth(normalizer):
    """Normalized true fields at the validated lead times (GPU)."""
    truth = {}
    for r in dl.RUN_IDS:
        for t0 in VAL_STARTS:
            for j in VAL_EVAL_STEPS:
                t = t0 - 1 + j * DT
                if (r, t) not in truth:
                    truth[(r, t)] = normalizer(torch.from_numpy(dl.read_cached_snapshot(r, t)).to(device))
    return truth


# ==================================================================================================
# 6. TRAINING FUNCTION
# ==================================================================================================

def training_step(model, opt, sched, store, starts, rng, k):
    sel = [starts[i] for i in rng.integers(len(starts), size=BATCH_SIZE)]
    w = torch.stack([store.sequence(ri, t_last, k) for ri, t_last in sel])            # (B, N + k, S, C)
    hist, target = w[:, :N_HISTORY], w[:, N_HISTORY:]
    ens = rollout_ensemble(model, hist, k, store.dstd, M_TRAIN)                        # (B, M, k, S, C)
    loss = fair_crps(ens / store.dstd, target / store.dstd)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step(); sched.step()
    with torch.no_grad():
        spread = ens.std(dim=1).div(store.dstd).mean()
    return loss.item(), spread.item()


def benchmark(n_steps):
    store = fc.LatentStore(on_gpu=DATA_ON_GPU)
    model = build_model(store.dstd)
    print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sched = make_scheduler(opt, 10 ** 6)
    starts = fc.train_starts(K_MAX)
    rng = np.random.default_rng(0)
    rows = []
    for k in sorted({kk for _, kk in ROLLOUT_SCHEDULE}):
        torch.cuda.reset_peak_memory_stats(); times = []
        for _ in range(n_steps):
            torch.cuda.synchronize(); t0 = time.time()
            training_step(model, opt, sched, store, starts, rng, k)
            torch.cuda.synchronize(); times.append(time.time() - t0)
        t = float(np.median(times[1:])); mem = torch.cuda.max_memory_allocated() / 1e9
        rows.append((k, t)); print(f"  K={k}: {t:.2f} s per step, peak memory {mem:.1f} GB", flush=True)
    per_k = dict(rows)
    total = sum(per_k[rollout_length(e)] * STEPS_PER_EPOCH for e in range(1, EPOCHS + 1))
    print(f"Estimated training time ({EPOCHS} x {STEPS_PER_EPOCH} steps): {total / 3600:.1f} h + validation")


def train_model(store, ae, normalizer):
    if os.path.exists(LAST_CKPT):
        done = torch.load(LAST_CKPT, map_location="cpu")["epoch"]
        if done >= EPOCHS:
            print(f"\nTraining already finished ({done}/{EPOCHS} epochs), skipping.")
            return
    with open(os.path.join(OUT_DIR, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    if SEED is not None:                 # initialization, data order and noise
        torch.manual_seed(SEED)
        print(f"Seed: {SEED}")
    model = build_model(store.dstd)
    print(f"\nProbabilistic hybrid forecaster: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, "
          f"{M_TRAIN} members per window")
    starts = fc.train_starts(K_MAX)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    sched = make_scheduler(opt, EPOCHS * STEPS_PER_EPOCH)
    val_truth = load_val_truth(normalizer)

    start_epoch, rng_state = 1, None
    best = {"crps": float("inf"), "calib": float("inf"), "crps_cal": float("inf")}
    if os.path.exists(LAST_CKPT):
        ck = torch.load(LAST_CKPT, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        if ck.get("pit") != "randomized":      # calibration was measured with the plain PIT before: restart its records
            best["calib"], best["crps_cal"] = float("inf"), float("inf")
        rng_state = ck.get("rng")
        print(f"Resumed from epoch {ck['epoch']} (best {best})")
    elif os.path.exists(LOG_CSV):
        os.remove(LOG_CSV)
    if not os.path.exists(LOG_CSV):
        with open(LOG_CSV, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "rollout_k", "train_crps", "train_spread", "epoch_min"]
                                   + [f"val_{v}_{m}" for v in ("plain", "recon")
                                      for m in ("crps", "rmse", "ssr", "sharpness", "calib_err", "calib_err_max", "pit_bias")]
                                   + [f"val_recon_ssr_{f}" for f in dl.FEATURES])

    rng = np.random.default_rng(1234 + start_epoch if SEED is None else SEED)
    if SEED is not None and start_epoch > 1 and rng_state is not None:   # same random streams after a restart
        torch.set_rng_state(rng_state["torch"].cpu()); torch.cuda.set_rng_state(rng_state["cuda"].cpu(), device)
        rng.bit_generator.state = json.loads(rng_state["numpy"])
    for epoch in range(start_epoch, EPOCHS + 1):
        t_ep = time.time()
        k = rollout_length(epoch)
        model.train()
        tot, spr, n = 0.0, 0.0, 0
        bar = tqdm(range(STEPS_PER_EPOCH), desc=f"Epoch {epoch}/{EPOCHS} (K={k})", dynamic_ncols=True, mininterval=10)
        for _ in bar:
            l, s = training_step(model, opt, sched, store, starts, rng, k)
            tot += l; spr += s; n += 1
            bar.set_postfix(crps=f"{tot / n:.4f}", spread=f"{spr / n:.4f}")

        val = validate(model, store, ae, val_truth)
        vr = val["recon"]
        minutes = (time.time() - t_ep) / 60
        is_cal = vr["calib_err"] <= CALIB_THRESHOLD and vr["calib_err_max"] <= FIELD_CALIB_THRESHOLD
        print(f"Epoch {epoch}/{EPOCHS}  K={k}  train CRPS {tot / n:.4f} spread {spr / n:.4f} | val CRPS "
              f"{val['plain']['crps']:.4f} (+recon {vr['crps']:.4f})  SSR {val['plain']['ssr']:.2f} (+recon {vr['ssr']:.2f})  "
              f"calib err {vr['calib_err']:.3f} (worst {vr['calib_err_max']:.3f})  PIT bias {vr['pit_bias']:.3f}  "
              f"{'calibrated' if is_cal else ''}  {minutes:.1f} min", flush=True)
        with open(LOG_CSV, "a", newline="") as f:
            csv.writer(f).writerow([epoch, sched.get_last_lr()[0], k, tot / n, spr / n, minutes]
                                   + [val[v][m] for v in ("plain", "recon")
                                      for m in ("crps", "rmse", "ssr", "sharpness", "calib_err", "calib_err_max", "pit_bias")]
                                   + list(vr["ssr_field"]))
        state = {"model": model.state_dict(), "epoch": epoch, "val": {v: {m: x for m, x in d.items() if not isinstance(x, np.ndarray)}
                                                                   for v, d in val.items()}, "config": CONFIG}
        if vr["crps"] < best["crps"]:
            best["crps"] = vr["crps"]; torch.save(state, BEST_CRPS_CKPT); print("  new best CRPS")
        if vr["calib_err"] < best["calib"]:
            best["calib"] = vr["calib_err"]; torch.save(state, BEST_CAL_CKPT); print("  new best calibration (fallback)")
        if is_cal and vr["crps"] < best["crps_cal"]:
            best["crps_cal"] = vr["crps"]; torch.save(state, BEST_CKPT); print(f"  new best calibrated CRPS -> {BEST_CKPT}")
        torch.save({**state, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "best": best,
                    "pit": "randomized",
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device),
                            "numpy": json.dumps(rng.bit_generator.state)}}, LAST_CKPT)


# ==================================================================================================
# 7. TRAINING PLOTS
# ==================================================================================================

def plot_training_curves():
    if not os.path.exists(LOG_CSV):
        print("No training log, no training plots.")
        return
    L = np.atleast_1d(np.genfromtxt(LOG_CSV, delimiter=",", names=True))
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    ax[0].semilogy(L["epoch"], L["train_crps"], label="train CRPS (latent)")
    ax[0].set_title(TAG, fontsize=8)
    for v, ls in (("plain", "-"), ("recon", "--")):
        ax[1].plot(L["epoch"], L[f"val_{v}_crps"], ls, label=f"val CRPS ({v})")
        ax[2].plot(L["epoch"], L[f"val_{v}_ssr"], ls, label=f"val SSR ({v})")
        ax[3].plot(L["epoch"], L[f"val_{v}_calib_err"], ls, label=f"calib. error ({v})")
    ax[2].axhline(1, color="k", lw=0.8)
    ax[3].axhline(CALIB_THRESHOLD, color="k", ls=":", label="threshold")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=100); plt.close()
    print(f"Training plots: {os.path.join(OUT_DIR, 'training_curves.png')}")


# ==================================================================================================
# 8. TEST EVALUATION (every field, both protocols)
# ==================================================================================================

def select_checkpoint():
    for path, name in ((BEST_CKPT, "best calibrated CRPS"), (BEST_CRPS_CKPT, "best CRPS"), (LAST_CKPT, "last")):
        if os.path.exists(path):
            return path, name
    raise FileNotFoundError("no checkpoint, train first")


@torch.no_grad()
def evaluate(model, store, ae, normalizer, protocol, ck_name):
    every, max_lead = EVAL_PROTOCOLS[protocol]
    n_steps = max_lead // DT
    nF = dl.N_FEATURES
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
    acc = {v: {"se": z(n_steps, nF), "se_std": z(n_steps, nF), "crps": z(n_steps, nF), "crps_std": z(n_steps, nF),
               "var": z(n_steps, nF), "rank": z(n_steps, nF, M_TEST + 1), "n": z(n_steps)} for v in ("plain", "recon")}
    a, b = dl.TIME_SPLIT["test"]
    per_fc = {"run": [], "t_last": [], "plain": [], "recon": []}          # --save-ranks: one histogram per forecast
    for ri, r in enumerate(dl.RUN_IDS):
        truth_phys = torch.from_numpy(dl.read_cached_window(r, a, b))                       # (61, cells, 12) CPU
        t_lasts = list(range(a + 1, a + 30)) if protocol == "spacecast" else list(range(a - 1, b - 1 - DT, every))
        for t_last in tqdm(t_lasts, desc=f"{protocol} run {r}", dynamic_ncols=True, mininterval=10):
            k = min(n_steps, (b - 1 - t_last) // DT)
            if k < 1:
                continue
            w = store.sequence(ri, t_last, k)[None]
            ens = rollout_ensemble(model, w[:, :N_HISTORY], k, store.dstd, M_TEST, bf16=False)[0]       # (M, k, S, C)
            fr = {v: z(n_steps, nF, M_TEST + 1) for v in ("plain", "recon")}
            for j in range(k):
                t = t_last + (j + 1) * DT
                y_phys = truth_phys[t - a].to(device)
                y = normalizer(y_phys)
                x = decode_members(ae, ens[:, j], store)
                for v, xx in (("plain", clamp_log(x)), ("recon", clamp_log(add_recon_noise(x)))):
                    xp = normalizer.inverse(xx)
                    A = acc[v]
                    A["se"][j] += ((xp.mean(0) - y_phys) ** 2).sum(0).double()
                    A["se_std"][j] += ((xx.mean(0) - y) ** 2).sum(0).double()
                    A["crps"][j] += crps_per_element(xp, y_phys).sum(0).double()
                    A["crps_std"][j] += crps_per_element(xx, y).sum(0).double()
                    A["var"][j] += xp.var(0, unbiased=True).sum(0).double()
                    rank = (xx < y[None]).sum(0)                                                          # (cells, 12)
                    oh = F.one_hot(rank, M_TEST + 1).sum(0).double()
                    A["rank"][j] += oh
                    fr[v][j] += oh
                    A["n"][j] += y.shape[0]
            if _args.save_ranks:
                per_fc["run"].append(r); per_fc["t_last"].append(t_last)
                for v in ("plain", "recon"):
                    per_fc[v].append(fr[v].cpu().numpy().astype(np.float32))
    leads = (np.arange(n_steps) + 1) * DT
    res = {"tag": TAG, "checkpoint": ck_name, "protocol": protocol, "members": M_TEST, "leads": leads.tolist(), "variants": {}}
    rows = []
    for v, A in acc.items():
        n = A["n"].clamp_min(1)[:, None]
        rmse = (A["se"] / n).sqrt(); crps = A["crps"] / n; spread = (A["var"] / n).sqrt()
        ssr = math.sqrt((M_TEST + 1) / M_TEST) * spread / rmse
        rank = (A["rank"] / A["rank"].sum(-1, keepdim=True).clamp_min(1)).cpu().numpy()
        res["variants"][v] = {"mse_std": (A["se_std"] / n).mean(1).cpu().tolist(), "crps_std": (A["crps_std"] / n).mean(1).cpu().tolist(),
                              "rmse": {f: rmse[:, i].cpu().tolist() for i, f in enumerate(dl.FEATURES)},
                              "crps": {f: crps[:, i].cpu().tolist() for i, f in enumerate(dl.FEATURES)},
                              "spread": {f: spread[:, i].cpu().tolist() for i, f in enumerate(dl.FEATURES)},
                              "ssr": {f: ssr[:, i].cpu().tolist() for i, f in enumerate(dl.FEATURES)},
                              "rank_histogram": {f: rank[:, i].tolist() for i, f in enumerate(dl.FEATURES)}}
        for j, L in enumerate(leads):
            rows.append([v, int(L), res["variants"][v]["mse_std"][j], res["variants"][v]["crps_std"][j]]
                        + [rmse[j, i].item() for i in range(nF)] + [crps[j, i].item() for i in range(nF)]
                        + [ssr[j, i].item() for i in range(nF)])
    prefix = {"long": "test", "paper": "test_paper", "spacecast": "test_spacecast"}[protocol] + _args.eval_suffix
    json.dump(res, open(os.path.join(OUT_DIR, f"{prefix}_prob_metrics.json"), "w"), indent=1)
    if _args.save_ranks:
        np.savez_compressed(os.path.join(OUT_DIR, f"{prefix}_ranks_per_forecast.npz"), run=np.array(per_fc["run"]),
                            t_last=np.array(per_fc["t_last"]), leads=leads, features=np.array(dl.FEATURES),
                            plain=np.stack(per_fc["plain"]), recon=np.stack(per_fc["recon"]))
    with open(os.path.join(OUT_DIR, f"{prefix}_prob_vs_horizon.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["variant", "h", "ens_mse_std", "crps_std"] + [f"rmse_{x}" for x in dl.FEATURES]
                    + [f"crps_{x}" for x in dl.FEATURES] + [f"ssr_{x}" for x in dl.FEATURES])
        wr.writerows(rows)
    print(f"\nProtocol {protocol} ({ck_name}, {M_TEST} members): ensemble-mean MSE / CRPS (std units), SSR mean over fields")
    for v in ("plain", "recon"):
        for j, L in enumerate(leads):
            if L in (3, 15, 30, 45, 60):
                print(f"  {v:5s} h={L:2d} s: MSE {res['variants'][v]['mse_std'][j]:.4f}  CRPS {res['variants'][v]['crps_std'][j]:.4f}  "
                      f"SSR {np.mean([res['variants'][v]['ssr'][f][j] for f in dl.FEATURES]):.2f}")
    return res


# ==================================================================================================
# RUN: train -> training plots -> test evaluation
# ==================================================================================================

if __name__ == "__main__":
    if _args.benchmark:
        benchmark(_args.benchmark)
        raise SystemExit
    print("Loading latents...")
    store = fc.LatentStore(on_gpu=DATA_ON_GPU)
    ae, grid, normalizer = fc.load_decoder()
    for p in ae.parameters():
        p.requires_grad_(False)
    if RUN_TRAINING:
        train_model(store, ae, normalizer)
    plot_training_curves()
    if RUN_EVALUATION:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        path, name = select_checkpoint()
        ck = torch.load(path, map_location=device)
        model = build_model(store.dstd)
        model.load_state_dict(ck["model"]); model.eval()
        print(f"\nEvaluating {name} checkpoint (epoch {ck['epoch']})")
        for protocol in PROTOCOLS:
            evaluate(model, store, ae, normalizer, protocol, name)
