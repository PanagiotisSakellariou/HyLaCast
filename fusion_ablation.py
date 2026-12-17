# ==================================================================================================
# SPACE WEATHER PROJECT - FUSION ABLATION OF THE TRAINED HYBRID AUTOENCODER (no training)
# ==================================================================================================
#
# Uses the trained HybridAE and decodes the SAME fused latent state in different ways:
#   learned   : the learned per-field mix w_f (the model as used in the paper)
#   conv_only : w_f = 1 (convolutional decoder alone)
#   graph_only: w_f = 0 (graph decoder alone)
#   fixed_0.5 : w_f = 0.5 for every field
#   optimal   : per-field w_f that minimizes the validation MSE (closed form), applied to test
#
# For every split the per-field sums S_cc = sum (c-x)^2, S_gg = sum (g-x)^2, S_cg = sum (c-x)(g-x)
# are accumulated (standardized units), so the MSE of ANY mix w is
#   MSE(w) = [w^2 S_cc + (1-w)^2 S_gg + 2 w (1-w) S_cg] / N.
#
# Output: outputs/fusion_ablation/fusion_ablation.csv  (split, variant, field, w, mse_std)
# Usage : python -u fusion_ablation.py [--gpu 1] [autoencoder flags, e.g. --no-derive-pressure --phys-schedule ramp
#         --phys-max-factor 1.0 --tf-ffn-mult 2 --qk-norm --seed 1]  (output then in fusion_ablation_<TAG>/)
# ==================================================================================================

import sys, os, csv, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=1)
a, extra = ap.parse_known_args()        # extra = flags of the autoencoder, e.g. --tf-ffn-mult 2 --qk-norm --seed 1 ...
sys.argv = [sys.argv[0], "--gpu", str(a.gpu), "--arch", "hybrid", "--skip-training", "--no-eval"] + extra

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import reconstructor as rc
import data_loader as dl

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

model, ck = rc.load_best_model()
w_learned = model.mix().detach().cpu().double().numpy()
OUT = os.path.join(dl.OUTPUT_DIR, "fusion_ablation" + ("" if not extra else "_" + rc.TAG))
os.makedirs(OUT, exist_ok=True)


@torch.no_grad()
def accumulate(split):
    loader = DataLoader(dl.SnapshotDataset(dl.get_split(split)), batch_size=rc.BATCH_SIZE, shuffle=False,
                        num_workers=rc.NUM_WORKERS, pin_memory=True)
    nf = dl.N_FEATURES
    S = {k: torch.zeros(nf, dtype=torch.float64, device=rc.device) for k in ("cc", "gg", "cg")}
    n = 0
    for batch in tqdm(loader, desc=split, dynamic_ncols=True, mininterval=10):
        x = rc.normalizer(batch["x"].to(rc.device, non_blocking=True))
        xc, xg = model.decode_branches(model.encode(x))
        dc = (rc.clamp_log(xc.float()) - x).double()
        dg = (rc.clamp_log(xg.float()) - x).double()
        S["cc"] += (dc * dc).sum(dim=(0, 1))
        S["gg"] += (dg * dg).sum(dim=(0, 1))
        S["cg"] += (dc * dg).sum(dim=(0, 1))
        n += x.shape[0] * x.shape[1]
    return {k: v.cpu().numpy() for k, v in S.items()}, n


def mse(S, n, w):
    return (w ** 2 * S["cc"] + (1 - w) ** 2 * S["gg"] + 2 * w * (1 - w) * S["cg"]) / n


stats = {s: accumulate(s) for s in ("val", "test")}
Sv, nv = stats["val"]
w_opt = np.clip((Sv["gg"] - Sv["cg"]) / (Sv["cc"] + Sv["gg"] - 2 * Sv["cg"]), 0, 1)

variants = {"learned": w_learned, "conv_only": np.ones_like(w_learned), "graph_only": np.zeros_like(w_learned),
            "fixed_0.5": np.full_like(w_learned, 0.5), "optimal_val": w_opt}
rows = []
for split, (S, n) in stats.items():
    print(f"\n{split}: MSE (std units, mean over 12 fields)")
    for name, w in variants.items():
        m = mse(S, n, w)
        print(f"  {name:>11}: {m.mean():.5f}")
        rows += [[split, name, f, float(w[i]), float(m[i])] for i, f in enumerate(dl.FEATURES)]
        rows.append([split, name, "mean", "", float(m.mean())])
print("\nper-field w: learned " + " ".join(f"{f}={w_learned[i]:.2f}" for i, f in enumerate(dl.FEATURES)))
print("per-field w: optimal " + " ".join(f"{f}={w_opt[i]:.2f}" for i, f in enumerate(dl.FEATURES)))

with open(os.path.join(OUT, "fusion_ablation.csv"), "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["split", "variant", "field", "w_conv", "mse_std"])
    wr.writerows(rows)
print(f"\nSaved {os.path.join(OUT, 'fusion_ablation.csv')}")
