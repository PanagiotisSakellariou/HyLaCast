# ==================================================================================================
# SPACE WEATHER PROJECT - UNCERTAINTY OF THE ENSEMBLE CALIBRATION METRICS (no GPU)
# ==================================================================================================
#
# Input : <prob run>/test_paper_ranks_ranks_per_forecast.npz  (prob_forecaster.py --save-ranks --eval-suffix _ranks)
#         one rank histogram per forecast, lead time and field (counts over all cells).
# Cells inside one snapshot are strongly correlated, and forecasts started one second apart overlap,
# so the uncertainty is estimated from
#   (a) the spread between the four runs, and
#   (b) a block bootstrap over forecast starts: blocks of BLOCK consecutive starts within a run are
#       resampled with replacement (B_BOOT times), the histograms of the drawn forecasts are summed.
# Metrics (same definitions as the paper): coverage of the central 90 % interval, calibration error
# (mean |coverage - nominal| at 50/70/90/95 %), PIT bias.
#
# Output: outputs/calibration_uncertainty/calibration_uncertainty.csv  (+ copy in paper/figure_data)
# ==================================================================================================

import os, csv, shutil
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(ROOT, "outputs", "probforecaster_hybrid_N8_dt3_M2_K4_e150_ctf2x2_seed1_qkn_phys")   # final model (was ..._e150_v2)
NPZ = os.path.join(RUN_DIR, "test_paper_ranks_ranks_per_forecast.npz")
OUT = os.path.join(ROOT, "outputs", "calibration_uncertainty")
LEADS = (3, 15, 30)
CAL_LEVELS = [0.5, 0.7, 0.9, 0.95]
BLOCK, B_BOOT = 10, 2000
rng = np.random.default_rng(0)


def pit_cdf(h, u):
    h = h / h.sum(); m1 = len(h)
    return np.interp(u, np.arange(m1 + 1) / m1, np.r_[0, np.cumsum(h)])


def coverage(h, a):
    return pit_cdf(h, 0.5 + a / 2) - pit_cdf(h, 0.5 - a / 2)


def stats(h):
    h = np.asarray(h, float)
    cal = np.mean([abs(coverage(h, a) - a) for a in CAL_LEVELS])
    m1 = len(h); bias = abs(np.sum(h / h.sum() * (np.arange(m1) + 0.5) / m1) - 0.5)
    return coverage(h, 0.9), cal, bias


d = np.load(NPZ)
runs, leads, feats = d["run"], list(d["leads"]), [str(f) for f in d["features"]]
os.makedirs(OUT, exist_ok=True)
rows = []
for var in ("plain", "recon"):
    H = d[var]                                                     # (n_fc, n_steps, nF, M+1)
    blocks = [np.flatnonzero(runs == r)[i:i + BLOCK] for r in np.unique(runs)
              for i in range(0, int((runs == r).sum()), BLOCK)]
    for L in LEADS:
        j = leads.index(L)
        for fi, f in enumerate(feats):
            Hj = H[:, j, fi]
            valid = Hj.sum(-1) > 0
            full = stats(Hj[valid].sum(0))
            per_run = np.array([stats(Hj[(runs == r) & valid].sum(0)) for r in np.unique(runs)])
            boot = []
            for _ in range(B_BOOT):
                pick = np.concatenate([blocks[k] for k in rng.integers(len(blocks), size=len(blocks))])
                pick = pick[valid[pick]]
                boot.append(stats(Hj[pick].sum(0)))
            boot = np.array(boot)
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            rows.append([var, L, f, *full, *per_run.min(0), *per_run.max(0), *lo, *hi])

hdr = ["variant", "lead_s", "field", "cov90", "cal_err", "pit_bias",
       "cov90_run_min", "cal_err_run_min", "pit_bias_run_min", "cov90_run_max", "cal_err_run_max", "pit_bias_run_max",
       "cov90_ci_lo", "cal_err_ci_lo", "pit_bias_ci_lo", "cov90_ci_hi", "cal_err_ci_hi", "pit_bias_ci_hi"]
path = os.path.join(OUT, "calibration_uncertainty.csv")
with open(path, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
shutil.copy(path, os.path.join(ROOT, "paper", "figure_data", "tab_calibration_uncertainty.csv"))

print(f"{'var':5s} {'L':>3s} {'field':>5s}  cov90 [95% CI]  (runs min-max)   cal.err [95% CI]")
for r in rows:
    print(f"{r[0]:5s} {r[1]:3d} {r[2]:>5s}  {r[3]:.3f} [{r[12]:.3f}-{r[15]:.3f}] ({r[6]:.3f}-{r[9]:.3f})   "
          f"{r[4]:.3f} [{r[13]:.3f}-{r[16]:.3f}]")
print(f"\nSaved {path}")
