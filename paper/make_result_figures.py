# ==================================================================================================
# Figures of the Results section, written as PDF to paper/figures/.
# Reads only finished outputs (no GPU, no training data):
#   outputs/reconstructor_*/test_metrics.json, training_log.csv
#   outputs/forecaster_*/test_rmse_vs_horizon.csv, test_paper_rmse_vs_horizon.csv, test_paper_metrics.json
#   paper_reference/spacecast_models/metrics/simple_fm*/test_rmse.csv  (published Graph-FM test RMSE)
# Run from anywhere:  python paper/make_result_figures.py
# Colors: validated categorical palette (colour-blind safe adjacent pairs); every series also has its
# own marker / line style, so identity never depends on colour alone (also in grayscale print).
# ==================================================================================================

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
OUT = os.path.join(PROJECT, "outputs")
FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "figure_data")          # the plotted numbers of every figure, as CSV
PAPER_METRICS = os.path.join(PROJECT, "paper_reference", "spacecast_models", "metrics")

FIELDS = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "vx", "vy", "vz", "rho", "P", "T"]
LABELS = [r"$B_x$", r"$B_y$", r"$B_z$", r"$E_x$", r"$E_y$", r"$E_z$", r"$V_x$", r"$V_y$", r"$V_z$",
          r"$\rho$", r"$P$", r"$T$"]
UNITS = ["nT", "nT", "nT", "mV/m", "mV/m", "mV/m", "km/s", "km/s", "km/s", r"cm$^{-3}$", "nPa", "MK"]

# palette (light): slots 1-5 in fixed order; ink and grid
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"

AE_RUNS = {"convolutional": "reconstructor_ConvAE_x8_z128_tf4_ffn2_qkn_freeP_e150_physramp_seed1",     # final recipe (pending)
           "graph": "reconstructor_GraphAE_simple_h128_z128_freeP_e150_physramp_seed1",               # final recipe (pending)
           "hybrid": "reconstructor_HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physramp_seed1"}       # final model
PHYS_RUNS = {"Capped at 0.15": "reconstructor_ConvAE_x8_z128_tf4_freeP_e150_physramp_max0.15",
             "Uncapped": "reconstructor_ConvAE_x8_z128_tf4_freeP_e150_physramp"}
DT_RUNS = {1: "forecaster_hybrid_N8_K4_e150_ctf2x2_seed1_full_qkn_phys", 2: "forecaster_hybrid_N8_K4_e150_ctf2x2_dt2_seed1_full_qkn_phys",
           3: "forecaster_hybrid_N8_K4_e150_ctf2x2_dt3_seed1_full_qkn_phys", 5: "forecaster_hybrid_N8_K4_e150_ctf2x2_dt5_seed1_full_qkn_phys",
           10: "forecaster_hybrid_N8_K4_e150_ctf2x2_dt10_seed1_full_qkn_phys"}   # final model (TF x2, lambda = 1, seed 1)      # full 150-epoch trainings
FULL_RUN = "forecaster_hybrid_N8_K4_e150_ctf2x2_dt3_seed1_full_qkn_phys"   # final model

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
FULL_W = 6.3          # inches, text width of the paper (16 cm)


def csv(path):
    return np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))


def write_csv(name, header, rows):
    import csv as _csv
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(header); w.writerows(rows)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print(path)


# --------------------------------------------------------------------------------------------------
# Reconstruction: test RMSE per field of the three autoencoders
# --------------------------------------------------------------------------------------------------
def fig_reconstruction():
    rmse = {k: [json.load(open(os.path.join(OUT, d, "test_metrics.json")))["per_field"][f]["rmse_std"] for f in FIELDS]
            for k, d in AE_RUNS.items()}
    mse = {k: json.load(open(os.path.join(OUT, d, "test_metrics.json")))["mse_std"] for k, d in AE_RUNS.items()}
    fig, ax = plt.subplots(figsize=(FULL_W, 2.4))
    x = np.arange(len(FIELDS))
    w = 0.26
    styles = {"convolutional": (ORANGE, None), "graph": (AQUA, "////"), "hybrid": (BLUE, None)}
    for i, (k, v) in enumerate(rmse.items()):
        c, hatch = styles[k]
        ax.bar(x + (i - 1) * (w + 0.02), v, w, color=c, hatch=hatch, edgecolor="white", linewidth=0.6,
               label=f"{k} (MSE {mse[k]:.5f})")
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("test RMSE (standard units)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left")
    ax.set_ylim(0, max(max(v) for v in rmse.values()) * 1.25)
    save(fig, "fig_reconstruction.pdf")
    write_csv("fig_reconstruction.csv", ["field"] + [f"rmse_std_{k}" for k in rmse],
              [[f] + [rmse[k][i] for k in rmse] for i, f in enumerate(FIELDS)] + [["MSE_mean"] + [mse[k] for k in rmse]])


# --------------------------------------------------------------------------------------------------
# Physics weight: factor schedule and validation error, capped vs uncapped ramp (conv autoencoder)
# --------------------------------------------------------------------------------------------------
def fig_physics_cap():
    fig, ax = plt.subplots(1, 2, figsize=(FULL_W, 2.3))
    for (label, d), c, ls in zip(PHYS_RUNS.items(), [BLUE, ORANGE], ["-", "--"]):
        L = csv(os.path.join(OUT, d, "training_log.csv"))
        ax[0].plot(L["epoch"], L["phys_factor"], color=c, ls=ls, label=label)
        ax[1].semilogy(L["epoch"], L["val_loss"], color=c, ls=ls, label=label)
        b = int(np.argmin(L["val_loss"]))
        ax[1].plot(L["epoch"][b], L["val_loss"][b], "o", color=c, ms=5, mec="white", mew=1)
    ax[0].set_ylabel(r"physics factor $\lambda$")
    ax[1].set_ylabel("validation MSE (std. units)")
    for a, t in zip(ax, ["(a)", "(b)"]):
        a.set_xlabel("epoch")
        a.text(0.02, 0.97, t, transform=a.transAxes, va="top", color=INK)
    ax[0].legend(loc="center right")
    fig.tight_layout(w_pad=2)
    save(fig, "fig_physics_cap.pdf")
    rows = []
    for label, d in PHYS_RUNS.items():
        L = csv(os.path.join(OUT, d, "training_log.csv"))
        rows += [[label, int(e), lam, v] for e, lam, v in zip(L["epoch"], L["phys_factor"], L["val_loss"])]
    write_csv("fig_physics_cap.csv", ["run", "epoch", "phys_factor", "val_mse_std"], rows)


# --------------------------------------------------------------------------------------------------
# Physics ablation: lambda = 0 vs lambda = 1 for the time split and the held-out runs 3 and 4
# (autoencoder test MSE, physics residuals, forecast MSE ratio vs lead time)
# --------------------------------------------------------------------------------------------------
ABL_AE = "reconstructor_HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_{}{}_seed1"
ABL_FC = "forecaster_hybrid_N8_K4_e150_ctf2x2_dt3_seed1_full_qkn_{}{}"
ABL_SPLITS = [("Time split", ""), ("Run 3 held out", "_splitrun3"), ("Run 4 held out", "_splitrun4")]


def fig_physics_ablation():
    """Top: reconstruction MSE and the three residual errors, lambda = 0 (gray) vs 1 (blue), per split.
    Bottom: forecast MSE vs lead time (six lines) and the relative difference lambda = 1 vs 0 in percent."""
    fig = plt.figure(figsize=(FULL_W, 4.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.7, wspace=0.6)
    colors, markers = [BLUE, ORANGE, AQUA], ["o", "s", "^"]
    x = np.arange(len(ABL_SPLITS)); w = 0.38
    res = {}
    rows = []
    for name, sfx in ABL_SPLITS:
        for lam, tag in (("0", "physnone"), ("1", "physramp")):
            j = json.load(open(os.path.join(OUT, ABL_AE.format(tag, sfx), "test_metrics.json")))
            res[name, lam] = j
            rows.append(["autoencoder", name, lam, "", j["mse_std"], j["physics"]["gas"], j["physics"]["divB"], j["physics"]["ohm"]])
    panels = [("reconstruction", lambda j: j["mse_std"]), ("gas law", lambda j: j["physics"]["gas"]),
              (r"$\nabla\cdot\mathbf{B}$", lambda j: j["physics"]["divB"]), ("Ohm's law", lambda j: j["physics"]["ohm"])]
    for k, ((title, get), lab) in enumerate(zip(panels, "abcd")):
        ax = fig.add_subplot(gs[0, k])
        v0 = np.array([get(res[n, "0"]) for n, _ in ABL_SPLITS]); v1 = np.array([get(res[n, "1"]) for n, _ in ABL_SPLITS])
        e = int(np.floor(np.log10(max(v0.max(), v1.max()))))
        ax.bar(x - w / 2, v0 / 10 ** e, w, color=GRAY, label=r"$\lambda=0$")
        ax.bar(x + w / 2, v1 / 10 ** e, w, color=BLUE, label=r"$\lambda=1$")
        ax.set_title(f"({lab}) {title}", loc="left", color=INK, fontsize=8.5)
        ax.set_ylabel(rf"$\times10^{{{e}}}$", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(["Time split", "Run 3", "Run 4"], fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, max(v0.max(), v1.max()) / 10 ** e * 1.18)
        if k == 0:
            ax.legend(loc="upper left", fontsize=7, handlelength=1.0)
    # (e) forecast MSE, six lines; (f) relative difference
    axe = fig.add_subplot(gs[1, :2]); axf = fig.add_subplot(gs[1, 2:])
    for (name, sfx), c, m in zip(ABL_SPLITS, colors, markers):
        A = csv(os.path.join(OUT, ABL_FC.format("l0", sfx), "test_rmse_vs_horizon.csv"))
        B = csv(os.path.join(OUT, ABL_FC.format("phys", sfx), "test_rmse_vs_horizon.csv"))
        keep = A["n"] >= 10
        h = A["h"][keep]
        axe.loglog(h, A["mse_std"][keep], color=c, ls="--", lw=1.2)
        axe.loglog(h, B["mse_std"][keep], color=c, ls="-", lw=1.4, label=name)
        d = 100 * (B["mse_std"][keep] / A["mse_std"][keep] - 1)
        axf.semilogx(h, d, color=c, lw=1.4, marker=m, ms=3, markevery=0.1, label=name)
        rows += [["forecast", name, "both", int(hh), a_, b_, dd, ""] for hh, a_, b_, dd in zip(h, A["mse_std"][keep], B["mse_std"][keep], d)]
    axe.plot([], [], color=INK2, ls="--", lw=1.2, label=r"$\lambda=0$")
    axe.plot([], [], color=INK2, ls="-", lw=1.4, label=r"$\lambda=1$")
    axe.set_xlabel("lead time (s)"); axe.set_ylabel("forecast MSE (std. units)")
    axe.set_title("(e) forecast error", loc="left", color=INK, fontsize=8.5)
    axe.legend(loc="lower right", fontsize=7, ncol=2)
    axf.axhline(0, color=INK2, lw=0.8)
    axf.set_ylim(-14, 14)
    axf.axhspan(0, 14, color=GRAY, alpha=0.13, lw=0, zorder=0)
    axf.axhspan(-14, 0, color=BLUE, alpha=0.10, lw=0, zorder=0)
    axf.text(0.03, 0.95, r"$\lambda=0$ better", transform=axf.transAxes, va="top", fontsize=8, color=INK2, weight="bold")
    axf.text(0.03, 0.05, r"$\lambda=1$ better", transform=axf.transAxes, va="bottom", fontsize=8, color=BLUE, weight="bold")
    axf.set_xlabel("lead time (s)"); axf.set_ylabel("MSE change (%), 0 = equal")
    axf.set_title(r"(f) change of forecast error, $\lambda=1$ vs $\lambda=0$", loc="left", color=INK, fontsize=8.5)
    save(fig, "fig_physics_ablation.pdf")
    write_csv("fig_physics_ablation.csv", ["part", "split", "lambda", "lead_s", "value_or_mse_l0", "gas_or_mse_l1", "divB_or_change_pct", "ohm"], rows)


# --------------------------------------------------------------------------------------------------
# Forecast step: test MSE vs lead time for dt = 1, 2, 3, 5, 10 s (short benchmark trainings)
# --------------------------------------------------------------------------------------------------
def fig_dt_sweep():
    fig, ax = plt.subplots(figsize=(FULL_W * 0.62, 2.6))
    colors = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    markers = ["o", "s", "D", "^", "v"]
    pers = None
    for (dt, d), c, m in zip(DT_RUNS.items(), colors, markers):
        C = csv(os.path.join(OUT, d, "test_rmse_vs_horizon.csv"))
        keep = (C["h"] % dt == 0) & (C["h"] <= 60)
        ax.semilogy(C["h"][keep], C["mse_std"][keep], color=c, marker=m, ms=4, lw=2.2 if dt == 3 else 1.3,
                    label=rf"$\Delta t$ = {dt} s")
        if dt == 1:
            pers = C
    keep = pers["h"] <= 60
    ax.semilogy(pers["h"][keep], pers["persistence_mse_std"][keep], color=GRAY, ls=":", lw=1.4, label="Persistence")
    ax.set_xlabel("lead time [s]")
    ax.set_ylabel("test MSE (standard units)")
    ax.set_xlim(0, 62)
    ax.legend(loc="lower right", ncol=2)
    save(fig, "fig_dt_sweep.pdf")
    rows = []
    for dt, d in DT_RUNS.items():
        C = csv(os.path.join(OUT, d, "test_rmse_vs_horizon.csv"))
        rows += [[dt, int(h), m, p] for h, m, p in zip(C["h"], C["mse_std"], C["persistence_mse_std"]) if h % dt == 0 and h <= 60]
    write_csv("fig_dt_sweep.csv", ["dt_s", "lead_s", "test_mse_std", "persistence_mse_std"], rows)


# --------------------------------------------------------------------------------------------------
# Forecast vs Graph-FM: RMSE per field (physical units), paper protocol, 1-30 s
# --------------------------------------------------------------------------------------------------
def paper_curve(name):
    a = np.loadtxt(os.path.join(PAPER_METRICS, name, "test_rmse.csv"), delimiter=",")
    return np.arange(1, a.shape[0] + 1) * (30 // a.shape[0]), a


def fig_forecast_fields():
    C = csv(os.path.join(OUT, FULL_RUN, "test_paper_rmse_vs_horizon.csv"))
    floor = json.load(open(os.path.join(OUT, FULL_RUN, "test_paper_metrics.json")))["autoencoder_floor"]
    h = C["h"]
    have = ~np.isnan(C["rmse_Bx"])
    fm1, fm3 = paper_curve("simple_fm"), paper_curve("simple_fm_3s")
    fig, axes = plt.subplots(3, 4, figsize=(FULL_W, 5.4), sharex=True)
    for j, (f, ax) in enumerate(zip(FIELDS, axes.flat)):
        ax.plot(h, C[f"persistence_rmse_{f}"], color=GRAY, ls=":", lw=1.3, label="Persistence")
        ax.plot(fm1[0], fm1[1][:, j], color=AQUA, ls="--", lw=1.3, label=r"Graph-FM, $\Delta t$ = 1 s")
        ax.plot(fm3[0], fm3[1][:, j], color=ORANGE, marker="s", ms=3.5, lw=1.3, label=r"Graph-FM, $\Delta t$ = 3 s")
        ax.plot(h[have], C[f"rmse_{f}"][have], color=BLUE, marker="o", ms=3.5, lw=2.0, label=r"HyLaCast, $\Delta t$ = 3 s")
        ax.axhline(floor[f]["rmse"], color=BLUE, lw=0.8, ls=(0, (1, 2)), alpha=0.8, label="Autoencoder floor")
        ax.set_title(f"{LABELS[j]} [{UNITS[j]}]", pad=3)
        ax.set_ylim(0, None)
        ax.set_xlim(0, 31)
        if j >= 8:
            ax.set_xlabel("lead time [s]")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    order = [3, 2, 1, 0, 4]
    fig.legend([h_[i] for i in order], [l_[i] for i in order], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.02), handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.8, w_pad=0.6)
    save(fig, "fig_forecast_fields.pdf")
    rows = []
    for j, f in enumerate(FIELDS):
        for i, hh in enumerate(h):
            if have[i]:
                rows.append(["HyLaCast_dt3", f, int(hh), C[f"rmse_{f}"][i]])
            rows.append(["persistence", f, int(hh), C[f"persistence_rmse_{f}"][i]])
        rows += [["GraphFM_dt1", f, int(L), fm1[1][k, j]] for k, L in enumerate(fm1[0])]
        rows += [["GraphFM_dt3", f, int(L), fm3[1][k, j]] for k, L in enumerate(fm3[0])]
        rows.append(["autoencoder_floor", f, 0, floor[f]["rmse"]])
    write_csv("fig_forecast_fields.csv", ["model", "field", "lead_s", "rmse_physical"], rows)


# --------------------------------------------------------------------------------------------------
# Ratio of our RMSE to Graph-FM (dt = 3 s), every field and lead time
# --------------------------------------------------------------------------------------------------
def fig_ratio():
    C = csv(os.path.join(OUT, FULL_RUN, "test_paper_rmse_vs_horizon.csv"))
    hs = [int(x) for x in C["h"]]
    leads, a = paper_curve("simple_fm_3s")
    R = np.array([[C[f"rmse_{f}"][hs.index(int(t))] / a[i, j] for i, t in enumerate(leads)] for j, f in enumerate(FIELDS)])
    # diverging blue (proposed better) <-> red (Graph-FM better), neutral gray at 1 (validated palette ramps)
    cmap = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a3a2", "#b8302f"])
    fig, ax = plt.subplots(figsize=(FULL_W, 3.0))
    im = ax.imshow(R, cmap=cmap, norm=LogNorm(vmin=0.4, vmax=2.5), aspect="auto")
    for j in range(R.shape[0]):
        for i in range(R.shape[1]):
            v = R[j, i]
            ax.text(i, j, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if (v < 0.55 or v > 1.8) else INK)
    ax.set_xticks(range(len(leads)), [f"{int(t)}" for t in leads])
    ax.set_yticks(range(len(FIELDS)), LABELS)
    ax.set_xlabel("lead time [s]")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.04, ticks=[0.5, 0.75, 1, 1.5, 2])
    cb.ax.minorticks_off()
    cb.ax.set_yticks([0.5, 0.75, 1, 1.5, 2], ["0.5", "0.75", "1", "1.5", "2"])
    cb.set_label("RMSE HyLaCast / RMSE Graph-FM")
    cb.outline.set_visible(False)
    save(fig, "fig_ratio_graphfm.pdf")
    write_csv("fig_ratio_graphfm.csv", ["field"] + [f"lead_{int(L)}s" for L in leads],
              [[f] + list(R[j]) for j, f in enumerate(FIELDS)])


# --------------------------------------------------------------------------------------------------
# Probabilistic forecasts: RMSE of the ensemble mean, CRPS and spread-skill ratio vs Graph-EFM
# (as Figs. 3, 16, 17 of Holmberg et al.), paper protocol, 5 members
# --------------------------------------------------------------------------------------------------
PROB_RUN = "probforecaster_hybrid_N8_dt3_M2_K4_e150_ctf2x2_seed1_qkn_phys"   # final model


def fig_prob():
    d = json.load(open(os.path.join(OUT, PROB_RUN, "test_paper_prob_metrics.json")))
    leads = np.array(d["leads"])
    P, R = d["variants"]["plain"], d["variants"]["recon"]
    det = csv(os.path.join(OUT, FULL_RUN, "test_paper_rmse_vs_horizon.csv"))
    have = ~np.isnan(det["rmse_Bx"])
    efm = {k: np.loadtxt(os.path.join(PAPER_METRICS, "simple_efm", f"test_{k}.csv"), delimiter=",")
           for k in ("ens_rmse", "crps_ens", "spsk_ratio")}
    fm = np.loadtxt(os.path.join(PAPER_METRICS, "simple_fm", "test_rmse.csv"), delimiter=",")
    le = np.arange(1, 31)
    rows = []
    for f in FIELDS:
        j = FIELDS.index(f)
        for i, L in enumerate(leads):
            rows.append(["HyLaCast_ens", f, int(L), P["rmse"][f][i], P["crps"][f][i], P["ssr"][f][i]])
            rows.append(["HyLaCast_ens_recon", f, int(L), R["rmse"][f][i], R["crps"][f][i], R["ssr"][f][i]])
        rows += [["GraphEFM", f, int(L), efm["ens_rmse"][k, j], efm["crps_ens"][k, j], efm["spsk_ratio"][k, j]]
                 for k, L in enumerate(le)]
    write_csv("fig_prob.csv", ["model", "field", "lead_s", "ens_mean_rmse", "crps", "spread_skill_ratio"], rows)

    def panel(fields, name):
        fig, axes = plt.subplots(3, len(fields), figsize=(FULL_W, 5.2), sharex=True)
        for c, f in enumerate(fields):
            j = FIELDS.index(f)
            ax = axes[0, c]
            ax.plot(le, fm[:, j], color=AQUA, ls="--", lw=1.2, label="Graph-FM")
            ax.plot(le, efm["ens_rmse"][:, j], color=ORANGE, lw=1.4, label="Graph-EFM")
            ax.plot(det["h"][have], det[f"rmse_{f}"][have], color=GRAY, marker="s", ms=2.5, lw=1.0, label="HyLaCast (det.)")
            ax.plot(leads, P["rmse"][f], color=BLUE, marker="o", ms=3, lw=1.8, label="HyLaCast (ens.)")
            ax.set_title(f"{LABELS[j]} [{UNITS[j]}]", pad=3)
            ax = axes[1, c]
            ax.plot(le, efm["crps_ens"][:, j], color=ORANGE, lw=1.4)
            ax.plot(leads, P["crps"][f], color=BLUE, marker="o", ms=3, lw=1.8)
            ax.plot(leads, R["crps"][f], color=BLUE, ls=":", lw=1.4, label="HyLaCast (ens.) + rec. noise")
            ax = axes[2, c]
            ax.axhline(1, color=INK2, lw=0.8)
            ax.plot(le, efm["spsk_ratio"][:, j], color=ORANGE, lw=1.4)
            ax.plot(leads, P["ssr"][f], color=BLUE, marker="o", ms=3, lw=1.8)
            ax.plot(leads, R["ssr"][f], color=BLUE, ls=":", lw=1.4)
            ax.set_ylim(0, 1.2); ax.set_xlabel("lead time [s]")
            for a in axes[:2, c]:
                a.set_ylim(0, None)
        axes[0, 0].set_ylabel("RMSE"); axes[1, 0].set_ylabel("CRPS"); axes[2, 0].set_ylabel("spread-skill ratio")
        h1, l1 = axes[0, 0].get_legend_handles_labels()
        h2, l2 = axes[1, 0].get_legend_handles_labels()
        fig.legend(h1 + h2, l1 + l2, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), handlelength=2.0,
                   columnspacing=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6, w_pad=0.5)
        save(fig, name)

    # rank histograms (5 members -> 6 ranks), with the reconstruction noise, at 3, 15 and 30 s
    fig, axes = plt.subplots(3, 4, figsize=(FULL_W, 4.4), sharex=True, sharey=True)
    lead_c = {3: "#86b6ef", 15: "#2a78d6", 30: "#0d366b"}
    rows_r = []
    for j, (f, ax) in enumerate(zip(FIELDS, axes.flat)):
        for L, c in lead_c.items():
            i = list(leads).index(L)
            for v, VV in (("plain", P), ("recon", R)):
                h = np.array(VV["rank_histogram"][f][i])
                rows_r.append([v, f, L] + list(h))
            h = np.array(R["rank_histogram"][f][i])
            ax.step(np.arange(len(h) + 1), np.r_[h, h[-1]], where="post", color=c, lw=1.4, label=f"{L} s")
        ax.axhline(1 / len(h), color=INK2, ls="--", lw=0.8)
        ax.set_title(LABELS[j], pad=2)
        ax.set_xticks(np.arange(len(h)) + 0.5, [str(k + 1) for k in range(len(h))])
        if j % 4 == 0:
            ax.set_ylabel("frequency")
        if j >= 8:
            ax.set_xlabel("rank of the truth")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), title="lead time", title_fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.5, w_pad=0.4)
    save(fig, "fig_rank_hist.pdf")
    write_csv("fig_rank_hist.csv", ["variant", "field", "lead_s"] + [f"rank_{k + 1}" for k in range(len(h))], rows_r)

    panel(["Bx", "Ex", "vx", "rho"], "fig_prob.pdf")
    panel(["By", "Bz", "Ey", "Ez"], "fig_prob_app1.pdf")
    panel(["vy", "vz", "P", "T"], "fig_prob_app2.pdf")


# --------------------------------------------------------------------------------------------------
# Unseen run: (a) skill vs persistence over the whole of run 3 (model trained without run 3),
# (b) RMSE of the held-out model relative to the normal model on the same forecasts (run 3, 740-800 s)
# --------------------------------------------------------------------------------------------------
RUN3_DIR = "forecaster_hybrid_N8_K4_e150_ctf2x2_dt3_seed1_full_qkn_phys_splitrun3"   # final recipe, run 3 held out
RUN4_DIR = "forecaster_hybrid_N8_K4_e150_ctf2x2_dt3_seed1_full_qkn_phys_splitrun4"   # final recipe, run 4 held out


def fig_run3():
    """Held-out runs: (a) skill vs persistence over the whole run for Run 3 and Run 4 held out,
    (b, c) per-field RMSE of the held-out model relative to the all-runs model on the same 32 forecasts."""
    runs = [(3, RUN3_DIR, BLUE, "-"), (4, RUN4_DIR, ORANGE, "--")]
    fig = plt.figure(figsize=(FULL_W, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.6], hspace=0.45, wspace=0.28)
    a0 = fig.add_subplot(gs[:, 0])
    skill_rows = []
    for r, d, c, ls in runs:
        C = csv(os.path.join(OUT, d, "test_rmse_vs_horizon.csv"))
        ok = ~np.isnan(C["mse_std"]) & (C["n"] >= 10)
        h, sk = C["h"][ok], 1 - C["mse_std"][ok] / C["persistence_mse_std"][ok]
        a0.semilogx(h, sk, color=c, ls=ls, lw=1.6, label=f"Run {r} held out")
        skill_rows += [[r, int(x), int(n), m, p_, s_] for x, n, m, p_, s_ in
                       zip(h, C["n"][ok], C["mse_std"][ok], C["persistence_mse_std"][ok], sk)]
    a0.axhline(0, color=INK2, lw=0.8)
    a0.set_xlabel("lead time [s]"); a0.set_ylabel("skill vs persistence")
    a0.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"])
    a0.set_ylim(-0.3, 1.0); a0.legend(loc="lower left")
    a0.set_title("(a)", loc="left", color=INK)
    leads = [3, 15, 30]
    ratio_rows = []
    for k_ax, (r, d, c, ls) in enumerate(runs):
        ax = fig.add_subplot(gs[k_ax, 1])
        fa = os.path.join(OUT, FULL_RUN, f"test_paper_run{r}only_rmse_vs_horizon.csv")
        fb = os.path.join(OUT, d, "test_paper_t740_rmse_vs_horizon.csv")
        ax.set_title(f"({'bc'[k_ax]}) Run {r} held out", loc="left", color=INK)
        if not (os.path.exists(fa) and os.path.exists(fb)):
            ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center"); continue
        A, B = csv(fa), csv(fb)
        ratio = np.array([[B[f"rmse_{f}"][list(B["h"]).index(L)] / A[f"rmse_{f}"][list(A["h"]).index(L)] for f in FIELDS] for L in leads])
        ratio_rows += [[r, L] + list(ratio[k]) for k, L in enumerate(leads)]
        w = 0.26
        for k, (L, cc) in enumerate(zip(leads, ["#86b6ef", "#2a78d6", "#0d366b"])):
            ax.bar(np.arange(12) + (k - 1) * (w + 0.02), ratio[k], w, color=cc, edgecolor="white", linewidth=0.5, label=f"{L} s")
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_xticks(np.arange(12), LABELS); ax.grid(axis="x", visible=False)
        top = max(1.5, float(np.ceil(ratio.max() * 10) / 10) + 0.1)
        ax.set_ylim(0.8, top); ax.set_ylabel("RMSE ratio", fontsize=8)
        if k_ax == 0:
            ax.legend(ncol=3, loc="upper right", title="lead time", title_fontsize=7, fontsize=7)
    save(fig, "fig_run3.pdf")
    write_csv("fig_run3_skill.csv", ["heldout_run", "lead_s", "n_forecasts", "mse_std", "persistence_mse_std", "skill"], skill_rows)
    write_csv("fig_run3_ratio.csv", ["heldout_run", "lead_s"] + FIELDS, ratio_rows)


# --------------------------------------------------------------------------------------------------
# Tables (LaTeX, \input in main.tex) + CSV: deterministic metrics per field vs Graph-FM (3 s step)
# --------------------------------------------------------------------------------------------------
TAB = os.path.join(HERE, "tables")
UNITS_TEX = ["nT", "nT", "nT", "mV/m", "mV/m", "mV/m", "km/s", "km/s", "km/s", "cm$^{-3}$", "nPa", "MK"]


def fmt(x):
    return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"


def table_deterministic():
    d = json.load(open(os.path.join(OUT, FULL_RUN, "test_paper_metrics.json")))["horizons"]
    fm_rmse = np.loadtxt(os.path.join(PAPER_METRICS, "simple_fm_3s", "test_rmse.csv"), delimiter=",")
    fm_mae = np.loadtxt(os.path.join(PAPER_METRICS, "simple_fm_3s", "test_mae.csv"), delimiter=",")
    leads = [3, 30]
    rows, csv_rows = [], []
    for j, f in enumerate(FIELDS):
        cells = [f"{LABELS[j]} [{UNITS_TEX[j]}]"]
        for L in leads:
            p = d[str(L)]["per_field"][f]
            k = L // 3 - 1
            cells += [f"{fmt(p['rmse'])} ({fmt(fm_rmse[k, j])})", f"{fmt(p['mae'])} ({fmt(fm_mae[k, j])})", f"{p['r2']:.4f}"]
            csv_rows.append([f, L, p["rmse"], fm_rmse[k, j], p["mae"], fm_mae[k, j], p["r2"]])
        rows.append(" & ".join(cells) + r" \\")
    os.makedirs(TAB, exist_ok=True)
    head = (r"""% generated by make_result_figures.py (table_deterministic) - do not edit by hand
\begin{table}[!htbp]
  \centering
  \caption{Test metrics of the deterministic forecasts per field in physical units, at lead times of 3 and \SI{30}{s} (forecasts started every second). In parentheses: Graph-FM with a \SI{3}{s} step \citep{Holmberg:2026}.}
  \label{tab:det-metrics}
  \begin{adjustbox}{max width=\textwidth}
  \begin{tabular}{lcccccc}
    \toprule
     & \multicolumn{3}{c}{\SI{3}{s}} & \multicolumn{3}{c}{\SI{30}{s}} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}
    Field & RMSE & MAE & $R^2$ & RMSE & MAE & $R^2$ \\
    \midrule
""")
    tail = "    \\bottomrule\n  \\end{tabular}\n  \\end{adjustbox}\n\\end{table}\n"
    with open(os.path.join(TAB, "tab_det_metrics.tex"), "w") as fh:
        fh.write(head + "\n".join("    " + r for r in rows) + "\n" + tail)
    write_csv("tab_det_metrics.csv", ["field", "lead_s", "rmse_hylacast", "rmse_graphfm_dt3", "mae_hylacast",
                                       "mae_graphfm_dt3", "r2_hylacast"], csv_rows)
    print(os.path.join(TAB, "tab_det_metrics.tex"))


# --------------------------------------------------------------------------------------------------
# Calibration of the ensembles from the rank histograms (randomized PIT): coverage (P-P) plot,
# calibration error, PIT bias, and a per-field table with CRPS, sharpness and spread-skill vs Graph-EFM
# --------------------------------------------------------------------------------------------------
LEVELS = np.linspace(0, 1, 101)
CAL_LEVELS = [0.5, 0.7, 0.9, 0.95]          # as in the validation (and the GW project)


def pit_cdf(hist, u):
    """CDF of the randomized PIT for a rank histogram (M+1 bins, uniform inside each bin)."""
    hist = np.asarray(hist, float); hist = hist / hist.sum(); m1 = len(hist)
    edges = np.arange(m1 + 1) / m1
    cdf_edges = np.r_[0, np.cumsum(hist)]
    return np.interp(u, edges, cdf_edges)


def coverage(hist, level):
    return pit_cdf(hist, 0.5 + level / 2) - pit_cdf(hist, 0.5 - level / 2)


def calib_stats(hist):
    hist = np.asarray(hist, float); hist = hist / hist.sum(); m1 = len(hist)
    err = np.mean([abs(coverage(hist, a) - a) for a in CAL_LEVELS])
    pit_mean = np.sum(hist * (np.arange(m1) + 0.5) / m1)
    return err, abs(pit_mean - 0.5)


def fig_pp():
    d = json.load(open(os.path.join(OUT, PROB_RUN, "test_paper_prob_metrics.json")))
    leads = list(d["leads"]); P, R = d["variants"]["plain"], d["variants"]["recon"]
    lead_c = {3: "#86b6ef", 15: "#2a78d6", 30: "#0d366b"}
    fig, axes = plt.subplots(3, 4, figsize=(FULL_W, 5.0), sharex=True, sharey=True)
    rows = []
    for j, (f, ax) in enumerate(zip(FIELDS, axes.flat)):
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
        for L, c in lead_c.items():
            i = leads.index(L)
            ax.plot(LEVELS, [coverage(R["rank_histogram"][f][i], a) for a in LEVELS], color=c, lw=1.5, label=f"{L} s, with rec. noise")
            ax.plot(LEVELS, [coverage(P["rank_histogram"][f][i], a) for a in LEVELS], color=c, lw=1.0, ls=":", label=f"{L} s, latent only")
            for v, VV in (("plain", P), ("recon", R)):
                rows.append([v, f, L] + [coverage(VV["rank_histogram"][f][i], a) for a in CAL_LEVELS] + list(calib_stats(VV["rank_histogram"][f][i])))
        ax.set_title(LABELS[j], pad=2); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        if j % 4 == 0:
            ax.set_ylabel("observed coverage")
        if j >= 8:
            ax.set_xlabel("nominal coverage")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5]
    fig.legend([h_[k] for k in order], [l_[k] for k in order], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4, w_pad=0.3)
    save(fig, "fig_pp.pdf")
    write_csv("fig_pp.csv", ["variant", "field", "lead_s"] + [f"coverage_{a}" for a in CAL_LEVELS] + ["calibration_error", "pit_bias"], rows)


def table_prob():
    d = json.load(open(os.path.join(OUT, PROB_RUN, "test_paper_prob_metrics.json")))
    leads = list(d["leads"]); P, R = d["variants"]["plain"], d["variants"]["recon"]
    efm = {k: np.loadtxt(os.path.join(PAPER_METRICS, "simple_efm", f"test_{k}.csv"), delimiter=",")
           for k in ("crps_ens", "spread", "spsk_ratio")}
    body, csv_rows = [], []
    for L in (3, 30):
        i = leads.index(L)
        body.append(r"    \midrule" if L == 30 else "")
        body.append(rf"    \multicolumn{{7}}{{l}}{{\emph{{Lead time \SI{{{L}}}{{s}}}}}} \\")
        for j, f in enumerate(FIELDS):
            ce, pb = calib_stats(R["rank_histogram"][f][i])
            vals = [P["crps"][f][i], efm["crps_ens"][L - 1, j], P["spread"][f][i], efm["spread"][L - 1, j],
                    P["ssr"][f][i], efm["spsk_ratio"][L - 1, j], R["ssr"][f][i], ce, pb]
            csv_rows.append([L, f] + vals)
            body.append(f"    {LABELS[j]} [{UNITS_TEX[j]}] & {fmt(vals[0])} ({fmt(vals[1])}) & {fmt(vals[2])} ({fmt(vals[3])}) & "
                        f"{vals[4]:.2f} ({vals[5]:.2f}) & {vals[6]:.2f} & {vals[7]:.3f} & {vals[8]:.3f} \\\\")
    head = r"""% generated by make_result_figures.py (table_prob) - do not edit by hand
\begin{table}[!htbp]
  \centering
  \caption{Test metrics of the HyLaCast ensembles (five members) per field in physical units, at lead times of 3 and \SI{30}{s} (forecasts started every second): CRPS, sharpness (ensemble spread $\sigma_{\mathrm{ens}}$) and spread--skill ratio of the latent ensemble, and spread--skill ratio, calibration error and PIT bias with the reconstruction noise. In parentheses: Graph-EFM with five members \citep{Holmberg:2026}. The calibration error is the mean absolute difference between observed and nominal coverage of the central 50, 70, 90 and 95\% intervals, and the PIT bias is $|\overline{\mathrm{PIT}} - 0.5|$.}
  \label{tab:prob-metrics}
  \begin{adjustbox}{max width=\textwidth}
  \begin{tabular}{lcccccc}
    \toprule
     & \multicolumn{3}{c}{Latent ensemble} & \multicolumn{3}{c}{With reconstruction noise} \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}
    Field & CRPS & $\sigma_{\mathrm{ens}}$ & SSR & SSR & Calibration error & PIT bias \\
"""
    tail = "    \\bottomrule\n  \\end{tabular}\n  \\end{adjustbox}\n\\end{table}\n"
    with open(os.path.join(TAB, "tab_prob_metrics.tex"), "w") as fh:
        fh.write(head + "\n".join(x for x in body if x) + "\n" + tail)
    write_csv("tab_prob_metrics.csv", ["lead_s", "field", "crps", "crps_graphefm", "spread", "spread_graphefm", "ssr",
                                       "ssr_graphefm", "ssr_recon", "calibration_error_recon", "pit_bias_recon"], csv_rows)
    print(os.path.join(TAB, "tab_prob_metrics.tex"))


# --------------------------------------------------------------------------------------------------
# Ensemble size: CRPS, ensemble-mean RMSE and spread-skill ratio for 2, 5, 10 and 32 members
# --------------------------------------------------------------------------------------------------
def fig_ensemble_size():
    sizes = [2, 5, 10, 32]
    D = {M: json.load(open(os.path.join(OUT, PROB_RUN, "test_paper" + ("" if M == 5 else f"_M{M}") + "_prob_metrics.json")))
         for M in sizes}
    leads = D[5]["leads"]
    colors = {2: "#cde2fb", 5: "#86b6ef", 10: "#2a78d6", 32: "#0d366b"}
    fig, ax = plt.subplots(1, 3, figsize=(FULL_W, 2.3))
    rows = []
    for M in sizes:
        V = D[M]["variants"]["plain"]
        rel = lambda key: [np.mean([V[key][f][i] / D[5]["variants"]["plain"][key][f][i] for f in FIELDS]) for i in range(len(leads))]
        ssr = [np.mean([V["ssr"][f][i] for f in FIELDS]) for i in range(len(leads))]
        c_rel, r_rel = rel("crps"), rel("rmse")
        ax[0].plot(leads, c_rel, color=colors[M], marker="o", ms=3, lw=1.5, label=f"{M} members")
        ax[1].plot(leads, r_rel, color=colors[M], marker="o", ms=3, lw=1.5)
        ax[2].plot(leads, ssr, color=colors[M], marker="o", ms=3, lw=1.5)
        rows += [[M, L, c_rel[i], r_rel[i], ssr[i]] for i, L in enumerate(leads)]
    ax[0].set_ylabel("CRPS / CRPS (5 members)"); ax[1].set_ylabel("RMSE / RMSE (5 members)"); ax[2].set_ylabel("spread-skill ratio")
    for a_ in ax:
        a_.set_xlabel("lead time [s]")
    ax[0].legend(fontsize=7)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_ensemble_size.pdf")
    write_csv("fig_ensemble_size.csv", ["members", "lead_s", "crps_rel_to_5", "rmse_ens_mean_rel_to_5", "ssr_mean_fields"], rows)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_reconstruction()
    fig_physics_ablation()
    fig_dt_sweep()
    fig_forecast_fields()
    fig_ratio()
    fig_prob()
    fig_run3()
    table_deterministic()
    fig_pp()
    table_prob()
    fig_ensemble_size()
