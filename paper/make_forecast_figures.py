# ==================================================================================================
# Forecast figures of the paper, in the style of Holmberg et al. (2026), Figs. 2, 4, 7-15, 18-20:
#   - maps: Vlasiator truth, HyLaCast forecast, error, for the four runs at 30 s (every field)
#   - density plots of predicted vs true values with Pearson r (all fields, three lead times)
#   - isotropic spatial power spectra (truth, autoencoder reconstruction, forecast)
#   - mean |div B| vs lead time (truth, reconstruction, forecast)
# Forecasts as in the paper: one rollout per run, initialized at the start of the test period
# (t = 740 s), 17 steps of 3 s (lead times 3..51 s; the closest multiples of 3 s to the paper's
# 1/10/30/50 s are 3/9/30/51 s).
#
# Two stages:
#   python paper/make_forecast_figures.py --compute --gpu 0   (GPU, ~10 GB: rollouts, decoded fields
#                                                             saved to outputs/paper_fields/)
#   python paper/make_forecast_figures.py                     (CPU: figures -> paper/figures/)
# ==================================================================================================

import os
import sys
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, PROJECT)
import data_loader as dl

FIG = os.path.join(HERE, "figures")
DATA = os.path.join(HERE, "figure_data")          # the plotted numbers of every figure, as CSV
FIELDS_DIR = os.path.join(dl.OUTPUT_DIR, "paper_fields")
LATENT_TAG = "HybridAE_x8_z128_h128_ffn2_qkn_freeP_e150_physramp_seed1"   # final model (was ..._freeP_e150_physramp_max0.15)
FC_TF_ARGS = ["--conv-tf-layers", "2", "--conv-tf-ffn-mult", "2"]          # Transformer U-Net x2
FC_DIR = os.path.join(dl.OUTPUT_DIR, "forecaster_hybrid_N8_K4_e150_ctf2x2_dt3_seed1_full_qkn_phys")
T_INIT = 740              # initial state (first snapshot of the test period)
DT, N_HIST, N_STEPS = 3, 8, 17
LEADS_SAVE = [3, 9, 30, 51]

FIELDS = dl.FEATURES
LABELS = [r"$B_x$", r"$B_y$", r"$B_z$", r"$E_x$", r"$E_y$", r"$E_z$", r"$V_x$", r"$V_y$", r"$V_z$",
          r"$\rho$", r"$P$", r"$T$"]
UNITS = ["nT", "nT", "nT", "mV/m", "mV/m", "mV/m", "km/s", "km/s", "km/s", r"cm$^{-3}$", "nPa", "MK"]
LOG_FIELDS = {"rho", "P", "T"}


# ==================================================================================================
# 1. COMPUTE (GPU): rollouts from t = 740 s, decoded fields saved to disk
# ==================================================================================================

def compute(gpu):
    import torch
    argv = sys.argv
    sys.argv = ["forecaster.py", "--gpu", str(gpu), "--arch", "hybrid", "--history", str(N_HIST), "--dt", str(DT),
                "--latent-tag", LATENT_TAG, "--tag-suffix", "paperfig_import_tmp"] + FC_TF_ARGS
    import forecaster as fc                  # model classes and decoder loading of the forecaster script
    sys.argv = argv
    try:
        os.rmdir(fc.OUT_DIR)
    except OSError:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = fc.device
    s = np.load(fc.STATS_FILE)
    mean, std, dstd = (torch.from_numpy(s[k]).to(device) for k in ("mean", "std", "dstd"))
    ck = torch.load(os.path.join(FC_DIR, "checkpoint_best.pth"), map_location=device)
    model = fc.build_model("hybrid", dstd)
    model.load_state_dict(ck["model"]); model.eval()
    ae, grid, normalizer = fc.load_decoder()
    os.makedirs(FIELDS_DIR, exist_ok=True)

    def to_phys(x_norm):
        return normalizer.inverse(fc.clamp_log(x_norm)).float().cpu().numpy()

    with torch.no_grad():
        for r in dl.RUN_IDS:
            Z = np.load(os.path.join(dl.DATA_ROOT, "latents", LATENT_TAG, f"run_{r}.npy"), mmap_mode="r")
            ts = [T_INIT - (N_HIST - 1 - i) * DT for i in range(N_HIST)]
            hist = ((torch.from_numpy(np.array(Z[ts])).to(device) - mean) / std)[None]
            preds = fc.rollout(model, hist, N_STEPS, dstd, bf16=False)[0]            # (steps, S, C) normalized
            out = {"leads": np.arange(1, N_STEPS + 1) * DT}
            truth, pred, recon = [], [], []
            for j in range(N_STEPS):
                t = T_INIT + (j + 1) * DT
                x_true = torch.from_numpy(dl.read_cached_snapshot(r, t)).to(device)[None]
                pred.append(to_phys(ae.decode(preds[j][None] * std + mean))[0])
                recon.append(to_phys(ae.decode(torch.from_numpy(np.array(Z[t])).to(device)[None]))[0])
                truth.append(x_true[0].cpu().numpy())
            # fields at the plotted lead times, |div B| at every lead time
            keep = [LEADS_SAVE.index(L) for L in LEADS_SAVE]
            for name, arr in (("truth", truth), ("pred", pred), ("recon", recon)):
                out[name] = np.stack([arr[L // DT - 1] for L in LEADS_SAVE]).astype(np.float32)
            phys = fc.PhysicsResiduals(grid, dl.FEATURES).to(device)
            for name, arr in (("truth", truth), ("pred", pred), ("recon", recon)):
                out[f"divB_{name}"] = np.array([phys.residuals(torch.from_numpy(a).to(device)[None])["divB"].abs().mean().item()
                                                for a in arr])
            np.savez(os.path.join(FIELDS_DIR, f"run_{r}.npz"), leads_saved=np.array(LEADS_SAVE), **out)
            print(f"run {r}: saved {os.path.join(FIELDS_DIR, f'run_{r}.npz')}", flush=True)


# ==================================================================================================
# 2. FIGURES (CPU)
# ==================================================================================================

def write_csv(name, header, rows):
    import csv as _csv
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(header); w.writerows(rows)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    from scipy.stats import pearsonr
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
    INK, BLUE, ORANGE, AQUA, GRAY = "#0b0b0b", "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
    W = 6.3
    grid = dl.Grid()
    D = {r: np.load(os.path.join(FIELDS_DIR, f"run_{r}.npz")) for r in dl.RUN_IDS}
    leads = list(D[1]["leads_saved"])
    extent = [grid.x[0], grid.x[-1], grid.z[0], grid.z[-1]]
    density = {1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0}

    def img(flat):
        return grid.flat_to_image(flat)

    # ---------------- maps: truth, forecast, error at 30 s, one figure per field ----------------
    li = leads.index(30)
    for j, f in enumerate(FIELDS):
        fig, axes = plt.subplots(4, 3, figsize=(W, 6.2), sharex=True, sharey=True)
        allv = np.concatenate([D[r]["truth"][li][:, j] for r in dl.RUN_IDS])
        if f in LOG_FIELDS:
            vnorm = LogNorm(vmin=np.percentile(allv, 0.5), vmax=np.percentile(allv, 99.5)); cmap = "viridis"
        else:
            lim = np.percentile(np.abs(allv), 99.5); vnorm = Normalize(-lim, lim); cmap = "RdBu_r"
        errs = np.concatenate([D[r]["pred"][li][:, j] - D[r]["truth"][li][:, j] for r in dl.RUN_IDS])
        elim = np.percentile(np.abs(errs), 99.5)
        for i, r in enumerate(dl.RUN_IDS):
            t, p = D[r]["truth"][li][:, j], D[r]["pred"][li][:, j]
            for k, (data, nrm, cm) in enumerate([(t, vnorm, cmap), (p, vnorm, cmap),
                                                  (p - t, TwoSlopeNorm(0, -elim, elim), "RdBu_r")]):
                ax = axes[i, k]
                im = ax.imshow(img(data), origin="lower", extent=extent, norm=nrm, cmap=cm, interpolation="nearest")
                ax.set_facecolor("#d9d9d6")
                if i == 0:
                    ax.set_title(["Vlasiator", "HyLaCast", "HyLaCast $-$ Vlasiator"][k])
                if k == 0:
                    ax.set_ylabel(f"Run {r}\n$z$ [$R_E$]")
                if i == 3:
                    ax.set_xlabel("$x$ [$R_E$]")
                if i == 0 and k in (1, 2):
                    cax = fig.add_axes([0.0, 0.0, 0.0, 0.0])
                    cax.remove()
            if i == 3:
                pass
        fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.3, w_pad=0.3)
        for k, (nrm, cm, lab) in enumerate([(vnorm, cmap, f"{LABELS[j]} [{UNITS[j]}]"),
                                            (TwoSlopeNorm(0, -elim, elim), "RdBu_r", f"error [{UNITS[j]}]")]):
            pos0 = axes[3, 0 if k == 0 else 2].get_position()
            pos1 = axes[3, 1].get_position() if k == 0 else pos0
            cax = fig.add_axes([pos0.x0, 0.025, (pos1.x1 - pos0.x0), 0.012])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=nrm, cmap=cm), cax=cax, orientation="horizontal")
            cb.set_label(lab); cb.outline.set_visible(False)
        fig.savefig(os.path.join(FIG, f"fig_maps_{f}.pdf"), dpi=200)
        plt.close(fig)
    print("maps done")

    # ---------------- density plots, all fields, three lead times ----------------
    rng = np.random.default_rng(0)
    for L in (9, 30, 51):
        li = leads.index(L)
        fig, axes = plt.subplots(4, 3, figsize=(W, 7.6))
        for j, (f, ax) in enumerate(zip(FIELDS, axes.flat)):
            t = np.concatenate([D[r]["truth"][li][:, j] for r in dl.RUN_IDS])
            p = np.concatenate([D[r]["pred"][li][:, j] for r in dl.RUN_IDS])
            lo, hi = np.percentile(np.concatenate([t, p]), [0.05, 99.95])
            h = ax.hist2d(t, p, bins=200, range=[[lo, hi], [lo, hi]], norm=LogNorm(), cmap="viridis", rasterized=True)
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            a, b = np.polyfit(t, p, 1)
            ax.plot([lo, hi], [a * lo + b, a * hi + b], color="white", lw=0.9)
            rr = pearsonr(t, p)[0]
            ax.text(0.04, 0.95, f"r = {rr:.3f}", transform=ax.transAxes, va="top", color="white", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#333333", ec="none", alpha=0.85))
            ax.set_title(f"{LABELS[j]} [{UNITS[j]}]")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            if j % 3 == 0:
                ax.set_ylabel("HyLaCast")
            if j >= 9:
                ax.set_xlabel("Vlasiator")
        fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.6, w_pad=0.4)
        cax = fig.add_axes([0.3, 0.01, 0.4, 0.012])
        cb = fig.colorbar(h[3], cax=cax, orientation="horizontal"); cb.set_label("count (log)"); cb.outline.set_visible(False)
        fig.savefig(os.path.join(FIG, f"fig_density_{L}s.pdf"), dpi=200)
        plt.close(fig)
        print(f"density {L} s: r = " + ", ".join(
            f"{f} {pearsonr(np.concatenate([D[r]['truth'][li][:, j] for r in dl.RUN_IDS]), np.concatenate([D[r]['pred'][li][:, j] for r in dl.RUN_IDS]))[0]:.3f}"
            for j, f in enumerate(FIELDS)))

    rows = []
    for L in leads:
        li = leads.index(L)
        for j, f in enumerate(FIELDS):
            tt = np.concatenate([D[r]["truth"][li][:, j] for r in dl.RUN_IDS])
            pp = np.concatenate([D[r]["pred"][li][:, j] for r in dl.RUN_IDS])
            a_, b_ = np.polyfit(tt, pp, 1)
            rows.append([L, f, pearsonr(tt, pp)[0], a_, b_])
    write_csv("fig_density_pearson.csv", ["lead_s", "field", "pearson_r", "fit_slope", "fit_intercept"], rows)

    # ---------------- isotropic power spectra ----------------
    dx = float(np.diff(grid.x).mean())                       # R_E per cell

    def spectrum(flat):
        im = img(flat)
        im = np.where(np.isnan(im), np.nanmean(im), im)
        im = im - im.mean()
        P = np.abs(np.fft.fftshift(np.fft.fft2(im))) ** 2
        ky = np.fft.fftshift(np.fft.fftfreq(im.shape[0], d=dx)) * 2 * np.pi
        kx = np.fft.fftshift(np.fft.fftfreq(im.shape[1], d=dx)) * 2 * np.pi
        K = np.hypot(*np.meshgrid(kx, ky))
        edges = np.linspace(0, K.max() / np.sqrt(2), 120)
        idx = np.digitize(K.ravel(), edges)
        pk = np.bincount(idx, weights=P.ravel(), minlength=len(edges) + 1)[1:len(edges)]
        cnt = np.bincount(idx, minlength=len(edges) + 1)[1:len(edges)]
        kc = 0.5 * (edges[1:] + edges[:-1])
        return kc[cnt > 0], (pk / np.maximum(cnt, 1))[cnt > 0]

    def spectra_fig(fields, name):
        fig, axes = plt.subplots(len(fields), len(leads), figsize=(W, 1.45 * len(fields) + 0.4), sharex=True)
        for a_i, f in enumerate(fields):
            j = FIELDS.index(f)
            for l_i, L in enumerate(leads):
                ax = axes[a_i, l_i]
                for key, c, ls, lab in (("pred", BLUE, "-", "HyLaCast"), ("recon", AQUA, "--", "Autoencoder"),
                                        ("truth", INK, (0, (2, 1.5)), "Vlasiator")):
                    k, pk = zip(*[spectrum(D[r][key][l_i][:, j]) for r in dl.RUN_IDS])
                    ax.loglog(k[0], np.mean(pk, axis=0), color=c, ls=ls, lw=1.1, label=lab)
                if a_i == 0:
                    ax.set_title(f"lead time {L} s")
                if l_i == 0:
                    ax.set_ylabel(f"{LABELS[j]}\n$P(k)$")
                if a_i == len(fields) - 1:
                    ax.set_xlabel(r"$k$ [$R_E^{-1}$]")
                ax.grid(alpha=0.3, lw=0.5)
        axes[0, 0].legend(loc="lower left")
        fig.tight_layout(h_pad=0.4, w_pad=0.3)
        fig.savefig(os.path.join(FIG, name)); plt.close(fig)

    rows = []
    for j, f in enumerate(FIELDS):
        for l_i, L in enumerate(leads):
            sp = {key: zip(*[spectrum(D[r][key][l_i][:, j]) for r in dl.RUN_IDS]) for key in ("truth", "recon", "pred")}
            sp = {key: (k_[0], np.mean(p_, axis=0)) for key, (k_, p_) in sp.items()}
            for i_k, kk in enumerate(sp["truth"][0]):
                rows.append([f, L, kk, sp["truth"][1][i_k], sp["recon"][1][i_k], sp["pred"][1][i_k]])
    write_csv("fig_spectra.csv", ["field", "lead_s", "k_per_RE", "P_vlasiator", "P_autoencoder", "P_hylacast"], rows)
    spectra_fig(["Bx", "Ex", "vx", "rho", "P", "T"], "fig_spectra_a.pdf")
    spectra_fig(["By", "Bz", "Ey", "Ez", "vy", "vz"], "fig_spectra_b.pdf")

    # ratio of the forecast spectrum to the true spectrum, all fields (1 = scales preserved)
    lead_colors = {3: "#86b6ef", 9: "#3987e5", 30: "#1c5cab", 51: "#0d366b"}
    fig, axes = plt.subplots(3, 4, figsize=(W, 4.6), sharex=True, sharey=True)
    for j, (f, ax) in enumerate(zip(FIELDS, axes.flat)):
        for l_i, L in enumerate(leads):
            kt, pt = zip(*[spectrum(D[r]["truth"][l_i][:, j]) for r in dl.RUN_IDS])
            kp, pp = zip(*[spectrum(D[r]["pred"][l_i][:, j]) for r in dl.RUN_IDS])
            ax.semilogx(kt[0], np.mean(pp, axis=0) / np.mean(pt, axis=0), color=lead_colors[L], lw=1.2, label=f"{L} s")
        kt, pt = zip(*[spectrum(D[r]["truth"][1][:, j]) for r in dl.RUN_IDS])
        kr, pr = zip(*[spectrum(D[r]["recon"][1][:, j]) for r in dl.RUN_IDS])
        ax.semilogx(kt[0], np.mean(pr, axis=0) / np.mean(pt, axis=0), color=AQUA, ls="--", lw=1.0, label="Autoencoder")
        ax.axhline(1, color=GRAY, lw=0.7)
        ax.set_title(LABELS[j]); ax.grid(alpha=0.3, lw=0.5); ax.set_yscale("log"); ax.set_ylim(0.25, 8)
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"]); ax.minorticks_off()
        if j % 4 == 0:
            ax.set_ylabel(r"$P_{\rm HyLaCast}/P_{\rm Vlasiator}$")
        if j >= 8:
            ax.set_xlabel(r"$k$ [$R_E^{-1}$]")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.03), title="lead time", title_fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.4, w_pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_spectra_ratio.pdf")); plt.close(fig)
    print("spectra done")

    # ---------------- mean |div B| vs lead time ----------------
    fl = D[1]["leads"]
    fig, ax = plt.subplots(figsize=(W * 0.5, 2.2))
    for key, c, ls, m, lab in (("truth", INK, "--", None, "Vlasiator"), ("recon", AQUA, ":", None, "Autoencoder"),
                               ("pred", BLUE, "-", "o", "HyLaCast")):
        v = np.mean([D[r][f"divB_{key}"] for r in dl.RUN_IDS], axis=0)
        ax.plot(fl, v, color=c, ls=ls, marker=m, ms=3, lw=1.3, label=lab)
    ax.set_xlabel("lead time [s]"); ax.set_ylabel(r"mean $|\nabla\cdot\mathbf{B}|$ [nT per cell]")
    ax.grid(alpha=0.3, lw=0.5); ax.legend()
    fig.savefig(os.path.join(FIG, "fig_divB.pdf")); plt.close(fig)
    write_csv("fig_divB.csv", ["lead_s"] + [f"mean_abs_divB_{k}_run{r}" for k in ("truth", "recon", "pred") for r in dl.RUN_IDS],
              [[int(L)] + [D[r][f"divB_{k}"][i] for k in ("truth", "recon", "pred") for r in dl.RUN_IDS] for i, L in enumerate(fl)])
    print("div B done")


# ==================================================================================================
# 3. ENSEMBLE (probabilistic HyLaCast): mean and spread of 5 members, same four forecasts
# ==================================================================================================
PROB_DIR = os.path.join(dl.OUTPUT_DIR, "probforecaster_hybrid_N8_dt3_M2_K4_e150_ctf2x2_seed1_qkn_phys")   # final model
M_ENS = 5


def compute_ensemble(gpu):
    import torch
    argv = sys.argv
    sys.argv = ["prob_forecaster.py", "--gpu", str(gpu), "--tag-suffix", "qkn_phys", "--seed", "1", "--latent-tag", LATENT_TAG] + FC_TF_ARGS
    import prob_forecaster as pf                 # model, ensemble rollout, decoder of the probabilistic script
    sys.argv = argv
    fc = pf.fc
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = fc.device
    s = np.load(fc.STATS_FILE)
    mean, std, dstd = (torch.from_numpy(s[k]).to(device) for k in ("mean", "std", "dstd"))
    path = next(p for p in (pf.BEST_CKPT, pf.BEST_CRPS_CKPT, pf.LAST_CKPT) if os.path.exists(p))
    ck = torch.load(path, map_location=device)
    model = pf.build_model(dstd); model.load_state_dict(ck["model"]); model.eval()
    ae, grid, normalizer = fc.load_decoder()
    store = type("S", (), {"mean": mean, "std": std})()
    torch.manual_seed(0)
    with torch.no_grad():
        for r in dl.RUN_IDS:
            Z = np.load(os.path.join(dl.DATA_ROOT, "latents", LATENT_TAG, f"run_{r}.npy"), mmap_mode="r")
            ts = [T_INIT - (N_HIST - 1 - i) * DT for i in range(N_HIST)]
            hist = ((torch.from_numpy(np.array(Z[ts])).to(device) - mean) / std)[None]
            ens = pf.rollout_ensemble(model, hist, N_STEPS, dstd, M_ENS, bf16=False)[0]          # (M, k, S, C)
            out = {}
            for name, noise in (("plain", False), ("recon", True)):
                means, stds = [], []
                for L in LEADS_SAVE:
                    x = pf.decode_members(ae, ens[:, L // DT - 1], store)
                    if noise:
                        x = pf.add_recon_noise(x)
                    xp = normalizer.inverse(pf.clamp_log(x))
                    means.append(xp.mean(0).cpu().numpy()); stds.append(xp.std(0, unbiased=True).cpu().numpy())
                out[f"mean_{name}"] = np.stack(means).astype(np.float32)
                out[f"std_{name}"] = np.stack(stds).astype(np.float32)
            np.savez(os.path.join(FIELDS_DIR, f"ens_run_{r}.npz"), leads_saved=np.array(LEADS_SAVE), checkpoint=path, **out)
            print(f"ensemble run {r} saved ({os.path.basename(path)})", flush=True)


def reconstruction_figure(run=4, lead=30, fields=("rho", "T", "Bz", "By", "Ex", "vy")):
    """Vlasiator vs autoencoder reconstruction vs difference for one snapshot (t = 740 s + lead), several fields."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
    grid = dl.Grid()
    D = np.load(os.path.join(FIELDS_DIR, f"run_{run}.npz"))
    li = list(D["leads_saved"]).index(lead)
    extent = [grid.x[0], grid.x[-1], grid.z[0], grid.z[-1]]
    fig, axes = plt.subplots(len(fields), 3, figsize=(6.3, 1.45 * len(fields) + 0.3), sharex=True, sharey=True)
    rows = []
    for i, f in enumerate(fields):
        j = FIELDS.index(f)
        t, rc = D["truth"][li][:, j], D["recon"][li][:, j]
        if f in LOG_FIELDS:
            vn = LogNorm(np.percentile(t, 0.5), np.percentile(t, 99.5)); cm = "viridis"
        else:
            lim = np.percentile(np.abs(t), 99.5); vn = Normalize(-lim, lim); cm = "RdBu_r"
        elim = np.percentile(np.abs(rc - t), 99.5)
        rows.append([f, run, 740 + lead, float(np.sqrt(np.mean((rc - t) ** 2))), float(np.corrcoef(t, rc)[0, 1])])
        for k, (data, nrm, c) in enumerate([(t, vn, cm), (rc, vn, cm), (rc - t, TwoSlopeNorm(0, -elim, elim), "RdBu_r")]):
            ax = axes[i, k]
            im = ax.imshow(grid.flat_to_image(data), origin="lower", extent=extent, norm=nrm, cmap=c, interpolation="nearest")
            ax.set_facecolor("#d9d9d6")
            if i == 0:
                ax.set_title(["Vlasiator", "reconstruction", "reconstruction $-$ Vlasiator"][k])
            if k == 0:
                ax.set_ylabel(f"{LABELS[j]} [{UNITS[j]}]\n$z$ [$R_E$]")
            if i == len(fields) - 1:
                ax.set_xlabel("$x$ [$R_E$]")
            if k in (1, 2):
                cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False)
                cb.ax.tick_params(labelsize=6)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_reconstruction_maps.pdf"), dpi=200); plt.close(fig)
    write_csv("fig_reconstruction_maps.csv", ["field", "run", "time_s", "rmse", "pearson_r"], rows)
    print("reconstruction maps done")


def ensemble_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})
    grid = dl.Grid()
    D = {r: np.load(os.path.join(FIELDS_DIR, f"run_{r}.npz")) for r in dl.RUN_IDS}
    E = {r: np.load(os.path.join(FIELDS_DIR, f"ens_run_{r}.npz")) for r in dl.RUN_IDS}
    leads = list(E[1]["leads_saved"]); li = leads.index(30)
    extent = [grid.x[0], grid.x[-1], grid.z[0], grid.z[-1]]
    rows = []
    for f in ("rho", "Bx", "Ex", "vx"):
        j = FIELDS.index(f)
        fig, axes = plt.subplots(4, 4, figsize=(6.3, 4.9), sharex=True, sharey=True)
        allv = np.concatenate([D[r]["truth"][li][:, j] for r in dl.RUN_IDS])
        if f in LOG_FIELDS:
            vn = LogNorm(np.percentile(allv, 0.5), np.percentile(allv, 99.5)); cm = "viridis"
        else:
            lim = np.percentile(np.abs(allv), 99.5); vn = Normalize(-lim, lim); cm = "RdBu_r"
        err = np.concatenate([E[r]["mean_recon"][li][:, j] - D[r]["truth"][li][:, j] for r in dl.RUN_IDS])
        elim = np.percentile(np.abs(err), 99.5)
        smax = np.percentile(np.concatenate([E[r]["std_recon"][li][:, j] for r in dl.RUN_IDS]), 99.5)
        for i, r in enumerate(dl.RUN_IDS):
            t, m, sd = D[r]["truth"][li][:, j], E[r]["mean_recon"][li][:, j], E[r]["std_recon"][li][:, j]
            rows.append([f, r, float(np.sqrt(np.mean((m - t) ** 2))), float(np.sqrt(np.mean(sd ** 2))),
                         float(np.corrcoef(np.abs(m - t), sd)[0, 1])])
            panels = [(t, vn, cm), (m, vn, cm), (m - t, TwoSlopeNorm(0, -elim, elim), "RdBu_r"), (sd, Normalize(0, smax), "magma")]
            for k, (data, nrm, c) in enumerate(panels):
                ax = axes[i, k]
                ax.imshow(grid.flat_to_image(data), origin="lower", extent=extent, norm=nrm, cmap=c, interpolation="nearest")
                ax.set_facecolor("#d9d9d6")
                if i == 0:
                    ax.set_title(["Vlasiator", "ensemble mean", "mean $-$ Vlasiator", "ensemble spread"][k])
                if k == 0:
                    ax.set_ylabel(f"Run {r}\n$z$ [$R_E$]")
                if i == 3:
                    ax.set_xlabel("$x$ [$R_E$]")
        fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.3, w_pad=0.3)
        for k, (nrm, c, lab) in enumerate([(vn, cm, f"{LABELS[j]} [{UNITS[j]}]"),
                                          (TwoSlopeNorm(0, -elim, elim), "RdBu_r", f"error [{UNITS[j]}]"),
                                          (Normalize(0, smax), "magma", f"spread [{UNITS[j]}]")]):
            a0 = axes[3, [0, 2, 3][k]].get_position(); a1 = axes[3, 1].get_position() if k == 0 else a0
            cax = fig.add_axes([a0.x0, 0.03, a1.x1 - a0.x0, 0.012])
            cb = fig.colorbar(plt.cm.ScalarMappable(norm=nrm, cmap=c), cax=cax, orientation="horizontal")
            cb.set_label(lab); cb.outline.set_visible(False)
        fig.savefig(os.path.join(FIG, f"fig_ens_maps_{f}.pdf"), dpi=200); plt.close(fig)
    write_csv("fig_ens_maps.csv", ["field", "run", "rmse_ens_mean_30s", "rms_spread_30s", "corr_abs_error_spread_30s"], rows)
    print("ensemble maps done; correlation |error| vs spread at 30 s: " +
          ", ".join(f"{x[0]} run{x[1]} {x[4]:.2f}" for x in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--compute-ensemble", action="store_true")
    ap.add_argument("--ensemble", action="store_true", help="only the ensemble figures")
    ap.add_argument("--reconstruction", action="store_true", help="only the reconstruction maps")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    if a.compute:
        compute(a.gpu)
    elif a.compute_ensemble:
        compute_ensemble(a.gpu)
    elif a.ensemble:
        ensemble_figures()
    elif a.reconstruction:
        reconstruction_figure()
    else:
        figures()
        reconstruction_figure()
        if os.path.exists(os.path.join(FIELDS_DIR, "ens_run_1.npz")):
            ensemble_figures()
