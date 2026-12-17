# ==================================================================================================
# SPACE WEATHER PROJECT - SHARED DATA CODE
# ==================================================================================================
#
# Everything that touches the Vlasiator data lives here, so every script (data_check, reconstructor,
# forecaster, evaluate_rollout) loads, transforms and normalizes the data in exactly the same way.
#
# Data layout on disk (raw SpaceCast / Vlasiator stores)
# -------------------------------------------------------
#   run_N.zarr/<field>   shape (time=801, z=671, x=1006), float64, 1 s between snapshots
#   static.zarr/mask     shape (z, x), 1 = valid cell, 0 = inside the inner boundary (fields are NaN)
#   graph/<name>/*.pt    Neural-LAM graphs (grid -> mesh -> grid)
#
# Grid node ordering (verified in data_check.py)
# ----------------------------------------------
# The graph files use only the 669,902 valid cells, ordered x-major: the image is transposed to
# (x, z), flattened, and masked. Every flat array in this project uses that same order, so node i
# of a snapshot is node i of the graph.
#
# Transform applied to the 12 fields
# ----------------------------------
#   rho, P, T  -> log10 (they are strictly positive and span several orders of magnitude)
#   all fields -> (value - mean) / std, with mean/std computed on the TRAINING split only
# ==================================================================================================

import os
import numpy as np
import torch
import zarr
from torch.utils.data import Dataset


# ==================================================================================================
# PATHS AND CONSTANTS
# ==================================================================================================

# Folder with the SpaceCast/Vlasiator data (run_N.zarr, static.zarr, graph/) from
# https://huggingface.co/datasets/deinal/spacecast-data . Set HYLACAST_DATA to use another location.
DATA_ROOT = os.environ.get("HYLACAST_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
STATIC_PATH = os.path.join(DATA_ROOT, "static.zarr")
GRAPH_ROOT = os.path.join(DATA_ROOT, "graph")
RUN_IDS = [1, 2, 3, 4]


# Float32 cache built by build_dataset.py: one file per run, shape (801, N_valid, 12), physical units,
# graph node order. The original float64 zarr stores are never modified.
CACHE_DIR = os.path.join(DATA_ROOT, "cache_float32")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
# The split can be switched without editing code: SW_SPLIT_MODE=run python ...  (see TRAIN / VAL / TEST SPLIT)
SPLIT_MODE = os.environ.get("SW_SPLIT_MODE", "time")
# Held-out run of SPLIT_MODE = "run" (environment variable SW_HELD_OUT_RUN, default 3)
HELD_OUT_RUN = int(os.environ.get("SW_HELD_OUT_RUN", "3"))
# normalization statistics come from the training split, so each split (and held-out run) has its own file;
# run 3 keeps the original name norm_stats_run.npz
NORM_STATS_FILE = os.path.join(OUTPUT_DIR, "norm_stats.npz" if SPLIT_MODE == "time" else
                               f"norm_stats_{SPLIT_MODE}.npz" if HELD_OUT_RUN == 3 else
                               f"norm_stats_{SPLIT_MODE}{HELD_OUT_RUN}.npz")

# Same feature order as the SpaceCast yaml files.
FEATURES = ["Bx", "By", "Bz", "Ex", "Ey", "Ez", "vx", "vy", "vz", "rho", "P", "T"]
UNITS = ["nT", "nT", "nT", "mV/m", "mV/m", "mV/m", "km/s", "km/s", "km/s", "1/cm^3", "nPa", "MK"]
LOG_FEATURES = ["rho", "P", "T"]
LOG_MASK = np.array([f in LOG_FEATURES for f in FEATURES])
N_FEATURES = len(FEATURES)

N_TIME = 801
DT_SECONDS = 1.0

# Mesh nodes come first in the Neural-LAM edge files, grid nodes are numbered after them.
# load_graph() removes this offset so grid and mesh indices both start at 0.


def run_path(run_id):
    return os.path.join(DATA_ROOT, f"run_{run_id}.zarr")


# ==================================================================================================
# TRAIN / VAL / TEST SPLIT
# ==================================================================================================
#
# SPLIT_MODE = "time": every run is split in time like the SpaceCast yaml files
#                      train 0-719 s, val 720-739 s, test 740-800 s.
# SPLIT_MODE = "run" : one whole run is held out for testing (unseen solar-wind density), the
#                      other runs are split into train / val in time.
#
# "time" is the default (the paper's split). "run" is chosen with the environment variable
# SW_SPLIT_MODE=run (defined above, next to NORM_STATS_FILE): train runs 1, 2, 4 at 0-720 s, validate on
# their last 80 s (721-800 s), test on all 801 s of run 3. SW_HELD_OUT_RUN=4 holds out run 4 instead
# (highest density: extrapolation instead of interpolation).

TIME_SPLIT = {"train": (0, 720), "val": (720, 740), "test": (740, N_TIME)}
RUN_MODE_VAL_FRACTION = 0.1


def get_split(name, mode=None):
    """Return a list of (run_id, time_index) pairs for 'train', 'val' or 'test' (mode None = SPLIT_MODE)."""
    mode = mode or SPLIT_MODE
    if mode == "time":
        start, end = TIME_SPLIT[name]
        return [(r, t) for r in RUN_IDS for t in range(start, end)]

    if mode == "run":
        if name == "test":
            return [(HELD_OUT_RUN, t) for t in range(N_TIME)]
        n_val = int(round(N_TIME * RUN_MODE_VAL_FRACTION))
        start, end = (0, N_TIME - n_val) if name == "train" else (N_TIME - n_val, N_TIME)
        return [(r, t) for r in RUN_IDS if r != HELD_OUT_RUN for t in range(start, end)]

    raise ValueError(f"Unknown SPLIT_MODE: {mode}")


# ==================================================================================================
# GRID: MASK, COORDINATES, FLATTEN / UNFLATTEN
# ==================================================================================================

class Grid:
    """
    Holds the mask and coordinates, and converts between images and flat node arrays.

    image : (..., z, x)   as stored in the zarr files
    flat  : (N_valid, ...) graph node order (x-major, valid cells only)
    """

    def __init__(self, static_path=STATIC_PATH):
        static = zarr.open_group(static_path, mode="r")
        self.x = np.asarray(static["x"][:], dtype=np.float64)          # (1006,) in Re
        self.z = np.asarray(static["z"][:], dtype=np.float64)          # (671,)  in Re
        self.mask = np.asarray(static["mask"][:]).astype(bool)         # (z, x)
        self.nz, self.nx = self.mask.shape

        # Indices of valid cells in the flattened (x, z) image = graph node order.
        self.flat_index = np.flatnonzero(self.mask.T.ravel())
        self.n_nodes = self.flat_index.size

        # Coordinates of every node, in Re.
        xx, zz = np.meshgrid(self.x, self.z)                            # both (z, x)
        self.node_x = self.image_to_flat(xx)
        self.node_z = self.image_to_flat(zz)
        self.node_r = np.sqrt(self.node_x**2 + self.node_z**2)

    def image_to_flat(self, image):
        """(..., z, x) -> (N_valid, ...)"""
        image = np.asarray(image)
        lead = image.shape[:-2]
        as_xz = np.swapaxes(image, -1, -2).reshape(*lead, self.nx * self.nz)
        return np.moveaxis(as_xz[..., self.flat_index], -1, 0)

    def flat_to_image(self, flat, fill=np.nan):
        """(N_valid, ...) -> (..., z, x), with `fill` outside the mask."""
        flat = np.asarray(flat)
        trail = flat.shape[1:]
        out = np.full((self.nx * self.nz,) + trail, fill, dtype=np.result_type(flat.dtype, np.float32))
        out[self.flat_index] = flat
        out = out.reshape((self.nx, self.nz) + trail)                  # (x, z, ...)
        out = np.moveaxis(out, (0, 1), (-1, -2))                       # (..., z, x)
        return out

    def static_node_features(self):
        """Standardized (x, z, r) per node, (N_valid, 3) float32. Network input, not a target."""
        feats = np.stack([self.node_x, self.node_z, self.node_r], axis=-1)
        feats = (feats - feats.mean(0)) / feats.std(0)
        return feats.astype(np.float32)


# ==================================================================================================
# READING SNAPSHOTS
# ==================================================================================================

_RUN_CACHE = {}


def open_run(run_id):
    """Open a run store once and keep it open (zarr groups are cheap to keep around)."""
    if run_id not in _RUN_CACHE:
        _RUN_CACHE[run_id] = zarr.open_group(run_path(run_id), mode="r")
    return _RUN_CACHE[run_id]


def read_snapshot_image(run_id, t):
    """Raw physical fields as an image, (12, z, x) float64, NaN inside the inner boundary."""
    store = open_run(run_id)
    return np.stack([store[f][t] for f in FEATURES], axis=0)


def read_snapshot(run_id, t, grid):
    """Raw physical fields in graph node order, (N_valid, 12) float64. Reads the zarr store (slow)."""
    return grid.image_to_flat(read_snapshot_image(run_id, t))


# ==================================================================================================
# FLOAT32 CACHE (FAST READS)
# ==================================================================================================
#
# Opened as memory maps: nothing is loaded into RAM until a snapshot is indexed, and then only that
# snapshot (32 MB) is read from disk. Works the same on a 32 GB laptop and on the server.

def cache_path(run_id):
    return os.path.join(CACHE_DIR, f"run_{run_id}.npy")


def cache_done_path(run_id):
    return os.path.join(CACHE_DIR, f"run_{run_id}_done.npy")


def cache_is_complete():
    for r in RUN_IDS:
        if not (os.path.exists(cache_path(r)) and os.path.exists(cache_done_path(r))):
            return False
        if not np.load(cache_done_path(r)).all():
            return False
    return True


_CACHE = {}


def open_cached_run(run_id):
    """Memory map of one run, (801, N_valid, 12) float32. Opened lazily once per process."""
    if run_id not in _CACHE:
        _CACHE[run_id] = np.load(cache_path(run_id), mmap_mode="r")
    return _CACHE[run_id]


def read_cached_snapshot(run_id, t):
    """(N_valid, 12) float32, physical units."""
    return np.array(open_cached_run(run_id)[t])


def read_cached_window(run_id, t_start, t_end):
    """Consecutive snapshots t_start..t_end-1 of one run, (T, N_valid, 12) float32, physical units."""
    return np.array(open_cached_run(run_id)[t_start:t_end])


# ==================================================================================================
# TRANSFORM + NORMALIZATION
# ==================================================================================================

def to_model_space(phys, mean, std):
    """Physical units -> normalized network space. phys: (N, 12)."""
    out = np.array(phys, dtype=np.float64, copy=True)
    out[:, LOG_MASK] = np.log10(out[:, LOG_MASK])
    return ((out - mean) / std).astype(np.float32)


def to_physical_space(norm, mean, std):
    """Normalized network space -> physical units. norm: (N, 12) numpy or torch."""
    if torch.is_tensor(norm):
        mean_t = torch.as_tensor(mean, dtype=norm.dtype, device=norm.device)
        std_t = torch.as_tensor(std, dtype=norm.dtype, device=norm.device)
        log_t = torch.as_tensor(LOG_MASK, device=norm.device)
        out = norm * std_t + mean_t
        return torch.where(log_t, torch.pow(10.0, out), out)
    out = np.asarray(norm, dtype=np.float64) * std + mean
    out[:, LOG_MASK] = 10.0 ** out[:, LOG_MASK]
    return out


class Normalizer(torch.nn.Module):
    """
    Physical <-> normalized conversion in torch, so it runs on the GPU right before the network.
    Works on any tensor whose last dimension is the 12 features.
    """

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.register_buffer("log_mask", torch.as_tensor(LOG_MASK))

    # torch.where evaluates BOTH branches and backpropagates through both. The unused branch
    # (log of a negative vx, 10^x of a large vx) must therefore get a harmless input, otherwise
    # its inf/NaN turns the gradient into NaN even though the forward value is fine.

    def forward(self, phys):
        """physical -> normalized"""
        safe = torch.where(self.log_mask, phys.clamp_min(1e-30), torch.ones_like(phys))
        x = torch.where(self.log_mask, torch.log10(safe), phys)
        return (x - self.mean) / self.std

    def inverse(self, norm):
        """normalized -> physical"""
        x = norm * self.std + self.mean
        safe = torch.where(self.log_mask, x, torch.zeros_like(x))
        return torch.where(self.log_mask, torch.pow(10.0, safe), x)


def compute_norm_stats(pairs, grid, stride=10, save_path=NORM_STATS_FILE):
    """
    Per-feature mean/std in the transformed (log) space over the given (run, t) pairs.
    Uses every `stride`-th pair; neighbouring seconds are almost identical, so this loses nothing.
    """
    total = np.zeros(N_FEATURES)
    total_sq = np.zeros(N_FEATURES)
    count = 0
    used = pairs[::stride]
    for i, (run_id, t) in enumerate(used):
        x = read_snapshot(run_id, t, grid)
        x[:, LOG_MASK] = np.log10(x[:, LOG_MASK])
        total += x.sum(0)
        total_sq += (x**2).sum(0)
        count += x.shape[0]
        if (i + 1) % 20 == 0 or i + 1 == len(used):
            print(f"  stats: {i + 1}/{len(used)} snapshots")
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 1e-24))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, mean=mean, std=std, features=np.array(FEATURES),
             log_features=np.array(LOG_FEATURES), n_snapshots=len(used), split_mode=SPLIT_MODE)
    return mean, std


def compute_norm_stats_cached(pairs, save_path, stride=10):
    """As compute_norm_stats, from the float32 cache (fast). Used for split modes other than "time"."""
    total, total_sq, count = np.zeros(N_FEATURES), np.zeros(N_FEATURES), 0
    used = pairs[::stride]
    for i, (run_id, t) in enumerate(used):
        x = read_cached_snapshot(run_id, t).astype(np.float64)
        x[:, LOG_MASK] = np.log10(np.maximum(x[:, LOG_MASK], 1e-30))
        total += x.sum(0); total_sq += (x ** 2).sum(0); count += x.shape[0]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-24))
    np.savez(save_path, mean=mean, std=std, features=np.array(FEATURES), log_features=np.array(LOG_FEATURES),
             n_snapshots=len(used), split_mode=SPLIT_MODE)
    print(f"Normalization statistics of the '{SPLIT_MODE}' training split ({len(used)} snapshots) -> {save_path}")
    return mean, std


def load_norm_stats(path=NORM_STATS_FILE):
    if not os.path.exists(path) and SPLIT_MODE != "time" and path == NORM_STATS_FILE:
        compute_norm_stats_cached(get_split("train"), path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run data_check.py first to compute it.")
    d = np.load(path)
    if list(d["features"]) != FEATURES:
        raise ValueError("Feature list in norm_stats.npz does not match FEATURES.")
    return d["mean"], d["std"]


# ==================================================================================================
# GRAPH
# ==================================================================================================

def load_graph(name="simple"):
    """
    Load a Neural-LAM graph with zero-based indices for both grid and mesh nodes.

    Returns a dict:
      g2m_edge_index (2, E)  row 0 = grid node, row 1 = mesh node
      m2g_edge_index (2, E)  row 0 = mesh node, row 1 = grid node
      g2m_features, m2g_features (E, 3)
      m2m_edge_index, m2m_features, mesh_features : lists, one entry per mesh level
      (the 'hierarchical' graph also has mesh_up_* and mesh_down_* lists)
    """
    path = os.path.join(GRAPH_ROOT, name)
    graph = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".pt"):
            graph[f[:-3]] = torch.load(os.path.join(path, f), map_location="cpu", weights_only=False)

    n_mesh = graph["mesh_features"][0].shape[0]   # finest mesh level
    graph["g2m_edge_index"] = graph["g2m_edge_index"].long().clone()
    graph["m2g_edge_index"] = graph["m2g_edge_index"].long().clone()
    graph["g2m_edge_index"][0] -= n_mesh
    graph["m2g_edge_index"][1] -= n_mesh

    for k, v in graph.items():
        if isinstance(v, list):
            graph[k] = [t.long() if "edge_index" in k else t.float() for t in v]
        elif torch.is_tensor(v) and "features" in k:
            graph[k] = v.float()
    graph["n_mesh"] = n_mesh
    return graph


# ==================================================================================================
# DATASETS
# ==================================================================================================

def available_ram_bytes():
    """MemAvailable from /proc/meminfo (Linux): free RAM + file cache the system can release."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


class SnapshotDataset(Dataset):
    """
    One snapshot per item from the float32 cache, used by Phase 1 and by the latent export.
    Values are in PHYSICAL units; normalize on the GPU with Normalizer.

    item = {"x": (N_valid, 12) float32, "run": int, "t": int}

    Shuffling: pass shuffle=True to the DataLoader. Every item is one contiguous block in the cache,
    so random order costs the same as sequential order.

    preload=False : read each snapshot from the disk cache when it is needed (works with 32 GB RAM).
    preload=True  : read all snapshots into RAM once at the start (train split = ~93 GB). The disk
                    (e.g. a network disk) is then read only once instead of once per epoch.
                    Refuses to start if the RAM is not enough (keeps ram_margin_gb free).
                    Use num_workers=0 in the DataLoader: items are copied from RAM, no disk reads.
    """

    def __init__(self, pairs, preload=False, ram_margin_gb=32):
        self.pairs = list(pairs)
        self.data = None
        if preload:
            self._preload(ram_margin_gb)

    def _preload(self, ram_margin_gb):
        import time
        n_valid = open_cached_run(self.pairs[0][0]).shape[1]
        need = len(self.pairs) * n_valid * N_FEATURES * 4
        avail = available_ram_bytes()
        avail_txt = f"{avail / 1e9:.0f} GB" if avail is not None else "unknown"
        print(f"Preloading {len(self.pairs)} snapshots into RAM: {need / 1e9:.1f} GB "
              f"(available: {avail_txt})", flush=True)
        if avail is not None and need > avail - ram_margin_gb * 1e9:
            raise MemoryError(f"Preload needs {need / 1e9:.1f} GB but only {avail / 1e9:.0f} GB is available "
                              f"(keeping {ram_margin_gb} GB free). Set preload=False.")
        self.data = np.empty((len(self.pairs), n_valid, N_FEATURES), dtype=np.float32)
        # Group consecutive times of the same run and read them as one sequential block.
        t0, i, done = time.time(), 0, 0
        while i < len(self.pairs):
            run_id, t_start = self.pairs[i]
            j = i + 1
            while (j < len(self.pairs) and j - i < 32 and self.pairs[j][0] == run_id
                   and self.pairs[j][1] == self.pairs[j - 1][1] + 1):
                j += 1
            self.data[i:j] = open_cached_run(run_id)[t_start:t_start + (j - i)]
            done += j - i
            if done % 320 < j - i or j == len(self.pairs):
                el = time.time() - t0
                print(f"  {done}/{len(self.pairs)} snapshots  {el:.0f} s  "
                      f"({done * n_valid * N_FEATURES * 4 / 1e6 / max(el, 1e-6):.0f} MB/s)", flush=True)
            i = j

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        run_id, t = self.pairs[i]
        if self.data is not None:
            return {"x": torch.from_numpy(self.data[i]), "run": run_id, "t": t}
        return {"x": torch.from_numpy(read_cached_snapshot(run_id, t)), "run": run_id, "t": t}
