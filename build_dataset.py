# ==================================================================================================
# SPACE WEATHER PROJECT - BUILD THE FLOAT32 DATASET
# ==================================================================================================
#
# Converts the raw float64 zarr stores into one memory-mappable file per run:
#
#   <DATA_ROOT>/cache_float32/run_N.npy        (801, 669902, 12) float32, physical units
#   <DATA_ROOT>/cache_float32/run_N_done.npy   (801,) bool, which snapshots are written
#   <DATA_ROOT>/cache_float32/metadata.json
#
# - Only the 669,902 valid cells are stored, in graph node order (see data_loader.py).
# - Values stay in physical units (no log, no normalization), so changing the transform later
#   never requires rebuilding. The float64 originals stay untouched in the zarr stores.
# - The split is NOT baked in: every snapshot of every run is stored, in time order.
# - Resumable: rerun the script after an interruption and it continues where it stopped.
# - At the end a sample of snapshots is compared against the zarr originals.
# ==================================================================================================

import os
import json
import time
import datetime
import numpy as np
from multiprocessing import Pool

import data_loader as dl


N_WORKERS = 8            # parallel readers; zarr decoding is the bottleneck, not the disk
N_VERIFY = 12            # snapshots compared against the zarr originals at the end
SAVE_FLAGS_EVERY = 25    # how often the progress flags are written to disk


def save_flags(run_id, flags):
    tmp = dl.cache_done_path(run_id) + ".tmp.npy"
    np.save(tmp, flags)
    os.replace(tmp, dl.cache_done_path(run_id))


def worker_init():
    global GRID
    GRID = dl.Grid()


def worker_write(task):
    run_id, t = task
    flat = dl.read_snapshot(run_id, t, GRID).astype(np.float32)
    out = np.load(dl.cache_path(run_id), mmap_mode="r+")
    out[t] = flat
    out.flush()
    del out
    return run_id, t


def main():
    os.makedirs(dl.CACHE_DIR, exist_ok=True)
    grid = dl.Grid()
    shape = (dl.N_TIME, grid.n_nodes, dl.N_FEATURES)
    print(f"Output: {dl.CACHE_DIR}")
    print(f"Per run: shape {shape}, float32, {np.prod(shape) * 4 / 1e9:.1f} GB")

    # 1. Create the files (or reopen them) and collect the snapshots still missing.
    flags, todo = {}, []
    for r in dl.RUN_IDS:
        if not os.path.exists(dl.cache_path(r)):
            np.lib.format.open_memmap(dl.cache_path(r), mode="w+", dtype=np.float32, shape=shape)
            save_flags(r, np.zeros(dl.N_TIME, dtype=bool))
        arr = np.load(dl.cache_path(r), mmap_mode="r")
        assert arr.shape == shape and arr.dtype == np.float32, f"existing {dl.cache_path(r)} has wrong shape"
        del arr
        flags[r] = np.load(dl.cache_done_path(r))
        todo += [(r, t) for t in range(dl.N_TIME) if not flags[r][t]]
    print(f"Snapshots to write: {len(todo)} of {len(dl.RUN_IDS) * dl.N_TIME}")

    # 2. Write them in parallel.
    if todo:
        t0 = time.time()
        with Pool(N_WORKERS, initializer=worker_init) as pool:
            for i, (r, t) in enumerate(pool.imap_unordered(worker_write, todo, chunksize=1), 1):
                flags[r][t] = True
                if i % SAVE_FLAGS_EVERY == 0 or i == len(todo):
                    for rr in dl.RUN_IDS:
                        save_flags(rr, flags[rr])
                    rate = i / (time.time() - t0)
                    print(f"  {i}/{len(todo)}  {rate:.2f} snapshots/s  "
                          f"~{(len(todo) - i) / rate / 60:.1f} min left", flush=True)

    # 3. Verify a random sample against the zarr originals.
    print("\nVerifying against zarr originals...")
    rng = np.random.default_rng(1)
    for _ in range(N_VERIFY):
        r, t = int(rng.choice(dl.RUN_IDS)), int(rng.integers(dl.N_TIME))
        ref = dl.read_snapshot(r, t, grid)
        got = dl.read_cached_snapshot(r, t).astype(np.float64)
        rel = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-30)
        ok = np.isfinite(got).all() and rel.max() < 1e-6
        print(f"  run {r} t={t:3d}: max relative difference {rel.max():.1e} {'OK' if ok else 'FAILED'}")
        assert ok, "cache does not match the zarr original"

    # 4. Read speed of the cache.
    times = []
    for _ in range(10):
        r, t = int(rng.choice(dl.RUN_IDS)), int(rng.integers(dl.N_TIME))
        t0 = time.perf_counter()
        dl.read_cached_snapshot(r, t)
        times.append(time.perf_counter() - t0)
    print(f"\nCache read: median {np.median(times) * 1000:.0f} ms per snapshot")

    with open(os.path.join(dl.CACHE_DIR, "metadata.json"), "w") as f:
        json.dump({
            "shape_per_run": list(shape), "dtype": "float32", "units": "physical",
            "features": dl.FEATURES, "feature_units": dl.UNITS,
            "node_order": "valid cells (static.zarr mask == 1) of the (x, z)-transposed image, x-major; "
                          "matches graph/*/g2m_edge_index after removing the mesh offset",
            "time": "index t = seconds since run start, 1 s cadence",
            "source": [dl.run_path(r) for r in dl.RUN_IDS],
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2)
    print("DATASET COMPLETE")


if __name__ == "__main__":
    main()
