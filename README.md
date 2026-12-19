# HyLaCast: latent-space emulation of global hybrid-Vlasov simulations

HyLaCast (Hybrid Latent Forecaster) is a latent-space emulator for the Vlasiator simulations of the solar
wind–magnetosphere interaction released by Holmberg et al. (2026). It consists of

- a **hybrid convolutional–graph autoencoder** that compresses each snapshot (669,902 cells, 12 quantities)
  into a latent state on an 84 × 126 token grid, trained with physics-informed losses on the ideal gas law,
  the magnetic divergence, and Ohm's law with the Hall term;
- a **latent forecaster** (convolutional U-Net with a Transformer bottleneck plus a Graph-FM-type processor)
  that advances the latent state in steps of 3 s;
- a **probabilistic forecaster** trained with the fair CRPS that produces ensemble forecasts.

This repository contains the code used for the paper (in preparation), from data preparation to the figures.

## Installation

Python 3.12 and a CUDA GPU are required (all results were produced on one NVIDIA A100 80 GB).

```bash
git clone https://github.com/PanagiotisSakellariou/HyLaCast.git
cd HyLaCast
pip install -r requirements.txt
```

## Data

The four Vlasiator runs are available on Hugging Face
([deinal/spacecast-data](https://huggingface.co/datasets/deinal/spacecast-data), CC BY 4.0, about 100 GB):

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="deinal/spacecast-data", repo_type="dataset", local_dir="data")
```

By default the code expects this folder at `HyLaCast/data`; to use another location, set
`export HYLACAST_DATA=/path/to/data`. Exported latent states are written to `$HYLACAST_DATA/latents`, and all
checkpoints, logs, and metrics to `outputs/`.

## Reproducing the paper

The scripts in `scripts/` contain the exact commands of every run in the paper. Select the GPU with `GPU=<index>`:

| Script | Content | Approx. time on one otherwise idle A100 |
|---|---|---|
| `01_build_dataset.sh` | float32 cache of the four runs | about 1 h |
| `02_autoencoders.sh` | final hybrid autoencoder, stand-alone branches, physics ablation, decoder ablation | 46 h per autoencoder |
| `03_forecasters.sh` | final forecaster (3 s), time-step sweep (1, 2, 5, 10 s), physics ablation | 14–16 h per forecaster |
| `04_probabilistic.sh` | probabilistic forecaster, ensemble-size and calibration evaluations | about 1 day per forecaster |
| `05_heldout_runs.sh` | models retrained without run 3 or run 4 | per run: as above |
| `06_joint_training.sh` | joint training with the two-phase scheme of Nellas et al. (2023) | about 2 days per variant |
| `07_figures.sh` | forecast and ensemble fields, all figures and tables | 1–2 h |
| `08_timing.sh` | inference times of HyLaCast (and of Graph-FM/EFM with the SpaceCast code) | < 1 h |

The scripts must run in this order (the forecasters use the latent states exported by the autoencoders).
For example:

```bash
GPU=0 bash scripts/01_build_dataset.sh
GPU=0 bash scripts/02_autoencoders.sh
```

### Memory requirements

By default the scripts load all training snapshots into RAM once (about 96 GB), which is fastest. With
`PRELOAD=0`, the autoencoder and joint trainings instead read each snapshot from the memory-mapped disk cache when it
is needed, and about 32 GB of RAM is enough; training is then slower if the disk is slow (about twice as slow for the
joint training on a network disk). The forecasters always keep the latent states of all runs in RAM (about 17 GB).

```bash
PRELOAD=0 GPU=0 bash scripts/02_autoencoders.sh
```

On the GPU, the joint training needs about 45 GB and the other runs less (one NVIDIA A100 80 GB was used).

Every training run writes a folder `outputs/<model>_<tag>/` with its configuration (`config.json`), training log,
best checkpoint, and test metrics. The test metrics are computed at the end of each training; add
`--skip-training` to a command to repeat only the evaluation.

### Comparison with Graph-FM and Graph-EFM

The figures compare HyLaCast with the published test metrics of Graph-FM and Graph-EFM. Download the folder
`metrics` from [deinal/spacecast-models](https://huggingface.co/deinal/spacecast-models) to
`paper_reference/spacecast_models/metrics` before running `07_figures.sh`. The same-GPU timing of Graph-FM and
Graph-EFM (`08_timing.sh`) requires a clone of [SpaceCast](https://github.com/fmihpc/spacecast) with the released
checkpoints; see the comments in the script.

## Code overview

| File | Content |
|---|---|
| `data_loader.py` | data paths, train/validation/test splits, normalization, graph loading |
| `build_dataset.py` | conversion of the zarr stores to a float32 cache |
| `models.py` | convolutional, graph, and hybrid autoencoders; building blocks |
| `physics_losses.py` | residuals of the gas law, magnetic divergence, and Ohm's law; residual-matching loss |
| `reconstructor.py` | autoencoder training, evaluation, and export of latent states |
| `forecaster.py` | latent forecaster training and evaluation (protocols `long`, `paper`, `spacecast`) |
| `prob_forecaster.py` | probabilistic forecaster (CRPS), ensemble evaluation |
| `joint_training.py` | joint training of autoencoder and forecaster (Nellas et al. 2023) |
| `fusion_ablation.py` | evaluation of the hybrid autoencoder with different decoder combinations |
| `calibration_uncertainty.py` | block-bootstrap uncertainty of the ensemble calibration |
| `paper/` | scripts that produce the figures and tables of the paper |
| `timing/` | same-GPU timing of the SpaceCast models |

Held-out-run experiments are selected with environment variables: `SW_SPLIT_MODE=run SW_HELD_OUT_RUN=3`
trains on the other three runs and tests on run 3 (the default `SW_SPLIT_MODE=time` uses the chronological split
of Holmberg et al.: 0–719 s training, 720–739 s validation, 740–800 s test in every run).

## References

- D. Holmberg et al., *Deterministic and probabilistic neural surrogates of global hybrid-Vlasov simulations*,
  Mach. Learn.: Sci. Technol. 7, 055036 (2026).
- I. Zaitsev et al., *Vlasiator Dataset for Machine Learning Studies*, Hugging Face (2025),
  doi:10.57967/hf/7027.
- I. A. Nellas et al., *Two phase cooperative learning for supervised dimensionality reduction*,
  Pattern Recognition 144, 109871 (2023).

## License

The code is released under the MIT License (see `LICENSE`). The Vlasiator dataset is distributed under CC BY 4.0
by its authors.
