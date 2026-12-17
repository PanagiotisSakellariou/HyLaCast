#!/bin/bash
# Fields and ensembles for the maps (GPU), then all figures and tables of the paper (paper/figures, paper/tables).
# The Graph-FM/EFM reference metrics must be in paper_reference/spacecast_models/metrics (see README).
source "$(dirname "$0")/common.sh"
python -u paper/make_forecast_figures.py --compute --gpu $GPU
python -u paper/make_forecast_figures.py --compute-ensemble --gpu $GPU
python -u paper/make_forecast_figures.py
python -u paper/make_result_figures.py
