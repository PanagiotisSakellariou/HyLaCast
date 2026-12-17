#!/bin/bash
# Converts the downloaded zarr stores into float32 memory-mappable files (<HYLACAST_DATA>/cache_float32).
source "$(dirname "$0")/common.sh"
python -u build_dataset.py
