#!/usr/bin/env bash
set -euo pipefail

competition="${1:-boxing-action-recognition-challenge}"
mkdir -p data
kaggle competitions download -c "$competition" -p data
unzip -n "data/${competition}.zip" -d data

