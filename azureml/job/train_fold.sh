#!/usr/bin/env bash
# Runs inside the Azure ML job: same code, data and settings as the Kaggle notebook, one fold only.
set -euo pipefail
arm=$1 out=$2

stamp() { echo "$1,$(date -u +%FT%TZ)" | tee -a "$out/times.csv"; }

mkdir -p "$out"
stamp started
lscpu | grep -E "Model name|^CPU\(s\)" | tee "$out/machine.txt"
git clone -q --branch eval-plan-v1 https://github.com/Pranav240/lesion-lab.git /tmp/lesion-lab
# The PyTorch version Kaggle used, built for the CPU.
python -m pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q -e /tmp/lesion-lab
python -m pip freeze > "$out/packages.txt"
export LESIONLAB_DATA=/tmp/data
stamp installed
python -m lesionlab.cli download
python -m lesionlab.cli prepare
stamp data_ready
python -m lesionlab.cli train --arms "$arm" --folds 0 --runs /tmp/runs --workers 4
stamp trained
cp -r /tmp/runs/. "$out/"
stamp saved
