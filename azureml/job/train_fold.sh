#!/usr/bin/env bash
# Runs inside the Azure ML job: same code, data and settings as the Kaggle notebook, one fold only.
set -euo pipefail
arm=$1 want=$2 out=$3

stamp() { echo "$1,$(date -u +%FT%TZ)" | tee -a "$out/times.csv"; }

mkdir -p "$out"
stamp started
# Stop at once if the GPU is missing, instead of paying for a slow CPU run.
python - "$want" <<'PY'
import sys, torch
print(torch.__version__, torch.cuda.is_available())
assert sys.argv[1] == "cpu" or torch.cuda.is_available(), "no GPU in this job"
PY
git clone -q --branch eval-plan-v1 https://github.com/Pranav240/lesion-lab.git /tmp/lesion-lab
python -m pip install -q "matplotlib>=3.9" "numpy>=1.26" "pandas>=2.2" "pillow>=10.4" "scikit-learn>=1.5" "seaborn>=0.13"
python -m pip install -q --no-deps -e /tmp/lesion-lab
export LESIONLAB_DATA=/tmp/data
stamp installed
python -m lesionlab.cli download
python -m lesionlab.cli prepare
stamp data_ready
python -m lesionlab.cli train --arms "$arm" --folds 0 --runs /tmp/runs --workers 4
stamp trained
cp -r /tmp/runs/. "$out/"
stamp saved
