#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

data_dir=${1:-data}
output_dir=${2:-runs/formal}
seed=${3:-3314}
epochs=${4:-20}
precision=${5:-bf16}
batch=${6:-128}
conv_lr=${7:-}

options=()
if [[ -n "$conv_lr" ]]; then
    options=(--conv-lr "$conv_lr")
fi

python -u data_svhn.py --data "$data_dir"
for group in baseline fc_only all_layers; do
    run="$output_dir/$group-$seed"
    if [[ -f "$run/result.json" ]]; then
        echo "Skipping completed run: $run"
        continue
    fi
    mkdir -p "$run"
    resume=()
    if [[ -f "$run/latest.pt" ]]; then
        resume=(--resume)
    fi
    python -u train.py --data "$data_dir" --out "$run" --group "$group" \
        --seed "$seed" --epochs "$epochs" --precision "$precision" \
        --batch-size "$batch" "${options[@]}" "${resume[@]}" 2>&1 | tee -a "$run/train.log"
    python summarize.py --runs "$output_dir" --out "$output_dir/report"
done
