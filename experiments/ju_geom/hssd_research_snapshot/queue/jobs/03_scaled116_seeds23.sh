#!/usr/bin/env bash
# REQUIRES: outputs/hssd_research/encoder_runs/scaled116_s0/best_ep5.pt
# REQUIRES: outputs/hssd_research/encoder_runs/scaled116_s1/best.pt
set -euo pipefail
py=/opt/conda/envs/shared_audio/bin/python
runs="$PWD/outputs/hssd_research/encoder_runs"
test -n "${CUDA_VISIBLE_DEVICES:-}"
for seed in 2 3; do
    run="$runs/scaled116_s$seed"
    if [[ ! -e $run ]]; then
        "$py" -u hssd_research/train_encoder_scaled.py --tag scaled116 --seed "$seed" --epochs 6 --device cuda
    fi
    test -s "$run/best.pt"
done
"$py" -u hssd_research/lite_eval.py --encoders "many116_ep5=$runs/scaled116_s0/best_ep5.pt" \
    "s1=$runs/scaled116_s1/best.pt" "s2=$runs/scaled116_s2/best.pt" "s3=$runs/scaled116_s3/best.pt" \
    --tag _seeds23 --parity-baseline .386
