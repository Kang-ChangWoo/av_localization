#!/usr/bin/env bash
# REQUIRES: workspace/hssd_root/manifests/scene_splits_v1.json
set -euo pipefail
py=/opt/conda/envs/shared_audio/bin/python
out=outputs/hssd_research
test -n "${CUDA_VISIBLE_DEVICES:-}"
models=()
for seed in 0 1; do
    for arm in twin control; do
        run="$out/colleague_ft/${arm}_scratch_s${seed}_40ep"
        if [[ ! -e $run ]]; then
            "$py" -u hssd_research/finetune_twin_align.py --init scratch --lr 1e-3 --epochs 40 \
                --arm "$arm" --seed "$seed" --device cuda --run-suffix _40ep
        fi
        test -s "$run/ep40.pt"
        models+=("${arm}_s${seed}=$run/ep40.pt")
    done
done
"$py" -u hssd_research/lite_fused_eval.py --tag _scratch40 --ckpts colleague=colleague "${models[@]}"
grids="$out/lite_fused_perscene"
"$py" -u hssd_research/pairwise_lite.py --protocol scratch40 --summary "$out/scratch40_pairs.json" \
    "$grids/twin_s0_scratch40.npz" "$grids/control_s0_scratch40.npz" \
    "$grids/twin_s1_scratch40.npz" "$grids/control_s1_scratch40.npz"
