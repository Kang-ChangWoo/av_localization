#!/usr/bin/env bash
# REQUIRES: outputs/hssd_research/lite_fused_perscene/twin_s0_ep4_cycle13ps.npz
# REQUIRES: outputs/hssd_research/lite_fused_perscene/control_s0_ep4_cycle13ps.npz
# REQUIRES: outputs/hssd_research/lite_fused_perscene/twin_s1_ep6_cycle13ps.npz
# REQUIRES: outputs/hssd_research/lite_fused_perscene/control_s1_ep6_cycle13ps.npz
# REQUIRES: outputs/hssd_research/lite_fused_perscene/twin_s2_ep6_cycle13ps.npz
# REQUIRES: outputs/hssd_research/lite_fused_perscene/control_s2_ep6_cycle13ps.npz
set -euo pipefail
py=/opt/conda/envs/shared_audio/bin/python
out=outputs/hssd_research
test -n "${CUDA_VISIBLE_DEVICES:-}"
models=()
for seed in 3 4; do
    for arm in twin control; do
        run="$out/colleague_ft/${arm}_s${seed}"
        if [[ ! -e $run ]]; then
            "$py" -u hssd_research/finetune_twin_align.py --arm "$arm" --seed "$seed" --epochs 6 --device cuda
        fi
        test -s "$run/ep6.pt"
        models+=("${arm}_s${seed}_ep6=$run/ep6.pt")
    done
done
"$py" -u hssd_research/lite_fused_eval.py --tag _cycle13_seeds34 --ckpts colleague=colleague "${models[@]}"
grids="$out/lite_fused_perscene"
"$py" -u hssd_research/pairwise_lite.py --protocol cycle13 --summary "$out/cycle13_seeds34_pairs.json" \
    "$grids/twin_s0_ep4_cycle13ps.npz" "$grids/control_s0_ep4_cycle13ps.npz" \
    "$grids/twin_s1_ep6_cycle13ps.npz" "$grids/control_s1_ep6_cycle13ps.npz" \
    "$grids/twin_s2_ep6_cycle13ps.npz" "$grids/control_s2_ep6_cycle13ps.npz" \
    "$grids/twin_s3_ep6_cycle13_seeds34.npz" "$grids/control_s3_ep6_cycle13_seeds34.npz" \
    "$grids/twin_s4_ep6_cycle13_seeds34.npz" "$grids/control_s4_ep6_cycle13_seeds34.npz"
