#!/usr/bin/env bash
# REQUIRES: workspace/hssd_root/UnLoc/evaluation_checkpoints/epoch020/model.ckpt
# REQUIRES: workspace/hssd_root/UnLoc/pretrained/depth_anything_v2_metric_hypersim_vitl.pth
# REQUIRES: /root/storage/implementation/shared_audio/av_localization/UnLoc/modules/depth_net_pl.py
# REQUIRES: outputs/hssd_research/colleague_ft/control_s0/ep4.pt
# REQUIRES: outputs/hssd_research/colleague_ft/twin_s0/ep4.pt
set -euo pipefail
py=/opt/conda/envs/shared_audio/bin/python
out=outputs/hssd_research
test -n "${CUDA_VISIBLE_DEVICES:-}"
/opt/conda/envs/unloc/bin/python -u hssd_research/unloc_depth_infer.py || {
    status=$?
    # A measured pilot mismatch completes Q1 with a preregistered Stop.
    if [[ $status == 3 ]]; then
        exit 0
    fi
    exit "$status"
}
"$py" -u hssd_research/lite_vision_gt.py --pred-dir "$out/vision_pred/val"
"$py" -u hssd_research/lite_fused_eval.py --vision vpred --tag _vpred --ckpts colleague=colleague \
    "control_s0_ep4=$out/colleague_ft/control_s0/ep4.pt" "twin_s0_ep4=$out/colleague_ft/twin_s0/ep4.pt"
"$py" -u hssd_research/pairwise_lite.py \
    "$out/lite_fused_perscene/twin_s0_ep4_vpred.npz" "$out/lite_fused_perscene/control_s0_ep4_vpred.npz"
