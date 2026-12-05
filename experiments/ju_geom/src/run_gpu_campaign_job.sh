#!/usr/bin/env bash
# Start one detached campaign job after its card has been published on the board.
set -euo pipefail
cd "$(dirname "$0")/.."
job=$1
gpu=$2
case "$job" in
    J[123]) cycle=26; offset=1; budget=1800 ;;
    J[456]) cycle=26b; offset=4; budget=1800 ;;
    J[789]) cycle=28; offset=7; budget=1800 ;;
    *) exit 2 ;;
esac
seed=$(( ${job#J} - offset ))
logs=outputs/hssd_research/logs
py=/opt/conda/envs/shared_audio/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
if [[ ${3:-} == execute ]]; then
    lease="$logs/gpu$gpu.lease.end"
    if [[ -f "$lease" ]]; then
        remaining=$(( $(cat "$lease") - $(date +%s) - 15 ))
        if (( remaining <= 0 )); then
            echo "GPU$gpu board reservation expires before this job can start."
            exit 75
        fi
        if (( remaining < budget )); then
            budget=$remaining
        fi
    fi
    exec 9>"/tmp/av_localization_ju-n1-k-gpu${gpu}.lock"
    flock -n 9
    IFS=, read -r uuid memory util < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if (( memory > 2000 || util >= 5 )); then
        printf 'GPU%s currently busy (mem=%s, util=%s)\n' "$gpu" "$memory" "$util" >&2
        exit 75
    fi
    # nvidia-smi compute process visibility can be limited to this container.
    if (( memory > 100 )); then
        printf 'GPU%s has an active context (%s MiB).\n' "$gpu" "$memory" >&2
        exit 75
    fi
    export CUDA_VISIBLE_DEVICES="$uuid"
    case "$cycle" in
        26)
            cmd=("$py" -u hssd_research/finetune_twin_align.py --mode furnished_pairs --arm control --towers shared --lr 1e-4 --epochs 6 --seed "$seed" --device cuda) ;;
        26b)
            cmd=("$py" -u hssd_research/finetune_twin_align.py --mode combined --arm twin --towers shared --lam 1 --lr 1e-4 --epochs 6 --seed "$seed" --device cuda) ;;
        28)
            [[ -f outputs/hssd_research/descriptor_cycle28/ready.json ]]
            cmd=("$py" -u hssd_research/furniture_descriptor_cycle28.py train --seed "$seed") ;;
    esac
    printf '%s GPU%s %s\n' "$(date -u +%FT%TZ)" "$gpu" "$uuid"
    set +e
    timeout --kill-after=15s "${budget}s" bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' _ "$logs/$job.trainer.pid" "${cmd[@]}"
    status=$?
    set -e
    flock -u 9
    printf '%s\n' "$status" > "$logs/$job.train.exit.tmp"
    mv "$logs/$job.train.exit.tmp" "$logs/$job.train.exit"
    (( status == 0 )) || exit "$status"
    CUDA_VISIBLE_DEVICES= "$py" -u hssd_research/gpu_campaign_results.py score "$cycle" "$seed"
    exit
fi
[[ ! -e "$logs/$job.train.exit" ]]
setsid nohup bash "$0" "$job" "$gpu" execute </dev/null >>"$logs/${job}_cycle${cycle}_s${seed}.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$logs/$job.pid"
printf '%s GPU%s wrapper PID %s\n' "$job" "$gpu" "$pid"
