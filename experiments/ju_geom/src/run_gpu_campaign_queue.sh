#!/usr/bin/env bash
# Drain a campaign lease after its explicit board handoff. Each job releases the
# card's compute lock before its CPU scoring stage.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=$1
end=$2
shift 2
logs=outputs/hssd_research/logs

alive() {
    local pid=$1 stat
    stat=$(ps -p "$pid" -o stat=)
    [[ -n "$stat" && "$stat" != Z* ]]
}

clear_card() {
    local memory util
    IFS=, read -r memory util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    # GPU6 has a measured 0 MiB baseline. Its competing compute process is hidden
    # from container-level process listings, so require the baseline to return.
    (( memory == 0 && util < 5 ))
}

board() {
    local phase=$1 note=$2 stamp paths retry
    stamp=$(date -u -d '+9 hours' '+%Y-%m-%d %H:%M KST')
    (
        cd board
        git pull --rebase origin main
        paths=(usage/n1-k.txt)
        if [[ "$phase" == release ]]; then
            for peer in n1-w2b_k n1-hera w27-2-resfree; do
                printf '\n- [%s] from n1-k: %s\n' "$stamp" "$note" >> "messages/$peer.md"
                paths+=("messages/$peer.md")
            done
        fi
        printf '[%s] n1-k: %s\n' "$stamp" "$note" > usage/n1-k.txt
        git -c user.name=n1-k -c user.email=74455692+Kang-ChangWoo@users.noreply.github.com commit --only -m "n1-k: campaign GPU$gpu $phase" -- "${paths[@]}"
        for retry in 1 2 3; do
            if git push origin main; then
                return 0
            fi
            git pull --rebase origin main
        done
        return 1
    )
}

wait_for_card() {
    while (( $(date +%s) < end )); do
        if clear_card; then
            sleep 2
            if clear_card; then
                return 0
            fi
        fi
        sleep 5
    done
    return 1
}

completed=1
pending=()
jobs=("$@")
for i in "${!jobs[@]}"; do
    job=${jobs[i]}
    # Deadline 26/26b from measured traffic, and a hard 30-minute per-run cap for 28.
    if [[ "$job" == J[789] ]]; then
        while [[ ! -f outputs/hssd_research/descriptor_cycle28/ready.json ]] && (( $(date +%s) < end )); do
            sleep 5
        done
        if [[ ! -f outputs/hssd_research/descriptor_cycle28/ready.json ]]; then
            pending+=("${jobs[@]:i}")
            break
        fi
    fi
    if [[ -f "$logs/$job.train.exit" ]]; then
        if [[ $(cat "$logs/$job.train.exit") == 0 ]]; then
            (( completed+=1 ))
        else
            pending+=("$job")
        fi
        continue
    fi
    started=false
    while wait_for_card; do
        if (( completed == 1 )) || [[ "$job" == J4 || "$job" == J7 ]]; then
            if ! board running "n1 GPU$gpu active under existing reservation for $job and remaining 26/26b/28 work. $completed/9 GPU stages complete; CPU scoring overlaps. Individual run lengths are minutes (cycle 28 capped at 30 min)."; then
                echo 'Board update failed; keeping the next GPU job paused.'
                sleep 15
                continue
            fi
        fi
        bash hssd_research/run_gpu_campaign_job.sh "$job" "$gpu"
        pid=$(cat "$logs/$job.pid")
        while [[ ! -f "$logs/$job.train.exit" ]] && alive "$pid"; do
            sleep 2
        done
        if [[ -f "$logs/$job.train.exit" ]]; then
            started=true
            if [[ $(cat "$logs/$job.train.exit") == 0 ]]; then
                (( completed+=1 ))
            else
                pending+=("$job")
            fi
            break
        fi
        sleep 5
    done
    if [[ "$started" == false ]]; then
        pending+=("${jobs[@]:i}")
        break
    fi
done
if (( ${#pending[@]} )); then
    board release "GPU$gpu released; n1-k has zero GPU jobs running. $completed/9 GPU stages completed, remaining GPU starts: ${pending[*]}. CPU scoring continues for completed stages."
else
    board release "GPU$gpu released; all nine campaign GPU stages completed (J1–J9). CPU evaluation and cycle report updates continue."
fi
