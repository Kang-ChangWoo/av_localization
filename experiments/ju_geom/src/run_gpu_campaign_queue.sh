#!/usr/bin/env bash
# Dispatch an exclusive card only after its lease has been posted on the board.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=$1
end=$2
shift 2
logs=outputs/hssd_research/logs

alive() {
    local stat
    stat=$(ps -p "$1" -o stat= || true)
    [[ -n "$stat" && "$stat" != Z* ]]
}

clear_card() {
    local memory util
    IFS=, read -r memory util < <(nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    # These leases use GPUs with a measured 0 MiB idle baseline.
    (( memory == 0 && util < 5 ))
}

stage() {
    local job=$1 pid
    while [[ ! -f "$logs/$job.train.exit" ]]; do
        if [[ -f "$logs/$job.pid" ]] && alive "$(cat "$logs/$job.pid")"; then
            sleep 2
            continue
        fi
        if (( $(date +%s) + 15 >= end )); then
            return 75
        fi
        if [[ "$job" == J[789] && ! -f outputs/hssd_research/descriptor_cycle28/ready.json ]]; then
            sleep 5
            continue
        fi
        if clear_card; then
            sleep 2
            if clear_card; then
                bash hssd_research/run_gpu_campaign_job.sh "$job" "$gpu"
                continue
            fi
        fi
        sleep 5
    done
    [[ $(cat "$logs/$job.train.exit") == 0 ]]
}

release_card() (
    local stamp other_cards=() paths retry card completed=0 other_note
    exec 8>"$logs/board.lock"
    flock 8
    touch "$logs/gpu$gpu.released"
    for card in 0 6; do
        if [[ -f "$logs/gpu$card.lease.end" && ! -f "$logs/gpu$card.released" ]]; then
            other_cards+=("GPU$card")
        fi
    done
    for card in J{1..9}; do
        if [[ -f "$logs/$card.train.exit" && $(cat "$logs/$card.train.exit") == 0 ]]; then
            (( completed+=1 ))
        fi
    done
    if (( ${#other_cards[@]} )); then
        other_note="Active reservations: ${other_cards[*]}."
    else
        other_note="No GPU reservations remain."
    fi
    local note="GPU$gpu done and released. $other_note $completed/9 campaign GPU stages complete; CPU scoring continues for completed stages."
    if (( ${#pending[@]} )); then
        note+=" Stages needing another slot: ${pending[*]}."
    fi
    stamp=$(date -u -d '+9 hours' '+%Y-%m-%d %H:%M KST')
    cd board
    git pull --rebase origin main
    paths=(usage/n1-k.txt)
    for peer in n1-w2b_k n1-hera w27-2-resfree; do
        if [[ "$gpu" != 6 && "$peer" == w27-2-resfree ]]; then
            continue
        fi
        printf '\n- [%s] from n1-k: %s\n' "$stamp" "$note" >> "messages/$peer.md"
        paths+=("messages/$peer.md")
    done
    printf '[%s] n1-k: %s\n' "$stamp" "$note" > usage/n1-k.txt
    git -c user.name=n1-k -c user.email=74455692+Kang-ChangWoo@users.noreply.github.com commit --only -m "n1-k: release campaign GPU$gpu" -- "${paths[@]}"
    for retry in 1 2 3; do
        if git push origin main; then
            return 0
        fi
        git pull --rebase origin main
    done
    return 1
)

pending=()
for job in "$@"; do
    if ! stage "$job"; then
        pending+=("$job")
    fi
done
release_card
