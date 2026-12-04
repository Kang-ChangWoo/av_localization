#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
cd -- "$(dirname -- "$0")/.."

board=/root/lab-gpu-board
idle_log=outputs/hssd_research/logs/gpu_idle_n1.log
python=/opt/conda/envs/shared_audio/bin/python
deadline=$(date -ud '2026-12-06 11:00:00 UTC' +%s)
gpu=6
shopt -s nullglob

live_gpu() {
    nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F '[ ,]+' 'NF == 3 && $1 ~ /^GPU-/ && $2 ~ /^[0-9]+$/ && $2 <= 5 && $3 == 0 { print $1 }'
}

idle_since() {
    "$python" - "$idle_log" "$gpu" <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import re
import sys

path, card = sys.argv[1:]
sample = re.compile(rf"(?:^|;){card},\s*(\d+) MiB,\s*(\d+) %;")
start = last = None
with Path(path).open() as log:
    for line in log:
        try:
            stamp = datetime.fromisoformat(line[:19]).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            start = last = None
            continue
        reading = sample.search(line[20:])
        if reading is None or int(reading[1]) > 5 or int(reading[2]) != 0:
            start = last = None
            continue
        if last is None or not 0 < stamp - last <= 360:
            start = stamp
        last = stamp
now = datetime.now(timezone.utc).timestamp()
if last is None or not 0 <= now - last <= 360 or last - start < 1800:
    raise SystemExit(1)
print(datetime.fromtimestamp(start, timezone.utc).isoformat())
PY
}

if [[ $(hostname) != a095cae0e45b ]]; then
    printf 'Expected n1 host a095cae0e45b\n' >&2
    exit 1
fi

if [[ ${1:-} == --check-idle ]]; then
    uuid=$(live_gpu)
    [[ -n $uuid ]] || { printf 'GPU6 is busy\n' >&2; exit 1; }
    since=$(idle_since) || { printf 'GPU6 lacks 30 minutes of continuous idle samples\n' >&2; exit 1; }
    printf 'GPU6 %s idle since %s\n' "$uuid" "$since"
    exit
fi

mkdir -p queue/{logs,done,failed}
exec 8>/tmp/av_localization_ju-n1-k-gpu6.lock
flock -n 8 || { printf 'n1-k GPU6 runner already holds lock\n' >&2; exit 1; }
printf '%s\n' "$$" > queue/runner.pid

log() {
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"
}

state() {
    if [[ $* != "$last_state" ]]; then
        printf '%s\n' "$*" > queue/state
        log "$*"
        last_state=$*
    fi
}

sync_mailbox() {
    timeout 45 git -C "$board" pull --rebase origin main 8>&- || return 1
    last_board_update=$(date +%s)
    cat "$board/messages/n1-k.md"
    mailbox_approved
}

mailbox_approved() {
    local current
    current=$(sha256sum "$board/messages/n1-k.md")
    if [[ ${current%% *} != "$(cat queue/mailbox-approved.sha256 2>/dev/null)" ]]; then
        log 'Mailbox changed. Review the message and record the approved digest.'
        return 1
    fi
}

pending_count() {
    local job name count=0
    for job in queue/jobs/*.sh; do
        name=${job##*/}
        name=${name%.sh}
        if [[ ! -e queue/done/$name && ! -e queue/failed/$name ]]; then
            count=$((count + 1))
        fi
    done
    printf '%s' "$count"
}

publish_usage() {
    local description=$1
    if ! timeout 45 git -C "$board" pull --rebase origin main 8>&-; then
        log 'Usage update deferred because board sync failed.'
        return
    fi
    printf '[%s KST] n1-k: %s; %s job(s) pending or active; deadline Dec 6 20:00 KST.\n' \
        "$(TZ=KST-9 date '+%F %H:%M')" "$description" "$(pending_count)" > "$board/usage/n1-k.txt"
    if ! git -C "$board" -c user.name=n1-k -c user.email=branden.c.w.kang@gmail.com \
        commit -m 'n1-k: queue status' -- usage/n1-k.txt 8>&-; then
        log 'Usage commit did not succeed.'
        return
    fi
    if ! timeout 45 git -C "$board" push origin main 8>&-; then
        timeout 45 git -C "$board" pull --rebase origin main 8>&- &&
            timeout 45 git -C "$board" push origin main 8>&- || log 'Usage push pending.'
    fi
}

held=
last_state=
last_board_update=$(date +%s)
mail_ok=1
while (( $(date +%s) < deadline )); do
    job=
    for path in queue/jobs/*.sh; do
        name=${path##*/}
        name=${name%.sh}
        [[ ! -e queue/done/$name && ! -e queue/failed/$name ]] || continue
        missing=
        while IFS= read -r required; do
            [[ -f $required ]] || { missing=$required; break; }
        done < <(sed -n 's/^# REQUIRES: //p' "$path")
        if [[ -n $missing ]]; then
            [[ -e queue/logs/$name.log ]] || log "SKIP $name: missing $missing" >> "queue/logs/$name.log"
            continue
        fi
        job=$path
        break
    done

    if (( $(date +%s) - last_board_update >= 7200 )); then
        sync_mailbox && mail_ok=1 || mail_ok=0
    fi
    if [[ -z $job ]]; then
        if [[ -n $held ]]; then
            held=
            publish_usage '0 GPUs, ready queue drained'
        fi
        state 'Waiting for a ready job'
        sleep 30
        continue
    fi
    uuid=$(live_gpu) || uuid=
    if [[ -z $uuid ]]; then
        held=
        state 'Waiting for GPU6 to become idle'
        sleep 30
        continue
    fi
    if [[ $held != "$uuid" || $mail_ok == 0 ]]; then
        if ! since=$(idle_since); then
            state 'Waiting for 30 continuous minutes of GPU6 idle samples'
            sleep 30
            continue
        fi
        if ! sync_mailbox; then
            state 'Waiting for GPU6 mailbox review'
            sleep 60
            continue
        fi
        mail_ok=1
        held=$uuid
        log "Acquired GPU6 $held, idle since $since"
    fi

    state "Running $name on GPU6"
    publish_usage "GPU6, $name"
    if ! mailbox_approved; then
        held=
        mail_ok=0
        state 'Waiting for GPU6 mailbox review'
        sleep 60
        continue
    fi
    remaining=$((deadline - $(date +%s)))
    (( remaining > 0 )) || break
    if [[ $(live_gpu) != "$held" ]]; then
        held=
        state 'GPU6 became busy before launch'
        continue
    fi
    (
        log "START $name on GPU6 $held"
        CUDA_VISIBLE_DEVICES="$held" exec timeout --signal=TERM --kill-after=30s "${remaining}s" bash "$job"
    ) 8>&- >> "queue/logs/$name.log" 2>&1 &
    worker=$!
    while kill -0 "$worker" 2>/dev/null; do
        if (( $(date +%s) - last_board_update >= 7200 )); then
            sync_mailbox && mail_ok=1 || mail_ok=0
        fi
        sleep 5
    done
    if wait "$worker"; then
        log "DONE $name" | tee -a "queue/logs/$name.log" > "queue/done/$name"
    else
        rc=$?
        log "EXIT $name rc=$rc" | tee -a "queue/logs/$name.log" > "queue/failed/$name"
    fi
    if (( mail_ok == 0 )); then
        held=
    fi
done
state 'Queue cutoff reached, GPU6 released'
publish_usage '0 GPUs, Sunday cutoff reached'
