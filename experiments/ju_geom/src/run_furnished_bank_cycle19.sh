#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''

py=/opt/conda/envs/shared_audio/bin/python
cd -- "$(PYTHONPATH="$script_dir" "$py" -B -c 'from hssd_paths import JU; print(JU)')"
out=outputs/hssd_research
bank="$out/furnished_bank"
first=102344457
second=105515448_173104512
mkdir -p "$bank/$first" "$bank/$second"
exec 8>"$bank/cycle19.lock"
flock -n 8
test ! -e "$bank/$first/render.exit" && test ! -e "$bank/$second/render.exit"
printf '%s\n' "$$" > "$bank/cycle19.pid"

run_scene() {
    local scene=$1
    local dependency=${2:-}
    if [[ -n $dependency ]]; then
        until [[ -s "$bank/$dependency/render.exit" ]]; do sleep 5; done
    fi
    date -u +%FT%TZ > "$bank/$scene/render.started"
    exec nice -n 10 "$py" -u "$script_dir"/render_furnished_bank.py --execute --workers 8 --scene "$scene"
}

receipt() {
    local scene=$1 status=$2
    printf '%s\n' "$status" > "$bank/$scene/.render.exit.$$"
    mv -- "$bank/$scene/.render.exit.$$" "$bank/$scene/render.exit"
}

run_scene "$first" 8>&- > "$out/logs/render_furnished_bank_cycle19_$first.log" 2>&1 &
first_pid=$!
printf '%s\n' "$first_pid" > "$bank/$first/render.pid"
run_scene "$second" "$first" 8>&- > "$out/logs/render_furnished_bank_cycle19_$second.log" 2>&1 &
second_pid=$!
printf '%s\n' "$second_pid" > "$bank/$second/render.pid"
printf 'Cycle 19 render PIDs %s=%s and %s=%s (waiting for %s)\n' "$first" "$first_pid" "$second" "$second_pid" "$first"

first_rc=0
wait "$first_pid" || first_rc=$?
receipt "$first" "$first_rc"
second_rc=0
wait "$second_pid" || second_rc=$?
receipt "$second" "$second_rc"
printf 'Cycle 19 render status %s=%s and %s=%s\n' "$first" "$first_rc" "$second" "$second_rc"

nice -n 10 "$py" -u "$script_dir"/furnished_bank_cycle19.py --finalize \
    > "$out/logs/eval_furnished_bank_cycle19.log" 2>&1
