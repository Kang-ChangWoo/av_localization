#!/usr/bin/env bash
# usage: wait_gpu_run.sh <min_free_MiB> <log> <cmd...>   -- waits for a GPU with enough free memory, then runs
need=$1; log=$2; shift 2
while true; do
  g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' -v n=$need '$2>=n{print $1; exit}')
  if [ -n "$g" ]; then echo "[waiter] GPU $g free, starting $(date -Is)" >> "$log"; CUDA_VISIBLE_DEVICES=$g "$@" >> "$log" 2>&1; exit $?; fi
  sleep 60
done
