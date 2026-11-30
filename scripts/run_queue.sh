#!/bin/bash
# usage: bash scripts/run_queue.sh queue.txt [parallel_jobs]
run_one() { name=$(echo "$@" | grep -o "name [A-Za-z0-9_]*" | cut -d" " -f2)
  [ -f runs/$name/final.json ] && return
  python scripts/train.py --eval-freq 50000 "$@" > runs/log_$name.txt 2>&1; }
export -f run_one
cat "$1" | xargs -P "${2:-2}" -L 1 bash -c 'run_one "$@"' _
