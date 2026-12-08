#!/bin/bash
# Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
# CS 654 Reinforcement Learning, San Diego State University, Fall 2026
#
# Like run_queue.sh, but appends to the log (used with --resume to extend finished runs).
# usage: bash scripts/run_extend.sh queue.txt [parallel_jobs]
# Each line of the queue file is one set of train.py arguments.
run_one() { name=$(echo "$@" | grep -o "name [A-Za-z0-9_]*" | cut -d" " -f2)
  python scripts/train.py --eval-freq 50000 "$@" >> runs/log_$name.txt 2>&1; }
export -f run_one
cat "$1" | xargs -P "${2:-2}" -L 1 bash -c 'run_one "$@"' _
