#!/bin/bash
# Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
# CS 654 Reinforcement Learning, San Diego State University, Fall 2026
#
# Stage 3 runs on the cluster (log in through CILogon, open a terminal, upload/clone this folder).
#   bash scripts/cluster_run.sh            # uses (cores - 1) parallel jobs
#   bash scripts/cluster_run.sh 8          # or set the number of parallel jobs
# Safe to re-run: run_queue.sh skips any run that already has final.json.
#
# train.py uses the GPU automatically (--device auto -> cuda). All parallel jobs share the
# one GPU; the maze envs themselves step on CPU cores, so a node with several cores helps.
set -e
cd "$(dirname "$0")/.."

# 1. Python environment (created once, reused afterwards)
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q -r requirements.txt
else
  . .venv/bin/activate
fi
python -m pytest -q tests             # 2. sanity-check the code before training

python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
# 3. train every configuration in queue_final.txt
JOBS=${1:-$(( $(nproc) - 1 ))}
mkdir -p runs results/failures
echo "running scripts/queue_final.txt with $JOBS parallel jobs"
bash scripts/run_queue.sh scripts/queue_final.txt "$JOBS"

# 4. baselines, summary tables, figures, failure analysis and demo GIF
python scripts/baselines.py          # random, tabular Q, wall-follower (reference for 15x15)
python scripts/summarize.py | tee results/summary.txt

# failure analysis + GIFs for the main agents (held-out 9x9, 11x11, 15x15)
for r in visit_loop_s0 big15_s0 cur15_s0 big15_last_s0 visit_loop_last_s0 lstm_shaped_s0 rew_shaped_s0 gen_1000_s0; do
  [ -f runs/$r/final.json ] && python scripts/failure_analysis.py --run runs/$r --sizes 9 11 15 --gifs 3
done
python scripts/render_demo.py --run runs/lstm_shaped_s0 --size 9 --out results/demo_lstm_9x9.gif
echo "done: see results/"
