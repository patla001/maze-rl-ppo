# Learning to Navigate Changing Mazes with PPO

Course project code: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan.

A Gymnasium environment that generates a new random maze every episode, plus
PPO / DQN / tabular-Q / random baselines and the experiments from the proposal.

## Setup

```bash
pip install gymnasium stable-baselines3 sb3-contrib torch numpy matplotlib pillow tensorboard pytest
python -m pytest -q tests            # env API, solvability, seed split, rewards
```

## Layout

| Path | What it is |
| --- | --- |
| `maze_rl/maze_gen.py` | Randomized-DFS maze generator, BFS, train/test seed ranges |
| `maze_rl/env.py` | `MazeEnv` (also registered as `RandomMaze-v0`): obs, rewards, rendering |
| `maze_rl/policies.py` | Small CNN feature extractor for SB3 |
| `maze_rl/evaluate.py` | Batched evaluator (500 mazes in lock-step) |
| `maze_rl/tabular.py` | Tabular Q-learning baseline |
| `scripts/train.py` | Train PPO/DQN, log curves, final eval -> `runs/<name>/` |
| `scripts/baselines.py` | Random + tabular Q -> `runs/baselines.json` |
| `scripts/summarize.py` | Aggregate seeds -> `results/summary.json` + PNG plots |
| `scripts/render_demo.py` | GIF of an agent on held-out mazes |
| `scripts/queue_*.txt`, `run_queue.sh`, `run_extend.sh` | Exact experiment list we ran |

## Seeds

* Training pools: maze seeds `0 .. k-1` (`--train-seeds k`, `0` = unlimited).
* Unlimited: sampled from `[10,000,000, 2^31)`.
* Test set: 500 fixed seeds `1,000,000 .. 1,000,499`, never used in training.

## Common commands

```bash
# sanity check: one fixed 7x7 maze
python scripts/train.py --size 7 --train-seeds 1 --reward sparse --steps 60000 --eval-freq 10000 --name sanity

# main agent: 9x9, unlimited mazes, visited-cell channel, shaped reward + loop penalty
python scripts/train.py --size 9 --train-seeds 0 --reward shaped --loop-penalty --visit-channel \
    --steps 2000000 --test-sizes 11 15 --name visit_loop_s0 --seed 0

# generalization sweep point: 100 training mazes
python scripts/train.py --size 9 --train-seeds 100 --reward shaped --visit-channel \
    --steps 1000000 --test-sizes 11 15 --name gen_100_s0

# continue a run to 2M steps
python scripts/train.py ... --steps 2000000 --resume

python scripts/baselines.py
python scripts/summarize.py
python scripts/render_demo.py --model runs/visit_loop_s0/model.zip --size 9 --visit-channel --out demo.gif
tensorboard --logdir runs/tb
```

Each 1M-step PPO run takes ~4.5 min on one CPU core (no GPU needed).

## Stage 3 (final) runs — on the cluster

```bash
bash scripts/cluster_run.sh        # venv + tests + queue_final.txt + summary + failure analysis + LSTM demo
```

* `queue_final.txt`: recurrent PPO / LSTM (`--algo rppo`, 3 seeds, 2M steps, no visit channel) and
  seeds 1–2 for the single-seed `rew_*` and `dqn_*` runs.
* Larger grids, as in the proposal (7x7 up to 15x15): `big11_*` and `big15_*` train directly on 11x11 / 15x15, and
  `cur15_*` uses the size curriculum (`--size 15 --curriculum 7 9 11`: move up a size once 80% of the last
  200 training episodes succeed). All are evaluated on 9x9, 11x11 and 15x15 held-out mazes.
* Beating 0.70 on 15x15: `--last-action` adds the agent's heading (one-hot of its last move) to the
  observation, enough for a memoryless policy to learn wall-following (`big15_last_*`, `visit_loop_last_*`).
  `scripts/baselines.py` now also scores a hand-coded right-hand wall-follower (always solves perfect mazes).
* `scripts/failure_analysis.py --run runs/<name> --sizes 9 11 15` labels each failure as
  `goal_seen`, `looping` (<50% of maze explored) or `wandering`, plots success vs BFS path length,
  and saves failure GIFs to `results/failures/`.
* `scripts/render_demo.py --run runs/<name> [--live]` works for PPO, LSTM and DQN runs.
* Models load on any machine (NumPy 1 or 2): `maze_rl/loading.py` rebuilds the pickled fields.

## Notes

* We wrote our own Gymnasium env rather than subclassing MiniGrid: the proposal's MDP uses
  four absolute moves and a 5x5 window, while MiniGrid uses turn/forward with a 7x7 egocentric view.
* `--visit-channel` adds a 4th view channel marking cells visited this episode. Without it the
  memoryless agent cannot backtrack and plateaus around 67% on 9x9.
* Evaluation reports success, wall hits per step, and steps / BFS shortest path, with both
  sampled (stochastic) and deterministic actions.
