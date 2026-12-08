# Learning to Navigate Changing Mazes with Proximal Policy Optimization

Final course project for **CS 654: Reinforcement Learning**, San Diego State University, Fall 2026.

## Team (Group 7)

| Member | Contributions |
| --- | --- |
| **Ania Lobsinger** | Code and preliminary results (Stage 2); Introduction of the final report |
| **Arturo Gourentchik** | Methods of the final report |
| **Ezer Patlan** | Updated code and new results (Stage 3); Results and Conclusion of the final report |

All source files list the three authors in their header.

## What this project does

An RL agent trained on a single fixed maze tends to memorize that maze instead of learning to navigate.
This project studies how well an agent generalizes when it is trained on many randomly generated mazes.

* `maze_rl/` is a [Gymnasium](https://gymnasium.farama.org/) environment (`RandomMaze-v0`) that builds a new
  random maze (randomized depth-first search) every episode. The agent sees only a 5x5 window around itself,
  its position and the direction of the goal.
* `scripts/train.py` trains **PPO**, **recurrent PPO (LSTM)** or **DQN** agents with
  [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) and evaluates them on 500 held-out test mazes.
* `scripts/baselines.py` runs the baselines: a random agent, tabular Q-learning and a hand-coded
  right-hand wall-follower.
* `results/` and `runs/` contain the results reported in our final paper (learning curves, final evaluations,
  figures and demo GIFs).

## 1. Installation

Requirements: Python 3.10 to 3.12 (recommended) and about 2 GB of disk space for PyTorch. A GPU is optional.

```bash
git clone https://github.com/patla001/maze-rl-ppo.git
cd maze-rl-ppo

python3 -m venv .venv                 # create a virtual environment
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt       # gymnasium, stable-baselines3, sb3-contrib, torch, ...
```

## 2. Check that everything works

```bash
python -m pytest -q tests
```

The tests check the environment interface, that every generated maze is solvable, that training and test
mazes never overlap, the wall penalty, the reward shaping and the wall-follower baseline. All tests should pass.

## 3. Quick start: train and watch an agent (a few minutes on a laptop CPU)

```bash
# train the main agent on 9x9 mazes for 500,000 steps
python scripts/train.py --size 9 --train-seeds 0 --reward shaped --loop-penalty --visit-channel \
    --steps 500000 --test-sizes 11 15 --name quick_demo

# save an animation of the trained agent solving 4 held-out mazes
python scripts/render_demo.py --run runs/quick_demo --size 9 --out quick_demo.gif
```

`train.py` prints the held-out success rate every `--eval-freq` steps and finishes with an evaluation on all
500 held-out mazes. Everything is saved in `runs/quick_demo/`:

| File | Contents |
| --- | --- |
| `model.zip` | the trained agent |
| `curve.csv` | learning curve (held-out success during training) |
| `final.json` | final results: success rate, path ratio and wall hits on training and held-out mazes, for sampled and greedy actions |

After 500,000 steps the agent usually solves about three quarters of the held-out 9x9 mazes, although this varies
between seeds. The paper's agents were trained for 2 million steps and reach about 0.94. To watch the agent live in a window, add `--live` to `render_demo.py`.
Without `--run`, `render_demo.py` shows the random agent.

## 4. Reproduce the results in the paper

The trained models are not stored in the repository (they are large), but all of their results are. You can
rebuild the paper's tables and figures from the saved results without training anything:

```bash
python scripts/summarize.py           # reads runs/*/final.json and curve.csv
                                       # writes results/summary.json and the learning-curve plots
```

To retrain every agent from scratch (54 runs; we used a cluster with a GPU and several CPU cores, about
1,100 s per 2M-step PPO run and about 7,100 s per LSTM run):

```bash
bash scripts/run_queue.sh scripts/queue_main.txt 4     # generalization, reward and DQN runs (1M steps)
bash scripts/run_queue.sh scripts/queue_seed0.txt 4    # seed-0 reward runs
bash scripts/run_queue.sh scripts/queue_other.txt 4    # fixed-maze sanity check, seed-0 loop-penalty run
bash scripts/run_extend.sh scripts/queue_extend.txt 4  # extend those runs to 2M steps (--resume)
bash scripts/cluster_run.sh                            # Stage 3 runs: LSTM, larger mazes, curriculum,
                                                       # heading, then baselines, summary, failure
                                                       # analysis and demo GIF
```

The last number is how many runs train in parallel. Each line of a `queue_*.txt` file is one `train.py`
command, so any single experiment can also be run on its own. For example, the best 9x9 agent from the paper:

```bash
python scripts/train.py --size 9 --train-seeds 0 --reward shaped --loop-penalty --visit-channel \
    --steps 2000000 --test-sizes 11 15 --seed 0 --name visit_loop_s0
```

Other scripts:

```bash
python scripts/baselines.py                                              # random, tabular Q, wall-follower
python scripts/failure_analysis.py --run runs/visit_loop_s0 --sizes 9 15  # classify failures, save GIFs
tensorboard --logdir runs/tb                                             # training logs
```

## 5. Main options of `scripts/train.py`

| Option | Meaning | Default |
| --- | --- | --- |
| `--algo` | `ppo`, `rppo` (recurrent PPO with an LSTM) or `dqn` | `ppo` |
| `--size` | maze size N (odd), e.g. 7, 9, 11, 15 | 7 |
| `--train-seeds` | number of distinct training mazes; `0` = a new random maze every episode | 0 |
| `--reward` | `sparse` (goal, wall and step penalties) or `shaped` (adds potential-based shaping) | `shaped` |
| `--loop-penalty` | extra -0.05 for revisiting one of the last 10 cells | off |
| `--visit-channel` | add a channel marking cells already visited in the episode | off |
| `--last-action` | add the agent's heading (its last move) to the observation | off |
| `--curriculum 7 9 11` | start on smaller mazes and move up a size at 80% success | off |
| `--steps` | training steps | 500,000 |
| `--test-sizes 11 15` | also evaluate on larger held-out mazes | none |
| `--seed` | training seed | 0 |
| `--resume` | continue an existing run up to `--steps` | off |
| `--device` | `auto`, `cuda` or `cpu` | `auto` |
| `--name` | run name; output goes to `runs/<name>/` | required |

## Repository layout

| Path | What it is |
| --- | --- |
| `maze_rl/maze_gen.py` | Randomized-DFS maze generator, BFS shortest paths, train/test seed ranges |
| `maze_rl/env.py` | `MazeEnv` (registered as `RandomMaze-v0`): observations, rewards, rendering |
| `maze_rl/policies.py` | Small CNN feature extractor used by PPO, recurrent PPO and DQN |
| `maze_rl/evaluate.py` | Fast batched evaluation on many mazes at once |
| `maze_rl/loading.py` | Loads a finished run (model and its environment settings) |
| `maze_rl/tabular.py` | Tabular Q-learning baseline |
| `maze_rl/wall_follower.py` | Hand-coded right-hand wall-follower baseline |
| `scripts/train.py` | Train and evaluate one agent |
| `scripts/baselines.py` | Random, tabular Q-learning and wall-follower baselines |
| `scripts/summarize.py` | Average results over seeds; make the summary table and plots |
| `scripts/failure_analysis.py` | Classify failures (goal seen, looping, wandering) and save failure GIFs |
| `scripts/render_demo.py` | Animated GIF or live window of an agent on held-out mazes |
| `scripts/queue_*.txt`, `run_queue.sh`, `run_extend.sh`, `cluster_run.sh` | The exact list of experiments we ran (one `train.py` command per line) |
| `tests/test_env.py` | Unit tests |
| `runs/` | Learning curves and final results of all 54 training runs |
| `results/` | Summary table, figures, demo GIFs and failure analysis used in the paper |

## Train/test split

* Training pools of size k use maze seeds `0 .. k-1`; the unlimited setting samples seeds from `[10,000,000, 2^31)`.
* The test set is 500 fixed seeds `1,000,000 .. 1,000,499`, never used for training.

## Notes

* We wrote our own Gymnasium environment instead of extending MiniGrid, because our MDP uses four absolute moves
  and a 5x5 window, while MiniGrid uses turn/forward actions and a 7x7 egocentric view.
* Without memory (`--visit-channel` or `--last-action`) the agent cannot tell explored corridors from new ones
  and levels off at about 0.67 success on 9x9.
* Evaluation reports the success rate, wall hits per step and the path ratio (steps / shortest path), with both
  sampled and greedy actions.
