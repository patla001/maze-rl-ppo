# Learning to Navigate Changing Mazes with Proximal Policy Optimization

Final course project for **CS 654: Reinforcement Learning**, San Diego State University, Fall 2026.

## Team (Group 7)

| Member | Contributions |
| --- | --- |
| **Ania Lobsinger** | Code and preliminary results; Introduction of the final report |
| **Arturo Gourentchik** | Methods of the final report |
| **Ezer Patlan** | Updated code and new results; Results and Conclusion of the final report |

All source files list the three authors in their header.

## Our best model (submitted for grading)

**`runs/big15_last_s0/model.zip`** is the model we submit as our best agent.

| | |
| --- | --- |
| Agent | PPO (Stable-Baselines3) with a small CNN, seed 0 |
| Observation | 5x5 local view + visited-cell channel + heading (last move) + position and goal direction |
| Reward | shaped reward (goal +10, wall -1, step -0.01, potential-based shaping) + loop penalty |
| Training | 5 million steps on random 15x15 mazes (a new maze every episode) |
| **Held-out success** (500 mazes never used in training, sampled actions) | **0.998 on 9x9, 0.996 on 11x11, 0.994 on 15x15** |
| Held-out success with greedy actions | 0.958 on 9x9, 0.960 on 11x11, 0.952 on 15x15 |

It is the best of all 54 models we trained on every maze size, and the "PPO + heading, trained on 15x15"
agent in the final paper. Its settings and full evaluation are in `runs/big15_last_s0/final.json`.
To watch it solve held-out mazes (no training needed), install the requirements (section 1) and run:

```bash
python demo.py --model big15_last_s0      # saves a GIF and an MP4 to demo_output/
```

A recording is in [demo/big15_last_s0_15x15.gif](demo/big15_last_s0_15x15.gif) ([MP4](demo/big15_last_s0_15x15.mp4)).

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

## Demo: trained agents on mazes they have never seen

<p align="center">
  <img src="demo/big15_last_s0_15x15.gif" width="420" alt="Our best trained PPO agent solving held-out 15x15 mazes">
</p>

Our best agent (PPO with the visit channel and the heading input, trained on 15x15) solving 15x15 mazes it has
never seen. It solves 99.4% of the 500 held-out 15x15 mazes. Red: agent; green: goal; purple: start; light blue:
cells visited so far; yellow: the 5x5 area the agent can see.

| Demo | GIF | Movie (MP4) |
| --- | --- | --- |
| **Best agent** (visit channel + heading) on held-out 15x15 mazes (solves 4 of 4) | [GIF](demo/big15_last_s0_15x15.gif) | [MP4](demo/big15_last_s0_15x15.mp4) |
| LSTM agent (learned memory) on held-out 9x9 mazes (solves 4 of 4) | [GIF](demo/lstm_shaped_s0_9x9.gif) | [MP4](demo/lstm_shaped_s0_9x9.mp4) |
| 9x9-trained agent with the visit channel on held-out 9x9 mazes (solves 4 of 4) | [GIF](demo/visit_loop_s0_9x9.gif) | [MP4](demo/visit_loop_s0_9x9.mp4) |
| Same 9x9-trained agent on larger held-out 15x15 mazes (solves 3 of 3, with long detours) | [GIF](demo/visit_loop_s0_15x15.gif) | [MP4](demo/visit_loop_s0_15x15.mp4) |
| Agent **without** memory on the same 9x9 mazes (solves 2 of 4; it loops until time runs out) | [GIF](demo/rew_shaped_s0_9x9.gif) | [MP4](demo/rew_shaped_s0_9x9.mp4) |

To make these yourself with the trained models included in the repository (no training needed), install the
requirements (section 1) and run:

```bash
python demo.py                                  # best model (big15_last_s0) on 4 held-out mazes -> GIF + MP4
python demo.py --model lstm_shaped_s0           # LSTM agent on 9x9 mazes
python demo.py --model visit_loop_s0 --size 15  # the 9x9-trained agent on larger 15x15 mazes
python demo.py --model rew_shaped_s0            # agent without memory, for comparison
python demo.py --live                           # also play the demo in a window
python demo.py --list                           # list the included models
```

The GIF and MP4 are written to `demo_output/`. The MP4 needs [ffmpeg](https://ffmpeg.org/) (the GIF does not).

### Included trained models

| Model (`runs/<name>/model.zip`) | Agent | Held-out success |
| --- | --- | --- |
| **`big15_last_s0`** (best) | PPO + visit channel + heading + shaped reward + loop penalty, trained on 15x15 | 0.998 (9x9), 0.996 (11x11), 0.994 (15x15) |
| `lstm_shaped_s0` | Recurrent PPO (LSTM, learned memory), shaped reward, trained on 9x9 | 0.990 (9x9), 0.946 (11x11), 0.820 (15x15) |
| `visit_loop_s0` | PPO + visit channel + shaped reward + loop penalty, trained on 9x9 | 0.92 (9x9), 0.84 (11x11), 0.67 (15x15) |
| `rew_shaped_s0` | PPO without memory, shaped reward, trained on 9x9 | 0.67 (9x9), 0.51 (11x11), 0.34 (15x15) |

Success rates are for this seed on the 500 held-out mazes with sampled actions (the paper reports the mean over
three seeds). Each model folder also holds `final.json` (its settings and full evaluation) and `curve.csv` (learning curve).

## 1. Installation

Requirements: Python 3.10 to 3.12 (recommended) and about 2 GB of disk space for PyTorch. A GPU is optional.
On an Intel Mac, PyTorch stops at version 2.2, which needs NumPy 1.x: use `pip install -r requirements.txt "numpy<2"`.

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

Only the models listed in the Demo section are stored in the repository, but the results of all 54 runs are
(`runs/*/final.json` and `curve.csv`). You can rebuild the paper's tables and figures from these saved results
without training anything:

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
| `demo.py` | Demo: a trained agent on held-out mazes, saved as GIF and MP4 |
| `demo/` | Demo GIFs and movies made with `demo.py` |
| `scripts/render_demo.py` | Simpler GIF or live window of any run (also the random agent) |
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
