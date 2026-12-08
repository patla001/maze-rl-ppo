"""Save a GIF (or show a live window) of an agent solving held-out mazes.

  python scripts/render_demo.py --run runs/visit_loop_s0 --size 15 --out results/demo_15x15.gif
  python scripts/render_demo.py --run runs/lstm_shaped_s0 --live            # in-class demo
  python scripts/render_demo.py --size 9 --out results/demo_random.gif      # random agent
--run reads algo / visit channel from the run's final.json, so PPO, LSTM and DQN all work.

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from maze_rl import TEST_SEEDS, MazeEnv          # noqa: E402
from maze_rl.evaluate import random_act_fn, sb3_act_fn  # noqa: E402

# ---------------------------------------------------------------- arguments
p = argparse.ArgumentParser()
p.add_argument("--run", default=None, help="run directory, e.g. runs/visit_loop_s0 (omit = random agent)")
p.add_argument("--size", type=int, default=None, help="maze size (default: the run's training size)")
p.add_argument("--n-mazes", type=int, default=4)
p.add_argument("--first-maze", type=int, default=0, help="index into the 500 held-out mazes")
p.add_argument("--deterministic", action="store_true")
p.add_argument("--out", default="demo.gif")
p.add_argument("--live", action="store_true", help="show a matplotlib window instead of only saving")
a = p.parse_args()

# load the trained agent (or fall back to the random agent)
if a.run:
    from maze_rl.loading import load_run
    model, cfg, env_kwargs = load_run(a.run)
    act = sb3_act_fn(model, a.deterministic)
else:
    env_kwargs = dict(size=9)
    act = random_act_fn(0)
env_kwargs["size"] = a.size or env_kwargs["size"]

# play each held-out maze to the end and collect one frame per step
frames = []
for s in TEST_SEEDS[a.first_maze: a.first_maze + a.n_mazes]:
    env = MazeEnv(**env_kwargs, render_mode="rgb_array")       # fresh env = fresh LSTM state
    obs, _ = env.reset(seed=s, options={"maze_seed": s})
    frames.append(env.render())
    done = False
    while not done:
        obs, _, term, trunc, _ = env.step(int(act(obs[None], [env])[0]))
        done = term or trunc
        frames.append(env.render())
    print(f"maze {s}: {'solved' if term else 'timed out'} in {env.steps} steps (BFS {env.shortest})")
    frames += [frames[-1]] * 6                       # pause on the final frame

# write all frames as one animated GIF
imgs = [Image.fromarray(f) for f in frames]
imgs[0].save(a.out, save_all=True, append_images=imgs[1:], duration=120, loop=0)
print(f"saved {len(frames)} frames to {a.out}")

# optional: play the frames in a window (for the in-class demo)
if a.live:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.axis("off")
    im = ax.imshow(frames[0])
    for f in frames:
        if not plt.fignum_exists(fig.number):
            break
        im.set_data(f)
        plt.pause(0.08)
    plt.show()
