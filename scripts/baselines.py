"""Random agent, tabular Q-learning and right-hand wall-follower baselines -> runs/baselines.json

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from maze_rl import TEST_SEEDS, MazeEnv                     # noqa: E402
from maze_rl.evaluate import evaluate, random_act_fn, summary  # noqa: E402
from maze_rl.tabular import TabularQ                         # noqa: E402
from maze_rl.wall_follower import wall_follower_act_fn       # noqa: E402

os.makedirs("runs", exist_ok=True)
# results[agent]["NxN"] = metrics on the 500 held-out mazes
out = {"random": {}, "tabular_q": {}, "wall_follower": {}}

# Random agent and wall-follower need no training: evaluate them at every size.
for n in (7, 9, 11, 15):
    kw = dict(size=n)
    out["random"][f"{n}x{n}"] = summary(evaluate(random_act_fn(0), TEST_SEEDS, kw))
    print("random", n, out["random"][f"{n}x{n}"]["success_rate"])
    out["wall_follower"][f"{n}x{n}"] = summary(evaluate(wall_follower_act_fn(), TEST_SEEDS, kw))
    print("wall follower", n, out["wall_follower"][f"{n}x{n}"]["success_rate"],
          "path ratio", round(out["wall_follower"][f"{n}x{n}"]["path_ratio"], 2))

# Tabular Q-learning: train on a single maze (seed 0), then test on its training maze
# and on the held-out mazes to show that memorization does not transfer.
for n in (7, 9):
    kw = dict(size=n, reward_mode="sparse")
    agent = TabularQ(n, seed=0)
    curve = agent.train(MazeEnv(**kw), maze_seed=0, episodes=2000)
    out["tabular_q"][f"{n}x{n}"] = {
        "trained_maze": summary(evaluate(agent.act_fn(), [0], kw)),
        "test": summary(evaluate(agent.act_fn(), TEST_SEEDS, kw)),
        "curve_success_last100": sum(c[2] for c in curve[-100:]) / 100,
        "episodes_to_first_success": next((c[0] for c in curve if c[2]), None),
    }
    with open(f"runs/tabular_curve_{n}x{n}.json", "w") as f:
        json.dump(curve, f)
    print("tabular", n, out["tabular_q"][f"{n}x{n}"]["trained_maze"]["success_rate"],
          out["tabular_q"][f"{n}x{n}"]["test"]["success_rate"])

with open("runs/baselines.json", "w") as f:
    json.dump(out, f, indent=2)
