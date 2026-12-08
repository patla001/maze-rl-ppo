"""Where and why does a trained agent fail? (final report, "failure analysis" section)

  python scripts/failure_analysis.py --run runs/visit_loop_s0 --sizes 9 11 15 --gifs 3

For every held-out maze it records the trajectory and classifies each failure:
  * goal_seen   - the goal entered the 5x5 view but the agent still timed out
  * looping     - goal never seen; the agent explored < 50% of the open cells
                  (stuck oscillating in one region)
  * wandering   - goal never seen; explored >= 50% of the maze but not the goal's branch
Outputs results/failures/<run>.json, a success-vs-path-length plot, and GIFs of
the first few failures (so you can show them in the presentation).

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402
from PIL import Image                                      # noqa: E402

from maze_rl import TEST_SEEDS, MazeEnv                   # noqa: E402
from maze_rl.evaluate import evaluate, sb3_act_fn         # noqa: E402
from maze_rl.loading import load_run                      # noqa: E402
from maze_rl.maze_gen import OPEN                          # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def episode_record(env, success):
    """Summarize one finished episode and label it success / goal_seen / looping / wandering."""
    trail = env.trail
    cells = set(trail)
    n_open = int((env.grid == OPEN).sum())
    gr, gc = env.goal
    # the goal was in the 5x5 view at some point along the trail
    goal_seen = any(max(abs(r - gr), abs(c - gc)) <= env.view // 2 for r, c in trail)
    coverage = len(cells) / n_open          # fraction of the maze the agent explored
    if success:
        kind = "success"
    elif goal_seen:
        kind = "goal_seen"
    elif coverage < 0.5:
        kind = "looping"
    else:
        kind = "wandering"
    return {"maze_seed": env.maze_seed, "success": bool(success), "kind": kind,
            "steps": env.steps, "shortest": env.shortest, "wall_hits": env.wall_hits,
            "coverage": round(coverage, 3), "revisit_rate": round(1 - len(cells) / len(trail), 3)}


def replay_gif(model, env_kwargs, maze_seed, deterministic, path, max_frames=400):
    """Re-run the agent on one maze and save the episode as an animated GIF."""
    env = MazeEnv(**env_kwargs)
    act = sb3_act_fn(model, deterministic)
    obs, _ = env.reset(seed=maze_seed, options={"maze_seed": maze_seed})
    frames, done = [env.render_rgb(cell=max(10, 300 // env.size))], False
    while not done:
        a = act(obs[None], [env])[0]
        obs, _, term, trunc, _ = env.step(int(a))
        done = term or trunc
        if len(frames) < max_frames:
            frames.append(env.render_rgb(cell=max(10, 300 // env.size)))
    imgs = [Image.fromarray(f) for f in frames + [frames[-1]] * 6]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=80, loop=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="e.g. runs/visit_loop_s0")
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--n", type=int, default=500, help="number of held-out mazes")
    p.add_argument("--gifs", type=int, default=3, help="GIFs of failures to save (stochastic, first size)")
    p.add_argument("--out", default="results/failures")
    a = p.parse_args()

    model, cfg, env_kwargs = load_run(a.run)
    name = os.path.basename(os.path.normpath(a.run))
    sizes = a.sizes or [cfg["size"]]
    os.makedirs(a.out, exist_ok=True)
    report = {"run": name, "config": cfg, "results": {}}

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    # For each test size, evaluate with sampled and greedy actions and classify every episode.
    for i, n in enumerate(sizes):
        kw = dict(env_kwargs, size=n)
        for det in (False, True):
            tag = f"{n}x{n}_{'deterministic' if det else 'stochastic'}"
            res = evaluate(sb3_act_fn(model, det), TEST_SEEDS[: a.n], kw, keep_envs=True)
            recs = [episode_record(e, s) for e, s in zip(res["envs"], res["success"])]
            kinds = {k: sum(r["kind"] == k for r in recs) / len(recs)
                     for k in ("success", "goal_seen", "looping", "wandering")}
            short = np.array([r["shortest"] for r in recs])
            succ = np.array([r["success"] for r in recs], dtype=float)
            # success rate within 5 bins of optimal path length (equal-count quantile bins)
            edges = np.unique(np.quantile(short, np.linspace(0, 1, 6)))
            bins = np.clip(np.digitize(short, edges[1:-1]), 0, len(edges) - 2)
            by_len = [{"path_len_lo": int(edges[b]), "path_len_hi": int(edges[b + 1]),
                       "n": int((bins == b).sum()), "success_rate": float(succ[bins == b].mean())}
                      for b in range(len(edges) - 1) if (bins == b).any()]
            report["results"][tag] = {"outcome_fractions": kinds, "success_by_path_length": by_len,
                                      "episodes": recs}
            print(f"{name} {tag:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in kinds.items()))
            if not det:              # plot the sampled-action curve, and save GIFs of a few failures
                mids = [(b["path_len_lo"] + b["path_len_hi"]) / 2 for b in by_len]
                ax.plot(mids, [b["success_rate"] for b in by_len], marker="o", markersize=6,
                        lw=2, color=COLORS[i % 4], label=f"{n}x{n}")
                if i == 0 and a.gifs:
                    for r in [r for r in recs if not r["success"]][: a.gifs]:
                        gif = os.path.join(a.out, f"{name}_{n}x{n}_fail_{r['kind']}_{r['maze_seed']}.gif")
                        replay_gif(model, kw, r["maze_seed"], False, gif)
                        print("  saved", gif)

    ax.set(xlabel="optimal (BFS) path length", ylabel="success rate (sampled actions)",
           ylim=(0, 1.02), title=f"Success vs. maze difficulty: {name}")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"{name}_success_vs_path_length.png"), dpi=150)
    with open(os.path.join(a.out, f"{name}.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
