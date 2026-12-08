"""Aggregate runs/*/final.json over seeds -> results/summary.json + learning-curve PNGs.

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

os.makedirs("results", exist_ok=True)
# Group runs by name without the seed suffix, e.g. visit_loop_s0/s1/s2 -> visit_loop.
groups = defaultdict(list)
for f in sorted(glob.glob("runs/*/final.json")):
    name = os.path.basename(os.path.dirname(f))
    groups[re.sub(r"_s\d+$", "", name)].append((name, json.load(open(f))))

# Mean and standard deviation over seeds of every metric, for every evaluation in final.json.
METRICS = ("success_rate", "wall_hit_rate", "path_ratio", "path_ratio_median")
summary = {}
for g, runs in groups.items():
    keys = [k for k, v in runs[0][1].items() if isinstance(v, dict) and "success_rate" in v]
    summary[g] = {"n_seeds": len(runs), "config": runs[0][1]["config"],
                  "train_time_s": float(np.mean([r[1]["train_time_s"] for r in runs]))}
    for k in keys:
        summary[g][k] = {}
        for m in METRICS:
            vals = np.array([r[1][k][m] for r in runs if k in r[1]], dtype=float)
            summary[g][k][m] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals)),
                                "values": [round(float(x), 4) for x in vals]}
json.dump(summary, open("results/summary.json", "w"), indent=2)


def curves(group):
    """Load curve.csv of every seed in a group as dicts of numpy arrays."""
    out = []
    for f in sorted(glob.glob(f"runs/{group}_s*/curve.csv")) or sorted(glob.glob(f"runs/{group}/curve.csv")):
        rows = list(csv.DictReader(open(f)))
        out.append({k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
                    for k in rows[0]})
    return out


def plot(groups_labels, key, fname, title, ylabel="success rate (100 held-out mazes)"):
    """One learning-curve figure: mean over seeds, shaded band = min to max."""
    plt.figure(figsize=(7, 4))
    for g, lab in groups_labels:
        cs = curves(g)
        if not cs:
            continue
        n = min(len(c["timesteps"]) for c in cs)
        x = cs[0]["timesteps"][:n] / 1e6
        y = np.stack([c[key][:n] for c in cs])
        plt.plot(x, y.mean(0), label=f"{lab} (n={len(cs)})")
        if len(cs) > 1:
            plt.fill_between(x, y.min(0), y.max(0), alpha=0.2)
    plt.xlabel("environment steps (millions)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"results/{fname}", dpi=150)
    plt.close()


# ---------------------------------------------------------------- figures in the report
plot([("gen_10", "10 mazes"), ("gen_100", "100 mazes"), ("gen_1000", "1,000 mazes"),
      ("visit_shaped", "unlimited")], "test_success", "gen_test_curves.png",
     "Generalization: held-out success vs training-set size (9x9)")
plot([("gen_10", "10 mazes"), ("gen_100", "100 mazes"), ("gen_1000", "1,000 mazes")],
     "train_success", "gen_train_curves.png", "Success on training mazes (9x9)",
     "success rate (training mazes)")
plot([("visit_sparse", "sparse"), ("visit_shaped", "shaped"), ("visit_loop", "shaped + loop penalty"),
      ("rew_sparse", "sparse, no visit channel"), ("rew_shaped", "shaped, no visit channel"),
      ("rew_loop", "shaped + loop, no visit channel")], "test_success", "reward_curves.png",
     "Reward design (9x9, unlimited mazes)")
plot([("visit_shaped", "PPO"), ("dqn_visit", "DQN"), ("dqn_base", "DQN, no visit channel"),
      ("rew_shaped", "PPO, no visit channel")], "test_success", "ppo_vs_dqn.png", "PPO vs DQN (9x9)")
plot([("rew_shaped", "PPO, no memory"), ("visit_shaped", "PPO + visited-cell channel"),
      ("lstm_shaped", "Recurrent PPO (LSTM)")], "test_success", "memory_curves.png",
     "Memory: none vs explicit (visit channel) vs learned (LSTM), 9x9")
plot([("big15", "trained on 15x15"), ("cur15", "curriculum 7 -> 9 -> 11 -> 15"),
      ("big15_last", "trained on 15x15 + last action")], "test_success",
     "size15_curves.png", "Training directly on 15x15 vs size curriculum",
     "success rate (100 held-out 15x15 mazes)")
plot([("ppo7_sparse", "sparse"), ("ppo7_shaped", "shaped")], "test_success", "ppo_7x7.png",
     "First PPO runs, 7x7, no visit channel")

# ---------------------------------------------------------------- text summary (results/summary.txt)
# S = sampled actions, D = greedy actions, pr = mean path ratio
for g in sorted(summary):
    s = summary[g]
    line = [f"{g:16s} n={s['n_seeds']}"]
    for k in ("train_stochastic", "test_stochastic", "test_deterministic", "test11x11_stochastic",
              "test15x15_stochastic", "test9x9_stochastic"):
        if k in s:
            line.append(f"{k.replace('_stochastic', 'S').replace('_deterministic', 'D')}="
                        f"{s[k]['success_rate']['mean']:.3f}±{s[k]['success_rate']['std']:.3f}"
                        f"/pr{s[k]['path_ratio']['mean']:.2f}")
    print(" ".join(line))


# Held-out success per grid size (sampled actions): train small, test big vs. train big.
print("\nheld-out success by test grid size (mean over seeds, sampled actions)")
for g, train_n in (("visit_loop", 9), ("visit_loop_last", 9), ("big11", 11), ("big15", 15),
                   ("cur15", 15), ("big15_last", 15)):
    if g not in summary:
        continue
    cells = []
    for n in (9, 11, 15):
        k = "test_stochastic" if n == train_n else f"test{n}x{n}_stochastic"
        if k in summary[g]:
            cells.append(f"{n}x{n}={summary[g][k]['success_rate']['mean']:.3f}")
    print(f"  {g:12s} (trained {train_n}x{train_n}) " + "  ".join(cells))
