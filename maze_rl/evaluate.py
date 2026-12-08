"""Batched evaluation over a list of maze seeds.

Runs one env per maze seed in lock-step so the policy is queried on a whole
batch at once (much faster than one predict() call per env step).

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import numpy as np

from .env import MazeEnv


def evaluate(act_fn, maze_seeds, env_kwargs, rng_seed=0, keep_envs=False):
    """act_fn(obs_batch [B, D], envs [list of B MazeEnv]) -> actions [B].

    Returns a dict of per-maze arrays plus summary metrics:
      success_rate, wall_hit_rate (wall hits / step), path_ratio (steps /
      BFS shortest path, successful episodes only), mean_steps.
    keep_envs=True also returns the finished envs (trails etc.) under "envs".
    """
    kw = dict(env_kwargs)
    kw.pop("seeds", None)          # each env gets its maze through reset(options=...)
    envs = [MazeEnv(**kw) for _ in maze_seeds]
    obs = np.stack([e.reset(seed=rng_seed + i, options={"maze_seed": s})[0]
                    for i, (e, s) in enumerate(zip(envs, maze_seeds))])
    n = len(envs)
    active = np.ones(n, dtype=bool)
    success = np.zeros(n, dtype=bool)
    steps = np.zeros(n, dtype=np.int32)
    walls = np.zeros(n, dtype=np.int32)
    shortest = np.array([e.shortest for e in envs])
    # Step all unfinished episodes together until every maze is solved or timed out.
    while active.any():
        idx = np.flatnonzero(active)
        acts = act_fn(obs[idx], [envs[i] for i in idx])
        for i, a in zip(idx, acts):
            o, _, term, trunc, info = envs[i].step(int(a))
            obs[i] = o
            if term or trunc:
                active[i] = False
                success[i] = term
                steps[i] = info["steps"]
                walls[i] = info["wall_hits"]
    # path ratio = steps taken / shortest path, only over solved mazes (1.0 = optimal)
    ratio = steps[success] / shortest[success] if success.any() else np.array([np.nan])
    return {
        "success_rate": float(success.mean()),
        "wall_hit_rate": float(walls.sum() / max(steps.sum(), 1)),
        "path_ratio": float(np.mean(ratio)),
        "path_ratio_median": float(np.median(ratio)),
        "mean_steps": float(steps.mean()),
        "success": success, "steps": steps, "shortest": shortest,
        **({"envs": envs} if keep_envs else {}),
    }


def sb3_act_fn(model, deterministic):
    """Wrap a Stable-Baselines3 model as an act_fn for evaluate().

    deterministic=True takes the most likely action (greedy); False samples from the policy.
    """
    if is_recurrent(model):
        return recurrent_act_fn(model, deterministic)

    def act(obs, _envs):
        a, _ = model.predict(obs, deterministic=deterministic)
        return a
    return act


def is_recurrent(model):
    """True for sb3-contrib RecurrentPPO (LSTM) models."""
    return hasattr(model.policy, "lstm_hidden_state_shape")


def recurrent_act_fn(model, deterministic):
    """LSTM policies (sb3-contrib RecurrentPPO) need their hidden state per maze.

    The evaluator only passes the still-active envs, so each env carries its own
    (h, c) as an attribute; a missing attribute means the episode just started.
    """
    n_layers, _, hidden = model.policy.lstm_hidden_state_shape
    zeros = np.zeros((n_layers, hidden), dtype=np.float32)

    def act(obs, envs):
        # gather each env's saved LSTM state (zeros at the start of an episode)
        starts = np.array([getattr(e, "_lstm_state", None) is None for e in envs])
        h = np.stack([(e._lstm_state[0] if not s else zeros) for e, s in zip(envs, starts)], axis=1)
        c = np.stack([(e._lstm_state[1] if not s else zeros) for e, s in zip(envs, starts)], axis=1)
        a, (h, c) = model.predict(obs, state=(h, c), episode_start=starts, deterministic=deterministic)
        for i, e in enumerate(envs):          # store the new state back on each env
            e._lstm_state = (h[:, i], c[:, i])
        return a
    return act


def random_act_fn(seed=0):
    """Baseline: uniformly random actions."""
    rng = np.random.default_rng(seed)
    return lambda obs, envs: rng.integers(4, size=len(obs))


def summary(res):
    """Keep only the scalar metrics (drop per-maze arrays and envs) so the result is JSON-friendly."""
    return {k: v for k, v in res.items() if not isinstance(v, np.ndarray) and k != "envs"}
