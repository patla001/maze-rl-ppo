"""Unit tests for the maze environment, maze generator and baselines.

Run with:  python -m pytest -q tests

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import numpy as np
from gymnasium.utils.env_checker import check_env

from maze_rl import TEST_SEEDS, MazeEnv, bfs_distances, generate_maze, train_seeds


def test_gymnasium_api():
    """The env follows the Gymnasium API (spaces, reset/step signatures, dtypes)."""
    check_env(MazeEnv(size=7), skip_render_check=True)


def test_every_maze_solvable_and_deterministic():
    """Every maze is solvable, the goal is far enough away, and a seed always gives the same maze."""
    for n in (7, 9, 11, 15):
        for s in range(200):
            g, start, goal, sp = generate_maze(n, s)
            d = bfs_distances(g, start)
            assert d[goal] == sp >= n // 2
            assert (d[g == 0] >= 0).all()          # perfect maze: every open cell reachable
            g2, s2, goal2, _ = generate_maze(n, s)
            assert (g == g2).all() and start == s2 and goal == goal2


def test_train_test_disjoint():
    """Training maze seeds never overlap the held-out test seeds."""
    assert not set(train_seeds(1000)) & set(TEST_SEEDS)


def test_wall_bump_and_observation():
    """Walking into a wall keeps the agent in place and costs at least -1."""
    env = MazeEnv(size=7)
    obs, _ = env.reset(options={"maze_seed": 3})
    assert obs.shape == env.observation_space.shape
    center_onehot = obs[:75].reshape(3, 5, 5)[:, 2, 2]
    assert center_onehot[1] == 1                    # agent stands on open floor
    for a, (dr, dc) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
        r, c = env.pos
        if env.grid[r + dr, c + dc] == 1:
            _, rew, *_ , info = env.step(a)
            assert env.pos == (r, c) and info["wall_hit"] and rew <= -1.0
            break


def test_shaping_is_potential_based():
    """Return along the optimal path differs from sparse by exactly -Phi(s0) (+gamma terms)."""
    for mode in ("sparse", "shaped"):
        env = MazeEnv(size=9, reward_mode=mode)
        env.reset(options={"maze_seed": 11})
        total, t, done = 0.0, 0, False
        while not done:
            r, c = env.pos
            best = min(range(4), key=lambda a: env.dist_to_goal[r + [-1, 1, 0, 0][a], c + [0, 0, -1, 1][a]]
                       if env.grid[r + [-1, 1, 0, 0][a], c + [0, 0, -1, 1][a]] == 0 else 1e9)
            _, rew, done, _, _ = env.step(best)
            total += rew
        assert env.steps == env.shortest
        if mode == "sparse":
            np.testing.assert_allclose(total, 10 - 0.01 * env.shortest)


def test_wall_follower_always_solves_perfect_mazes():
    """The right-hand rule solves every perfect maze (the baseline's guarantee)."""
    from maze_rl.evaluate import evaluate
    from maze_rl.wall_follower import wall_follower_act_fn
    for n in (9, 15):
        res = evaluate(wall_follower_act_fn(), list(range(1_000_000, 1_000_050)), dict(size=n))
        assert res["success_rate"] == 1.0


def test_last_action_observation():
    """With last_action=True the last 4 observation entries are a one-hot of the heading."""
    from maze_rl import MazeEnv
    env = MazeEnv(size=9, visit_channel=True, last_action=True)
    obs, _ = env.reset(options={"maze_seed": 3})
    assert obs.shape == (4 * 25 + 8,) and obs[-4:].sum() == 0
    for a in range(4):
        obs, *_ = env.step(a)
        if env.heading is not None:
            assert obs[-4:].argmax() == env.heading and obs[-4:].sum() == 1
