"""Tabular Q-learning baseline. State = agent (row, col) on one fixed maze.

Because the Q-table is indexed by position only, it can memorize a single maze
but has nothing to transfer to a new layout -- that is the point of this baseline.

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import numpy as np

from .env import MazeEnv


class TabularQ:
    """Q-table of shape (N, N, 4): one value per (row, col, action)."""

    def __init__(self, size, alpha=0.5, gamma=0.99, eps_start=1.0, eps_end=0.05, seed=0):
        self.q = np.zeros((size, size, 4))
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end = eps_start, eps_end
        self.rng = np.random.default_rng(seed)

    def greedy(self, pos):
        """Best action at `pos` according to the Q-table."""
        qs = self.q[pos]
        best = np.flatnonzero(qs == qs.max())
        return int(self.rng.choice(best))          # random tie-break

    def train(self, env: MazeEnv, maze_seed, episodes=2000):
        """Epsilon-greedy Q-learning on one fixed maze; returns (episode, return, success, steps) rows."""
        curve = []
        for ep in range(episodes):
            # epsilon decays linearly from eps_start to eps_end over the first 60% of episodes
            eps = max(self.eps_end, self.eps_start - (self.eps_start - self.eps_end) * ep / (0.6 * episodes))
            env.reset(seed=ep, options={"maze_seed": maze_seed})
            done, ret = False, 0.0
            while not done:
                s = env.pos
                a = int(self.rng.integers(4)) if self.rng.random() < eps else self.greedy(s)
                _, r, term, trunc, info = env.step(a)
                # one-step Q-learning update (no bootstrap from a terminal state)
                target = r if term else r + self.gamma * self.q[env.pos].max()
                self.q[s][a] += self.alpha * (target - self.q[s][a])
                ret += r
                done = term or trunc
            curve.append((ep, ret, info["is_success"], info["steps"]))
        return curve

    def act_fn(self):
        """Greedy policy as an act_fn for evaluate() (reads each env's position directly)."""
        return lambda obs, envs: np.array([self.greedy(e.pos) for e in envs])
