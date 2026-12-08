"""Gymnasium maze environment: a new random maze every episode.

Observation (flat float32 vector, works with SB3 MlpPolicy or MazeCNN):
  * 5x5 egocentric window, one-hot over {wall, open, goal}  -> 3*5*5 = 75
    (+ optional 4th channel: 1 if the cell was already visited this episode)
    (cells outside the grid count as wall; laid out channel-first)
  * agent position (row, col) / (N-1)                       -> 2
  * goal offset (goal - agent) / (N-1), in [-1, 1]          -> 2
  * optional (last_action=True): one-hot of the last successful move -> 4
    (the agent's heading; enough for a memoryless policy to learn wall-following)
Actions: 0 up, 1 down, 2 left, 3 right. Moving into a wall = stay in place.
Episode ends at the goal (terminated) or after 4*N^2 steps (truncated).

Rewards (proposal Section 2):
  goal +10, wall hit -1, every step -0.01                     ("sparse")
  + potential-based distance shaping, Phi(s) = -0.1 * BFS distance to goal,
    F = gamma*Phi(s') - Phi(s)  (~ +0.1 per step closer)      ("shaped")
  + optional -0.05 for moving onto one of the last 10 cells    (loop_penalty)

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .maze_gen import MOVES, OPEN, UNLIMITED_RANGE, WALL, bfs_distances, generate_maze

# Reward constants (see Table 1 of the report).
GOAL_REWARD, WALL_REWARD, STEP_REWARD = 10.0, -1.0, -0.01
LOOP_REWARD, SHAPING_SCALE = -0.05, 0.1


class MazeEnv(gym.Env):
    """Grid maze where every reset() draws a new maze from a pool of seeds.

    Args:
        size: maze side length N (odd, >= 5).
        seeds: list of training maze seeds, or None to sample from an unlimited range.
        reward_mode: "sparse" or "shaped" (adds potential-based distance shaping).
        loop_penalty: add -0.05 when the agent steps onto one of its last `loop_window` cells.
        view: side of the egocentric window (5 -> 5x5).
        max_steps: episode step limit (default 4 * N^2).
        gamma: discount used inside the shaping term (must match the learner's gamma).
        min_goal_dist: minimum BFS distance between start and goal (default N // 2).
        visit_channel: add a 4th view channel marking cells visited this episode.
        last_action: append a one-hot of the last successful move (the heading).
    """
    metadata = {"render_modes": ["rgb_array", "ansi"], "render_fps": 8}

    def __init__(self, size=7, seeds=None, reward_mode="sparse", loop_penalty=False,
                 view=5, max_steps=None, gamma=0.99, loop_window=10,
                 min_goal_dist=None, visit_channel=False, last_action=False, render_mode=None):
        assert reward_mode in ("sparse", "shaped")
        self.size, self.view = size, view
        self.seeds = None if seeds is None else list(seeds)   # None = unlimited
        self.reward_mode, self.loop_penalty = reward_mode, loop_penalty
        self.gamma, self.loop_window = gamma, loop_window
        self._max_steps_arg = max_steps
        self.max_steps = max_steps or 4 * size * size
        self.min_goal_dist = min_goal_dist
        self.render_mode = render_mode
        self.visit_channel = visit_channel
        self.n_channels = 4 if visit_channel else 3
        self.last_action = last_action
        n_img = self.n_channels * view * view
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(n_img + (8 if last_action else 4),), dtype=np.float32)
        self.action_space = spaces.Discrete(4)
        self._pad = view // 2          # half-width of the view window

    def set_size(self, size):
        """Curriculum hook (VecEnv.env_method): takes effect at the next reset."""
        self.size = int(size)
        self.max_steps = self._max_steps_arg or 4 * self.size * self.size

    # ------------------------------------------------------------------ core
    def reset(self, seed=None, options=None):
        """Start a new episode on a new maze.

        options={"maze_seed": s} forces a specific maze (used for evaluation);
        otherwise a seed is drawn from the training pool or the unlimited range.
        """
        super().reset(seed=seed)
        options = options or {}
        if "maze_seed" in options:
            maze_seed = int(options["maze_seed"])
        elif self.seeds is None:
            maze_seed = int(self.np_random.integers(*UNLIMITED_RANGE))
        else:
            maze_seed = int(self.seeds[self.np_random.integers(len(self.seeds))])
        self.maze_seed = maze_seed
        self.grid, self.start, self.goal, self.shortest = generate_maze(
            self.size, maze_seed, self.min_goal_dist)
        # BFS distance from every cell to the goal: used for reward shaping
        self.dist_to_goal = bfs_distances(self.grid, self.goal)
        # padded copy so the view window never indexes out of bounds
        self._padded = np.pad(self.grid, self._pad, constant_values=WALL)
        self.pos = self.start
        self.steps, self.wall_hits = 0, 0
        self.heading = None              # last successful move (0-3)
        self.recent = deque([self.pos], maxlen=self.loop_window)   # last cells, for the loop penalty
        self.trail = [self.pos]                                    # full path, for rendering/analysis
        # visited-cell map (padded like the grid so the view can be sliced directly)
        self.visited = np.zeros_like(self._padded, dtype=np.float32)
        self.visited[self.pos[0] + self._pad, self.pos[1] + self._pad] = 1.0
        return self._obs(), self._info()

    def step(self, action):
        """Move one cell (or bump into a wall) and return the Gymnasium 5-tuple."""
        r, c = self.pos
        dr, dc = MOVES[int(action)]
        nr, nc = r + dr, c + dc
        reward = STEP_REWARD
        hit = self.grid[nr, nc] == WALL
        old_d = self.dist_to_goal[self.pos]
        if hit:                                   # stay in place and pay the wall penalty
            reward += WALL_REWARD
            self.wall_hits += 1
        else:
            self.pos = (int(nr), int(nc))
            self.heading = int(action)
            if self.loop_penalty and self.pos in self.recent:
                reward += LOOP_REWARD
            self.recent.append(self.pos)
            self.trail.append(self.pos)
            self.visited[self.pos[0] + self._pad, self.pos[1] + self._pad] = 1.0
        self.steps += 1
        terminated = self.pos == self.goal        # reached the goal
        if terminated:
            reward += GOAL_REWARD
        if self.reward_mode == "shaped":
            # Phi(goal) = 0, so this is exact potential-based shaping (Ng et al., 1999)
            new_d = self.dist_to_goal[self.pos]
            reward += self.gamma * (-SHAPING_SCALE * new_d) - (-SHAPING_SCALE * old_d)
        truncated = (not terminated) and self.steps >= self.max_steps   # ran out of time
        info = self._info()
        info["wall_hit"] = bool(hit)
        info["is_success"] = bool(terminated)
        return self._obs(), float(reward), terminated, truncated, info

    def _obs(self):
        """Build the flat observation vector described in the module docstring."""
        r, c = self.pos
        v = self.view
        win = self._padded[r:r + v, c:c + v]          # padded offset cancels the -v//2
        img = np.zeros((self.n_channels, v, v), dtype=np.float32)
        img[0] = win == WALL                        # channel 0: walls
        img[1] = win == OPEN                        # channel 1: open cells
        # channel 2: the goal, if it is inside the window
        gr, gc = self.goal[0] - r + self._pad, self.goal[1] - c + self._pad
        if 0 <= gr < v and 0 <= gc < v:
            img[1, gr, gc] = 0.0
            img[2, gr, gc] = 1.0
        if self.visit_channel:                      # channel 3: cells visited this episode
            img[3] = self.visited[r:r + v, c:c + v]
        # position and goal offset, normalized by N - 1 so they lie in [-1, 1]
        n1 = self.size - 1
        extra = np.array([r / n1, c / n1, (self.goal[0] - r) / n1, (self.goal[1] - c) / n1],
                         dtype=np.float32)
        if self.last_action:
            onehot = np.zeros(4, dtype=np.float32)
            if self.heading is not None:
                onehot[self.heading] = 1.0
            extra = np.concatenate([extra, onehot])
        return np.concatenate([img.ravel(), extra])

    def _info(self):
        """Per-step info dict (used by the evaluator and SB3's Monitor)."""
        return {"maze_seed": self.maze_seed, "shortest_path": self.shortest,
                "steps": self.steps, "wall_hits": self.wall_hits}

    # ------------------------------------------------------------- rendering
    def render(self):
        if self.render_mode == "ansi":
            return self.render_ansi()
        if self.render_mode == "rgb_array":
            return self.render_rgb()
        return None

    def render_ansi(self):
        """Text rendering: # wall, . open, o trail, S start, G goal, A agent."""
        chars = np.where(self.grid == WALL, "#", ".").astype("<U1")
        for p in self.trail:
            chars[p] = "o"
        chars[self.start] = "S"
        chars[self.goal] = "G"
        chars[self.pos] = "A"
        return "\n".join("".join(row) for row in chars)

    def render_rgb(self, cell=24, show_view=True):
        """RGB image of the maze; each grid cell becomes a cell x cell pixel block."""
        colors = {"wall": (40, 44, 52), "open": (236, 236, 228), "trail": (170, 205, 240),
                  "view": (255, 240, 190), "start": (120, 120, 220),
                  "goal": (60, 170, 90), "agent": (220, 70, 60)}
        img = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        img[self.grid == WALL] = colors["wall"]
        img[self.grid == OPEN] = colors["open"]
        if show_view:                       # highlight the open cells inside the agent's view
            r, c = self.pos
            p = self._pad
            r0, r1 = max(r - p, 0), min(r + p + 1, self.size)
            c0, c1 = max(c - p, 0), min(c + p + 1, self.size)
            sub = img[r0:r1, c0:c1]
            mask = self.grid[r0:r1, c0:c1] == OPEN
            sub[mask] = colors["view"]
        for t in self.trail:
            img[t] = colors["trail"]
        img[self.start] = colors["start"]
        img[self.goal] = colors["goal"]
        img[self.pos] = colors["agent"]
        return np.kron(img, np.ones((cell, cell, 1), dtype=np.uint8))   # upscale each cell
