"""Maze generation (randomized depth-first search) and BFS utilities.

Grid convention: grid[r, c] == 1 is a wall, 0 is open. The outer border is
always wall, so an N x N maze (N odd) has ((N-1)/2)^2 "rooms" connected by
carved corridors. Every maze is a perfect maze (exactly one path between any
two open cells), so it is always solvable; BFS is still run to verify that and
to get the shortest-path length used for evaluation.

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
from collections import deque

import numpy as np

WALL, OPEN = 1, 0
MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])  # up, down, left, right

# Seed ranges for maze generation. Train pools are prefixes of [0, ...),
# the fixed test set is 500 seeds starting at 1,000,000, and the
# "unlimited" pool samples from a range that never overlaps either.
TEST_SEED_START = 1_000_000
N_TEST_SEEDS = 500
TEST_SEEDS = list(range(TEST_SEED_START, TEST_SEED_START + N_TEST_SEEDS))
UNLIMITED_RANGE = (10_000_000, 2**31 - 1)


def train_seeds(k):
    """First k training maze seeds (always disjoint from TEST_SEEDS for k < 1e6)."""
    assert k < TEST_SEED_START
    return list(range(k))


def bfs_distances(grid, src):
    """Shortest-path distance from src to every cell (-1 = unreachable or wall)."""
    n_r, n_c = grid.shape
    dist = np.full(grid.shape, -1, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n_r and 0 <= nc < n_c and grid[nr, nc] == OPEN and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def carve_maze(n, rng):
    """Randomized DFS (recursive backtracker) on an n x n grid, n odd."""
    assert n % 2 == 1 and n >= 5, "maze size must be odd and >= 5"
    grid = np.ones((n, n), dtype=np.int8)
    # Rooms sit at odd coordinates (2i+1, 2j+1); the even rows/columns between them are walls
    # that get knocked down to form corridors.
    rooms = (n - 1) // 2
    visited = np.zeros((rooms, rooms), dtype=bool)
    cur = (int(rng.integers(rooms)), int(rng.integers(rooms)))
    visited[cur] = True
    grid[2 * cur[0] + 1, 2 * cur[1] + 1] = OPEN
    stack = [cur]
    while stack:
        # look at the current room's unvisited neighbors; backtrack if there are none
        i, j = stack[-1]
        nbrs = [(i + di, j + dj) for di, dj in MOVES
                if 0 <= i + di < rooms and 0 <= j + dj < rooms and not visited[i + di, j + dj]]
        if not nbrs:
            stack.pop()
            continue
        ni, nj = nbrs[int(rng.integers(len(nbrs)))]
        grid[i + ni + 1, j + nj + 1] = OPEN          # knock down the wall between rooms
        grid[2 * ni + 1, 2 * nj + 1] = OPEN
        visited[ni, nj] = True
        stack.append((ni, nj))
    return grid


def generate_maze(n, seed, min_goal_dist=None):
    """Return (grid, start, goal, shortest_path_len) fully determined by `seed`.

    Start is a uniformly random open cell; goal is a uniformly random open cell
    at least `min_goal_dist` BFS steps away (default n // 2) so that episodes
    are never trivially short.
    """
    if min_goal_dist is None:
        min_goal_dist = n // 2
    rng = np.random.default_rng(seed)
    grid = carve_maze(n, rng)
    open_cells = np.argwhere(grid == OPEN)
    # Resample the start until some cell is far enough away to be the goal.
    while True:
        start = tuple(int(x) for x in open_cells[rng.integers(len(open_cells))])
        dist = bfs_distances(grid, start)
        candidates = np.argwhere(dist >= min_goal_dist)
        if len(candidates):
            goal = tuple(int(x) for x in candidates[rng.integers(len(candidates))])
            return grid, start, goal, int(dist[goal])
