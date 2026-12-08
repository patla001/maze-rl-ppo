"""Hand-coded right-hand-rule baseline.

It only uses the 4 cells next to the agent (all inside the 5x5 view) plus its heading,
i.e. exactly the information that --last-action gives the learned policy. In a perfect
maze (ours) it is guaranteed to reach the goal, walking each corridor at most twice,
so it bounds what a memoryless policy with a heading could achieve.

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import numpy as np

from .maze_gen import MOVES, WALL

# Direction lookups for actions 0 up, 1 down, 2 left, 3 right.
RIGHT = {0: 3, 3: 1, 1: 2, 2: 0}      # up -> right -> down -> left -> up
LEFT = {v: k for k, v in RIGHT.items()}
BACK = {0: 1, 1: 0, 2: 3, 3: 2}


def wall_follower_action(env):
    """Right-hand rule: try right, then straight, then left, then turn back."""
    h = env.heading if env.heading is not None else 0
    r, c = env.pos
    for a in (RIGHT[h], h, LEFT[h], BACK[h]):
        dr, dc = MOVES[a]
        if env.grid[r + dr, c + dc] != WALL:
            return a
    return h       # unreachable in a valid maze (every cell has an open neighbor)


def wall_follower_act_fn():
    """Wall-follower as an act_fn for evaluate()."""
    return lambda obs, envs: np.array([wall_follower_action(e) for e in envs])
