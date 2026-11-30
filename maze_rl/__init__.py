"""maze_rl: procedurally generated maze environment and helpers for the PPO project.

Importing the package also registers the environment with Gymnasium, so
`gymnasium.make("RandomMaze-v0", size=9)` works anywhere.
"""
from gymnasium.envs.registration import register

from .env import MazeEnv
from .maze_gen import TEST_SEEDS, bfs_distances, generate_maze, train_seeds

register(id="RandomMaze-v0", entry_point="maze_rl.env:MazeEnv")

__all__ = ["MazeEnv", "generate_maze", "bfs_distances", "train_seeds", "TEST_SEEDS"]
