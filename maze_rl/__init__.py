from gymnasium.envs.registration import register

from .env import MazeEnv
from .maze_gen import TEST_SEEDS, bfs_distances, generate_maze, train_seeds

register(id="RandomMaze-v0", entry_point="maze_rl.env:MazeEnv")

__all__ = ["MazeEnv", "generate_maze", "bfs_distances", "train_seeds", "TEST_SEEDS"]
