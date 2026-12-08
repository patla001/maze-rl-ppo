"""Load a finished run (model + the env settings it was trained with).

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import json
import os

from sb3_contrib import RecurrentPPO
from stable_baselines3 import DQN, PPO

from .env import MazeEnv
from .policies import DQN_POLICY_KWARGS, POLICY_KWARGS, RPPO_POLICY_KWARGS

ALGOS = {"ppo": PPO, "rppo": RecurrentPPO, "dqn": DQN}


def load_run(run_dir, device="auto"):
    """Return (model, config, env_kwargs) for runs/<name>/ produced by scripts/train.py."""
    cfg = json.load(open(os.path.join(run_dir, "final.json")))["config"]
    # early runs predate the --visit-channel flag, so default to False
    env_kwargs = dict(size=cfg["size"], reward_mode=cfg["reward"],
                      loop_penalty=cfg.get("loop_penalty", False),
                      visit_channel=cfg.get("visit_channel", False),
                      last_action=cfg.get("last_action", False))
    # Rebuild spaces/schedules instead of unpickling them, so a model saved on one
    # machine loads on another even if the NumPy/Python versions differ.
    env = MazeEnv(**env_kwargs)
    const = lambda _: 0.0  # noqa: E731  (schedules are only used for training)
    algo = ALGOS[cfg["algo"]]
    policy_name, policy_kwargs = {"ppo": ("MlpPolicy", POLICY_KWARGS),
                                  "rppo": ("MlpLstmPolicy", RPPO_POLICY_KWARGS),
                                  "dqn": ("MlpPolicy", DQN_POLICY_KWARGS)}[cfg["algo"]]
    custom = {"observation_space": env.observation_space, "action_space": env.action_space,
              "policy_class": algo.policy_aliases[policy_name], "policy_kwargs": policy_kwargs,
              "lr_schedule": const, "learning_rate": 0.0, "clip_range": const,
              "exploration_schedule": const, "rollout_buffer_class": None,
              "_last_obs": None, "_last_episode_starts": None, "_last_original_obs": None,
              "ep_info_buffer": None, "ep_success_buffer": None}
    model = ALGOS[cfg["algo"]].load(os.path.join(run_dir, "model.zip"), device=device,
                                    custom_objects=custom)
    return model, cfg, env_kwargs
