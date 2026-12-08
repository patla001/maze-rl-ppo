"""Train PPO or DQN on random mazes and evaluate on train + held-out mazes.

Examples
  python scripts/train.py --algo ppo --size 7 --train-seeds 1 --steps 100000 --name sanity
  python scripts/train.py --algo ppo --size 9 --train-seeds 100 --reward shaped --name gen_100
  python scripts/train.py --algo ppo --size 9 --train-seeds 0 ...   # 0 = unlimited
  python scripts/train.py --algo rppo --size 9 --train-seeds 0 --name lstm_shaped_s0   # LSTM policy
  python scripts/train.py --size 15 --curriculum 7 9 11 --name cur15_s0   # 7 -> 9 -> 11 -> 15

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

# make the maze_rl package importable when running the script from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sb3_contrib import RecurrentPPO                                     # noqa: E402
from stable_baselines3 import DQN, PPO                                   # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback              # noqa: E402
from stable_baselines3.common.env_util import make_vec_env              # noqa: E402

from maze_rl import TEST_SEEDS, MazeEnv, train_seeds                     # noqa: E402
from maze_rl.evaluate import evaluate, sb3_act_fn, summary               # noqa: E402
from maze_rl.policies import DQN_POLICY_KWARGS, POLICY_KWARGS, RPPO_POLICY_KWARGS  # noqa: E402

ALGOS = {"ppo": PPO, "rppo": RecurrentPPO, "dqn": DQN}


class EvalLogger(BaseCallback):
    """Every `freq` env steps: success on held-out mazes + rolling train success.

    With `stages` (curriculum sizes, ending at the target size) the training size moves
    to the next stage once >= `threshold` of the last 200 training episodes succeed.
    Evaluation always uses env_kwargs["size"], i.e. the target size.
    """

    def __init__(self, env_kwargs, train_pool, freq, path, n_eval=100, stages=None, threshold=0.8):
        super().__init__()
        self.stages = stages or [env_kwargs["size"]]
        self.stage, self.threshold = 0, threshold
        self.stage_success = []
        self.env_kwargs, self.freq, self.path = env_kwargs, freq, path
        self.test = TEST_SEEDS[:n_eval]
        self.train = train_pool[:n_eval] if train_pool else None
        self.next = 0
        self.ep_success = []
        self.rows = []

    def _on_step(self):
        """Called by SB3 after every vectorized env step."""
        # record the outcome of every training episode that just ended
        for info in self.locals["infos"]:
            if "episode" in info:
                self.ep_success.append(info.get("is_success", False))
                self.stage_success.append(info.get("is_success", False))
        # curriculum: move to the next maze size once the agent is good enough at this one
        if (self.stage < len(self.stages) - 1 and len(self.stage_success) >= 200
                and np.mean(self.stage_success[-200:]) >= self.threshold):
            self.set_stage(self.stage + 1)
        # periodic evaluation on held-out mazes -> one row of curve.csv
        if self.num_timesteps >= self.next:
            self.next += self.freq
            act = sb3_act_fn(self.model, deterministic=False)
            te = evaluate(act, self.test, self.env_kwargs)
            row = {"timesteps": self.num_timesteps, "train_size": self.stages[self.stage],
                   "rollout_success": float(np.mean(self.ep_success[-200:])) if self.ep_success else 0.0,
                   "test_success": te["success_rate"], "test_wall_hit_rate": te["wall_hit_rate"],
                   "test_path_ratio": te["path_ratio"]}
            if self.train:
                row["train_success"] = evaluate(act, self.train, self.env_kwargs)["success_rate"]
            self.rows.append(row)
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(self.rows[-1].keys()))
                w.writeheader()
                w.writerows(self.rows)
            print(json.dumps(row), flush=True)
        return True

    def set_stage(self, stage):
        """Switch every training env to the maze size of curriculum stage `stage`."""
        self.stage, self.stage_success = stage, []
        self.training_env.env_method("set_size", self.stages[stage])
        print(f"[curriculum] t={self.num_timesteps:,}: training size -> {self.stages[stage]}", flush=True)


def main():
    # ---------------------------------------------------------------- arguments
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "rppo", "dqn"], default="ppo")
    p.add_argument("--size", type=int, default=7)
    p.add_argument("--train-seeds", type=int, default=0, help="number of training mazes, 0 = unlimited")
    p.add_argument("--reward", choices=["sparse", "shaped"], default="shaped")
    p.add_argument("--loop-penalty", action="store_true")
    p.add_argument("--visit-channel", action="store_true", help="add visited-cells channel to the view")
    p.add_argument("--last-action", action="store_true", help="add one-hot of the last move (heading) to obs")
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-freq", type=int, default=25_000)
    p.add_argument("--test-sizes", type=int, nargs="*", default=[])
    p.add_argument("--curriculum", type=int, nargs="*", default=[],
                   help="smaller sizes to train on first, e.g. 7 9 11 (then --size)")
    p.add_argument("--curriculum-threshold", type=float, default=0.8)
    p.add_argument("--device", default="auto", help="auto (cuda if available), cuda, or cpu")
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--resume", action="store_true",
                   help="continue a finished run in runs/<name> up to --steps total")
    a = p.parse_args()

    torch.set_num_threads(1)     # several runs share the machine; one thread each is faster overall
    # GPU by default when the node has one (CILogon cluster); falls back to CPU otherwise.
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"device: {device}", flush=True)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    # --resume: keep the old final.json (renamed) and continue training the saved model
    prev_time = 0.0
    if a.resume:
        prev = json.load(open(os.path.join(out, "final.json")))
        if prev["config"]["steps"] >= a.steps:
            print("already trained to", prev["config"]["steps"]); return
        prev_time = prev["train_time_s"]
        os.replace(os.path.join(out, "final.json"), os.path.join(out, f"final_{prev['config']['steps']}.json"))
    # ---------------------------------------------------------------- environments
    pool = train_seeds(a.train_seeds) if a.train_seeds > 0 else None
    env_kwargs = dict(size=a.size, seeds=pool, reward_mode=a.reward, loop_penalty=a.loop_penalty,
                      visit_channel=a.visit_channel, last_action=a.last_action)
    # curriculum stages, smallest first and always ending at the target size
    stages = sorted(set(a.curriculum) - {a.size}) + [a.size]
    venv = make_vec_env(MazeEnv, n_envs=a.n_envs, seed=a.seed,
                        env_kwargs=dict(env_kwargs, size=stages[0]))

    # ---------------------------------------------------------------- model
    if a.resume:
        model = ALGOS[a.algo].load(os.path.join(out, "model"), env=venv, device=device)
    elif a.algo == "ppo":
        # Starting point: RL Zoo MiniGrid PPO settings, with a small entropy bonus.
        model = PPO("MlpPolicy", venv, n_steps=256, batch_size=256, n_epochs=4,
                    learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                    ent_coef=0.01, policy_kwargs=POLICY_KWARGS, seed=a.seed,
                    tensorboard_log=os.path.join(a.out, "tb"), verbose=0, device=device)
    elif a.algo == "rppo":
        # Same PPO settings; the LSTM gives the agent learned memory instead of the visit channel.
        model = RecurrentPPO("MlpLstmPolicy", venv, n_steps=256, batch_size=256, n_epochs=4,
                             learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                             ent_coef=0.01, policy_kwargs=RPPO_POLICY_KWARGS, seed=a.seed,
                             tensorboard_log=os.path.join(a.out, "tb"), verbose=0, device=device)
    else:
        # DQN: replay buffer + target network; epsilon decays over the first 30% of training
        model = DQN("MlpPolicy", venv, learning_rate=1e-4, buffer_size=200_000,
                    learning_starts=10_000, batch_size=128, train_freq=4, gradient_steps=2,
                    target_update_interval=2_000, exploration_fraction=0.3,
                    exploration_final_eps=0.05, gamma=0.99, policy_kwargs=DQN_POLICY_KWARGS,
                    seed=a.seed, tensorboard_log=os.path.join(a.out, "tb"), verbose=0, device=device)

    # ---------------------------------------------------------------- training
    cb = EvalLogger(env_kwargs, pool, a.eval_freq, os.path.join(out, "curve.csv"),
                    stages=stages, threshold=a.curriculum_threshold)
    if a.resume:                 # reload the learning curve and the curriculum stage
        with open(os.path.join(out, "curve.csv")) as f:
            cb.rows = [{k: float(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]
        cb.next = int(cb.rows[-1]["timesteps"]) + a.eval_freq
        last = int(cb.rows[-1].get("train_size", a.size))       # resume the curriculum stage
        cb.stage = stages.index(last) if last in stages else len(stages) - 1
        venv.env_method("set_size", stages[cb.stage])
    t0 = time.time()
    model.learn(a.steps - model.num_timesteps, callback=cb, tb_log_name=a.name,
                reset_num_timesteps=not a.resume)
    train_time = time.time() - t0 + prev_time
    model.save(os.path.join(out, "model"))

    # Final evaluation: 500 held-out mazes (+ up to 500 training mazes), both action modes.
    final = {"config": vars(a), "train_time_s": round(train_time, 1),
             "final_train_size": stages[cb.stage]}
    for det in (False, True):
        tag = "deterministic" if det else "stochastic"
        act = sb3_act_fn(model, det)
        final[f"test_{tag}"] = summary(evaluate(act, TEST_SEEDS, env_kwargs))
        if pool:
            final[f"train_{tag}"] = summary(evaluate(act, pool[:500], env_kwargs))
        for n in a.test_sizes:
            final[f"test{n}x{n}_{tag}"] = summary(evaluate(act, TEST_SEEDS, dict(env_kwargs, size=n)))
    with open(os.path.join(out, "final.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
