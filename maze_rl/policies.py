"""Small CNN over the 5x5 view, concatenated with position + goal direction.

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MazeCNN(BaseFeaturesExtractor):
    """Feature extractor: two 3x3 conv layers over the view, then a dense layer that
    also takes the position, goal offset and (optionally) heading."""

    def __init__(self, observation_space, view=5, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.view = view
        # obs = ch*view*view image + n_extra scalars (4 = position + goal offset, 8 with last action)
        self.ch = observation_space.shape[0] // (view * view)
        n_extra = observation_space.shape[0] - self.ch * view * view
        self.n_img = self.ch * view * view
        self.cnn = nn.Sequential(
            nn.Conv2d(self.ch, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(32 * view * view + n_extra, features_dim), nn.ReLU())

    def forward(self, obs):
        # split the flat observation back into the image part and the extra scalars
        img = obs[:, : self.n_img].reshape(-1, self.ch, self.view, self.view)
        return self.head(torch.cat([self.cnn(img), obs[:, self.n_img:]], dim=1))


# PPO: CNN features (128) -> separate 64-unit policy and value heads.
POLICY_KWARGS = dict(features_extractor_class=MazeCNN,
                     features_extractor_kwargs=dict(features_dim=128),
                     net_arch=dict(pi=[64], vf=[64]))
# Recurrent PPO: same CNN encoder, then a 128-unit LSTM before the policy/value heads.
RPPO_POLICY_KWARGS = dict(POLICY_KWARGS, lstm_hidden_size=128, n_lstm_layers=1)
# DQN: same CNN features -> one 64-unit layer -> Q-values for the 4 actions.
DQN_POLICY_KWARGS = dict(features_extractor_class=MazeCNN,
                         features_extractor_kwargs=dict(features_dim=128),
                         net_arch=[64])
