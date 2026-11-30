"""Small CNN over the 5x5 view, concatenated with position + goal direction."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MazeCNN(BaseFeaturesExtractor):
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
        img = obs[:, : self.n_img].reshape(-1, self.ch, self.view, self.view)
        return self.head(torch.cat([self.cnn(img), obs[:, self.n_img:]], dim=1))


POLICY_KWARGS = dict(features_extractor_class=MazeCNN,
                     features_extractor_kwargs=dict(features_dim=128),
                     net_arch=dict(pi=[64], vf=[64]))
# Recurrent PPO: same CNN encoder, then a 128-unit LSTM before the policy/value heads.
RPPO_POLICY_KWARGS = dict(POLICY_KWARGS, lstm_hidden_size=128, n_lstm_layers=1)
DQN_POLICY_KWARGS = dict(features_extractor_class=MazeCNN,
                         features_extractor_kwargs=dict(features_dim=128),
                         net_arch=[64])
