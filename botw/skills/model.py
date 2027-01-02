"""The policy network."""
import torch
from torch import nn

class Policy(nn.Module):
    """Reads one row of numbers for each game.

    Gives the stick centres, the button scores and the value of the state.
    log_std holds the logarithm of the spread of each stick axis.
    """

    def __init__(self, obs_dim: int, act_dim: int, width=128, sticks=4):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),)
        self.sticks_head = nn.Linear(width, sticks)
        self.button_head = nn.Linear(width, act_dim - sticks)
        self.value_head = nn.Linear(width, 1)
        self.log_std = nn.Parameter(torch.zeros(sticks))

    def forward(self, x):
        hidden = self.body(x)
        return torch.tanh(self.sticks_head(hidden)), self.button_head(hidden), self.value_head(hidden)