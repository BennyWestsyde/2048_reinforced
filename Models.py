import torch
from torch import nn as nn
from torch.nn import functional as F

from KEYS import action_size, conv_channels, hidden_size

NUM_TILES = 16  # Empty, 2, 4, ... 32768


class DuelingDQN(nn.Module):
    """Takes a (batch, 4, 4) board of tile exponents and returns one Q-value per move."""

    def __init__(self):
        super().__init__()
        # One channel per tile value, so 1024 and 2048 are as easy to tell apart as 2 and 4
        self.register_buffer("one_hot", torch.eye(NUM_TILES), persistent=False)
        self.conv1 = nn.Conv2d(NUM_TILES, conv_channels, kernel_size=2)  # 4x4 -> 3x3
        self.conv2 = nn.Conv2d(conv_channels, conv_channels, kernel_size=2)  # 3x3 -> 2x2
        self.fc = nn.Linear(conv_channels * 4, hidden_size)
        self.fc_value = nn.Linear(hidden_size, 1)
        self.fc_advantage = nn.Linear(hidden_size, action_size)

    def forward(self, boards):
        x = self.one_hot[boards.long()].permute(0, 3, 1, 2)
        on_mac_gpu = x.device.type == "mps"
        if on_mac_gpu:
            x = x.contiguous()  # Much faster convolutions on Apple GPUs, but slower on the CPU
        # The large layers use half precision on Apple GPUs. The Q-values stay in full precision.
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=on_mac_gpu):
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.relu(self.fc(x.flatten(1)))
        x = x.float()
        advantage = self.fc_advantage(x)
        return self.fc_value(x) + advantage - advantage.mean(dim=1, keepdim=True)


def load_model(path, device):
    """Loads a model from a checkpoint saved by Reinforced.py."""
    model = DuelingDQN().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return model.eval()
