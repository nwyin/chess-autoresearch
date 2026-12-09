"""Pure policy network for 8x8 Standard Chess (1 forward pass per move)."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from engine.env import NUM_ACTIONS


def get_device() -> torch.device:
    override = os.environ.get("CHESS_AR_DEVICE")
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.relu(x + h)


class PolicyNet(nn.Module):
    """NHWC (B, 8, 8, 19) -> AlphaZero policy logits (B, 4672)."""

    def __init__(self, in_channels: int = 19, channels: int = 48, num_blocks: int = 2):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False)
        self.stem_norm = nn.GroupNorm(1, channels)
        self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(num_blocks)])
        self.head_conv = nn.Conv2d(channels, 73, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.permute(0, 3, 1, 2).contiguous()
        h = F.relu(self.stem_norm(self.stem(h)))
        for block in self.blocks:
            h = block(h)
        logits = self.head_conv(h)
        return logits.permute(0, 2, 3, 1).reshape(x.shape[0], NUM_ACTIONS)


def count_params(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def save_weights(model: nn.Module, path: str) -> None:
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, path)


def load_weights(model: nn.Module, path: str, device: torch.device | str | None = None) -> None:
    state = load_file(path, device=str(device or "cpu"))
    model.load_state_dict(state)
