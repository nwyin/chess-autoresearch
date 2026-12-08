"""Pure policy network for 6x6 Los Alamos Chess (1 forward pass per move)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.utils

from engine.env import NUM_ACTIONS


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.LayerNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.LayerNorm(channels)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return nn.relu(x + h)


class PolicyNet(nn.Module):
    """NHWC (B, 6, 6, 12) -> policy logits (B, 1332)."""

    def __init__(self, in_channels: int = 12, channels: int = 64, num_blocks: int = 2):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False)
        self.stem_norm = nn.LayerNorm(channels)
        self.blocks = [ResBlock(channels) for _ in range(num_blocks)]
        self.head_conv = nn.Conv2d(channels, 8, kernel_size=1, bias=False)
        self.head_norm = nn.LayerNorm(8)
        self.head_fc = nn.Linear(6 * 6 * 8, NUM_ACTIONS)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.stem_norm(self.stem(x)))
        for block in self.blocks:
            h = block(h)
        h = nn.relu(self.head_norm(self.head_conv(h)))
        h = h.reshape(h.shape[0], -1)
        return self.head_fc(h)


def count_params(model: nn.Module) -> int:
    return sum(int(v.size) for _, v in mlx.utils.tree_flatten(model.parameters()))


def save_weights(model: nn.Module, path: str) -> None:
    flat = dict(mlx.utils.tree_flatten(model.parameters()))
    mx.save_safetensors(path, flat)


def load_weights(model: nn.Module, path: str) -> None:
    weights = mx.load(path)
    model.load_weights(list(weights.items()))
