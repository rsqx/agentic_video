"""Official GridDehazeNet residual_dense_block.py, Xiaohong Liu, 2019-01-08.

Source: https://github.com/proteus1991/GridDehazeNet/blob/master/residual_dense_block.py
Retrieved 2026-10-16 via jsDelivr; formatting/docstrings shortened only.
Used only when the external checkout is missing this file.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MakeDense(nn.Module):
    def __init__(self, in_channels, growth_rate, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, growth_rate, kernel_size=kernel_size,
                              padding=(kernel_size - 1) // 2)

    def forward(self, x):
        return torch.cat((x, F.relu(self.conv(x))), 1)


class RDB(nn.Module):
    def __init__(self, in_channels, num_dense_layer, growth_rate):
        super().__init__()
        channels = in_channels
        modules = []
        for _ in range(num_dense_layer):
            modules.append(MakeDense(channels, growth_rate))
            channels += growth_rate
        self.residual_dense_layers = nn.Sequential(*modules)
        self.conv_1x1 = nn.Conv2d(channels, in_channels, kernel_size=1, padding=0)

    def forward(self, x):
        return self.conv_1x1(self.residual_dense_layers(x)) + x
