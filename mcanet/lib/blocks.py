"""Basic convolution, batch normalization and ReLU building block."""
import torch.nn as nn


class CBR(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(CBR, self).__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)
