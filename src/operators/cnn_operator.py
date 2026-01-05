import torch.nn as nn
import torch.nn.functional as F


class CNN2d(nn.Module):
    def __init__(self, modes_h, modes_w, width):
        super().__init__()

        # Lift input (equivalent to fc0)
        self.lift = nn.Conv2d(1, width, kernel_size=1)

        # Main convolutional blocks (replace SpectralConv2d)
        self.conv0 = nn.Conv2d(width, width, kernel_size=3, padding=1)
        self.w0 = nn.Conv2d(width, width, kernel_size=1)

        self.conv1 = nn.Conv2d(width, width, kernel_size=3, padding=1)
        self.w1 = nn.Conv2d(width, width, kernel_size=1)

        # Projection head (equivalent to fc1, fc2)
        self.proj1 = nn.Conv2d(width, 64, kernel_size=1)
        self.proj2 = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # x: (B, 1, H, W)
        x = self.lift(x)

        x = self.conv0(x) + self.w0(x)
        x = F.relu(x)

        x = self.conv1(x) + self.w1(x)
        x = F.relu(x)

        x = self.proj1(x)
        x = F.relu(x)

        x = self.proj2(x)
        return x
