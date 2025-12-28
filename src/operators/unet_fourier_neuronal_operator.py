import torch
import torch.nn as nn

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes_h, modes_w):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_h = modes_h
        self.modes_w = modes_w
        self.weights = nn.Parameter(
            0.02 * torch.randn(in_channels, out_channels, modes_h, modes_w, 2)
        )

    def compl_mul2d(self, input_ft, weights):
        return torch.einsum("bixy,ioxy->boxy", input_ft, weights)

    def forward(self, x):
        x_ft = torch.fft.rfft2(x, norm="ortho")
        Hf, Wf = x_ft.shape[-2], x_ft.shape[-1]
        weight = torch.view_as_complex(self.weights)

        out_ft = torch.zeros(
            x.shape[0], self.out_channels, Hf, Wf,
            dtype=torch.cfloat, device=x.device
        )

        mh = min(self.modes_h, Hf)
        mw = min(self.modes_w, Wf)

        out_ft[:, :, :mh, :mw] = self.compl_mul2d(
            x_ft[:, :, :mh, :mw],
            weight[:, :, :mh, :mw]
        )

        x = torch.fft.irfft2(
            out_ft, s=(x.shape[-2], x.shape[-1]), norm="ortho"
        )
        return x.real
    
class FNOBlock(nn.Module):
    def __init__(self, in_channels, out_channels, modes_h, modes_w):
        super().__init__()
        self.spectral = SpectralConv2d(
            in_channels, out_channels, modes_h, modes_w
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return torch.relu(self.spectral(x) + self.pointwise(x))

class UFNO2d(nn.Module):
    def __init__(self, modes_h, modes_w, width):
        super().__init__()

        # input lifting
        self.fc0 = nn.Linear(1, width)

        # encoder
        self.enc1 = FNOBlock(width, width, modes_h, modes_w)
        self.enc2 = FNOBlock(width, width, modes_h // 2, modes_w // 2)

        # bottleneck
        self.bottleneck = FNOBlock(width, width, modes_h // 4, modes_w // 4)

        # decoder
        self.dec2 = FNOBlock(width * 2, width, modes_h // 2, modes_w // 2)
        self.dec1 = FNOBlock(width * 2, width, modes_h, modes_w)

        # projection
        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, 1)

        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        b, c, H, W = x.shape

        # lift
        x = x.permute(0, 2, 3, 1)
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)

        # encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))

        # bottleneck
        b = self.bottleneck(self.pool(e2))

        # decoder
        d2 = self.up(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        # project
        x = d1.permute(0, 2, 3, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        x = x.permute(0, 3, 1, 2)

        return x
