import torch
import torch.nn as nn

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes_h, modes_w):
        super().__init__()
        self.in_channels = in_channels; self.out_channels = out_channels
        self.modes_h = modes_h; self.modes_w = modes_w
        # store real and imag parts in last dim length 2
        self.weights = nn.Parameter(0.02 * torch.randn(in_channels, out_channels, modes_h, modes_w, 2))

    def compl_mul2d(self, input_ft, weights):
        # input_ft: (b, in, mh, mw) complex, weights: (in, out, mh, mw) complex
        return torch.einsum("bixy,ioxy->boxy", input_ft, weights)

    def forward(self, x):
        # x: (b, in, H, W)
        x_ft = torch.fft.rfft2(x, norm='ortho')
        Hf, Wf = x_ft.shape[-2], x_ft.shape[-1]
        weight = torch.view_as_complex(self.weights)  # now complex tensor
        out_ft = torch.zeros(x_ft.shape[0], self.out_channels, Hf, Wf, dtype=torch.cfloat, device=x.device)
        mh = min(self.modes_h, Hf); mw = min(self.modes_w, Wf)
        input_slice = x_ft[:, :, :mh, :mw]
        w_slice = weight[:, :, :mh, :mw]
        out_slice = self.compl_mul2d(input_slice, w_slice)
        out_ft[:, :, :mh, :mw] = out_slice
        x = torch.fft.irfft2(out_ft, s=(x.shape[-2], x.shape[-1]), norm='ortho').real
        return x

class FNO2d(nn.Module):
    def __init__(self, modes_h, modes_w, width):
        super().__init__()
        self.fc0 = nn.Linear(1, width)
        self.conv0 = SpectralConv2d(width, width, modes_h, modes_w); self.w0 = nn.Conv2d(width, width, 1)
        self.conv1 = SpectralConv2d(width, width, modes_h, modes_w); self.w1 = nn.Conv2d(width, width, 1)
        self.fc1 = nn.Linear(width, 64); self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        b,c,H,W = x.shape
        x = x.permute(0,2,3,1)
        x = self.fc0(x)
        x = x.permute(0,3,1,2)
        x = self.conv0(x) + self.w0(x); x = torch.relu(x)
        x = self.conv1(x) + self.w1(x); x = torch.relu(x)
        x = x.permute(0,2,3,1)
        x = self.fc1(x); x = torch.relu(x)
        x = self.fc2(x)
        x = x.permute(0,3,1,2)
        return x