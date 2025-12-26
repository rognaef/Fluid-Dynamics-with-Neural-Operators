import pytest
import torch

from operators.fourier_neuronal_operator import SpectralConv2d, FNO2d


@pytest.mark.parametrize("batch,in_ch,out_ch,H,W,mh,mw", [
    (2, 4, 8, 32, 32, 8, 8),
    (1, 3, 3, 16, 20, 6, 5),
])
def test_spectralconv2d_output_shape(batch, in_ch, out_ch, H, W, mh, mw):
    layer = SpectralConv2d(in_ch, out_ch, mh, mw)
    x = torch.randn(batch, in_ch, H, W)

    y = layer(x)

    assert y.shape == (batch, out_ch, H, W)
    assert y.dtype == x.dtype


def test_spectralconv2d_backward():
    layer = SpectralConv2d(4, 6, 5, 5)
    x = torch.randn(2, 4, 16, 16, requires_grad=True)

    y = layer(x)
    loss = y.mean()
    loss.backward()

    assert x.grad is not None
    assert layer.weights.grad is not None


def test_spectralconv2d_zero_weights_gives_zero_output():
    layer = SpectralConv2d(3, 5, 4, 4)
    with torch.no_grad():
        layer.weights.zero_()

    x = torch.randn(2, 3, 16, 16)
    y = layer(x)

    assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)


@pytest.mark.parametrize("batch,H,W,width,mh,mw", [
    (2, 32, 32, 16, 8, 8),
    (1, 16, 20, 32, 6, 5),
])
def test_fno2d_output_shape(batch, H, W, width, mh, mw):
    model = FNO2d(modes_h=mh, modes_w=mw, width=width)
    x = torch.randn(batch, 1, H, W)

    y = model(x)

    assert y.shape == (batch, 1, H, W)
    assert y.dtype == x.dtype


def test_fno2d_backward():
    model = FNO2d(modes_h=6, modes_w=6, width=16)
    x = torch.randn(2, 1, 24, 24, requires_grad=True)

    y = model(x)
    loss = y.sum()
    loss.backward()

    # check some representative gradients
    assert x.grad is not None
    assert model.fc0.weight.grad is not None
    assert model.conv0.weights.grad is not None
    assert model.fc2.weight.grad is not None


def test_fno2d_is_deterministic_in_eval_mode():
    torch.manual_seed(0)
    model = FNO2d(modes_h=4, modes_w=4, width=8).eval()
    x = torch.randn(1, 1, 16, 16)

    y1 = model(x)
    y2 = model(x)

    assert torch.allclose(y1, y2, atol=1e-6)