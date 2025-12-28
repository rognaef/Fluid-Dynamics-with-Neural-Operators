import torch
import pytest

from operators.unet_fourier_neuronal_operator import SpectralConv2d, FNOBlock, UFNO2d

@pytest.fixture(scope="module")
def device():
    return torch.device("cpu")

def test_spectralconv2d_output_shape(device):
    layer = SpectralConv2d(
        in_channels=4,
        out_channels=6,
        modes_h=8,
        modes_w=8,
    ).to(device)

    x = torch.randn(2, 4, 32, 32, device=device)
    y = layer(x)

    assert y.shape == (2, 6, 32, 32)

def test_spectralconv2d_large_modes(device):
    layer = SpectralConv2d(
        in_channels=3,
        out_channels=5,
        modes_h=64,   # larger than spatial dims
        modes_w=64,
    ).to(device)

    x = torch.randn(1, 3, 16, 16, device=device)
    y = layer(x)

    assert y.shape == (1, 5, 16, 16)
    assert torch.isfinite(y).all()

def test_spectralconv2d_backward(device):
    layer = SpectralConv2d(2, 3, 4, 4).to(device)

    x = torch.randn(1, 2, 16, 16, device=device, requires_grad=True)
    y = layer(x).mean()
    y.backward()

    assert x.grad is not None
    assert layer.weights.grad is not None

def test_fnoblock_forward(device):
    block = FNOBlock(4, 4, 8, 8).to(device)

    x = torch.randn(2, 4, 32, 32, device=device)
    y = block(x)

    assert y.shape == x.shape
    assert (y >= 0).all()  # ReLU

def test_fnoblock_backward(device):
    block = FNOBlock(4, 4, 8, 8).to(device)

    x = torch.randn(1, 4, 16, 16, device=device, requires_grad=True)
    loss = block(x).sum()
    loss.backward()

    grads = [p.grad for p in block.parameters()]
    assert all(g is not None for g in grads)

def test_ufno2d_forward_shape(device):
    model = UFNO2d(modes_h=16, modes_w=16, width=8).to(device)

    x = torch.randn(2, 1, 64, 64, device=device)
    y = model(x)

    assert y.shape == x.shape

def test_ufno2d_internal_channels(device):
    model = UFNO2d(modes_h=16, modes_w=16, width=8).to(device)

    x = torch.randn(1, 1, 64, 64, device=device)

    # Smoke test
    with torch.no_grad():
        y = model(x)

    assert torch.isfinite(y).all()

def test_ufno2d_backward(device):
    model = UFNO2d(modes_h=16, modes_w=16, width=8).to(device)

    x = torch.randn(1, 1, 32, 32, device=device)
    y = model(x).mean()
    y.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)

def test_ufno2d_deterministic(device):
    torch.manual_seed(0)
    model1 = UFNO2d(8, 8, 4).to(device)
    x = torch.randn(1, 1, 32, 32, device=device)

    y1 = model1(x)

    torch.manual_seed(0)
    model2 = UFNO2d(8, 8, 4).to(device)
    y2 = model2(x)

    assert torch.allclose(y1, y2)
