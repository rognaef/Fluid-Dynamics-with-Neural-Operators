import torch
import pytest
from operators.cnn_operator import CNN2d

@pytest.fixture
def cnn_model():
    return CNN2d(modes_h=8, modes_w=8, width=32)


@pytest.fixture
def dummy_input():
    B, C, H, W = 4, 1, 32, 32
    return torch.randn(B, C, H, W)

def test_cnn_forward_runs(cnn_model, dummy_input):
    y = cnn_model(dummy_input)
    assert y is not None

def test_cnn_output_shape(cnn_model, dummy_input):
    y = cnn_model(dummy_input)
    assert y.shape == dummy_input.shape

def test_cnn_deterministic_forward(cnn_model, dummy_input):
    y1 = cnn_model(dummy_input)
    y2 = cnn_model(dummy_input)
    assert torch.allclose(y1, y2)

def test_cnn_backward_pass(cnn_model, dummy_input):
    y = cnn_model(dummy_input)
    loss = y.mean()
    loss.backward()

    grads = [
        p.grad for p in cnn_model.parameters()
        if p.requires_grad
    ]

    assert all(g is not None for g in grads)

def test_cnn_has_parameters(cnn_model):
    n_params = sum(p.numel() for p in cnn_model.parameters())
    assert n_params > 0

@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_cnn_batch_sizes(batch_size):
    model = CNN2d(modes_h=8, modes_w=8, width=16)
    x = torch.randn(batch_size, 1, 16, 16)
    y = model(x)
    assert y.shape == x.shape

@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_cnn_device(device):
    model = CNN2d(modes_h=8, modes_w=8, width=16).to(device)
    x = torch.randn(2, 1, 16, 16).to(device)
    y = model(x)
    assert y.device.type == device

def test_cnn_numerical_stability(cnn_model, dummy_input):
    y = cnn_model(dummy_input)
    assert torch.isfinite(y).all()
