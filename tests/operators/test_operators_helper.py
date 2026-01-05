import os
import torch
import pytest
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from operators.operators_helper import train, load_model, compute_model_metrics_full

class DummyModel(nn.Module):
    def __init__(self, modes_h=4, modes_w=4, width=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 1),
            nn.ReLU(),
            nn.Conv2d(width, 1, 1)
        )

    def forward(self, x):
        return self.net(x)

@pytest.fixture
def dataloaders():
    torch.manual_seed(0)

    x = torch.randn(8, 1, 16, 16)
    y = torch.randn(8, 1, 16, 16)

    dataset = TensorDataset(x, y)

    train_loader = DataLoader(dataset, batch_size=4)
    test_loader = DataLoader(dataset, batch_size=4)

    return train_loader, test_loader

@pytest.fixture(autouse=True)
def temp_workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

def test_train_saves_model(dataloaders):
    train_loader, test_loader = dataloaders

    model = DummyModel()
    device = torch.device("cpu")

    train(
        model=model,
        model_name="test_model",
        modes_h=4,
        modes_w=4,
        width=8,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
    )

    assert os.path.exists("models/test_model.pt")

@pytest.fixture
def dummy_model():
    """A simple linear model that just adds 1 to input."""
    class Model(torch.nn.Module):
        def forward(self, x):
            return x + 1
    return Model()

@pytest.fixture
def dummy_data():
    """Creates small dummy input/output tensors"""
    # 5 frames, 1 channel, 4x4 images
    test_x = torch.zeros((5, 1, 4, 4))
    # Ground truth is all ones
    test_y = torch.ones((5, 4, 4))
    return test_x, test_y

def test_load_model_forward(dataloaders):
    train_loader, test_loader = dataloaders

    device = torch.device("cpu")

    model = DummyModel()

    train(
        model=model,
        model_name="test_model",
        modes_h=4,
        modes_w=4,
        width=8,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
    )

    loaded_model = load_model(
        DummyModel,
        model_name="test_model",
        device=device
    )

    x = torch.randn(2, 1, 16, 16)
    y = loaded_model(x)

    assert y.shape == x.shape

def test_model_state_restored(dataloaders):
    train_loader, test_loader = dataloaders
    device = torch.device("cpu")

    model = DummyModel()

    train(
        model=model,
        model_name="test_model",
        modes_h=4,
        modes_w=4,
        width=8,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
    )

    loaded_model = load_model(DummyModel, "test_model", device)

    for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
        assert torch.allclose(p1, p2)

def test_tensorboard_logs_created(dataloaders):
    train_loader, test_loader = dataloaders
    model = DummyModel()

    train(
        model=model,
        model_name="tb_test",
        modes_h=4,
        modes_w=4,
        width=8,
        device=torch.device("cpu"),
        train_loader=train_loader,
        test_loader=test_loader,
    )

    assert os.path.exists("data/runs")

def test_metrics_runs(dummy_model, dummy_data):
    model = dummy_model
    test_x, test_y = dummy_data

    results = compute_model_metrics_full(model, test_x, test_y, device=torch.device("cpu"))

    
    # Check that all keys exist
    expected_keys = {"MSE", "MAE", "Max Error", "Relative L2", "SSIM"}
    assert expected_keys.issubset(results.keys()), "Missing metric keys"

def test_metrics_shape(dummy_model):
    # Random input/output
    model = dummy_model
    test_x = torch.randn((3, 1, 8, 8))
    test_y = torch.randn((3, 8, 8))

    results = compute_model_metrics_full(model, test_x, test_y, device=torch.device("cpu"))


    # All metrics should be scalar floats
    for value in results.values():
        assert isinstance(value, float)
