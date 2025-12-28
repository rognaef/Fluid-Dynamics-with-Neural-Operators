import os
import torch
import pytest
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from operators.operators_helper import train, load_model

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
