import numpy as np
import torch
import pytest

from simulation.curl_dataloader import CurlDataset, load_dataset, get_dataloader

@pytest.fixture
def dummy_npz_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    os_train = tmp_path / "data/train"
    os_test = tmp_path / "data/test"
    os_train.mkdir(parents=True)
    os_test.mkdir(parents=True)

    # Shapes: (N, H, W)
    train_x = np.random.randn(10, 4, 5).astype(np.float32)
    train_y = np.random.randn(10, 4, 5).astype(np.float32)
    test_x = np.random.randn(6, 4, 5).astype(np.float32)
    test_y = np.random.randn(6, 4, 5).astype(np.float32)

    np.savez(
        os_train / "dataset.npz",
        x=train_x,
        y=train_y,
        mean=train_x.mean(),
        std=train_x.std(),
    )

    np.savez(
        os_test / "dataset.npz",
        x=test_x,
        y=test_y,
    )

    return train_x, train_y, test_x, test_y

def test_curl_dataset_len():
    x = torch.zeros(8, 1, 4, 4)
    y = torch.zeros(8, 1, 4, 4)

    ds = CurlDataset(x, y)

    assert len(ds) == 8

def test_curl_dataset_getitem():
    x = torch.randn(5, 1, 3, 3)
    y = torch.randn(5, 1, 3, 3)

    ds = CurlDataset(x, y)

    x0, y0 = ds[0]

    assert torch.equal(x0, x[0])
    assert torch.equal(y0, y[0])

def test_load_dataset_shapes_and_device(dummy_npz_dataset):
    train_x, train_y, test_x, test_y = load_dataset()

    assert train_x.shape == (10, 1, 4, 5)
    assert train_y.shape == (10, 1, 4, 5)
    assert test_x.shape == (6, 1, 4, 5)
    assert test_y.shape == (6, 1, 4, 5)

    assert train_x.dtype == torch.float32
    assert train_x.device.type == "cpu"

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_load_dataset_cuda(dummy_npz_dataset):
    device = torch.device("cuda")

    train_x, train_y, _, _ = load_dataset(device=device)

    assert train_x.device.type == "cuda"
    assert train_y.device.type == "cuda"

def test_get_dataloader_batch_shapes(dummy_npz_dataset):
    train_x, train_y, test_x, test_y = load_dataset()

    train_loader, test_loader = get_dataloader(
        train_x, train_y, test_x, test_y, batch_size=4
    )

    x_batch, y_batch = next(iter(train_loader))

    assert x_batch.shape == (4, 1, 4, 5)
    assert y_batch.shape == (4, 1, 4, 5)

def test_dataloader_shuffle_behavior(dummy_npz_dataset):
    train_x, train_y, test_x, test_y = load_dataset()

    train_loader, test_loader = get_dataloader(
        train_x, train_y, test_x, test_y, batch_size=2
    )

    train_indices_epoch1 = [batch[0][0, 0, 0, 0].item() for batch in train_loader]
    train_indices_epoch2 = [batch[0][0, 0, 0, 0].item() for batch in train_loader]

    assert train_indices_epoch1 != train_indices_epoch2

    test_indices_epoch1 = [batch[0][0, 0, 0, 0].item() for batch in test_loader]
    test_indices_epoch2 = [batch[0][0, 0, 0, 0].item() for batch in test_loader]

    assert test_indices_epoch1 == test_indices_epoch2

def test_dataset_preserves_pairing(dummy_npz_dataset):
    train_x, train_y, _, _ = load_dataset()

    ds = CurlDataset(train_x, train_y)

    for i in range(len(ds)):
        x_i, y_i = ds[i]
        assert torch.equal(x_i, train_x[i])
        assert torch.equal(y_i, train_y[i])