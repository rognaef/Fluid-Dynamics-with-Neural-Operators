import numpy as np
import pytest
import types
import os

import simulation.simulation_helper

@pytest.fixture
def mock_lbm(monkeypatch):
    mock = types.SimpleNamespace()

    mock.height = 4
    mock.width = 5

    def init_lbm_small(h, w):
        return {
            "ux": np.zeros((h, w)),
            "uy": np.zeros((h, w)),
            "barrier": [[False for _ in range(w)] for _ in range(h)],
        }

    def stream(state):
        state["ux"] += 1

    def collide(state):
        state["uy"] += 1

    def curl(ux, uy):
        return ux - uy

    mock.init_lbm_small = init_lbm_small
    mock.stream = stream
    mock.collide = collide
    mock.curl = curl

    monkeypatch.setattr(simulation.simulation_helper, "lattice_boltzmann_simulation", mock)
    return mock

def test_generate_dataset_creates_files(tmp_path, monkeypatch, mock_lbm):
    monkeypatch.chdir(tmp_path)

    simulation.simulation_helper.generate_dataset(total_steps=10, sample_every=1)

    train_path = tmp_path / "data/train/dataset.npz"
    test_path = tmp_path / "data/test/dataset.npz"

    assert train_path.exists()
    assert test_path.exists()

def test_generate_dataset_shapes(tmp_path, monkeypatch, mock_lbm):
    monkeypatch.chdir(tmp_path)

    simulation.simulation_helper.generate_dataset(total_steps=10, sample_every=1)

    train = np.load("data/train/dataset.npz")
    test = np.load("data/test/dataset.npz")

    x_train, y_train = train["x"], train["y"]
    x_test, y_test = test["x"], test["y"]

    # frames = 10 → inputs = 9 → 70% split = 6 train / 3 test
    assert x_train.shape == (6, 4, 5)
    assert y_train.shape == (6, 4, 5)
    assert x_test.shape == (3, 4, 5)
    assert y_test.shape == (3, 4, 5)

def test_generate_dataset_normalization(tmp_path, monkeypatch, mock_lbm):
    monkeypatch.chdir(tmp_path)

    simulation.simulation_helper.generate_dataset(total_steps=10, sample_every=1)

    train = np.load("data/train/dataset.npz")
    x_train = train["x"]

    # Mean should be ~0 after normalization
    np.testing.assert_allclose(x_train.mean(), 0.0, atol=1e-6)

    # Std should be finite (not NaN or Inf)
    assert np.isfinite(x_train.std())

def test_get_barrier_mask_shape_and_type(mock_lbm):
    barrier = simulation.simulation_helper.get_barrier_mask()

    assert isinstance(barrier, list)
    assert len(barrier) == mock_lbm.height
    assert len(barrier[0]) == mock_lbm.width
    assert all(isinstance(cell, bool) for row in barrier for cell in row)

def test_get_barrier_mask_calls_stream_and_collide(monkeypatch, mock_lbm):
    stream_calls = {"count": 0}
    collide_calls = {"count": 0}

    def stream(state):
        stream_calls["count"] += 1

    def collide(state):
        collide_calls["count"] += 1

    mock_lbm.stream = stream
    mock_lbm.collide = collide

    monkeypatch.setattr(simulation.simulation_helper, "lattice_boltzmann_simulation", mock_lbm)

    simulation.simulation_helper.get_barrier_mask()

    assert stream_calls["count"] == 500
    assert collide_calls["count"] == 500
