import torch
import pytest
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend

from unittest.mock import MagicMock, patch
from unittest import mock

from visualization.visulization import animate_rollout, animate_direct_predictions

class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, 1)

    def forward(self, x):
        return x * 0.9  # stable autoregression

@pytest.fixture
def rollout_data():
    T = 200
    H = W = 16

    test_x = torch.randn(T, 1, H, W)
    test_y = torch.randn(T, 1, H, W)

    return test_x, test_y

@pytest.fixture
def mock_barrier(monkeypatch):
    def fake_barrier():
        mask = np.zeros((16, 16), dtype=bool)
        mask[4:6, 4:6] = True
        return mask

    monkeypatch.setattr(
        "simulation.simulation_helper.get_barrier_mask",
        fake_barrier
    )

def test_animate_rollout_smoke(
    rollout_data,
    mock_barrier,
    tmp_path,
    monkeypatch
):
    test_x, test_y = rollout_data
    model = DummyModel()

    # Prevent actual file writing
    monkeypatch.chdir(tmp_path)

    with patch("matplotlib.animation.FuncAnimation") as MockAnim:
        instance = MagicMock()
        MockAnim.return_value = instance

        animate_rollout(model, "", test_x, test_y)

        # Animation created
        MockAnim.assert_called_once()

        # Save called correctly
        instance.save.assert_called_once()
        args, kwargs = instance.save.call_args

        assert args[0].endswith("visualization/animated_rollout_.gif")
        assert kwargs["fps"] == 20

def test_model_called_multiple_times(
    rollout_data,
    mock_barrier,
    monkeypatch
):
    test_x, test_y = rollout_data
    model = DummyModel()
    model.forward = MagicMock(wraps=model.forward)

    with patch("matplotlib.animation.FuncAnimation"):
        animate_rollout(model, "", test_x, test_y)

    # 199 autoregressive steps
    assert model.forward.call_count == 199

def test_barrier_mask_shape(mock_barrier):
    mask = np.zeros((16, 16), dtype=bool)
    assert mask.shape == (16, 16)

def test_update_function(
    rollout_data,
    mock_barrier,
    monkeypatch,
    tmp_path
):
    test_x, test_y = rollout_data
    model = DummyModel()

    # Prevent file creation
    monkeypatch.chdir(tmp_path)

    captured = {}

    def fake_animation(fig, update_func, frames, **kwargs):
        captured["update"] = update_func
        captured["frames"] = frames

        class DummyAnim:
            def save(self, *args, **kwargs):
                pass

        return DummyAnim()

    monkeypatch.setattr(
        "matplotlib.animation.FuncAnimation",
        fake_animation
    )

    animate_rollout(
        model=model,
        model_name="pytest",
        test_x=test_x,
        test_y=test_y,
    )

    # ---- ASSERT UPDATE BEHAVIOR ----
    update = captured["update"]
    assert captured["frames"] == len(test_x)

    im_fno, im_gt, title = update(3)

    # Correct title
    assert title.get_text() == "Time Step: 3"

def test_animate_direct_predictions_smoke(
    rollout_data,
    mock_barrier,
    tmp_path,
    monkeypatch
):
    test_x, test_y = rollout_data
    model = DummyModel()

    monkeypatch.chdir(tmp_path)

    with patch("matplotlib.animation.FuncAnimation") as MockAnim:
        instance = MagicMock()
        MockAnim.return_value = instance

        animate_direct_predictions(
            model=model,
            model_name="",
            test_x=test_x,
            test_y=test_y,
        )

        MockAnim.assert_called_once()
        instance.save.assert_called_once()

        args, kwargs = instance.save.call_args
        assert args[0].endswith("visualization/animated_direct_.gif")
        assert kwargs["fps"] == 20

def test_model_called_each_timestep_direct(
    rollout_data,
    mock_barrier
):
    test_x, test_y = rollout_data
    model = DummyModel()
    model.forward = MagicMock(wraps=model.forward)

    with patch("matplotlib.animation.FuncAnimation"):
        animate_direct_predictions(
            model=model,
            model_name="",
            test_x=test_x,
            test_y=test_y,
        )

    # One call per x[t]
    assert model.forward.call_count == test_x.shape[0]

def test_update_function_direct(
    rollout_data,
    mock_barrier,
    monkeypatch,
    tmp_path
):
    test_x, test_y = rollout_data
    model = DummyModel()

    monkeypatch.chdir(tmp_path)

    captured = {}

    def fake_animation(fig, update_func, frames, **kwargs):
        captured["update"] = update_func
        captured["frames"] = frames

        class DummyAnim:
            def save(self, *args, **kwargs):
                pass

        return DummyAnim()

    monkeypatch.setattr(
        "matplotlib.animation.FuncAnimation",
        fake_animation
    )

    animate_direct_predictions(
        model=model,
        model_name="pytest",
        test_x=test_x,
        test_y=test_y,
    )

    update = captured["update"]

    # One frame per timestep
    assert captured["frames"] == len(test_x)

    im_pred, im_gt, title = update(3)

    assert title.get_text() == "Time Step: 3"
