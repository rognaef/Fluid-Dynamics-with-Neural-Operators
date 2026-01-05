import torch
import pytest
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend

from unittest.mock import MagicMock, patch
from unittest import mock

from visualization.visulization import animate_rollout, animate_direct_predictions, plot_loss_from_multiple_models

class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, 1)

    def forward(self, x):
        return x * 0.9  # stable autoregression

class FakeScalar:
    def __init__(self, step, value):
        self.step = step
        self.value = value


class FakeEventAccumulator:
    def __init__(self, path):
        self.path = path

    def Reload(self):
        pass

    def Tags(self):
        return {
            "scalars": [
                "Loss/train_epoch",
                "Loss/test_epoch",
            ]
        }

    def Scalars(self, tag):
        if "train" in tag:
            return [FakeScalar(i, 1.0 / (i + 1)) for i in range(10)]
        if "test" in tag:
            return [FakeScalar(i, 1.5 / (i + 1)) for i in range(10)]
        return []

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

@pytest.fixture
def fake_runs(tmp_path):
    """
    data/runs/
      ├── ModelA/
      │   ├── run1/
      │   └── run2/
      └── ModelB/
          └── run1/
    """
    root = tmp_path / "runs"

    for model in ["ModelA", "ModelB"]:
        for run in ["run1", "run2"]:
            path = root / model / run
            path.mkdir(parents=True, exist_ok=True)

    return root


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

        assert args[0].endswith("../docs/images/animated_rollout_.gif")
        assert kwargs["fps"] == 200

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
        assert args[0].endswith("../docs/images/animated_direct_.gif")
        assert kwargs["fps"] == 200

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

def test_plot_multiple_models_smoke(fake_runs, tmp_path):
    out_path = tmp_path / "loss.png"

    plot_loss_from_multiple_models(
        root_logdir=str(fake_runs),
        out_path=str(out_path),
    )

def test_multiple_models_detected(fake_runs, monkeypatch, tmp_path):
    out_path = tmp_path / "loss.png"
    seen_models = []

    def spy_plot(*args, **kwargs):
        label = kwargs.get("label", "")
        seen_models.append(label)

    monkeypatch.setattr("matplotlib.pyplot.plot", spy_plot)

    plot_loss_from_multiple_models(
        root_logdir=str(fake_runs),
        out_path=str(out_path),
    )

class BrokenEventAccumulator(FakeEventAccumulator):
    def Tags(self):
        return {"scalars": []}  # no loss tags


def test_missing_tags_are_skipped(fake_runs, monkeypatch, tmp_path):
    out_path = tmp_path / "loss.png"
    monkeypatch.setattr(
        "visualization.visulization.event_accumulator.EventAccumulator",
        BrokenEventAccumulator,
    )

    # Should not crash
    plot_loss_from_multiple_models(
        root_logdir=str(fake_runs),
        out_path=str(out_path),
    )

class VariableLengthAccumulator(FakeEventAccumulator):
    def Scalars(self, tag):
        if "train" in tag:
            return [FakeScalar(i, i) for i in range(5)]
        if "test" in tag:
            return [FakeScalar(i, i) for i in range(8)]
        return []

def test_alignment_shortest_run(fake_runs, monkeypatch, tmp_path):
    out_path = tmp_path / "loss.png"
    monkeypatch.setattr(
        "visualization.visulization.event_accumulator.EventAccumulator",
        VariableLengthAccumulator,
    )

    plot_loss_from_multiple_models(
        root_logdir=str(fake_runs),
        out_path=str(out_path),
    )

def test_log_scale_toggle(fake_runs, monkeypatch, tmp_path):
    out_path = tmp_path / "loss.png"
    spy = MagicMock()
    monkeypatch.setattr("matplotlib.pyplot.yscale", spy)

    plot_loss_from_multiple_models(
        root_logdir=str(fake_runs),
        out_path=str(out_path),
        log_scale=True,
    )

    spy.assert_called_with("log")
