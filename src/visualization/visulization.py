import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from simulation.simulation_helper import get_barrier_mask
from tensorboard.backend.event_processing import event_accumulator

def animate_rollout(model:nn.Module,
                    model_name:str,
                    test_x:torch.tensor,
                    test_y:torch.tensor):
    SAMPLE_IDX = 0  # start from first test sample

    device = next(model.parameters()).device
    H, W = test_x.shape[-2], test_x.shape[-1]

    # Initialize rollout
    current_state = test_x[SAMPLE_IDX:SAMPLE_IDX + 1].to(device)
    # Store FNO predictions and ground truth
    fno_rollout_history = [(current_state).squeeze().cpu().numpy()]
    gt_history = [(test_y[SAMPLE_IDX]).squeeze().cpu().numpy()]

    # Autoregressive rollout
    model.eval()
    with torch.no_grad():
        for step in range(1, test_x.shape[0]):
            # Predict next state
            next_state_norm = model(current_state)
            # Record frames
            fno_rollout_history.append(next_state_norm.squeeze().cpu().numpy())
            gt_history.append((test_y[SAMPLE_IDX + step]).squeeze().cpu().numpy())

            # Prepare next input
            current_state = next_state_norm
    print(f"Frames recorded: {len(fno_rollout_history)}")

    # Setup Animation
    fig, axes = plt.subplots(1, 2, figsize=(20, 4))
    norm_val = max(
        np.max(np.abs(np.array(fno_rollout_history))),
        np.max(np.abs(np.array(gt_history)))
    )

    # Initial frames
    im_fno = axes[0].imshow(
        fno_rollout_history[0],
        origin="lower",
        cmap="jet",
        vmin=-norm_val,
        vmax=norm_val,
        interpolation="none"
    )
    axes[0].set_title("FNO Prediction (Vorticity)")

    im_gt = axes[1].imshow(
        gt_history[0],
        origin="lower",
        cmap="jet",
        vmin=-norm_val,
        vmax=norm_val,
        interpolation="none"
    )
    axes[1].set_title("Ground Truth (Vorticity)")

    fig.colorbar(im_fno, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im_gt, ax=axes[1], fraction=0.046, pad=0.04)

    # Add barrier overlay
    barrier = get_barrier_mask()
    if barrier.shape != (H, W):
        barrier = torch.from_numpy(barrier).float()
        barrier = torch.nn.functional.interpolate(
            barrier[None, None],
            size=(H, W),
            mode="nearest"
        )[0, 0].bool().numpy()
    bimg = np.zeros((H, W, 4), np.uint8)
    bimg[barrier, 3] = 255
    axes[0].imshow(bimg, origin="lower", interpolation="none")
    axes[1].imshow(bimg, origin="lower", interpolation="none")

    time_text = fig.suptitle("Time Step: 0", fontsize=16)

    # Animation Update
    def update(frame_idx):
        im_fno.set_array(fno_rollout_history[frame_idx])
        im_gt.set_array(gt_history[frame_idx])
        time_text.set_text(f"Time Step: {frame_idx}")
        return im_fno, im_gt, time_text

    # Save Animation
    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(fno_rollout_history),
        interval=50,
        blit=False
    )

    path = f"../docs/images/animated_rollout_{model_name}.gif"
    anim.save(path, writer="ffmpeg", fps=20);
    print(f"Saved animation: {path}")

def animate_direct_predictions(model: nn.Module,
                               model_name: str,
                               test_x: torch.Tensor,
                               test_y: torch.Tensor):
    device = next(model.parameters()).device
    T, H, W = test_x.shape[0], test_x.shape[-2], test_x.shape[-1]

    model.eval()

    preds = []
    gts = []

    with torch.no_grad():
        for t in range(T):
            x_t = test_x[t:t+1].to(device)   # (1, C, H, W) or similar
            y_hat = model(x_t)

            preds.append(y_hat.squeeze().cpu().numpy())
            gts.append(test_y[t].squeeze().cpu().numpy())

    print(f"Frames recorded: {len(preds)}")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(20, 4))

    norm_val = max(
        np.max(np.abs(np.array(preds))),
        np.max(np.abs(np.array(gts)))
    )

    im_pred = axes[0].imshow(
        preds[0],
        origin="lower",
        cmap="jet",
        vmin=-norm_val,
        vmax=norm_val,
        interpolation="none"
    )
    axes[0].set_title("Model Prediction")

    im_gt = axes[1].imshow(
        gts[0],
        origin="lower",
        cmap="jet",
        vmin=-norm_val,
        vmax=norm_val,
        interpolation="none"
    )
    axes[1].set_title("Ground Truth")

    fig.colorbar(im_pred, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im_gt, ax=axes[1], fraction=0.046, pad=0.04)

    # Barrier overlay
    barrier = get_barrier_mask()
    if barrier.shape != (H, W):
        barrier = torch.from_numpy(barrier).float()
        barrier = torch.nn.functional.interpolate(
            barrier[None, None],
            size=(H, W),
            mode="nearest"
        )[0, 0].bool().numpy()

    bimg = np.zeros((H, W, 4), np.uint8)
    bimg[barrier, 3] = 255

    axes[0].imshow(bimg, origin="lower", interpolation="none")
    axes[1].imshow(bimg, origin="lower", interpolation="none")

    time_text = fig.suptitle("Time Step: 0", fontsize=16)

    # Animation update
    def update(frame_idx):
        im_pred.set_array(preds[frame_idx])
        im_gt.set_array(gts[frame_idx])
        time_text.set_text(f"Time Step: {frame_idx}")
        return im_pred, im_gt, time_text

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=T,
        interval=50,
        blit=False
    )

    path = f"../docs/images/animated_direct_{model_name}.gif"
    anim.save(path, writer="ffmpeg", fps=20)

    print(f"Saved animation: {path}")

def plot_loss_from_multiple_models(
    root_logdir: str,
    out_path: str,
    train_tag: str = "Loss/train_epoch",
    test_tag: str = "Loss/test_epoch",
    dpi: int = 300,
    log_scale: bool = True,
):
    """
    Plot train/test loss curves (mean ± std) for multiple models.

    Args:
        root_logdir: e.g. 'data/runs'
        out_path: path to save PNG
        train_tag: scalar tag for training loss
        test_tag: scalar tag for test loss
    """

    model_dirs = sorted(
        d for d in os.listdir(root_logdir)
        if os.path.isdir(os.path.join(root_logdir, d))
    )

    if not model_dirs: raise RuntimeError(f"No models found in {root_logdir}")

    plt.figure(figsize=(8, 6))

    for model_name in model_dirs:
        model_path = os.path.join(root_logdir, model_name)

        run_dirs = sorted(
            d for d in os.listdir(model_path)
            if os.path.isdir(os.path.join(model_path, d))
        )

        train_curves = []
        test_curves = []

        for run in run_dirs:
            run_path = os.path.join(model_path, run)
            ea = event_accumulator.EventAccumulator(run_path)
            ea.Reload()

            tags = ea.Tags()["scalars"]
            if train_tag not in tags or test_tag not in tags:
                continue

            train_events = ea.Scalars(train_tag)
            test_events = ea.Scalars(test_tag)

            train_curves.append([e.value for e in train_events])
            test_curves.append([e.value for e in test_events])

        if not train_curves:
            print(f"⚠️ Skipping {model_name}: no valid runs")
            continue

        # --- Align lengths ---
        min_len = min(
            min(len(c) for c in train_curves),
            min(len(c) for c in test_curves),
        )

        train_curves = np.array([c[:min_len] for c in train_curves])
        test_curves = np.array([c[:min_len] for c in test_curves])

        epochs = np.arange(min_len)

        # --- Statistics ---
        train_mean = train_curves.mean(axis=0)
        train_std = train_curves.std(axis=0)

        test_mean = test_curves.mean(axis=0)
        test_std = test_curves.std(axis=0)

        # --- Plot ---
        plt.plot(
            epochs,
            train_mean,
            label=f"{model_name} (train)",
            linewidth=2,
        )
        plt.fill_between(
            epochs,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.2,
        )

        plt.plot(
            epochs,
            test_mean,
            linestyle="--",
            label=f"{model_name} (test)",
            linewidth=2,
        )
        plt.fill_between(
            epochs,
            test_mean - test_std,
            test_mean + test_std,
            alpha=0.2,
        )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")

    if log_scale: plt.yscale("log")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_dir = os.path.dirname(out_path)
    if out_dir:  os.makedirs(out_dir, exist_ok=True); plt.savefig(out_path, dpi=dpi); plt.close()

    print(f"Saved comparison plot → {out_path}")
