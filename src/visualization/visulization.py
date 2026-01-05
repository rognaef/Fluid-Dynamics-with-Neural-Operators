import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from simulation.simulation_helper import get_barrier_mask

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

    path = f"visualization/animated_rollout_{model_name}.gif"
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

    path = f"visualization/animated_direct_{model_name}.gif"
    anim.save(path, writer="ffmpeg", fps=20)

    print(f"Saved animation: {path}")
