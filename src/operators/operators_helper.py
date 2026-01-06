import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from datetime import datetime
import numpy as np
from typing import Dict, Callable
from skimage.metrics import structural_similarity as ssim

def train(model:nn.Module,
          model_name:str,
          modes_h:int,
          modes_w:int,
          width:int,
          device:torch.device,
          train_loader:DataLoader,
          test_loader:DataLoader):
    # ---- LOGS ----
    log_dir = f"data/runs/{model_name}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir)
    print("TensorBoard logs:", log_dir)

    epochs = 10
    global_step = 0
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        # ---- TRAIN ----
        model.train()
        train_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            # 🔹 log per iteration
            writer.add_scalar("Loss/train_iter", loss.item(), global_step)
            global_step += 1

        train_loss /= len(train_loader)

        # ---- EVAL ----
        model.eval()
        test_loss = 0.0

        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                test_loss += criterion(model(xb), yb).item()

        test_loss /= len(test_loader)

        # log per epoch
        writer.add_scalar("Loss/train_epoch", train_loss, ep)
        writer.add_scalar("Loss/test_epoch", test_loss, ep)

        print(
            f"Epoch {ep+1}/{epochs} "
            f"train_loss={train_loss:.6f} "
            f"test_loss={test_loss:.6f}"
        )

    # ---- SAVE MODEL ----
    os.makedirs("models", exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "model_args": {
            "modes_h": modes_h,
            "modes_w": modes_w,
            "width": width,
        }
    }, f"models/{model_name}.pt")
    print(f"Model saved to models/{model_name}.pt")

def load_model(model_cls:nn.Module, 
               model_name:str, 
               device=None) -> nn.Module:
    checkpoint_path = f"models/{model_name}.pt"
    device = device or torch.device("cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = model_cls(**checkpoint["model_args"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"Model loaded from {checkpoint_path}")
    return model

def compute_model_metrics_full(model: torch.nn.Module,
                               test_x: torch.Tensor,
                               test_y: torch.Tensor,
                               device: torch.device = None)-> Dict[str, float]:
    if device is None: device = next(model.parameters()).device

    model.eval()
    preds = []

    with torch.no_grad():
        for t in range(test_x.shape[0]):
            x_t = test_x[t:t+1].to(device)
            y_hat = model(x_t)
            preds.append(y_hat.squeeze().cpu().numpy())

    preds = np.array(preds)        # (T, H, W)
    gts = test_y.squeeze().cpu().numpy()     # (T, H, W)

    # Initialize metrics
    mse_list = []
    mae_list = []
    max_list = []
    rel_l2_list = []
    ssim_list = []

    for y_true, y_pred in zip(gts, preds):
        mse_list.append(np.mean((y_true - y_pred)**2))
        mae_list.append(np.mean(np.abs(y_true - y_pred)))
        max_list.append(np.max(np.abs(y_true - y_pred)))
        rel_l2_list.append(np.linalg.norm(y_true - y_pred) / (np.linalg.norm(y_true) + 1e-12))
        # SSIM expects 2D images, scale to [0,1]
        y_true_norm = (y_true - y_true.min()) / (y_true.max() - y_true.min() + 1e-12)
        y_pred_norm = (y_pred - y_pred.min()) / (y_pred.max() - y_pred.min() + 1e-12)
        data_range = np.max([y_true_norm.max(), y_pred_norm.max()]) - np.min([y_true_norm.min(), y_pred_norm.min()])
        H, W = y_true.shape
        if min(H, W) >= 7: ssim_val = ssim(y_true_norm, y_pred_norm, data_range=data_range)
        else: ssim_val = ssim(y_true_norm, y_pred_norm, win_size=3, data_range=data_range)
        ssim_list.append(ssim_val)

    results = {
        "MSE": float(np.mean(mse_list)),
        "MAE": float(np.mean(mae_list)),
        "Max Error": float(np.mean(max_list)),
        "Relative L2": float(np.mean(rel_l2_list)),
        "SSIM": float(np.mean(ssim_list))
    }

    return results
