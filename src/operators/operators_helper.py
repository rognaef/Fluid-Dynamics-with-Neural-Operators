import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from datetime import datetime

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