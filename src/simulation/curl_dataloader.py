import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class CurlDataset(Dataset):
    def __init__(self, x, y):
        """
        x, y: torch tensors of shape (N, 1, H, W)
        """
        self.x = x
        self.y = y

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

def load_dataset(device:torch.device = torch.device("cpu")) -> tuple[torch.tensor, torch.tensor, torch.tensor, torch.tensor]:
    # Load training data
    train_data = np.load("data/train/dataset.npz")
    train_x = torch.tensor(train_data["x"], dtype=torch.float32).unsqueeze(1).to(device)
    train_y = torch.tensor(train_data["y"], dtype=torch.float32).unsqueeze(1).to(device)
    mean = train_data["mean"].item()
    std = train_data["std"].item()

    # Load test data
    test_data = np.load("data/test/dataset.npz")
    test_x = torch.tensor(test_data["x"], dtype=torch.float32).unsqueeze(1).to(device)
    test_y = torch.tensor(test_data["y"], dtype=torch.float32).unsqueeze(1).to(device)
    return train_x, train_y, test_x, test_y

def get_dataloader(train_x:torch.tensor,
                   train_y:torch.tensor,
                   test_x:torch.tensor,
                   test_y:torch.tensor,
                   batch_size:int = 6) -> tuple[DataLoader, DataLoader]:
    print("Datasets loaded from disk.")
    print("Train:", train_x.shape, train_y.shape)
    print("Test:", test_x.shape, test_y.shape)

    train_dataset = CurlDataset(train_x, train_y)
    test_dataset  = CurlDataset(test_x, test_y)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader
