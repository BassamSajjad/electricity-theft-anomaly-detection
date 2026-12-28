"""Member 2: PyTorch Dataset and DataLoader."""
import torch
from torch.utils.data import DataLoader, Dataset


class WindowDataset(Dataset):
    def __init__(self, windows, mask):
        self.x = torch.from_numpy(windows)
        self.m = torch.from_numpy(mask)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.m[i]            # each of shape (window,)


def make_loader(split, batch_size, shuffle=False):
    return DataLoader(WindowDataset(split.windows, split.mask),
                      batch_size=batch_size, shuffle=shuffle)
