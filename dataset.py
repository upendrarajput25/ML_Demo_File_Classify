import torch
from torch.utils.data import Dataset
import numpy as np
import os
import random
import sys
from typing import Optional, Literal
from dataclasses import dataclass


def _get_num_workers() -> int:
    if sys.platform == 'win32':
        return 0
    return min(4, os.cpu_count() or 1)


@dataclass
class AugmentationConfig:
    enabled: bool = True
    byte_corruption_rate: float = 0.05
    byte_swap_rate: float = 0.02
    truncate_fragments: bool = True
    truncate_min_ratio: float = 0.5
    add_padding: bool = True
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    random_position: bool = True  # NEW: random crop from anywhere in file
    position_context: float = 0.5  # NEW: portion of file to use for random start


class FileTypeDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        mode: Literal["train", "val"] = "train",
        block_size: int = 4096,
        kernel_size: int = 512,
        overlap: bool = True,
        augmentation: Optional[AugmentationConfig] = None
    ):
        self.data_path = data_path
        self.mode = mode
        self.block_size = block_size
        self.kernel_size = kernel_size
        self.overlap = overlap
        self.augmentation = augmentation or AugmentationConfig(enabled=False)

        if overlap:
            self.stride = kernel_size // 2
        else:
            self.stride = kernel_size

        self._load_data()

    def _load_data(self):
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset not found: {self.data_path}")

        data = np.load(self.data_path)
        self.x_data = torch.from_numpy(data['x']).long()
        self.y_data = torch.from_numpy(data['y']).long()

    def __len__(self):
        return len(self.y_data)

    def __getitem__(self, idx):
        x = self.x_data[idx].long()
        y = self.y_data[idx].long()

        # Random position crop during training - extract from random position in file
        if self.mode == "train" and self.augmentation.enabled and self.augmentation.random_position:
            max_start = max(0, len(x) - self.block_size)
            if max_start > self.block_size:
                start_pos = random.randint(0, max(self.block_size, int(max_start * self.augmentation.position_context)))
                x = x[start_pos:start_pos + self.block_size]

        if x.shape[0] == self.kernel_size:
            x = x.unsqueeze(0)
        else:
            x = x.unfold(0, self.kernel_size, self.stride)

        if self.mode == "train" and self.augmentation.enabled:
            x = self._augment(x)

        return x, y

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if self.augmentation.byte_corruption_rate > 0:
            mask = torch.rand_like(x.float()) < self.augmentation.byte_corruption_rate
            x_corrupted = torch.randint(0, 256, x.shape, dtype=x.dtype)
            x = torch.where(mask, x_corrupted, x)

        if self.augmentation.byte_swap_rate > 0:
            x = x.clone()
            for _ in range(x.shape[0]):
                for __ in range(x.shape[1]):
                    if random.random() < self.augmentation.byte_swap_rate:
                        idx1 = random.randint(0, x.shape[2] - 1)
                        idx2 = random.randint(0, x.shape[2] - 1)
                        x[_, __, idx1], x[_, __, idx2] = x[_, __, idx2], x[_, __, idx1]

        if self.augmentation.truncate_fragments:
            batch_size, num_patches, patch_len = x.shape
            min_patches = max(1, int(num_patches * self.augmentation.truncate_min_ratio))
            num_patches_new = random.randint(min_patches, num_patches)
            x = x[:, :num_patches_new, :]

        return x


class BackboneDataset(Dataset):
    def __init__(self, data_path: str, is_fixed: bool = False):
        self.is_fixed = is_fixed
        self.fragment_size = 512

        data = np.load(data_path)
        self.x_data = torch.from_numpy(data['x']).long()
        self.y_data = torch.from_numpy(data['y']).long()

    def __len__(self):
        return len(self.y_data)

    def __getitem__(self, idx):
        x = self.x_data[idx].long()
        y = self.y_data[idx].long()

        if self.is_fixed:
            rand_idx = 0
        else:
            rand_idx = random.randint(0, 4096 - self.fragment_size)

        x = x[rand_idx:rand_idx + self.fragment_size]

        return x, y


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x.float() + (1 - lam) * x[index].float()
    y_a, y_b = y, y[index]

    return mixed_x.long(), y_a, y_b, lam


def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size, num_patches, patch_len = x.shape
    cut_len = int(patch_len * (1 - lam))

    index = torch.randperm(batch_size).to(x.device)

    cut_start = random.randint(0, patch_len - cut_len)
    x = x.clone()
    x[:, :, cut_start:cut_start + cut_len] = x[index, :, cut_start:cut_start + cut_len]

    y_a, y_b = y, y[index]
    lam = 1 - cut_len / patch_len

    return x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def create_dataloaders(
    data_dir: str,
    block_size: int = 4096,
    kernel_size: int = 512,
    overlap: bool = True,
    batch_size: int = 128,
    augmentation: Optional[AugmentationConfig] = None,
    num_workers: int = None,
    pin_memory: bool = True
):
    train_path = os.path.join(data_dir, f"train_{block_size}.npz")
    val_path = os.path.join(data_dir, f"val_{block_size}.npz")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found: {train_path}")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Validation data not found: {val_path}")

    train_dataset = FileTypeDataset(
        data_path=train_path,
        mode="train",
        block_size=block_size,
        kernel_size=kernel_size,
        overlap=overlap,
        augmentation=augmentation
    )

    val_dataset = FileTypeDataset(
        data_path=val_path,
        mode="val",
        block_size=block_size,
        kernel_size=kernel_size,
        overlap=overlap,
        augmentation=AugmentationConfig(enabled=False)
    )

    if num_workers is None:
        num_workers = _get_num_workers()

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory and num_workers > 0,
        persistent_workers=num_workers > 0
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory and num_workers > 0,
        persistent_workers=num_workers > 0
    )

    return train_loader, val_loader


if __name__ == "__main__":
    print("Testing dataset...")
    print("Dataset module ready!")