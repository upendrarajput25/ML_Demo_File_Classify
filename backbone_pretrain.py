import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
import argparse
import random
import time


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ByteEmbedding(nn.Module):
    def __init__(self, num_embeddings: int = 256, embedding_dim: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        return self.embedding(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: nn.Module = None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = F.relu(out)
        return out


class ResNet1DBackbone(nn.Module):
    def __init__(self, in_channels: int = 256, channel_dims: list = None, depths: list = None):
        super().__init__()
        if channel_dims is None:
            channel_dims = [64, 128, 256, 512]
        if depths is None:
            depths = [2, 2, 2, 2]

        self.in_channels = channel_dims[0]

        self.conv1 = nn.Conv1d(in_channels, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(self.in_channels)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(channel_dims[0], depths[0], stride=1)
        self.layer2 = self._make_layer(channel_dims[1], depths[1], stride=2)
        self.layer3 = self._make_layer(channel_dims[2], depths[2], stride=2)
        self.layer4 = self._make_layer(channel_dims[3], depths[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def _make_layer(self, out_channels: int, depth: int, stride: int):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

        layers = []
        layers.append(ResidualBlock1D(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels

        for _ in range(1, depth):
            layers.append(ResidualBlock1D(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        global_features = self.avgpool(x)
        return x, global_features


class BackbonePretrainModel(nn.Module):
    def __init__(self, num_classes: int = 75, embed_dim: int = 256, backbone_channels: list = None):
        super().__init__()
        if backbone_channels is None:
            backbone_channels = [64, 128, 256, 512]
        self.embedding = ByteEmbedding(num_embeddings=256, embedding_dim=embed_dim)
        self.backbone = ResNet1DBackbone(in_channels=embed_dim, channel_dims=backbone_channels)

        self.classifier = nn.Linear(backbone_channels[-1], num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        features, _ = self.backbone(x)
        features = features.mean(dim=2)
        output = self.classifier(features)
        return output


class BackboneDataset(Dataset):
    def __init__(self, data_path: str, is_fixed: bool = False, block_size: int = 4096, fragment_size: int = 512):
        self.is_fixed = is_fixed
        self.fragment_size = fragment_size
        self.block_size = block_size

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
            rand_idx = random.randint(0, self.block_size - self.fragment_size)

        x = x[rand_idx:rand_idx + self.fragment_size]

        return x, y


def train_epoch(model, train_loader, criterion, optimizer, device, augment: bool = True, epoch: int = 0, total_epochs: int = 1):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    num_batches = len(train_loader)
    epoch_start = time.time()

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        if augment:
            mask = torch.rand_like(data.float()) < 0.05
            noise = torch.randint_like(data, 0, 256)
            data = torch.where(mask, noise, data)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)

        # Live progress update every batch
        elapsed = time.time() - epoch_start
        progress = (batch_idx + 1) / num_batches * 100
        eta_batch = elapsed / (batch_idx + 1) * (num_batches - batch_idx - 1)
        batch_acc = correct / total if total > 0 else 0

        # Format ETA
        if eta_batch < 60:
            eta_str = f"{eta_batch:.0f}s"
        elif eta_batch < 3600:
            eta_str = f"{eta_batch/60:.0f}m"
        else:
            eta_str = f"{eta_batch/3600:.1f}h"

        status = f"\rEpoch {epoch}/{total_epochs} [{batch_idx+1}/{num_batches}] {progress:5.1f}% | "
        status += f"Loss: {loss.item():.4f} | Acc: {batch_acc:.4f} | "
        status += f"Elapsed: {elapsed:.0f}s | ETA: {eta_str}"
        print(status, end='')

    print()  # newline after epoch
    return total_loss / num_batches, correct / total


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    return total_loss / len(val_loader), correct / total


def main():
    parser = argparse.ArgumentParser(description='Backbone Pretraining')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--data_dir', type=str, default=None, help='Dataset directory (overrides config)')
    parser.add_argument('--output_dir', type=str, default='ckpt/backbone', help='Output directory')
    parser.add_argument('--dataset_type', type=str, default='fft', choices=['fft', 'govdocs'])
    parser.add_argument('--crop_type', type=str, default='RandomCrop', choices=['RandomCrop', 'FixedCrop'])
    parser.add_argument('--block_size', type=int, default=None, help='Block size (uses config if not specified)')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size (uses config if not specified)')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    set_seed(42)

    # Load config if exists
    config = None
    if os.path.exists(args.config):
        from config_loader import load_config
        config = load_config(args.config)

    num_classes = config.classes.num_classes if config else 75
    embed_dim = config.model.embed_dim if config else 256
    backbone_channels = config.model.backbone_channels if config else [64, 128, 256, 512]
    data_dir = args.data_dir or (config.dataset.root_dir + "/fft" if config else "dataset/fft")
    batch_size = args.batch_size or (config.training.batch_size if config else 256)
    block_size = args.block_size or (config.dataset.default_block_size if config else 4096)

    os.makedirs(args.output_dir, exist_ok=True)

    train_path = os.path.join(data_dir, f'train_{block_size}.npz')
    val_path = os.path.join(data_dir, f'val_{block_size}.npz')

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training data not found: {train_path}")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Validation data not found: {val_path}")

    is_fixed = args.crop_type == 'FixedCrop'
    fragment_size = 512  # Backbone always uses 512-byte fragments

    train_dataset = BackboneDataset(train_path, is_fixed=is_fixed, block_size=block_size, fragment_size=fragment_size)
    val_dataset = BackboneDataset(val_path, is_fixed=is_fixed, block_size=block_size, fragment_size=fragment_size)

    num_workers = 0 if sys.platform == 'win32' else min(4, os.cpu_count() or 1)

    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = BackbonePretrainModel(
        num_classes=num_classes,
        embed_dim=embed_dim,
        backbone_channels=backbone_channels
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=4)

    best_val_acc = 0.0

    print("\nStarting backbone pretraining...")
    print("-" * 60)

    total_start_time = time.time()
    best_val_acc = 0.0

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device,
                                           augment=True, epoch=epoch+1, total_epochs=args.epochs)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        epoch_elapsed = time.time() - epoch_start

        # Calculate remaining time
        epochs_done = epoch + 1
        avg_epoch_time = (time.time() - total_start_time) / epochs_done
        remaining_epochs = args.epochs - epochs_done
        remaining_time = avg_epoch_time * remaining_epochs

        # Format remaining time
        if remaining_time < 60:
            remaining_str = f"{remaining_time:.0f}s"
        elif remaining_time < 3600:
            remaining_str = f"{remaining_time/60:.1f}m"
        else:
            remaining_str = f"{remaining_time/3600:.1f}h {(remaining_time%3600)/60:.0f}m"

        print(f"Epoch {epoch+1:3d}/{args.epochs} completed in {epoch_elapsed:.1f}s | ETA: {remaining_str} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_name = f"{args.dataset_type.upper()}_{args.crop_type}_ResNet18.pth"
            torch.save(model.backbone.state_dict(), os.path.join(args.output_dir, save_name))
            print(f"  --> Saved best backbone ({val_acc:.4f})")

    print("-" * 60)
    total_time = time.time() - total_start_time
    print(f"Backbone pretraining complete! Best val acc: {best_val_acc:.4f}")
    print(f"Total time: {total_time/60:.1f} minutes")


if __name__ == "__main__":
    main()