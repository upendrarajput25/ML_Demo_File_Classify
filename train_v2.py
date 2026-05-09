import argparse
import os
import time
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.cuda.amp import autocast, GradScaler

from config_loader import load_config, Config
from models.byte_scan_v2 import ByteSCANv2, count_parameters
from dataset import create_dataloaders, AugmentationConfig, mixup_data, cutmix_data, mixup_criterion


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(-1)
        log_preds = F.log_softmax(pred, dim=-1)
        nll = F.nll_loss(log_preds, target, reduction='mean')
        uniform_loss = -log_preds.mean(dim=-1).mean()
        return (1 - self.smoothing) * nll + self.smoothing * uniform_loss


class EarlyStopper:
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = float('-inf') if mode == 'max' else float('inf')
        self.early_stop = False

    def __call__(self, score: float):
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def train_epoch_v2(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    use_mixup: bool = False,
    use_cutmix: bool = False,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    scaler: torch.cuda.amp.GradScaler = None,
    use_amp: bool = True
):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        use_mix = use_mixup and random.random() < 0.5
        use_cut = use_cutmix and not use_mix and random.random() < 0.5

        if use_mix:
            data, y_a, y_b, lam = mixup_data(data, target, mixup_alpha)
            if use_amp and scaler is not None:
                with autocast():
                    output = model(data)
                    loss = mixup_criterion(criterion, output, y_a, y_b, lam)
            else:
                output = model(data)
                loss = mixup_criterion(criterion, output, y_a, y_b, lam)
        elif use_cut:
            data, y_a, y_b, lam = cutmix_data(data, target, cutmix_alpha)
            if use_amp and scaler is not None:
                with autocast():
                    output = model(data)
                    loss = mixup_criterion(criterion, output, y_a, y_b, lam)
            else:
                output = model(data)
                loss = mixup_criterion(criterion, output, y_a, y_b, lam)
        else:
            if use_amp and scaler is not None:
                with autocast():
                    output = model(data)
                    loss = criterion(output, target)
            else:
                output = model(data)
                loss = criterion(output, target)

        optimizer.zero_grad()
        if use_amp and scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

        if not (use_mix or use_cut):
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy


def validate_v2(model, val_loader, criterion, device, use_amp: bool = True):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)

            if use_amp and device.startswith('cuda'):
                with autocast():
                    output = model(data)
                    loss = criterion(output, target)
            else:
                output = model(data)
                loss = criterion(output, target)

            total_loss += loss.item()
            probs = torch.softmax(output, dim=1)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)

            all_preds.extend(pred.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    return avg_loss, accuracy, all_preds, all_probs


def train(config: Config, args):
    set_seed(42)

    data_dir = os.path.join(config.dataset.root_dir, "fft")

    # Validate config
    if config.model.embed_dim % config.model.num_heads != 0:
        raise ValueError(f"embed_dim ({config.model.embed_dim}) must be divisible by num_heads ({config.model.num_heads})")

    if config.dataset.default_block_size not in config.dataset.block_sizes:
        raise ValueError(f"default_block_size ({config.dataset.default_block_size}) not in block_sizes ({config.dataset.block_sizes})")

    aug_config = config.training.augmentation
    aug = AugmentationConfig(
        enabled=aug_config.enabled,
        byte_corruption_rate=aug_config.byte_corruption_rate,
        byte_swap_rate=0.02,
        truncate_fragments=aug_config.truncate_fragments,
        truncate_min_ratio=aug_config.truncate_min_ratio,
        random_position=aug_config.random_position,
        position_context=aug_config.position_context
    )

    print(f"\n{'='*60}")
    print(f"Enhanced ByteSCAN v2 Training")
    print(f"{'='*60}")
    print(f"  Block size: {config.dataset.default_block_size}")
    print(f"  Kernel size: {config.dataset.kernel_size}")
    print(f"  Classes: {config.classes.get_total_classes()}")
    print(f"  Model: ByteSCANv2")
    print(f"  Transformer layers: {config.model.num_layers}")
    print(f"  Attention heads: {config.model.num_heads}")
    print(f"  Positional encoding: {config.model.pos_encoder_type}")
    print(f"  Random position training: {aug.random_position}")
    print(f"  Augmentation: {aug.enabled}")
    print(f"  Mixup: {args.use_mixup}")
    print(f"  CutMix: {args.use_cutmix}")
    print(f"  Label smoothing: {args.label_smoothing}")
    print(f"{'='*60}\n")

    train_loader, val_loader = create_dataloaders(
        data_dir=data_dir,
        block_size=config.dataset.default_block_size,
        kernel_size=config.dataset.kernel_size,
        overlap=config.dataset.overlap,
        batch_size=config.training.batch_size,
        augmentation=aug
    )

    model = ByteSCANv2(
        num_classes=config.classes.get_total_classes(),
        embed_dim=config.model.embed_dim,
        backbone_channels=config.model.backbone_channels,
        backbone_depths=config.model.backbone_depths,
        num_heads=config.model.num_heads,
        num_transformer_layers=config.model.num_layers,
        dropout=config.model.dropout,
        pos_encoder_type=config.model.pos_encoder_type,
        max_patches=config.model.max_patches
    ).to(config.device)

    if args.backbone_pretrained and args.backbone_path:
        print(f"Loading pretrained backbone from {args.backbone_path}")
        backbone_state = torch.load(args.backbone_path, map_location=config.device)
        model.backbone.load_state_dict(backbone_state, strict=False)
        print("Backbone loaded successfully!")

    print(f"Model parameters: {count_parameters(model):,}")

    criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.999)
    )

    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )

    is_amp_available = (config.device.startswith('cuda') and torch.cuda.is_available())
    amp_scaler = GradScaler() if is_amp_available else None

    if not is_amp_available:
        print("  WARNING: AMP disabled (CPU mode or CUDA unavailable)")

    early_stopper = EarlyStopper(
        patience=config.training.early_stop_patience,
        min_delta=0.001,
        mode='max'
    )

    os.makedirs(config.paths.checkpoint_dir, exist_ok=True)

    best_val_acc = 0.0

    print("\nStarting training...")
    print("-" * 80)

    for epoch in range(config.training.epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch_v2(
            model, train_loader, criterion, optimizer, config.device,
            use_mixup=args.use_mixup,
            use_cutmix=args.use_cutmix,
            mixup_alpha=args.mixup_alpha,
            cutmix_alpha=args.cutmix_alpha,
            scaler=amp_scaler,
            use_amp=is_amp_available
        )

        val_loss, val_acc, _, _ = validate_v2(model, val_loader, criterion, config.device, use_amp=is_amp_available)

        scheduler.step()

        elapsed = time.time() - epoch_start

        print(f"Epoch {epoch+1:3d} | LR: {optimizer.param_groups[0]['lr']:.6f} | "
              f"Time: {elapsed:.1f}s | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': vars(args)
            }
            torch.save(checkpoint, os.path.join(config.paths.checkpoint_dir, 'best_model_v2.pth'))
            print(f"  --> Saved best model (acc: {val_acc:.4f})")

        if early_stopper(val_acc):
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    print("-" * 80)
    print(f"Training complete! Best val acc: {best_val_acc:.4f}")

    metrics = {
        "best_val_acc": best_val_acc,
        "total_classes": config.classes.get_total_classes(),
        "block_size": config.dataset.default_block_size,
        "model": "ByteSCANv2"
    }

    with open(os.path.join(config.paths.checkpoint_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    return model


def main():
    parser = argparse.ArgumentParser(description='Enhanced File Type Classification')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--block_size', type=int, default=None, help='Override block size')
    parser.add_argument('--backbone_path', type=str, default=None, help='Pretrained backbone path')
    parser.add_argument('--backbone_pretrained', action='store_true', help='Use pretrained backbone')
    parser.add_argument('--use_mixup', action='store_true', help='Use Mixup augmentation')
    parser.add_argument('--use_cutmix', action='store_true', help='Use CutMix augmentation')
    parser.add_argument('--mixup_alpha', type=float, default=0.2, help='Mixup alpha')
    parser.add_argument('--cutmix_alpha', type=float, default=1.0, help='CutMix alpha')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='Label smoothing')
    args = parser.parse_args()

    config = load_config(args.config)

    if args.block_size:
        config.dataset.default_block_size = args.block_size

    print(f"Loaded config: {config.classes.get_total_classes()} classes")

    scaler = None
    train(config, args)


if __name__ == "__main__":
    main()