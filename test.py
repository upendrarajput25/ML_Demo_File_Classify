import torch
import argparse
import os
import json
import numpy as np
from torch.utils.data import DataLoader

from config_loader import load_config
from models.byte_scan_v2 import ByteSCANv2, count_parameters
from dataset import FileTypeDataset, AugmentationConfig, _get_num_workers


def load_checkpoint(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def evaluate_model(model, test_loader, device):
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0
    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item()

            probs = torch.softmax(output, dim=1)
            preds = output.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_probs = np.vstack(all_probs)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    avg_loss = total_loss / len(test_loader)
    accuracy = (all_preds == all_labels).mean()

    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }


def compute_metrics(predictions, labels, num_classes):
    metrics = {}

    # Per-class metrics
    true_positives = {}
    false_positives = {}
    false_negatives = {}
    class_names = {}

    for cls in range(num_classes):
        true_positives[cls] = np.sum((predictions == cls) & (labels == cls))
        false_positives[cls] = np.sum((predictions == cls) & (labels != cls))
        false_negatives[cls] = np.sum((predictions != cls) & (labels == cls))

        precision = true_positives[cls] / (true_positives[cls] + false_positives[cls] + 1e-10)
        recall = true_positives[cls] / (true_positives[cls] + false_negatives[cls] + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)

        metrics[f'class_{cls}'] = {
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'support': int(true_positives[cls] + false_negatives[cls])
        }

    # Overall metrics
    tp_total = sum(true_positives.values())
    fp_total = sum(false_positives.values())
    fn_total = sum(false_negatives.values())

    macro_precision = np.mean([m['precision'] for m in metrics.values()])
    macro_recall = np.mean([m['recall'] for m in metrics.values()])
    macro_f1 = np.mean([m['f1'] for m in metrics.values()])

    micro_precision = tp_total / (tp_total + fp_total + 1e-10)
    micro_recall = tp_total / (tp_total + fn_total + 1e-10)
    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall + 1e-10)

    metrics['overall'] = {
        'macro_precision': float(macro_precision),
        'macro_recall': float(macro_recall),
        'macro_f1': float(macro_f1),
        'micro_precision': float(micro_precision),
        'micro_recall': float(micro_recall),
        'micro_f1': float(micro_f1),
        'accuracy': float((predictions == labels).mean()),
        'total_samples': int(len(labels))
    }

    return metrics


def print_metrics(metrics, class_names=None, top_n=10):
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)

    overall = metrics['overall']
    print(f"\n📊 OVERALL METRICS:")
    print(f"   Accuracy:        {overall['accuracy']*100:.2f}%")
    print(f"   Macro F1:        {overall['macro_f1']*100:.2f}%")
    print(f"   Macro Precision: {overall['macro_precision']*100:.2f}%")
    print(f"   Macro Recall:    {overall['macro_recall']*100:.2f}%")
    print(f"   Micro F1:        {overall['micro_f1']*100:.2f}%")
    print(f"   Test Loss:       {metrics.get('loss', 0):.4f}")
    print(f"   Total Samples:   {overall['total_samples']:,}")

    if class_names:
        print(f"\n📈 TOP {top_n} CLASSES BY F1:")
        class_f1 = [(k, v['f1'], v['support']) for k, v in metrics.items() if k != 'overall']
        class_f1.sort(key=lambda x: x[1], reverse=True)

        for idx, (cls, f1, support) in enumerate(class_f1[:top_n]):
            name = class_names.get(cls, cls)
            print(f"   {idx+1:2d}. {name:15s} F1: {f1*100:6.2f}%  Support: {support:,}")

    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Test File Type Classification Model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='ckpt/best_model_v2.pth', help='Path to model checkpoint')
    parser.add_argument('--block_size', type=int, default=None, help='Block size (uses config default)')
    parser.add_argument('--test_split', type=str, default='test', help='Test split name (test/val)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for evaluation')
    parser.add_argument('--output', type=str, default='test_results.json', help='Output JSON file')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    config = load_config(args.config)

    if config.model.embed_dim % config.model.num_heads != 0:
        raise ValueError(f"embed_dim ({config.model.embed_dim}) must be divisible by num_heads ({config.model.num_heads})")

    device = config.device

    block_size = args.block_size if args.block_size else config.dataset.default_block_size
    data_dir = os.path.join(config.dataset.root_dir, "fft")

    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)
    print(f"\n📁 Configuration:")
    print(f"   Config:    {args.config}")
    print(f"   Checkpoint: {args.checkpoint}")
    print(f"   Block size: {block_size}")
    print(f"   Test split: {args.test_split}")

    print(f"\n🤖 Model:")
    num_classes = config.classes.get_total_classes()
    print(f"   Classes:          {num_classes}")
    print(f"   Embed dim:        {config.model.embed_dim}")
    print(f"   Backbone channels: {config.model.backbone_channels}")
    print(f"   Heads:            {config.model.num_heads}")
    print(f"   Layers:           {config.model.num_layers}")
    print(f"   Pos encoder:      {config.model.pos_encoder_type}")

    model = ByteSCANv2(
        num_classes=num_classes,
        embed_dim=config.model.embed_dim,
        backbone_channels=config.model.backbone_channels,
        num_heads=config.model.num_heads,
        num_transformer_layers=config.model.num_layers,
        dropout=config.model.dropout,
        pos_encoder_type=config.model.pos_encoder_type,
        max_patches=config.model.max_patches
    ).to(device)

    checkpoint = load_checkpoint(args.checkpoint, device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        epoch = checkpoint.get('epoch', 'N/A')
        val_acc = checkpoint.get('val_acc', 'N/A')
        print(f"\n📦 Checkpoint loaded:")
        print(f"   Epoch: {epoch}")
        print(f"   Val accuracy: {val_acc}")
    else:
        model.load_state_dict(checkpoint, strict=False)
        print(f"\n📦 Loaded backbone weights only")

    total_params = count_parameters(model)
    print(f"   Parameters: {total_params:,}")

    test_path = os.path.join(data_dir, f'{args.test_split}_{block_size}.npz')

    if not os.path.exists(test_path):
        print(f"\n⚠️ Test file not found: {test_path}")
        print("   Trying with val split instead...")
        test_path = os.path.join(data_dir, f'val_{block_size}.npz')

        if not os.path.exists(test_path):
            print(f"❌ Error: No test or validation data found!")
            print(f"   Expected: {data_dir}/test_{block_size}.npz or val_{block_size}.npz")
            return

    print(f"\n📂 Loading test data: {test_path}")

    test_dataset = FileTypeDataset(
        data_path=test_path,
        mode="val",
        block_size=block_size,
        kernel_size=config.dataset.kernel_size,
        overlap=config.dataset.overlap,
        augmentation=AugmentationConfig(enabled=False)
    )

    num_workers = _get_num_workers()
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        persistent_workers=num_workers > 0
    )

    print(f"   Test samples: {len(test_dataset)}")

    print("\n🔄 Running evaluation...")
    results = evaluate_model(model, test_loader, device)

    metrics = compute_metrics(
        results['predictions'],
        results['labels'],
        num_classes
    )

    metrics['loss'] = results['loss']

    class_names = config.classes.names if hasattr(config.classes, 'names') else {}
    print_metrics(metrics, class_names)

    results_output = {
        'config': {
            'num_classes': num_classes,
            'block_size': block_size,
            'checkpoint': args.checkpoint
        },
        'model_info': {
            'total_parameters': total_params
        },
        'metrics': metrics
    }

    with open(args.output, 'w') as f:
        json.dump(results_output, f, indent=2)

    print(f"\n💾 Results saved to: {args.output}")
    print("="*70)


if __name__ == "__main__":
    main()