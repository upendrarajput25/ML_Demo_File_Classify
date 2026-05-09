import torch
import argparse
import os
import numpy as np

from config_loader import load_config
from models.byte_scan_v2 import ByteSCANv2


def load_checkpoint(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def predict_single(model, data, device):
    model.eval()
    with torch.no_grad():
        data = data.to(device)
        output = model(data)
        probs = torch.softmax(output, dim=1)
        pred_class = output.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()
    return pred_class, confidence, probs


def predict_aggregate(model, data, device, aggregation: str = "voting"):
    model.eval()
    all_preds = []
    all_probs = []

    batch_size = 32
    for i in range(0, data.size(0), batch_size):
        batch = data[i:i+batch_size]
        with torch.no_grad():
            batch = batch.to(device)
            output = model(batch)
            probs = torch.softmax(output, dim=1)
            preds = output.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.append(probs.cpu())

    all_probs = torch.cat(all_probs, dim=0)

    if aggregation == "voting":
        pred_counts = {}
        for p in all_preds:
            pred_counts[p] = pred_counts.get(p, 0) + 1
        pred_class = max(pred_counts, key=pred_counts.get)
        avg_confidence = all_probs[:, pred_class].mean().item()
    elif aggregation == "average":
        avg_probs = all_probs.mean(dim=0)
        pred_class = avg_probs.argmax().item()
        avg_confidence = avg_probs[pred_class].item()
    else:
        pred_class = all_preds[0]
        avg_confidence = all_probs[0, pred_class].item()

    return pred_class, avg_confidence, len(all_preds)


def load_fragment(file_path: str, block_size: int, kernel_size: int = 512, overlap: bool = True, offset: int = 0):
    with open(file_path, 'rb') as f:
        f.seek(offset)
        data = f.read(block_size)

    if len(data) == 0:
        raise ValueError(f"File is empty or offset {offset} is past end of file")

    byte_data = np.frombuffer(data, dtype=np.uint8)

    if len(byte_data) < block_size:
        byte_data = np.pad(byte_data, (0, block_size - len(byte_data)), constant_values=0)

    if overlap:
        stride = kernel_size // 2
    else:
        stride = kernel_size

    patches = []
    for i in range(0, len(byte_data) - kernel_size + 1, stride):
        patch = byte_data[i:i + kernel_size]
        patches.append(patch)

    if len(patches) == 0:
        patches = [byte_data[:kernel_size]]

    patches = np.array(patches, dtype=np.int64)
    tensor = torch.from_numpy(patches).long()

    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)

    return tensor


def load_fragments_sliding_window(file_path: str, block_size: int, kernel_size: int = 512, overlap: bool = True, chunk_stride: int = None):
    with open(file_path, 'rb') as f:
        data = f.read()

    total_len = len(data)
    chunk_stride = chunk_stride or block_size

    all_patches = []

    for start in range(0, total_len, chunk_stride):
        end = min(start + block_size, total_len)
        chunk = data[start:end]

        byte_data = np.frombuffer(chunk, dtype=np.uint8)

        if len(byte_data) < block_size:
            byte_data = np.pad(byte_data, (0, block_size - len(byte_data)), constant_values=0)

        if overlap:
            stride = kernel_size // 2
        else:
            stride = kernel_size

        patches = []
        for i in range(0, len(byte_data) - kernel_size + 1, stride):
            patch = byte_data[i:i + kernel_size]
            patches.append(patch)

        if len(patches) == 0:
            patches = [byte_data[:kernel_size]]

        all_patches.extend(patches)

    all_patches = np.array(all_patches, dtype=np.int64)
    tensor = torch.from_numpy(all_patches).long()

    return tensor


def main():
    parser = argparse.ArgumentParser(description='File Type Inference')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='ckpt/best_model_v2.pth', help='Path to model checkpoint')
    parser.add_argument('--file', type=str, required=True, help='File to classify')
    parser.add_argument('--block_size', type=int, default=None, help='Block size for fragment (uses config default if not specified)')
    parser.add_argument('--full_file', action='store_true', help='Read entire file with sliding window (default: first block_size only)')
    parser.add_argument('--chunk_stride', type=int, default=None, help='Stride between chunks when using --full_file (default: block_size)')
    parser.add_argument('--aggregation', type=str, default='voting', choices=['voting', 'average'], help='Aggregation method for multiple predictions')
    parser.add_argument('--top_k', type=int, default=3, help='Show top K predictions')
    parser.add_argument('--offset', type=int, default=None, help='Byte offset to start reading from (for testing middle fragments)')
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.exists(args.file):
        raise FileNotFoundError(f"File not found: {args.file}")

    config = load_config(args.config)

    if config.model.embed_dim % config.model.num_heads != 0:
        raise ValueError(f"embed_dim ({config.model.embed_dim}) must be divisible by num_heads ({config.model.num_heads})")

    device = config.device

    block_size = args.block_size if args.block_size else config.dataset.default_block_size
    kernel_size = config.dataset.kernel_size
    overlap = config.dataset.overlap

    print(f"Loading model with {config.classes.get_total_classes()} classes...")
    print(f"Using block_size: {block_size}, kernel_size: {kernel_size}, overlap: {overlap}")
    print(f"Positional encoding: {config.model.pos_encoder_type}")

    model = ByteSCANv2(
        num_classes=config.classes.get_total_classes(),
        embed_dim=config.model.embed_dim,
        backbone_channels=config.model.backbone_channels,
        num_heads=config.model.num_heads,
        num_transformer_layers=config.model.num_layers,
        dropout=config.model.dropout,
        pos_encoder_type=config.model.pos_encoder_type,
        max_patches=config.model.max_patches
    ).to(device)

    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)

    print(f"Loading file: {args.file}")

    if args.full_file:
        print(f"Reading entire file with sliding window (stride: {args.chunk_stride or block_size})")
        data = load_fragments_sliding_window(
            args.file,
            block_size,
            kernel_size,
            overlap,
            args.chunk_stride
        )
        pred_class, confidence, num_chunks = predict_aggregate(model, data, device, args.aggregation)
        print(f"Analyzed {num_chunks} patches across entire file")
    else:
        data = load_fragment(args.file, block_size, kernel_size, overlap, args.offset)
        print(f"Loaded {data.shape[0]} patches of size {data.shape[1]}")
        if args.offset:
            print(f"Reading from offset: {args.offset} bytes")
        pred_class, confidence, _ = predict_single(model, data, device)

    class_name = config.classes.get_class_name(pred_class)
    print(f"\n{'='*40}")
    print(f"Predicted class: {class_name} (index: {pred_class})")
    print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")

    if args.full_file:
        print(f"Aggregation: {args.aggregation}")

    if confidence < 0.5:
        print("\n⚠️ Low confidence! Consider using --full_file to analyze more of the file.")

    print(f"{'='*40}")


if __name__ == "__main__":
    main()