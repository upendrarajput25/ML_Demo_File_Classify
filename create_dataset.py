"""
Dataset Creation Script for ByteSCAN

Creates NPZ datasets from folder-structured file collections.
Expected folder structure:
    data_dir/
        png/
            file1.png
            file2.png
        gif/
            file1.gif
        jpg/
            file1.jpg
        ...

Usage:
    python create_dataset.py --input_dir ./data_set --output_dir ./dataset/fft --block_sizes 512 1024 2048 4096

Author: ByteSCAN
"""

import argparse
import os
import sys
import random
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


@dataclass
class DatasetConfig:
    """Configuration for dataset creation."""
    input_dir: str
    output_dir: str
    block_size: int = 4096
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    min_file_size: int = 128  # Minimum bytes to be considered valid
    max_samples_per_class: Optional[int] = None  # None = unlimited
    shuffle: bool = True
    seed: int = 42
    num_workers: int = 0
    verbose: bool = True


class FileTypeClassifier:
    """Infers file type from content when extension is unreliable."""

    MAGIC_SIGNATURES = {
        'pdf': [(b'%PDF', 0)],
        'png': [(b'\x89PNG\r\n\x1a\n', 0)],
        'jpg': [(b'\xff\xd8\xff', 0)],
        'gif': [(b'GIF87a', 0), (b'GIF89a', 0)],
        'bmp': [(b'BM', 0)],
        'zip': [(b'PK\x03\x04', 0), (b'PK\x05\x06', 0)],
        'gz': [(b'\x1f\x8b', 0)],
        'bz2': [(b'BZ', 0)],
        '7z': [(b'7z\xbc\xaf\x27\x1c', 0)],
        'rar': [(b'Rar!\x1a\x07', 0)],
        'tar': [(b'ustar', 257)],
        'xz': [(b'\xfd7zXZ\x00', 0)],
        'mp3': [(b'ID3', 0), (b'\xff\xfb', 0), (b'\xff\xf3', 0), (b'\xff\xf2', 0)],
        'mp4': [(b'\x00\x00\x00', 0), (b'ftyp', 4)],
        'avi': [(b'RIFF', 0), (b'AVI ', 8)],
        'mkv': [(b'\x1a\x45\xdf\xa3', 0)],
        'webm': [(b'\x1a\x45\xdf\xa3', 0)],
        'flac': [(b'fLaC', 0)],
        'ogg': [(b'OggS', 0)],
        'wav': [(b'RIFF', 0), (b'WAVE', 8)],
        'aac': [(b'\xff\xf1', 0), (b'\xff\xf9', 0)],
        'm4a': [(b'ftyp', 4)],
        'wma': [(b'\x30\x26\xb2\x1c\x85', 0)],
        'aiff': [(b'FORM', 0), (b'AIFF', 8)],
        'elf': [(b'\x7fELF', 0)],
        'class': [(b'\xca\xfe\xba\xbe', 0)],
        'jar': [(b'PK\x03\x04', 0), (b'\x50\x4b\x03\x04', 0)],
        'apk': [(b'PK\x03\x04', 0)],
        'dex': [(b'dex\n', 0)],
        'html': [(b'<html', 0), (b'<!DOCTYPE', 0), (b'<head', 0)],
        'xml': [(b'<?xml', 0)],
        'json': [(b'{', 0), (b'[', 0)],
        'txt': [],  # Text files have no magic bytes
        'sh': [(b'#!/bin/bash', 0), (b'#!/bin/sh', 0)],
        'exe': [(b'MZ', 0)],
        'dll': [(b'MZ', 0)],
        'so': [(b'\x7fELF', 0)],
        'dat': [],  # Generic data
        'log': [],  # Log files
    }

    @classmethod
    def detect_type(cls, data: bytes, filename: str = "") -> Optional[str]:
        """Detect file type from content using magic bytes."""
        ext = Path(filename).suffix.lower().lstrip('.')

        for file_type, signatures in cls.MAGIC_SIGNATURES.items():
            for sig, offset in signatures:
                if data.startswith(sig, offset):
                    return file_type

        return ext if ext else None

    @classmethod
    def is_valid_file_type(cls, file_type: str) -> bool:
        """Check if file type is recognized."""
        return file_type is not None and file_type in cls.MAGIC_SIGNATURES


class FileFragmentDataset(Dataset):
    """Dataset that extracts fragments from files."""

    def __init__(
        self,
        file_fragments: List[Tuple[bytes, str]],
        block_size: int = 4096,
        transform=None
    ):
        self.file_fragments = file_fragments
        self.block_size = block_size
        self.transform = transform

    def __len__(self):
        return len(self.file_fragments)

    def __getitem__(self, idx):
        data, label = self.file_fragments[idx]

        # Convert to tensor
        data = np.frombuffer(data, dtype=np.uint8)
        if len(data) < self.block_size:
            data = np.pad(data, (0, self.block_size - len(data)), constant_values=0)

        data = torch.from_numpy(data).long()
        label = torch.tensor(label).long()

        return data, label


def discover_file_types(input_dir: str, verbose: bool = True) -> Dict[str, List[Path]]:
    """
    Discover all file types and their files from directory structure.

    Directory structure assumed:
        input_dir/
            png/
                file1.png
            gif/
                file1.gif
            ...

    Returns:
        Dict mapping file_type -> list of file paths
    """
    input_path = Path(input_dir)

    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    file_types = {}

    # Scan all subdirectories
    for subdir in input_path.iterdir():
        if not subdir.is_dir():
            continue

        file_type = subdir.name.lower()
        files = list(subdir.glob('*.*'))  # All files in directory

        if files:
            file_types[file_type] = files

    if verbose:
        print(f"\nDiscovered {len(file_types)} file types:")
        for ftype, files in sorted(file_types.items()):
            print(f"  {ftype:15s}: {len(files):,} files")

    return file_types


def extract_fragments_multi_size(
    file_path: Path,
    block_sizes: List[int],
    min_size: int = 128,
    stride_ratio: float = 0.5,
    verify_type: bool = False
) -> Dict[int, List[bytes]]:
    """
    Extract ALL fragments using sliding window from a single file.

    Args:
        file_path: Path to file
        block_sizes: List of block sizes to extract (e.g., [512, 1024, 2048, 4096])
        min_size: Minimum file size to process
        stride_ratio: Stride as fraction of block_size (0.5 = 50% overlap)
        verify_type: Whether to verify file type via magic bytes

    Returns:
        Dict mapping block_size -> list of byte fragments
    """
    try:
        file_size = file_path.stat().st_size
        if file_size < min_size:
            return {bs: [] for bs in block_sizes}

        with open(file_path, 'rb') as f:
            data = f.read()

        # Verify type if requested
        if verify_type:
            detected = FileTypeClassifier.detect_type(data, file_path.name)
            folder_type = file_path.parent.name.lower()
            if detected and detected != folder_type:
                return {bs: [] for bs in block_sizes}

        result = {}

        for block_size in block_sizes:
            fragments = []
            stride = int(block_size * stride_ratio)

            # Sliding window extraction
            for start in range(0, file_size - block_size + 1, stride):
                fragment = data[start:start + block_size]
                fragments.append(fragment)

            # If file is smaller than block_size, use whatever we have (padded)
            if not fragments and file_size > 0:
                fragments.append(data[:block_size] if len(data) >= block_size else data)

            result[block_size] = fragments

        return result

    except (IOError, OSError, PermissionError):
        return {bs: [] for bs in block_sizes}


def extract_fragments(
    file_path: Path,
    block_size: int,
    min_size: int = 128,
    verify_type: bool = False
) -> List[bytes]:
    """
    Extract fragments from a single file at a single block size.

    Args:
        file_path: Path to file
        block_size: Size of each fragment
        min_size: Minimum file size to process
        verify_type: Whether to verify file type via magic bytes

    Returns:
        List of byte fragments
    """
    result = extract_fragments_multi_size(
        file_path, [block_size], min_size, verify_type=verify_type
    )
    return result.get(block_size, [])


def create_class_mapping(file_types: Dict[str, List[Path]]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Create class index mapping."""
    sorted_types = sorted(file_types.keys())
    class_to_idx = {ftype: idx for idx, ftype in enumerate(sorted_types)}
    idx_to_class = {idx: ftype for ftype, idx in class_to_idx.items()}
    return class_to_idx, idx_to_class


def split_data(
    fragments: List[Tuple[bytes, int]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    shuffle: bool = True,
    seed: int = 42
) -> Tuple[List, List, List]:
    """Split fragments into train/val/test sets."""
    if shuffle:
        random.seed(seed)
        random.shuffle(fragments)

    n = len(fragments)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_data = fragments[:n_train]
    val_data = fragments[n_train:n_train + n_val]
    test_data = fragments[n_train + n_val:]

    return train_data, val_data, test_data


def create_npz_dataset(
    data: List[Tuple[bytes, int]],
    output_path: str,
    block_size: int,
    verbose: bool = True
):
    """Create NPZ file from fragment list."""
    if not data:
        if verbose:
            print(f"  No data for {output_path}, skipping...")
        return False

    x_data = []
    y_data = []

    for bytes_data, label in tqdm(data, desc=f"  Processing", leave=False):
        arr = np.frombuffer(bytes_data, dtype=np.uint8)
        if len(arr) < block_size:
            arr = np.pad(arr, (0, block_size - len(arr)), constant_values=0)
        x_data.append(arr.astype(np.int64))
        y_data.append(label)

    x_data = np.array(x_data, dtype=np.int64)
    y_data = np.array(y_data, dtype=np.int64)

    np.savez(output_path, x=x_data, y=y_data)

    if verbose:
        print(f"  Saved: {output_path} ({len(x_data):,} samples, {x_data.nbytes / 1024 / 1024:.1f} MB)")

    return True


def print_class_distribution(
    class_to_idx: Dict[str, int],
    idx_to_class: Dict[int, str],
    all_fragments: List[Tuple[bytes, int]],
    block_size: int
):
    """Print distribution of classes."""
    counts = defaultdict(int)
    for _, label in all_fragments:
        counts[label] += 1

    print(f"\nClass Distribution (block_size={block_size}):")
    print("-" * 50)
    for idx in sorted(counts.keys()):
        class_name = idx_to_class[idx]
        count = counts[idx]
        print(f"  {class_name:15s}: {count:,} samples")
    print("-" * 50)
    print(f"  Total:          {len(all_fragments):,} samples")


def main():
    parser = argparse.ArgumentParser(
        description='Create ByteSCAN dataset from folder-structured file collection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract ALL fragments using sliding window (default 50% overlap)
  python create_dataset.py --input_dir ./data_set --output_dir ./dataset/fft \\
      --block_sizes 512 1024 2048 4096

  # Lower overlap (faster, fewer samples)
  python create_dataset.py -i ./data_set -o ./dataset/fft --stride_ratio 0.25

  # No overlap (stride = block_size)
  python create_dataset.py -i ./data_set -o ./dataset/fft --stride_ratio 1.0
        """
    )

    # Input/Output
    parser.add_argument('--input_dir', '-i', type=str, required=True,
                        help='Input directory containing file type subfolders')
    parser.add_argument('--output_dir', '-o', type=str, required=True,
                        help='Output directory for NPZ files')
    parser.add_argument('--block_sizes', '-b', type=int, nargs='+', default=[512, 1024, 2048, 4096],
                        help='Block sizes for fragments (default: 512 1024 2048 4096)')

    # Dataset split
    parser.add_argument('--train_ratio', '-tr', type=float, default=0.7,
                        help='Training set ratio (default: 0.7)')
    parser.add_argument('--val_ratio', '-vr', type=float, default=0.15,
                        help='Validation set ratio (default: 0.15)')
    parser.add_argument('--test_ratio', '-ter', type=float, default=0.15,
                        help='Test set ratio (default: 0.15)')

    # Filtering
    parser.add_argument('--min_file_size', type=int, default=128,
                        help='Minimum file size in bytes (default: 128)')
    parser.add_argument('--max_samples_per_class', type=int, default=None,
                        help='Maximum samples per class (default: unlimited)')
    parser.add_argument('--stride_ratio', type=float, default=0.5,
                        help='Stride as fraction of block_size (0.5=50%% overlap, default: 0.5)')
    parser.add_argument('--verify_type', action='store_true',
                        help='Verify file type using magic bytes')

    # Other options
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--no_shuffle', action='store_true',
                        help='Disable shuffling')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress verbose output')
    parser.add_argument('--list_types', action='store_true',
                        help='Only list discovered file types and exit')

    args = parser.parse_args()

    # Validate split ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 0.001:
        print(f"ERROR: Split ratios must sum to 1.0 (got {total_ratio})")
        sys.exit(1)

    # Validate block sizes
    valid_sizes = [512, 1024, 2048, 4096]
    for bs in args.block_sizes:
        if bs not in valid_sizes:
            print(f"ERROR: Invalid block size {bs}. Must be one of {valid_sizes}")
            sys.exit(1)

    args.block_sizes = sorted(args.block_sizes)  # Process in order

    verbose = not args.quiet

    if verbose:
        print("=" * 60)
        print("ByteSCAN Dataset Creator")
        print("=" * 60)
        print(f"Input directory:  {args.input_dir}")
        print(f"Output directory: {args.output_dir}")
        print(f"Block sizes:     {args.block_sizes}")
        print(f"Split ratios:    train={args.train_ratio}, val={args.val_ratio}, test={args.test_ratio}")

    # Discover file types
    file_types = discover_file_types(args.input_dir, verbose)

    if not file_types:
        print("ERROR: No file types found in input directory")
        sys.exit(1)

    # List types and exit if requested
    if args.list_types:
        print("\nDiscovered file types:")
        for ftype in sorted(file_types.keys()):
            print(f"  - {ftype}")
        sys.exit(0)

    # Create class mapping (same for all block sizes)
    class_to_idx, idx_to_class = create_class_mapping(file_types)
    num_classes = len(class_to_idx)

    if verbose:
        print(f"\nClass mapping created ({num_classes} classes)")
        for ftype, idx in sorted(class_to_idx.items(), key=lambda x: x[1]):
            print(f"  {idx:2d}: {ftype}")

    # Extract fragments from all files at all block sizes
    if verbose:
        print(f"\nExtracting fragments for block sizes: {args.block_sizes}...")

    # Store fragments per block size
    fragments_by_size = {bs: [] for bs in args.block_sizes}

    for file_type, files in tqdm(file_types.items(), desc="File types", leave=False):
        class_idx = class_to_idx[file_type]

        # Limit samples per class if requested
        processed_files = files
        if args.max_samples_per_class:
            random.seed(args.seed)
            processed_files = random.sample(files, min(len(files), args.max_samples_per_class))

        for file_path in tqdm(processed_files, desc=f"  {file_type}", leave=False):
            # Extract fragments at all block sizes in one file read
            multi_fragments = extract_fragments_multi_size(
                file_path,
                args.block_sizes,
                args.min_file_size,
                stride_ratio=args.stride_ratio,
                verify_type=args.verify_type
            )

            # Store fragments for each block size
            for block_size, frags in multi_fragments.items():
                for fragment in frags:
                    fragments_by_size[block_size].append((fragment, class_idx))

    if verbose:
        total = sum(len(frags) for frags in fragments_by_size.values())
        print(f"\nTotal fragments extracted: {total:,}")
        for bs in args.block_sizes:
            print(f"  {bs:,} bytes: {len(fragments_by_size[bs]):,} fragments")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save master class mapping (same for all block sizes)
    mapping_path = os.path.join(args.output_dir, 'class_mapping.json')
    import json
    mapping_data = {
        'class_to_idx': class_to_idx,
        'idx_to_class': idx_to_class,
        'num_classes': num_classes,
        'block_sizes': args.block_sizes,
        'description': 'File type classification dataset for ByteSCAN'
    }
    with open(mapping_path, 'w') as f:
        json.dump(mapping_data, f, indent=2)
    if verbose:
        print(f"\nClass mapping saved: {mapping_path}")

    # Create NPZ files for each block size
    if verbose:
        print("\nCreating NPZ files...")

    for block_size in args.block_sizes:
        fragments = fragments_by_size[block_size]

        if len(fragments) == 0:
            if verbose:
                print(f"\n  Skipping block_size {block_size} - no fragments")
            continue

        if verbose:
            print(f"\n  Processing block_size={block_size} ({len(fragments):,} fragments)")

        # Print class distribution
        print_class_distribution(class_to_idx, idx_to_class, fragments, block_size)

        # Split into train/val/test
        train_data, val_data, test_data = split_data(
            fragments,
            args.train_ratio,
            args.val_ratio,
            args.test_ratio,
            shuffle=not args.no_shuffle,
            seed=args.seed
        )

        if verbose:
            print(f"    Train: {len(train_data):,} samples")
            print(f"    Val:   {len(val_data):,} samples")
            print(f"    Test:  {len(test_data):,} samples")

        # Create NPZ files
        create_npz_dataset(
            train_data,
            os.path.join(args.output_dir, f'train_{block_size}.npz'),
            block_size,
            verbose
        )

        create_npz_dataset(
            val_data,
            os.path.join(args.output_dir, f'val_{block_size}.npz'),
            block_size,
            verbose
        )

        create_npz_dataset(
            test_data,
            os.path.join(args.output_dir, f'test_{block_size}.npz'),
            block_size,
            verbose
        )

    # Summary
    if verbose:
        print("\n" + "=" * 60)
        print("Dataset Creation Complete!")
        print("=" * 60)
        print(f"Output directory: {args.output_dir}")
        print(f"Block sizes:      {args.block_sizes}")
        print(f"Total classes:     {num_classes}")
        print()
        print("Created files:")
        for bs in args.block_sizes:
            for split in ['train', 'val', 'test']:
                npz_path = os.path.join(args.output_dir, f'{split}_{bs}.npz')
                if os.path.exists(npz_path):
                    size_mb = os.path.getsize(npz_path) / 1024 / 1024
                    print(f"  {split}_{bs}.npz ({size_mb:.1f} MB)")
        print()
        print("To use with ByteSCAN:")
        print(f"  1. Update config.yaml: set dataset.root_dir to '{args.output_dir}'")
        print(f"  2. Update config.yaml: set classes.num_classes to {num_classes}")
        print(f"  3. Update config.yaml: set dataset.block_sizes to {args.block_sizes}")
        print(f"  4. Run training: python train_v2.py --config config.yaml")


if __name__ == "__main__":
    main()
