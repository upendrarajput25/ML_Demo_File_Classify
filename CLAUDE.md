# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ByteSCAN is a PyTorch-based ML project for classifying file types from raw byte fragments (512-4096 bytes). Uses 1D ResNet backbone + Transformer encoder architecture.

## Architecture

```
Input Bytes (0-255) → ByteEmbedding(256) → 1D ResNet → Transformer → FC Classifier
```

- **ByteEmbedding**: 256-dimensional learnable embedding for each byte value
- **ResNet1D**: 4 stages [64→128→256→512] with residual blocks, outputs spatial features
- **Transformer**: Multi-head self-attention with positional encoding, learns patch relationships
- **Classifier**: FC layer for class prediction

Key flow in `models/byte_scan_v2.py`:
1. `ByteEmbedding` converts byte tensor to embeddings
2. Permute to (B, C, seq_len) for Conv1d operations
3. `ResNet1D.forward()` returns both spatial features and global features
4. Only spatial features are used (shape: B, num_patches, 512)
5. Project to embed_dim if needed, then pass to Transformer

## Commands Quick Reference

```bash
# Install dependencies
pip install -r requirements.txt

# Create dataset from files
python create_dataset.py --input_dir ./data_set --output_dir ./dataset/fft

# Train model
python train_v2.py --config config.yaml

# Evaluate model
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth

# Run inference
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --file test.bin
```

## Dataset Creation

### Expected Folder Structure

```
data_set/
    png/
        file1.png
        file2.png
    gif/
        file1.gif
        file2.gif
    jpg/
        file1.jpg
        file2.jpg
    ...
```

### Dataset Creation Examples

```bash
# Create all block sizes with 50% overlap (RECOMMENDED - most training data)
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 512 1024 2048 4096 \
    --stride_ratio 0.5

# Single block size (faster, less disk space)
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 4096

# Higher overlap for more training samples
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 4096 \
    --stride_ratio 0.25

# No overlap (fastest, fewest samples)
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 4096 \
    --stride_ratio 1.0

# Limit samples per class (useful for large datasets)
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 4096 \
    --max_samples_per_class 10000

# Custom split ratios
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 4096 \
    --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1

# Verify file types using magic bytes
python create_dataset.py -i ./data_set -o ./dataset/fft \
    --block_sizes 4096 \
    --verify_type

# List discovered file types only (dry run)
python create_dataset.py -i ./data_set --list_types
```

### create_dataset.py Options

| Option | Description | Default |
|--------|-------------|---------|
| `--input_dir`, `-i` | Folder with file type subdirectories | (required) |
| `--output_dir`, `-o` | Output directory for NPZ files | (required) |
| `--block_sizes`, `-b` | Fragment sizes | 512 1024 2048 4096 |
| `--stride_ratio` | Overlap fraction (0.5=50% overlap) | 0.5 |
| `--max_samples_per_class` | Limit samples per class | unlimited |
| `--train_ratio`, `-tr` | Training split | 0.7 |
| `--val_ratio`, `-vr` | Validation split | 0.15 |
| `--test_ratio`, `-ter` | Test split | 0.15 |
| `--verify_type` | Verify file type via magic bytes | false |
| `--seed` | Random seed | 42 |
| `--no_shuffle` | Disable shuffling | false |
| `--quiet`, `-q` | Suppress verbose output | false |
| `--list_types` | List discovered types only | false |

## Training Pipeline

### Full Training Steps (Recommended)

**Step 1: Create dataset**
```bash
python create_dataset.py -i ./data_set -o ./dataset/fft --block_sizes 4096
```

**Step 2: Pretrain backbone (OPTIONAL but recommended)**
```bash
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone
```

**Step 3: Train full model**
```bash
python train_v2.py --config config.yaml \
    --backbone_pretrained \
    --backbone_path ckpt/backbone/FFT_RandomCrop_ResNet18.pth \
    --use_mixup --use_cutmix --label_smoothing 0.1
```

**Step 4: Evaluate**
```bash
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth
```

**Step 5: Run inference**
```bash
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --file test.bin
```

### Training Examples

```bash
# Basic training (no pretrained backbone)
python train_v2.py --config config.yaml

# With data augmentation only
python train_v2.py --config config.yaml --use_mixup

# Full training with all enhancements (RECOMMENDED)
python train_v2.py --config config.yaml \
    --use_mixup --use_cutmix --label_smoothing 0.1

# Use pretrained backbone
python train_v2.py --config config.yaml \
    --backbone_pretrained \
    --backbone_path ckpt/backbone/FFT_RandomCrop_ResNet18.pth

# With pretrained backbone + all enhancements (BEST)
python train_v2.py --config config.yaml \
    --backbone_pretrained \
    --backbone_path ckpt/backbone/FFT_RandomCrop_ResNet18.pth \
    --use_mixup --use_cutmix --label_smoothing 0.1

# Custom Mixup/CutMix alpha
python train_v2.py --config config.yaml \
    --use_mixup --use_cutmix \
    --mixup_alpha 0.3 --cutmix_alpha 1.5 \
    --label_smoothing 0.15

# Override block size from command line
python train_v2.py --config config.yaml --block_size 2048

# Custom label smoothing
python train_v2.py --config config.yaml \
    --use_mixup --use_cutmix \
    --label_smoothing 0.05
```

### train_v2.py Options

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Config file path | config.yaml |
| `--block_size` | Override block size | (from config) |
| `--backbone_path` | Pretrained backbone path | (none) |
| `--backbone_pretrained` | Use pretrained backbone | false |
| `--use_mixup` | Enable Mixup augmentation | false |
| `--use_cutmix` | Enable CutMix augmentation | false |
| `--mixup_alpha` | Mixup alpha parameter | 0.2 |
| `--cutmix_alpha` | CutMix alpha parameter | 1.0 |
| `--label_smoothing` | Label smoothing factor | 0.1 |

## Evaluation Examples

```bash
# Evaluate on validation set (default)
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth

# Evaluate on test set
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --test_split test

# Custom batch size
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --batch_size 256

# Custom block size
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --block_size 2048

# Save results to custom file
python test.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --output my_results.json
```

### test.py Options

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Config file path | config.yaml |
| `--checkpoint` | Model checkpoint path | ckpt/best_model_v2.pth |
| `--block_size` | Override block size | (from config) |
| `--test_split` | Split to evaluate | test |
| `--batch_size` | Batch size | 128 |
| `--output` | Output JSON file | test_results.json |

## Inference Examples

```bash
# Single file classification
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth --file test.bin

# Full file with sliding window
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth \
    --file test.bin --full_file --aggregation average

# Test middle of file
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth \
    --file test.bin --offset 10000

# Voting aggregation (for full file)
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth \
    --file test.bin --full_file --aggregation voting

# Show top 5 predictions
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth \
    --file test.bin --top_k 5

# Custom block size
python inference.py --config config.yaml --checkpoint ckpt/best_model_v2.pth \
    --file test.bin --block_size 2048
```

### inference.py Options

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Config file path | config.yaml |
| `--checkpoint` | Model checkpoint path | ckpt/best_model_v2.pth |
| `--file` | File to classify | (required) |
| `--block_size` | Override block size | (from config) |
| `--full_file` | Read entire file | false |
| `--chunk_stride` | Stride for sliding window | block_size |
| `--aggregation` | voting or average | voting |
| `--top_k` | Show top K predictions | 3 |
| `--offset` | Byte offset to start | 0 |

## Backbone Pretraining Examples

```bash
# Basic pretraining
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone

# Custom epochs
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone --epochs 50

# Custom learning rate
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone --lr 0.0005

# Fixed crop instead of random crop
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone \
    --crop_type FixedCrop

# Custom block size
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone \
    --block_size 2048

# Override data directory
python backbone_pretrain.py --config config.yaml --output_dir ckpt/backbone \
    --data_dir ./my_dataset/fft
```

### backbone_pretrain.py Options

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Config file path | config.yaml |
| `--data_dir` | Dataset directory | (from config) |
| `--output_dir` | Output directory | ckpt/backbone |
| `--block_size` | Block size | (from config) |
| `--batch_size` | Batch size | (from config) |
| `--epochs` | Number of epochs | 100 |
| `--lr` | Learning rate | 1e-3 |
| `--crop_type` | RandomCrop or FixedCrop | RandomCrop |
| `--device` | Device to use | cuda:0 |

## Model Variants

- `ByteSCANv2`: Full model with ResNet + Transformer
- `ByteSCANWithPretrain`: Same architecture, compatible with pretrained backbone weights

## Configuration

All settings in `config.yaml`. Key parameters:

### Model Config
```yaml
model:
  embed_dim: 256              # Embedding dimension
  backbone_channels: [64, 128, 256, 512]  # Channel dimensions
  backbone_depths: [2, 2, 2, 2]  # Depth per stage
  num_heads: 8                # Attention heads
  num_layers: 2               # Transformer layers
  dropout: 0.1                 # Dropout rate
  pos_encoder_type: 'none'     # 'sinusoidal', 'learnable', 'none'
  max_patches: 32              # Max patches for learnable pos encoding
```

### Training Config
```yaml
training:
  epochs: 100
  batch_size: 128
  learning_rate: 0.001
  weight_decay: 0.0001
  early_stop_patience: 11
  augmentation:
    enabled: true
    byte_corruption_rate: 0.05
    truncate_fragments: true
    truncate_min_ratio: 0.5
    random_position: true       # Enable position-agnostic training
    position_context: 0.5
```

### Dataset Config
```yaml
dataset:
  root_dir: "dataset"
  block_sizes: [512, 1024, 2048, 4096]
  default_block_size: 4096
  kernel_size: 512
  overlap: true
```

## Position-Agnostic Classification

To classify fragments from **any position** (not just beginning):
1. Set `model.pos_encoder_type: 'none'` in config.yaml
2. Set `training.augmentation.random_position: true`
3. Retrain the model

This removes positional bias so the model learns content patterns regardless of file position.

## Position Modes

### Position-Agnostic Mode (Current - Recommended)

Use when you need to classify fragments from **ANY position** in a file (beginning, middle, end).

```yaml
model:
  pos_encoder_type: 'none'       # Removes position signals

training:
  augmentation:
    random_position: true         # Random crops during training
    position_context: 0.5          # Sample from up to 50% of file
```

**Use cases:**
- Unknown file fragment location
- Classify middle or end fragments
- Forensic file analysis
- Partial/corrupted file recovery

### Position-Aware Mode

Use when you **only** need to classify file **beginnings**.

```yaml
model:
  pos_encoder_type: 'sinusoidal'  # or 'learnable'

training:
  augmentation:
    random_position: false        # Always use file beginning
```

**Use cases:**
- Fast file type detection by header only
- File upload validation
- Known file format verification

### Mode Comparison

| Feature | Position-Agnostic | Position-Aware |
|---------|-------------------|----------------|
| `pos_encoder_type` | `'none'` | `'sinusoidal'` or `'learnable'` |
| `random_position` | `true` | `false` |
| Works on beginning | Yes | Yes |
| Works on middle | Yes | No |
| Works on end | Yes | No |
| Training data needed | More diverse | File headers only |

### Quick Switch

To **change modes**, modify config.yaml and retrain:

```bash
# For position-agnostic (any position)
sed -i "s/pos_encoder_type: 'sinusoidal'/pos_encoder_type: 'none'/" config.yaml
sed -i "s/random_position: false/random_position: true/" config.yaml

# For position-aware (beginning only)
sed -i "s/pos_encoder_type: 'none'/pos_encoder_type: 'sinusoidal'/" config.yaml
sed -i "s/random_position: true/random_position: false/" config.yaml
```

**Your current config is set to Position-Agnostic Mode.**

## Dataset Format

NPZ files with `x` (bytes as int64) and `y` (labels as int64):
```
dataset/fft/
    train_512.npz, val_512.npz, test_512.npz
    train_1024.npz, val_1024.npz, test_1024.npz
    train_2048.npz, val_2048.npz, test_2048.npz
    train_4096.npz, val_4096.npz, test_4096.npz
    class_mapping.json
```

## Key Implementation Details

- **Dataset creation**: `create_dataset.py` extracts all fragments using sliding window
- **Patch extraction**: Fragments split into overlapping patches (kernel_size=512, stride=256)
- **Augmentation**: Applied in `dataset.py`'s `FileTypeDataset._augment()` during training only
- **Mixup/CutMix**: Applied per-batch in `train_epoch_v2()` (50% probability each)
- **AMP**: Automatically disabled on CPU (checked via `is_amp_available`)
- **Early stopping**: Tracks validation accuracy (not loss)

## File Responsibilities

| File | Purpose |
|------|---------|
| `config_loader.py` | YAML parsing into dataclasses, validates config keys |
| `dataset.py` | `FileTypeDataset`, `create_dataloaders()`, Mixup/CutMix |
| `models/byte_scan_v2.py` | Model architectures: ByteEmbedding, ResNet1D, Transformer |
| `create_dataset.py` | Create NPZ datasets from folder-structured file collections |
| `train_v2.py` | Training loop with AMP, label smoothing, early stopping |
| `inference.py` | Single fragment or sliding-window prediction |
| `test.py` | Evaluation with per-class and macro/micro metrics |
| `backbone_pretrain.py` | Backbone pretraining on 512-byte fragments |

## Common Issues

- Wrong parameter names in model instantiation: use `backbone_channels` and `num_transformer_layers` (not `cnn_channels` or `num_layers`)
- Byte embedding expects int64 tensor, not float
- Load checkpoint with `strict=False` for backward compatibility
- On Windows, DataLoader uses `num_workers=0` to avoid multiprocessing issues
