# ByteSCAN Architecture (Mermaid Diagrams)

This directory contains architecture diagrams for the ByteSCAN model.

## Files

- `architecture.md` - Mermaid source code for documentation
- `architecture.html` - Interactive HTML visualization with Mermaid.js

## View Diagrams

### Option 1: Open HTML (Recommended)
Open `architecture.html` in any web browser for interactive diagrams.

### Option 2: VS Code Mermaid Preview
Install "Markdown Preview Mermaid Support" extension in VS Code.
Open `architecture.md` and use Ctrl+Shift+V for preview.

### Option 3: Paste into Mermaid Editor
Copy content from `architecture.md` and paste into:
- https://mermaid.live
- https://mermaid.js.org/ecosystem/tutorials.html

## Quick Reference

```
┌─────────────────────────────────────────────────────────────────┐
│                     ByteSCAN Architecture                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Raw Bytes [B, 4096]                                            │
│         │                                                       │
│         ▼                                                       │
│  ByteEmbedding(256) → [B, 4096, 256]                           │
│         │                                                       │
│         ▼                                                       │
│  Patch Extract → 15 patches × 512 bytes                        │
│         │                                                       │
│         ▼                                                       │
│  Permute → [B, 256, 4096] (for Conv1d)                         │
│         │                                                       │
│         ▼                                                       │
│  1D ResNet Backbone:                                            │
│    Conv1d(256→64) → [B, 64, 2048]                              │
│    Stage1(64→64) → [B, 64, 2048]                               │
│    Stage2(64→128, stride2) → [B, 128, 1024]                    │
│    Stage3(128→256, stride2) → [B, 256, 512]                    │
│    Stage4(256→512, stride2) → [B, 512, 256]                    │
│         │                                                       │
│         ▼                                                       │
│  Permute → [B, 256, 512]                                       │
│         │                                                       │
│         ▼                                                       │
│  Project (512→256) → [B, 256, 512]                             │
│         │                                                       │
│         ▼                                                       │
│  Add CLS Token → [B, 257, 256]                                 │
│         │                                                       │
│         ▼                                                       │
│  Transformer × 2 layers → [B, 257, 256]                        │
│         │                                                       │
│         ▼                                                       │
│  LayerNorm → [B, 257, 256]                                     │
│         │                                                       │
│         ▼                                                       │
│  Extract CLS → [B, 256]                                        │
│         │                                                       │
│         ▼                                                       │
│  FC(256→76) → [B, 76]                                          │
│         │                                                       │
│         ▼                                                       │
│  Softmax → Probabilities                                        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Key Components

### ByteEmbedding
- Maps each byte (0-255) to a 256-dimensional vector
- Total parameters: 256 × 256 = 65,536

### ResNet1D Backbone
- 4 stages with 2 residual blocks each
- Channels: 64 → 128 → 256 → 512
- Each stage halves spatial dimension

### Transformer Encoder
- 2 layers (configurable)
- 8 attention heads
- GELU activation
- Learned CLS token for classification

### Classification Head
- Linear(256 → num_classes)
- Softmax for probability output