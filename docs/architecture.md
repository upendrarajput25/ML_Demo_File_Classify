# ByteSCAN Architecture Diagram

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#4A90D9', 'primaryTextColor': '#fff', 'primaryBorderColor': '#2E5090'}}}%%
flowchart TB
    subgraph INPUT["INPUT LAYER"]
        A1["Raw Bytes<br/>[B, 4096]"]
    end

    subgraph EMBEDDING["STAGE 1: Byte Embedding"]
        A2["ByteEmbedding(256)<br/>256-dim learnable vector per byte"]
        A1 --> A2
    end

    subgraph PATCH["STAGE 2: Patch Extraction"]
        A3["Split into Patches<br/>512 bytes/patch, stride 256"]
        A2 --> A3
    end

    subgraph RESHAPE["Reshape for Conv1d"]
        A4["Permute: [B, patches, 512, 256]<br/>→ [B, 256, patches]"]
        A3 --> A4
    end

    subgraph BACKBONE["STAGE 3: 1D ResNet Backbone"]
        B1["Conv1d + BN + ReLU<br/>[256 → 64]"]
        B2["MaxPool1d<br/>k=7, s=2"]
        B3["ResNet Stage 1<br/>64 → 64, 2 blocks"]
        B4["ResNet Stage 2<br/>64 → 128, 2 blocks<br/>stride=2"]
        B5["ResNet Stage 3<br/>128 → 256, 2 blocks<br/>stride=2"]
        B6["ResNet Stage 4<br/>256 → 512, 2 blocks<br/>stride=2"]
        A4 --> B1 --> B2 --> B3 --> B4 --> B5 --> B6
    end

    subgraph PROJECT["STAGE 4: Projection"]
        P1["Linear(512 → 256)<br/>if needed"]
        B6 --> P1
    end

    subgraph TRANSFORMER["STAGE 5: Transformer Encoder"]
        T1["Add CLS Token<br/>[batch, 1, 256]"]
        T2["Positional Encoding<br/>sinusoidal / learnable / none"]
        T3["Transformer Layer 1"]
        T4["Transformer Layer 2"]
        T5["LayerNorm"]
        P1 --> T1 --> T2 --> T3 --> T4 --> T5
    end

    subgraph CLAZZ["STAGE 6: Classification"]
        C1["Extract CLS Output<br/>[batch, 256]"]
        C2["Linear(256 → 76)<br/>FC Classifier"]
        C3["Softmax → Probabilities"]
        T5 --> C1 --> C2 --> C3
    end

    subgraph OUTPUT["OUTPUT"]
        O1["Predicted Class<br/>& Confidence"]
        C3 --> O1
    end

    style INPUT fill:#E3F2FD,stroke:#1976D2,stroke-width:2px
    style EMBEDDING fill:#E8F5E9,stroke:#388E3C,stroke-width:2px
    style PATCH fill:#FFF3E0,stroke:#F57C00,stroke-width:2px
    style BACKBONE fill:#F3E5F5,stroke:#7B1FA2,stroke-width:2px
    style TRANSFORMER fill:#FFEBEE,stroke:#C62828,stroke-width:2px
    style CLAZZ fill:#E0F7FA,stroke:#00796B,stroke-width:2px
```

## Component Details

```mermaid
%%{init: {'theme': 'base'}}%%
flowchart LR
    subgraph RESIDUAL["Residual Block"]
        direction TB
        R1["Conv1d(in_ch → out_ch, k=3)"]
        R2["BatchNorm"]
        R3["ReLU"]
        R4["Conv1d(out_ch → out_ch, k=3)"]
        R5["BatchNorm"]
        R6["Add: input + output"]
        R7["ReLU"]
        R1 --> R2 --> R3 --> R4 --> R5 --> R6 --> R7
    end

    subgraph ATTENTION["Multi-Head Self-Attention"]
        direction TB
        Q["Q = X @ Wq"]
        K["K = X @ Wk"]
        V["V = X @ Wv"]
        QM["Query<br/>[B, heads, seq, dim/heads]"]
        KM["Key"]
        VM["Value"]
        Q --> QM
        K --> KM
        V --> VM
        SCORE["Attention Scores<br/>Q @ K^T / √dim"]
        SM["Softmax"]
        OUT["Output = attn @ V"]
        QM & KM --> SCORE --> SM --> OUT
    end
```

## Data Shapes Through Pipeline

```mermaid
%%{init: {'theme': 'base'}}%%
flowchart TB
    S1["Input: [B, 4096]<br/>Raw bytes"]
    S2["Embedding: [B, 4096, 256]<br/>256-dim per byte"]
    S3["Reshape: [B, 256, 4096]<br/>For Conv1d"]
    S4["Conv+Pool: [B, 64, 2048]"]
    S5["Stage 1: [B, 64, 2048]"]
    S6["Stage 2: [B, 128, 1024]<br/>stride=2"]
    S7["Stage 3: [B, 256, 512]<br/>stride=2"]
    S8["Stage 4: [B, 512, 256]<br/>stride=2"]
    S9["Reshape: [B, 256, 512]"]
    S10["Project: [B, 256, 512]<br/>512→256 if needed"]
    S11["Add CLS: [B, 257, 256]<br/>+1 for CLS token"]
    S12["Transformer: [B, 257, 256]<br/>×2 layers"]
    S13["CLS Output: [B, 256]<br/>Extract CLS token"]
    S14["Logits: [B, 76]<br/>76 classes"]
    S15["Probs: [B, 76]<br/>Softmax"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10 --> S11 --> S12 --> S13 --> S14 --> S15

    style S1 fill:#E3F2FD
    style S14 fill:#E8F5E9
    style S15 fill:#C8E6C9
```

## Transformer Block Detail

```mermaid
%%{init: {'theme': 'base'}}%%
flowchart TB
    TB1["Input: [B, 257, 256]"]
    TB2["LayerNorm"]
    TB3["Multi-Head Attention"]
    TB4["Add + Norm"]
    TB5["LayerNorm"]
    TB6["MLP: Linear→GELU→Linear"]
    TB7["Add + Norm"]
    TB8["Output: [B, 257, 256]"]

    TB1 --> TB2 --> TB3 --> TB4 --> TB5 --> TB6 --> TB7 --> TB8

    style TB3 fill:#FFEBEE,stroke:#C62828
    style TB6 fill:#FFF3E0,stroke:#F57C00
```

## Full Pipeline with 15 Patches

```mermaid
%%{init: {'theme': 'base'}}%%
flowchart TB
    subgraph WHOLE["ByteSCAN v2 Full Architecture"]
        direction TB
        IN["Bytes: [72, 69, 76, 76, 79, 32, ...]<br/>4096 total"]
        EM["ByteEmbedding<br/>4096 × 256 = 1M params"]
        PE["Patch Extract<br/>15 patches × 512 bytes"]
        RES["1D ResNet<br/>[64, 128, 256, 512]"]
        PRJ["Project<br/>512 → 256"]
        CLS["Prepend CLS<br/>token"]
        PE2["Positional<br/>Encoding"]
        TRA["Transformer<br/>2 layers, 8 heads"]
        LN["LayerNorm"]
        FC["FC(256→76)<br/>Softmax"]
        OUT["Predicted: PDF (92.3%)"]
    end

    IN --> EM --> PE --> RES --> PRJ --> CLS --> PE2 --> TRA --> LN --> FC --> OUT

    style WHOLE fill:#FAFAFA,stroke:#333
    style IN fill:#E3F2FD
    style OUT fill:#C8E6C9
    style TRA fill:#FFEBEE
    style RES fill:#F3E5F5
```