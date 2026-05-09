import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class ByteEmbedding(nn.Module):
    def __init__(self, num_embeddings: int = 256, embedding_dim: int = 256):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x):
        return self.embedding(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: Optional[nn.Module] = None):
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


class ResNet1D(nn.Module):
    def __init__(
        self,
        in_channels: int = 256,
        channel_dims: list = None,
        depths: list = None,
        kernel_size: int = 27
    ):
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

    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        global_features = self.avgpool(x)
        return x, global_features


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional embeddings - learns position-independent representations."""
    def __init__(self, num_patches: int, d_model: int):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        return x + self.pos_embed[:, :x.size(1), :]


class NoPositionalEncoding(nn.Module):
    """No positional encoding - fully position-agnostic."""
    def forward(self, x):
        return x


def get_positional_encoder(encoder_type: str, d_model: int, num_patches: int = 32):
    """Factory function to get positional encoder."""
    if encoder_type == 'sinusoidal':
        return PositionalEncoding(d_model)
    elif encoder_type == 'learnable':
        return LearnablePositionalEncoding(num_patches, d_model)
    elif encoder_type == 'none':
        return NoPositionalEncoding()
    else:
        raise ValueError(f"Unknown positional encoder type: {encoder_type}")


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class EnhancedTransformerClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        pos_encoder_type: str = 'sinusoidal',  # 'sinusoidal', 'learnable', 'none'
        max_patches: int = 32
    ):
        super().__init__()
        self.pos_encoder_type = pos_encoder_type

        self.pos_encoder = get_positional_encoder(pos_encoder_type, embed_dim, max_patches)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio=4.0, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        B = x.shape[0]

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = self.pos_encoder(x)

        x = self.dropout(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        cls_output = x[:, 0]
        output = self.head(cls_output)
        return output


class ByteSCANv2(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        backbone_channels: list = None,
        backbone_depths: list = None,
        num_heads: int = 8,
        num_transformer_layers: int = 2,
        dropout: float = 0.1,
        pos_encoder_type: str = 'sinusoidal',
        max_patches: int = 32
    ):
        super().__init__()
        if backbone_channels is None:
            backbone_channels = [64, 128, 256, 512]
        if backbone_depths is None:
            backbone_depths = [2, 2, 2, 2]

        self.embedding = ByteEmbedding(num_embeddings=256, embedding_dim=embed_dim)
        self.backbone = ResNet1D(
            in_channels=embed_dim,
            channel_dims=backbone_channels,
            depths=backbone_depths,
            kernel_size=27
        )

        backbone_out_dim = backbone_channels[-1]

        if backbone_out_dim != embed_dim:
            self.proj = nn.Linear(backbone_out_dim, embed_dim)
        else:
            self.proj = nn.Identity()

        self.classifier = EnhancedTransformerClassifier(
            embed_dim=embed_dim,
            num_classes=num_classes,
            num_heads=num_heads,
            num_layers=num_transformer_layers,
            dropout=dropout,
            pos_encoder_type=pos_encoder_type,
            max_patches=max_patches
        )

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)

        features, _ = self.backbone(x)

        features = features.permute(0, 2, 1)
        features = self.proj(features)

        output = self.classifier(features)
        return output


class ByteSCANWithPretrain(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        backbone_channels: list = None,
        num_heads: int = 8,
        num_transformer_layers: int = 2,
        dropout: float = 0.1,
        pos_encoder_type: str = 'sinusoidal',
        max_patches: int = 32
    ):
        super().__init__()
        if backbone_channels is None:
            backbone_channels = [64, 128, 256, 512]

        self.embedding = ByteEmbedding(num_embeddings=256, embedding_dim=embed_dim)
        self.backbone = ResNet1D(
            in_channels=embed_dim,
            channel_dims=backbone_channels,
            depths=[2, 2, 2, 2],
            kernel_size=27
        )

        backbone_out_dim = backbone_channels[-1]

        if backbone_out_dim != embed_dim:
            self.proj = nn.Linear(backbone_out_dim, embed_dim)
        else:
            self.proj = nn.Identity()

        self.classifier = EnhancedTransformerClassifier(
            embed_dim=embed_dim,
            num_classes=num_classes,
            num_heads=num_heads,
            num_layers=num_transformer_layers,
            dropout=dropout,
            pos_encoder_type=pos_encoder_type,
            max_patches=max_patches
        )

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        features, _ = self.backbone(x)
        features = features.permute(0, 2, 1)
        features = self.proj(features)
        output = self.classifier(features)
        return output


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = ByteSCANv2(
        num_classes=76,
        embed_dim=256,
        backbone_channels=[64, 128, 256, 512],
        backbone_depths=[2, 2, 2, 2],
        num_heads=8,
        num_transformer_layers=2,
        dropout=0.1,
        pos_encoder_type='none'
    )
    print(f"ByteSCANv2 parameters: {count_parameters(model):,}")

    model2 = ByteSCANWithPretrain(
        num_classes=75,
        embed_dim=256,
        backbone_channels=[64, 128, 256, 512],
        num_heads=8,
        num_transformer_layers=2,
        pos_encoder_type='none'
    )
    print(f"ByteSCANWithPretrain parameters: {count_parameters(model2):,}")