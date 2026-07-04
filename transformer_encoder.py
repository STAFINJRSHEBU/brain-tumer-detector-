"""
Transformer Encoder Model for Brain Tumor Classification
Uses CNN feature extraction + Transformer Encoder for classification
Built from scratch - no pretrained weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence data."""

    def __init__(self, d_model, max_len=1024, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class TransformerEncoderModel(nn.Module):
    """
    Hybrid CNN + Transformer Encoder model.
    CNN extracts spatial features, which are serialized into patches
    and processed by a Transformer Encoder.
    """

    def __init__(self, num_classes=4, in_channels=3, d_model=256,
                 nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1):
        super(TransformerEncoderModel, self).__init__()
        self.model_name = "TransformerEncoder"

        # CNN backbone for feature extraction
        self.cnn_backbone = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, d_model, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.ReLU(inplace=True),
        )

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # Transformer Encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)

        # CLS token for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.GELU(),
            nn.Dropout(0.4), # Increased for strict regularization 
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # Extract CNN features
        features = self.cnn_backbone(x)  # (B, d_model, H', W')
        B, C, H, W = features.shape

        # Reshape to sequence: (B, H'*W', d_model)
        features = features.flatten(2).transpose(1, 2)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        features = torch.cat([cls_tokens, features], dim=1)

        # Add positional encoding
        features = self.pos_encoder(features)

        # Pass through Transformer Encoder
        features = self.transformer_encoder(features)
        features = self.layer_norm(features)

        # Use CLS token output for classification
        cls_output = features[:, 0]
        output = self.classifier(cls_output)
        return output

    def get_features(self, x):
        """Extract CNN feature maps (for Grad-CAM)."""
        return self.cnn_backbone(x)
