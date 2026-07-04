"""
Attention CNN Model with CBAM (Convolutional Block Attention Module)
Built from scratch - no pretrained weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel Attention Module using both avg-pool and max-pool."""

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = torch.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    """Spatial Attention Module using channel-wise pooling."""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = torch.sigmoid(self.conv(combined))
        return x * attention


class CBAMBlock(nn.Module):
    """CBAM: Convolutional Block Attention Module."""

    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAMBlock, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class AttentionConvBlock(nn.Module):
    """Conv block with CBAM attention and residual connection."""

    def __init__(self, in_channels, out_channels, stride=1):
        super(AttentionConvBlock, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.cbam = CBAMBlock(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv(x)
        out = self.cbam(out)
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class AttentionCNN(nn.Module):
    """
    CNN with CBAM (Convolutional Block Attention Module).
    Applies both channel and spatial attention after every conv block.
    """

    def __init__(self, num_classes=4, in_channels=3):
        super(AttentionCNN, self).__init__()
        self.model_name = "AttentionCNN"

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )

        # Attention-enhanced residual blocks
        self.layer1 = nn.Sequential(
            AttentionConvBlock(64, 64),
            AttentionConvBlock(64, 64)
        )
        self.layer2 = nn.Sequential(
            AttentionConvBlock(64, 128, stride=2),
            AttentionConvBlock(128, 128)
        )
        self.layer3 = nn.Sequential(
            AttentionConvBlock(128, 256, stride=2),
            AttentionConvBlock(256, 256)
        )
        self.layer4 = nn.Sequential(
            AttentionConvBlock(256, 512, stride=2),
            AttentionConvBlock(512, 512)
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x

    def get_features(self, x):
        """Extract feature maps from the last attention block (for Grad-CAM)."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x
