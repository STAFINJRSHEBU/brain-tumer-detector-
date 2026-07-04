"""
Hybrid Fusion Model for Brain Tumor Classification
Combines CNN, Residual CNN, Attention CNN, Transformer Encoder, and ViT
into a single ensemble model with learnable fusion weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cnn import SimpleCNN
from .residual_cnn import ResidualCNN
from .attention_cnn import AttentionCNN
from .transformer_encoder import TransformerEncoderModel
from .vit import VisionTransformer


class HybridFusionModel(nn.Module):
    """
    Hybrid Fusion Model that combines outputs from all 5 sub-models
    using a learnable attention-based fusion mechanism.
    """

    def __init__(self, num_classes=4, in_channels=3, img_size=224):
        super(HybridFusionModel, self).__init__()
        self.model_name = "HybridFusion"
        self.num_classes = num_classes

        # Initialize all sub-models
        self.cnn = SimpleCNN(num_classes=num_classes, in_channels=in_channels)
        self.residual_cnn = ResidualCNN(num_classes=num_classes, in_channels=in_channels)
        self.attention_cnn = AttentionCNN(num_classes=num_classes, in_channels=in_channels)
        self.transformer_enc = TransformerEncoderModel(num_classes=num_classes, in_channels=in_channels)
        self.vit = VisionTransformer(num_classes=num_classes, in_channels=in_channels, img_size=img_size)

        self.num_models = 5

        # Learnable fusion weights (attention over model outputs)
        self.fusion_attention = nn.Sequential(
            nn.Linear(num_classes * self.num_models, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, self.num_models),
            nn.Softmax(dim=-1)
        )

        # Final classification refinement
        self.fusion_classifier = nn.Sequential(
            nn.Linear(num_classes * self.num_models, 256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Optimization: If the input doesn't require gradients (standard training/inference),
        # we can skip building the computation graph for frozen sub-models to save memory/time.
        # If input.requires_grad is True (e.g. during Grad-CAM), we MUST build the graph.
        if not x.requires_grad:
            with torch.no_grad():
                out_cnn = self.cnn(x)
                out_res = self.residual_cnn(x)
                out_att = self.attention_cnn(x)
                out_trans = self.transformer_enc(x)
                out_vit = self.vit(x)
        else:
            out_cnn = self.cnn(x)
            out_res = self.residual_cnn(x)
            out_att = self.attention_cnn(x)
            out_trans = self.transformer_enc(x)
            out_vit = self.vit(x)

        # Stack all outputs: (B, 5, num_classes)
        all_outputs = torch.stack([out_cnn, out_res, out_att, out_trans, out_vit], dim=1)

        # Concatenate for fusion
        concat_outputs = torch.cat([out_cnn, out_res, out_att, out_trans, out_vit], dim=1)

        # Compute attention weights for each model
        attn_weights = self.fusion_attention(concat_outputs)  # (B, 5)
        attn_weights = attn_weights.unsqueeze(-1)  # (B, 5, 1)

        # Weighted combination
        weighted_output = (all_outputs * attn_weights).sum(dim=1)  # (B, num_classes)

        # Also get refined output from concatenated features
        refined_output = self.fusion_classifier(concat_outputs)

        # Final output: blend weighted combination and refined output
        final_output = 0.5 * weighted_output + 0.5 * refined_output

        return final_output

    def get_individual_predictions(self, x):
        """Get predictions from each sub-model individually."""
        with torch.no_grad():
            predictions = {
                'SimpleCNN': F.softmax(self.cnn(x), dim=1),
                'ResidualCNN': F.softmax(self.residual_cnn(x), dim=1),
                'AttentionCNN': F.softmax(self.attention_cnn(x), dim=1),
                'TransformerEncoder': F.softmax(self.transformer_enc(x), dim=1),
                'VisionTransformer': F.softmax(self.vit(x), dim=1),
            }
        return predictions

    def get_features(self, x):
        """Extract features from the Attention CNN sub-model (for Grad-CAM)."""
        return self.attention_cnn.get_features(x)

    def load_pretrained_weights(self, save_dir, device):
        """Load pretrained best weights for all sub-models."""
        import os
        models_dict = {
            'SimpleCNN': self.cnn,
            'ResidualCNN': self.residual_cnn,
            'AttentionCNN': self.attention_cnn,
            'TransformerEncoder': self.transformer_enc,
            'VisionTransformer': self.vit
        }
        for name, submodel in models_dict.items():
            path = os.path.join(save_dir, f"{name}_best.pth")
            if os.path.exists(path):
                print(f"[HybridFusion] Loading pretrained {name} from {path}")
                checkpoint = torch.load(path, map_location=device, weights_only=False)
                submodel.load_state_dict(checkpoint['model_state_dict'])
            else:
                print(f"[WARNING] Pretrained weights for {name} not found at {path}!")

    def freeze_submodels(self):
        """Freeze all sub-models for fine-tuning only the fusion layers."""
        for param in self.cnn.parameters():
            param.requires_grad = False
        for param in self.residual_cnn.parameters():
            param.requires_grad = False
        for param in self.attention_cnn.parameters():
            param.requires_grad = False
        for param in self.transformer_enc.parameters():
            param.requires_grad = False
        for param in self.vit.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
