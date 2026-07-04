"""
Grad-CAM Visualization Module.
Generates class activation maps to explain model predictions.
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping.
    Visualizes which regions of the input image contribute most
    to the model's prediction.
    """

    def __init__(self, model, target_layer=None):
        """
        Args:
            model: Trained model
            target_layer: Layer to compute Grad-CAM for. If None, auto-detect.
        """
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        # Auto-detect target layer
        if target_layer is None:
            target_layer = self._find_target_layer()

        self.target_layer = target_layer

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _find_target_layer(self):
        """Find the last convolutional layer."""
        last_conv = None
        for module in self.model.modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv = module

        if last_conv is None:
            # For Transformer models, try to find the last normalization layer
            for name, module in self.model.named_modules():
                if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.LayerNorm)):
                    last_conv = module

        if last_conv is None:
            raise ValueError("Could not find suitable target layer for Grad-CAM")

        return last_conv

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap.

        Args:
            input_tensor: Preprocessed input image (1, C, H, W)
            target_class: Class index to generate CAM for. If None, use predicted class.

        Returns:
            cam: Normalized Grad-CAM heatmap (H, W) in [0, 1]
            predicted_class: Predicted class index
            confidence: Prediction confidence
        """
        self.model.eval()

        # Forward pass
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        probabilities = F.softmax(output, dim=1)

        # Get predicted class
        predicted_class = output.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()

        if target_class is None:
            target_class = predicted_class

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for target class
        target_score = output[0, target_class]
        target_score.backward(retain_graph=True)

        # Get gradients and activations
        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            # Fallback: return uniform heatmap
            return np.ones((input_tensor.shape[2], input_tensor.shape[3])) * 0.5, \
                   predicted_class, confidence

        # Handle different tensor shapes (CNN vs Transformer)
        if len(gradients.shape) == 4:
            # Standard CNN: (B, C, H, W)
            weights = gradients.mean(dim=[2, 3], keepdim=True)  # Global Average Pooling
            cam = (weights * activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = cam.squeeze().cpu().numpy()
        elif len(gradients.shape) == 3:
            # Transformer: (B, N, D)
            weights = gradients.mean(dim=1, keepdim=True)
            cam = (weights * activations).sum(dim=-1)
            cam = F.relu(cam)
            cam = cam.squeeze().cpu().numpy()
            # Reshape to 2D
            size = int(np.sqrt(cam.shape[0]))
            if size * size == cam.shape[0]:
                cam = cam.reshape(size, size)
            else:
                cam = cam.reshape(-1, 1).repeat(size, axis=1)
        else:
            cam = np.ones((7, 7)) * 0.5

        # Normalize to [0, 1]
        if cam.max() != cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, predicted_class, confidence

    def overlay_heatmap(self, original_image, cam, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        Overlay Grad-CAM heatmap on the original image.

        Args:
            original_image: Original image as numpy array (H, W, 3) in [0, 255]
            cam: Grad-CAM heatmap (H', W') in [0, 1]
            alpha: Overlay transparency
            colormap: OpenCV colormap

        Returns:
            overlay: Image with heatmap overlay (H, W, 3) in [0, 255]
        """
        h, w = original_image.shape[:2]

        # Resize CAM to match image
        cam_resized = cv2.resize(cam.astype(np.float32), (w, h))

        # Apply colormap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        # Overlay
        overlay = np.float32(heatmap) * alpha + np.float32(original_image) * (1 - alpha)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        return overlay, heatmap
