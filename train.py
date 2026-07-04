"""
Training module for Brain Tumor Classification models.
Supports training any model with configurable hyperparameters.
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm
import numpy as np


class Trainer:
    """Modular trainer for brain tumor classification models."""

    def __init__(self, model, device='auto', save_dir='saved_models'):
        self.model = model
        self.device = self._get_device(device)
        self.model = self.model.to(self.device)
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': [],
            'epoch_times': []
        }

        model_name = getattr(model, 'model_name', model.__class__.__name__)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"Total Parameters: {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")

    def _get_device(self, device):
        if device == 'auto':
            if torch.cuda.is_available():
                return torch.device('cuda')
            else:
                return torch.device('cpu')
        return torch.device(device)

    def train(self, train_loader, val_loader, epochs=30, lr=1e-3,
              weight_decay=1e-4, scheduler_type='cosine', patience=7, class_weights=None):
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            lr: Learning rate
            weight_decay: L2 regularization
            scheduler_type: 'cosine' or 'plateau'
            patience: Early stopping patience
            class_weights: Optional class weights tensor for imbalance

        Returns:
            dict: Training history
        """
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
            
        optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        if scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        else:
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                          patience=3, min_lr=1e-6)

        best_val_acc = 0.0
        best_val_loss = float('inf')
        no_improve_count = 0
        model_name = getattr(self.model, 'model_name', self.model.__class__.__name__)

        print(f"Starting training for {model_name}...")
        print(f"Epochs: {epochs}, LR: {lr}, Scheduler: {scheduler_type}")
        print(f"{'='*60}")

        for epoch in range(epochs):
            epoch_start = time.time()

            # Training phase
            train_loss, train_acc = self._train_epoch(
                train_loader, criterion, optimizer
            )

            # Validation phase
            val_loss, val_acc = self._validate(val_loader, criterion)

            # Learning rate scheduling
            current_lr = optimizer.param_groups[0]['lr']
            if scheduler_type == 'cosine':
                scheduler.step()
            else:
                scheduler.step(val_loss)

            epoch_time = time.time() - epoch_start

            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            self.history['epoch_times'].append(epoch_time)

            # Print progress
            print(f"Epoch [{epoch+1}/{epochs}] "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
                  f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                no_improve_count = 0
                self._save_checkpoint(model_name, epoch, val_acc, val_loss, is_best=True)
            else:
                no_improve_count += 1

            # Early stopping
            if no_improve_count >= patience:
                print(f"\n[Early Stopping] No improvement for {patience} epochs. Stopping.")
                break

        print(f"\n{'='*60}")
        print(f"Training Complete for {model_name}")
        print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"{'='*60}")

        # Save training history
        history_path = os.path.join(self.save_dir, f"{model_name}_history.json")
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        return self.history

    def _train_epoch(self, train_loader, criterion, optimizer):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc="Training", leave=False)
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })

        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        return epoch_loss, epoch_acc

    def _validate(self, val_loader, criterion):
        """Validate the model."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        return epoch_loss, epoch_acc

    def _save_checkpoint(self, model_name, epoch, val_acc, val_loss, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'model_name': model_name,
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'val_acc': val_acc,
            'val_loss': val_loss,
            'history': self.history
        }

        filename = f"{model_name}_best.pth" if is_best else f"{model_name}_epoch{epoch}.pth"
        filepath = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, filepath)

        if is_best:
            print(f"  >> Saved best model (Acc: {val_acc:.2f}%) to {filepath}")
