"""
PyTorch Dataset and DataLoader utilities for Brain Tumor MRI data.
"""

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from .preprocess import get_train_transforms, get_val_transforms, CLASS_NAMES


class BrainTumorDataset(Dataset):
    """Custom PyTorch Dataset for Brain Tumor MRI images."""

    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: Path to data split (e.g., 'dataset/Training')
            transform: torchvision transforms to apply
        """
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.class_names = sorted([d for d in os.listdir(root_dir)
                                   if os.path.isdir(os.path.join(root_dir, d))])

        # Build class-to-index mapping using standard order
        self.class_to_idx = {}
        for cls_name in self.class_names:
            # Map to standard class indices
            cls_lower = cls_name.lower()
            if cls_lower in ['glioma', 'glioma_tumor']:
                self.class_to_idx[cls_name] = 0
            elif cls_lower in ['meningioma', 'meningioma_tumor']:
                self.class_to_idx[cls_name] = 1
            elif cls_lower in ['notumor', 'no_tumor', 'no tumor', 'healthy']:
                self.class_to_idx[cls_name] = 2
            elif cls_lower in ['pituitary', 'pituitary_tumor']:
                self.class_to_idx[cls_name] = 3
            else:
                # Fallback: use sorted order
                self.class_to_idx[cls_name] = CLASS_NAMES.index(cls_lower) if cls_lower in CLASS_NAMES else len(self.class_to_idx)

        # Load all image paths and labels
        for cls_name in self.class_names:
            cls_dir = os.path.join(root_dir, cls_name)
            label = self.class_to_idx[cls_name]
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')):
                    self.images.append(os.path.join(cls_dir, img_name))
                    self.labels.append(label)

        print(f"[Dataset] Loaded {len(self.images)} images from {root_dir}")
        for cls_name, idx in self.class_to_idx.items():
            count = self.labels.count(idx)
            print(f"  Class '{cls_name}' (idx={idx}): {count} images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_loaders(data_dir="dataset", batch_size=32, num_workers=4,
                     val_split=0.15, img_size=224):
    """
    Create train, validation, and test data loaders.

    The dataset has Training and Testing splits. We further split
    Training into train and validation.

    Args:
        data_dir: Root data directory
        batch_size: Batch size
        num_workers: Number of workers for data loading
        val_split: Fraction of training data to use for validation
        img_size: Image size

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names)
    """
    train_dir = os.path.join(data_dir, "Training")
    test_dir = os.path.join(data_dir, "Testing")

    # Create datasets
    train_dataset = BrainTumorDataset(train_dir, transform=get_train_transforms(img_size))
    test_dataset = BrainTumorDataset(test_dir, transform=get_val_transforms(img_size))

    # Split training into train and validation
    total = len(train_dataset)
    val_size = int(total * val_split)
    train_size = total - val_size

    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size],
        generator=__import__('torch').Generator().manual_seed(42)
    )

    # Create a validation dataset with val transforms
    # We wrap the subset to override transforms
    val_dataset_proper = BrainTumorDataset(train_dir, transform=get_val_transforms(img_size))
    val_subset_proper = __import__('torch.utils.data', fromlist=['Subset']).Subset(
        val_dataset_proper, val_subset.indices
    )

    print(f"\n[DataLoader] Split sizes:")
    print(f"  Train: {train_size}")
    print(f"  Validation: {val_size}")
    print(f"  Test: {len(test_dataset)}")

    # Create data loaders
    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_subset_proper, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # Calculate class weights to fix class imbalance bias
    import numpy as np
    train_labels = [train_dataset.labels[i] for i in train_subset.indices]
    class_counts = np.bincount(train_labels, minlength=4)
    total_samples = len(train_labels)
    # Give higher weight to classes with fewer samples
    weights = total_samples / (4.0 * (class_counts + 1e-5))
    class_weights = __import__('torch').FloatTensor(weights)

    class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
    return train_loader, val_loader, test_loader, class_names, class_weights
