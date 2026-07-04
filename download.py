"""
Dataset download utilities for Brain Tumor MRI Dataset.
Automatically downloads from Kaggle using kagglehub.
"""

import os
import shutil
import glob


def download_dataset(data_dir="dataset"):
    """
    Download the Brain Tumor MRI dataset from Kaggle.
    Uses kagglehub for automatic download.

    The dataset contains 4 classes:
    - glioma
    - meningioma
    - notumor
    - pituitary

    Args:
        data_dir: Directory to store the dataset

    Returns:
        dict with 'train' and 'test' paths
    """
    os.makedirs(data_dir, exist_ok=True)

    train_dir = os.path.join(data_dir, "Training")
    test_dir = os.path.join(data_dir, "Testing")

    # Check if data already exists
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        train_classes = os.listdir(train_dir)
        test_classes = os.listdir(test_dir)
        if len(train_classes) >= 4 and len(test_classes) >= 4:
            print(f"[INFO] Dataset already exists at '{data_dir}'")
            print(f"  Training classes: {train_classes}")
            print(f"  Testing classes: {test_classes}")
            return {"train": train_dir, "test": test_dir}

    print("[INFO] Downloading Brain Tumor MRI dataset from Kaggle...")
    print("[INFO] Using kagglehub to download 'masoudnickparvar/brain-tumor-mri-dataset'")

    try:
        import kagglehub

        # Download dataset
        path = kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset")
        print(f"[INFO] Dataset down055loaded to: {path}")

        # Find the Training and Testing directories
        # kagglehub may download to a versioned subdirectory
        training_src = None
        testing_src = None

        for root, dirs, files in os.walk(path):
            if "Training" in dirs:
                training_src = os.path.join(root, "Training")
            if "Testing" in dirs:
                testing_src = os.path.join(root, "Testing")
            if training_src and testing_src:
                break

        if training_src is None or testing_src is None:
            raise FileNotFoundError(
                f"Could not find Training/Testing directories in {path}. "
                f"Contents: {os.listdir(path)}"
            )

        # Copy to our data directory
        if not os.path.exists(train_dir):
            print(f"[INFO] Copying training data from {training_src} to {train_dir}")
            shutil.copytree(training_src, train_dir)
        if not os.path.exists(test_dir):
            print(f"[INFO] Copying testing data from {testing_src} to {test_dir}")
            shutil.copytree(testing_src, test_dir)

        print("[INFO] Dataset ready!")

    except ImportError:
        print("[ERROR] kagglehub not installed. Install with: pip install kagglehub")
        print("[INFO] Alternatively, manually download from:")
        print("  https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset")
        print(f"  Extract to: {data_dir}/")
        raise

    except Exception as e:
        print(f"[ERROR] Failed to download dataset: {e}")
        print("[INFO] Please manually download from:")
        print("  https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset")
        print(f"  Extract to: {data_dir}/ with Training/ and Testing/ subdirectories")
        raise

    # Print dataset statistics
    print("\n[INFO] Dataset Statistics:")
    for split_name, split_dir in [("Training", train_dir), ("Testing", test_dir)]:
        print(f"  {split_name}:")
        if os.path.exists(split_dir):
            for cls in sorted(os.listdir(split_dir)):
                cls_path = os.path.join(split_dir, cls)
                if os.path.isdir(cls_path):
                    count = len([f for f in os.listdir(cls_path)
                                if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    print(f"    {cls}: {count} images")

    return {"train": train_dir, "test": test_dir}


if __name__ == "__main__":
    download_dataset()
