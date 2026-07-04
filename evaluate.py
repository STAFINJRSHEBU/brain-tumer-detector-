"""
Model evaluation utilities.
Generates classification report, confusion matrix, and per-class metrics.
"""

import torch
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score
)
from tqdm import tqdm


def evaluate_model(model, test_loader, device='auto', class_names=None):
    """
    Comprehensive model evaluation.

    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to use
        class_names: List of class names

    Returns:
        dict: Evaluation results
    """
    if device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    if class_names is None:
        class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    print("\nEvaluating model on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Metrics
    accuracy = accuracy_score(all_labels, all_preds) * 100
    precision = precision_score(all_labels, all_preds, average='weighted') * 100
    recall = recall_score(all_labels, all_preds, average='weighted') * 100
    f1 = f1_score(all_labels, all_preds, average='weighted') * 100

    # ROC AUC (multi-class)
    try:
        roc_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='weighted') * 100
    except ValueError:
        roc_auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Classification report
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, digits=4)

    # Per-class accuracy
    per_class_acc = {}
    for i, name in enumerate(class_names):
        mask = all_labels == i
        if mask.sum() > 0:
            per_class_acc[name] = (all_preds[mask] == all_labels[mask]).mean() * 100
        else:
            per_class_acc[name] = 0.0

    # Print results
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"  Accuracy:  {accuracy:.2f}%")
    print(f"  Precision: {precision:.2f}%")
    print(f"  Recall:    {recall:.2f}%")
    print(f"  F1 Score:  {f1:.2f}%")
    print(f"  ROC AUC:   {roc_auc:.2f}%")
    print(f"\nPer-Class Accuracy:")
    for name, acc in per_class_acc.items():
        print(f"  {name}: {acc:.2f}%")
    print(f"\nClassification Report:\n{report}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"{'='*60}")

    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist(),
        'per_class_accuracy': per_class_acc,
        'classification_report': report,
        'predictions': all_preds.tolist(),
        'labels': all_labels.tolist(),
        'probabilities': all_probs.tolist()
    }

    return results
