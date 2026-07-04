"""
Main Training Script for Brain Tumor Detection System.
Downloads data, trains all models, generates evaluation graphs.

Usage:
    python train_model.py                          # Train all models
    python train_model.py --model SimpleCNN        # Train specific model
    python train_model.py --epochs 50 --batch_size 16
"""

import os
import sys
import argparse
import json
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.download import download_dataset
from data.dataset import get_data_loaders
from models import (
    SimpleCNN, ResidualCNN, AttentionCNN,
    TransformerEncoderModel, VisionTransformer, HybridFusionModel
)
from training.train import Trainer
from training.evaluate import evaluate_model
from training.visualize import TrainingVisualizer, generate_model_comparison


def get_model(model_name, num_classes=4):
    """Get model by name."""
    models = {
        'SimpleCNN': SimpleCNN(num_classes=num_classes),
        'ResidualCNN': ResidualCNN(num_classes=num_classes),
        'AttentionCNN': AttentionCNN(num_classes=num_classes),
        'TransformerEncoder': TransformerEncoderModel(num_classes=num_classes),
        'VisionTransformer': VisionTransformer(num_classes=num_classes),
        'HybridFusion': HybridFusionModel(num_classes=num_classes),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name]


def train_single_model(model_name, train_loader, val_loader, test_loader,
                       class_names, class_weights, args):
    """Train and evaluate a single model."""
    print(f"\n{'#'*70}")
    print(f"#  TRAINING: {model_name}")
    print(f"{'#'*70}")

    model = get_model(model_name)
    trainer = Trainer(model, save_dir=args.save_dir)

    if model_name == 'HybridFusion':
        print("\n[INFO] Loading pretrained sub-models and freezing them for Fusion Training...")
        model.load_pretrained_weights(args.save_dir, trainer.device)
        model.freeze_submodels()

    # Train
    history = trainer.train(
        train_loader, val_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler_type=args.scheduler,
        patience=args.patience,
        class_weights=class_weights
    )

    # Evaluate
    eval_results = evaluate_model(model, test_loader, class_names=class_names)

    # Generate graphs
    visualizer = TrainingVisualizer(save_dir=args.graph_dir)
    visualizer.generate_all_graphs(history, eval_results, class_names, model_name)

    # Save eval results
    results_path = os.path.join(args.save_dir, f"{model_name}_eval_results.json")
    serializable_results = {k: v for k, v in eval_results.items()
                           if k != 'classification_report'}
    serializable_results['classification_report'] = eval_results['classification_report']
    with open(results_path, 'w') as f:
        json.dump(serializable_results, f, indent=2, default=str)

    return eval_results


def main():
    parser = argparse.ArgumentParser(description='Brain Tumor Detection - Training')
    parser.add_argument('--model', type=str, default='all',
                       choices=['SimpleCNN', 'ResidualCNN', 'AttentionCNN',
                                'TransformerEncoder', 'VisionTransformer',
                                'HybridFusion', 'all'],
                       help='Model to train (default: all)')
    parser.add_argument('--data_dir', type=str, default='dataset',
                       help='Dataset directory')
    parser.add_argument('--save_dir', type=str, default='saved_models',
                       help='Directory to save models')
    parser.add_argument('--graph_dir', type=str, default='graphs',
                       help='Directory to save graphs')
    parser.add_argument('--epochs', type=int, default=25,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'plateau'],
                       help='LR scheduler type')
    parser.add_argument('--patience', type=int, default=7,
                       help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')

    args = parser.parse_args()

    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.graph_dir, exist_ok=True)

    # Step 1: Download dataset
    print("=" * 70)
    print("STEP 1: Downloading / Verifying Dataset")
    print("=" * 70)
    download_dataset(args.data_dir)

    # Step 2: Create data loaders
    print("\n" + "=" * 70)
    print("STEP 2: Creating Data Loaders")
    print("=" * 70)
    train_loader, val_loader, test_loader, class_names, class_weights = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Step 3: Train model(s)
    print("\n" + "=" * 70)
    print("STEP 3: Training Models")
    print("=" * 70)

    all_results = {}

    if args.model == 'all':
        model_names = ['SimpleCNN', 'ResidualCNN', 'AttentionCNN',
                       'TransformerEncoder', 'VisionTransformer', 'HybridFusion']
    else:
        model_names = [args.model]

    for model_name in model_names:
        try:
            results = train_single_model(
                model_name, train_loader, val_loader,
                test_loader, class_names, class_weights, args
            )
            all_results[model_name] = results
        except Exception as e:
            print(f"\n[ERROR] Failed to train {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Step 4: Generate comparison chart
    if len(all_results) > 1:
        print("\n" + "=" * 70)
        print("STEP 4: Generating Model Comparison")
        print("=" * 70)
        generate_model_comparison(all_results, save_dir=args.graph_dir)

    # Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE — SUMMARY")
    print("=" * 70)
    for name, results in all_results.items():
        print(f"  {name:25s} | Accuracy: {results['accuracy']:.2f}% | "
              f"F1: {results['f1']:.2f}%")

    print(f"\nModels saved to: {args.save_dir}/")
    print(f"Graphs saved to: {args.graph_dir}/")
    print("=" * 70)


if __name__ == '__main__':
    main()
