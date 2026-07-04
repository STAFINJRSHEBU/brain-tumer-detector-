"""
Training Visualization Module
Generates 8 types of graphs for model analysis.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import json


# Set dark theme for all plots
plt.style.use('dark_background')
sns.set_theme(style="darkgrid")

COLORS = ['#00d4ff', '#ff6b6b', '#51cf66', '#ffd43b', '#845ef7',
          '#ff922b', '#20c997', '#f06595']

GRAPH_DIR = 'graphs'


class TrainingVisualizer:
    """Generate all training and evaluation graphs."""

    def __init__(self, save_dir=GRAPH_DIR):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def generate_all_graphs(self, history, eval_results, class_names, model_name="Model"):
        """Generate all 8 types of graphs."""
        print(f"\n[Visualizer] Generating graphs for {model_name}...")

        self.plot_training_loss(history, model_name)
        self.plot_training_accuracy(history, model_name)
        self.plot_confusion_matrix(eval_results, class_names, model_name)
        self.plot_per_class_accuracy(eval_results, class_names, model_name)
        self.plot_roc_curves(eval_results, class_names, model_name)
        self.plot_learning_rate(history, model_name)
        self.plot_precision_recall_f1(eval_results, class_names, model_name)
        self.plot_prediction_distribution(eval_results, class_names, model_name)

        print(f"[Visualizer] All graphs saved to '{self.save_dir}/'")

    # ── Graph 1: Training & Validation Loss ──────────────────────────────
    def plot_training_loss(self, history, model_name="Model"):
        """Plot training and validation loss curves."""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        epochs = range(1, len(history['train_loss']) + 1)

        ax.plot(epochs, history['train_loss'], color='#00d4ff',
                linewidth=2.5, label='Training Loss', marker='o', markersize=4)
        ax.plot(epochs, history['val_loss'], color='#ff6b6b',
                linewidth=2.5, label='Validation Loss', marker='s', markersize=4)

        ax.fill_between(epochs, history['train_loss'], alpha=0.1, color='#00d4ff')
        ax.fill_between(epochs, history['val_loss'], alpha=0.1, color='#ff6b6b')

        ax.set_xlabel('Epoch', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('Loss', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — Training & Validation Loss',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.legend(fontsize=12, loc='upper right',
                  facecolor='#21262d', edgecolor='#30363d')
        ax.grid(True, alpha=0.2)
        ax.tick_params(colors='white')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_loss.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 2: Training & Validation Accuracy ──────────────────────────
    def plot_training_accuracy(self, history, model_name="Model"):
        """Plot training and validation accuracy curves."""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        epochs = range(1, len(history['train_acc']) + 1)

        ax.plot(epochs, history['train_acc'], color='#51cf66',
                linewidth=2.5, label='Training Accuracy', marker='o', markersize=4)
        ax.plot(epochs, history['val_acc'], color='#ffd43b',
                linewidth=2.5, label='Validation Accuracy', marker='s', markersize=4)

        ax.fill_between(epochs, history['train_acc'], alpha=0.1, color='#51cf66')
        ax.fill_between(epochs, history['val_acc'], alpha=0.1, color='#ffd43b')

        ax.set_xlabel('Epoch', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — Training & Validation Accuracy',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.legend(fontsize=12, loc='lower right',
                  facecolor='#21262d', edgecolor='#30363d')
        ax.grid(True, alpha=0.2)
        ax.tick_params(colors='white')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_accuracy.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 3: Confusion Matrix ────────────────────────────────────────
    def plot_confusion_matrix(self, eval_results, class_names, model_name="Model"):
        """Plot confusion matrix as a heatmap."""
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        cm = np.array(eval_results['confusion_matrix'])

        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='YlOrRd',
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax, linewidths=2, linecolor='#30363d',
                    cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)

        # Add raw counts as secondary annotation
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(j + 0.5, i + 0.75, f'(n={cm[i][j]})',
                        ha='center', va='center', fontsize=8,
                        color='white', alpha=0.7)

        ax.set_xlabel('Predicted Label', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('True Label', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — Confusion Matrix',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.tick_params(colors='white')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_confusion_matrix.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 4: Per-Class Accuracy Bar Chart ────────────────────────────
    def plot_per_class_accuracy(self, eval_results, class_names, model_name="Model"):
        """Plot per-class accuracy as a bar chart."""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        per_class_acc = eval_results['per_class_accuracy']
        classes = list(per_class_acc.keys())
        accuracies = list(per_class_acc.values())

        bars = ax.bar(classes, accuracies, color=COLORS[:len(classes)],
                      edgecolor='white', linewidth=0.5, width=0.6)

        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{acc:.1f}%', ha='center', va='bottom',
                    fontsize=13, color='white', fontweight='bold')

        # Add average line
        avg_acc = np.mean(accuracies)
        ax.axhline(y=avg_acc, color='#ff922b', linestyle='--',
                   linewidth=2, label=f'Average: {avg_acc:.1f}%')

        ax.set_xlabel('Class', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('Accuracy (%)', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — Per-Class Accuracy',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=12, facecolor='#21262d', edgecolor='#30363d')
        ax.grid(True, alpha=0.2, axis='y')
        ax.tick_params(colors='white')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_per_class_accuracy.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 5: ROC Curves (Multi-class) ────────────────────────────────
    def plot_roc_curves(self, eval_results, class_names, model_name="Model"):
        """Plot ROC curves for each class."""
        fig, ax = plt.subplots(figsize=(10, 8))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        labels = np.array(eval_results['labels'])
        probs = np.array(eval_results['probabilities'])
        n_classes = len(class_names)

        # Binarize labels
        labels_bin = label_binarize(labels, classes=range(n_classes))

        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=COLORS[i], linewidth=2.5,
                    label=f'{class_names[i]} (AUC = {roc_auc:.3f})')

        # Diagonal line
        ax.plot([0, 1], [0, 1], 'w--', linewidth=1, alpha=0.5, label='Random')

        ax.set_xlabel('False Positive Rate', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('True Positive Rate', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — ROC Curves (One-vs-Rest)',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.legend(fontsize=11, loc='lower right',
                  facecolor='#21262d', edgecolor='#30363d')
        ax.grid(True, alpha=0.2)
        ax.tick_params(colors='white')
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_roc_curves.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 6: Learning Rate Schedule ──────────────────────────────────
    def plot_learning_rate(self, history, model_name="Model"):
        """Plot learning rate schedule over training."""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        epochs = range(1, len(history['lr']) + 1)

        ax.plot(epochs, history['lr'], color='#845ef7',
                linewidth=2.5, marker='D', markersize=5)
        ax.fill_between(epochs, history['lr'], alpha=0.15, color='#845ef7')

        ax.set_xlabel('Epoch', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('Learning Rate', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — Learning Rate Schedule',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.2)
        ax.tick_params(colors='white')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_learning_rate.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 7: Precision, Recall, F1 Per Class ─────────────────────────
    def plot_precision_recall_f1(self, eval_results, class_names, model_name="Model"):
        """Plot grouped bar chart of precision, recall, and F1 per class."""
        fig, ax = plt.subplots(figsize=(12, 7))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        # Parse classification report for per-class metrics
        labels = np.array(eval_results['labels'])
        preds = np.array(eval_results['predictions'])

        from sklearn.metrics import precision_score, recall_score, f1_score

        precisions = []
        recalls = []
        f1s = []

        for i in range(len(class_names)):
            mask = labels == i
            if mask.sum() > 0:
                binary_labels = (labels == i).astype(int)
                binary_preds = (preds == i).astype(int)
                precisions.append(precision_score(binary_labels, binary_preds, zero_division=0) * 100)
                recalls.append(recall_score(binary_labels, binary_preds, zero_division=0) * 100)
                f1s.append(f1_score(binary_labels, binary_preds, zero_division=0) * 100)
            else:
                precisions.append(0)
                recalls.append(0)
                f1s.append(0)

        x = np.arange(len(class_names))
        width = 0.25

        bars1 = ax.bar(x - width, precisions, width, label='Precision',
                       color='#00d4ff', edgecolor='white', linewidth=0.5)
        bars2 = ax.bar(x, recalls, width, label='Recall',
                       color='#51cf66', edgecolor='white', linewidth=0.5)
        bars3 = ax.bar(x + width, f1s, width, label='F1-Score',
                       color='#ffd43b', edgecolor='white', linewidth=0.5)

        # Value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2, height + 0.5,
                        f'{height:.1f}', ha='center', va='bottom',
                        fontsize=9, color='white')

        ax.set_xlabel('Class', fontsize=13, color='white', fontweight='bold')
        ax.set_ylabel('Score (%)', fontsize=13, color='white', fontweight='bold')
        ax.set_title(f'{model_name} — Precision, Recall & F1-Score per Class',
                     fontsize=16, color='white', fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(class_names)
        ax.set_ylim(0, 110)
        ax.legend(fontsize=12, facecolor='#21262d', edgecolor='#30363d')
        ax.grid(True, alpha=0.2, axis='y')
        ax.tick_params(colors='white')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_precision_recall_f1.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()

    # ── Graph 8: Prediction Distribution ─────────────────────────────────
    def plot_prediction_distribution(self, eval_results, class_names, model_name="Model"):
        """Plot distribution of predicted vs actual classes."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.patch.set_facecolor('#0d1117')

        labels = np.array(eval_results['labels'])
        preds = np.array(eval_results['predictions'])

        # Actual distribution
        ax1 = axes[0]
        ax1.set_facecolor('#161b22')
        actual_counts = [np.sum(labels == i) for i in range(len(class_names))]
        wedges1, texts1, autotexts1 = ax1.pie(
            actual_counts, labels=class_names, autopct='%1.1f%%',
            colors=COLORS[:len(class_names)], startangle=90,
            textprops={'color': 'white', 'fontsize': 11},
            wedgeprops={'edgecolor': '#0d1117', 'linewidth': 2}
        )
        ax1.set_title('Actual Distribution', fontsize=14, color='white',
                      fontweight='bold', pad=15)

        # Predicted distribution
        ax2 = axes[1]
        ax2.set_facecolor('#161b22')
        pred_counts = [np.sum(preds == i) for i in range(len(class_names))]
        wedges2, texts2, autotexts2 = ax2.pie(
            pred_counts, labels=class_names, autopct='%1.1f%%',
            colors=COLORS[:len(class_names)], startangle=90,
            textprops={'color': 'white', 'fontsize': 11},
            wedgeprops={'edgecolor': '#0d1117', 'linewidth': 2}
        )
        ax2.set_title('Predicted Distribution', fontsize=14, color='white',
                      fontweight='bold', pad=15)

        fig.suptitle(f'{model_name} — Prediction Distribution',
                     fontsize=16, color='white', fontweight='bold', y=1.02)

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'{model_name}_prediction_distribution.png'),
                    dpi=150, bbox_inches='tight', facecolor='#0d1117')
        plt.close()


def generate_model_comparison(all_results, save_dir=GRAPH_DIR):
    """Generate a comparison chart across all models."""
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    model_names = list(all_results.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

    x = np.arange(len(model_names))
    width = 0.18

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [all_results[m].get(metric, 0) for m in model_names]
        bars = ax.bar(x + i * width, values, width, label=label,
                      color=COLORS[i], edgecolor='white', linewidth=0.5)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}', ha='center', va='bottom',
                    fontsize=8, color='white', fontweight='bold')

    ax.set_xlabel('Model', fontsize=13, color='white', fontweight='bold')
    ax.set_ylabel('Score (%)', fontsize=13, color='white', fontweight='bold')
    ax.set_title('Model Comparison — All Architectures',
                 fontsize=16, color='white', fontweight='bold', pad=20)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, rotation=15, ha='right')
    ax.set_ylim(0, 110)
    ax.legend(fontsize=11, facecolor='#21262d', edgecolor='#30363d')
    ax.grid(True, alpha=0.2, axis='y')
    ax.tick_params(colors='white')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'model_comparison.png'),
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"[Visualizer] Model comparison chart saved to '{save_dir}/model_comparison.png'")
