"""Evaluate model predictions on a test dataset and generate comprehensive evaluation visualizations."""
import torch
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from inference import RetCLIPInference


def evaluate_test_dataset(model_path, test_dir, output_dir='evaluation_results', device=None):
    """
    Evaluate model on test dataset and generate 3 visualization images.
    
    Args:
        model_path: Path to the model checkpoint file
        test_dir: Path to test dataset directory (should contain class subdirectories 0, 1, 2, 3, 4)
        output_dir: Directory to save output images
        device: Device to use (cuda/cpu). Auto-detect if None
    """
    
    # Load model
    checkpoint_path = Path(model_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model path not found: {checkpoint_path}")
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print(f"Loading model from {checkpoint_path}...")
    inference = RetCLIPInference(str(checkpoint_path), device=device)
    
    # Test dataset path
    test_root = Path(test_dir)
    if not test_root.exists():
        raise FileNotFoundError(f"Test directory not found: {test_root}")
    
    # Check if we need to look in a 'test' subdirectory
    # Try direct class directories first, then test/ subdirectory
    search_root = test_root
    class_dirs = []
    
    # First, try to find class directories directly in test_root
    for item in test_root.iterdir():
        if item.is_dir():
            try:
                class_idx = int(item.name)
                class_dirs.append((class_idx, item))
            except ValueError:
                # Skip non-numeric directories
                continue
    
    # If no class directories found, try test/ subdirectory
    if not class_dirs:
        test_subdir = test_root / 'test'
        if test_subdir.exists():
            search_root = test_subdir
            print(f"Looking for class directories in: {test_subdir}")
            for item in test_subdir.iterdir():
                if item.is_dir():
                    try:
                        class_idx = int(item.name)
                        class_dirs.append((class_idx, item))
                    except ValueError:
                        continue
    
    # Sort by class index
    class_dirs.sort(key=lambda x: x[0])
    
    if not class_dirs:
        raise ValueError(
            f"No class directories found in {test_root}. "
            f"Expected directories named 0, 1, 2, 3, 4, etc. "
            f"Either directly in the path or in a 'test' subdirectory."
        )
    
    # Collect all predictions
    all_true_labels = []
    all_pred_labels = []
    all_confidences = []
    class_counts = {}
    
    print("\nCollecting predictions from all classes...")
    
    print(f"Found {len(class_dirs)} class directories")
    
    # Process each class
    for class_idx, class_dir in class_dirs:
        # Get all images (collect all extensions, then remove duplicates using set)
        # On Windows, glob is case-insensitive, so *.jpg and *.JPG return same files
        # Use resolved paths to ensure proper deduplication on case-insensitive filesystems
        image_files_set = set()
        for pattern in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
            for img_path in class_dir.glob(pattern):
                # Use resolve() to get canonical path, then convert to string for set comparison
                # This ensures files like 'image.jpg' and 'image.JPG' are treated as same on Windows
                image_files_set.add(str(img_path.resolve()))
        
        # Convert back to Path objects and sort
        image_files = sorted([Path(p) for p in image_files_set])
        
        class_counts[class_idx] = len(image_files)
        print(f"  Class {class_idx} ({inference.class_names.get(class_idx, f'Class {class_idx}')}): {len(image_files)} images")
        
        for img_path in image_files:
            result = inference.predict_image(img_path)
            if 'error' not in result:
                all_true_labels.append(class_idx)
                all_pred_labels.append(result['predicted_class'])
                all_confidences.append(result['confidence'])
    
    if not all_true_labels:
        raise ValueError("No valid predictions collected. Check if images exist in the dataset.")
    
    print(f"\nTotal predictions collected: {len(all_true_labels)}")
    print(f"Class distribution in dataset: {class_counts}")
    
    # Convert to numpy arrays
    all_true_labels = np.array(all_true_labels)
    all_pred_labels = np.array(all_pred_labels)
    all_confidences = np.array(all_confidences)
    
    # Get unique classes (in case some classes are missing)
    unique_classes = sorted(set(all_true_labels) | set(all_pred_labels))
    num_classes = len(unique_classes)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Get class names
    class_names = [inference.class_names.get(i, f'Class {i}') for i in unique_classes]
    
    # Calculate metrics
    accuracy = accuracy_score(all_true_labels, all_pred_labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_true_labels, all_pred_labels, labels=unique_classes, zero_division=0
    )
    
    # Create confusion matrix
    cm = confusion_matrix(all_true_labels, all_pred_labels, labels=unique_classes)
    
    # Normalized confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Replace NaN with 0
    
    # ============================================
    # Image 1: Confusion Matrix
    # ============================================
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'}, linewidths=0.5)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    
    confusion_matrix_path = output_path / 'confusion_matrix.png'
    plt.savefig(confusion_matrix_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved confusion matrix to: {confusion_matrix_path}")
    plt.close()
    
    # ============================================
    # Image 2: Normalized Confusion Matrix
    # ============================================
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'}, linewidths=0.5,
                vmin=0, vmax=1)
    plt.title('Normalized Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=14)
    plt.tight_layout()
    
    normalized_cm_path = output_path / 'normalized_confusion_matrix.png'
    plt.savefig(normalized_cm_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved normalized confusion matrix to: {normalized_cm_path}")
    plt.close()
    
    # ============================================
    # Image 3: Evaluation Metrics
    # ============================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Model Evaluation Metrics', fontsize=18, fontweight='bold', y=0.995)
    
    # Subplot 1: Per-class metrics (bar chart)
    ax1 = axes[0, 0]
    x_pos = np.arange(num_classes)
    width = 0.25
    
    ax1.bar(x_pos - width, precision, width, label='Precision', alpha=0.8, color='#3498db')
    ax1.bar(x_pos, recall, width, label='Recall', alpha=0.8, color='#2ecc71')
    ax1.bar(x_pos + width, f1, width, label='F1-Score', alpha=0.8, color='#e74c3c')
    
    ax1.set_xlabel('Class', fontsize=12)
    ax1.set_ylabel('Score', fontsize=12)
    ax1.set_title('Per-Class Metrics (Precision, Recall, F1-Score)', fontsize=13, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(class_names, rotation=45, ha='right')
    ax1.set_ylim([0, 1.1])
    ax1.legend(loc='upper right')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
        ax1.text(i - width, p + 0.02, f'{p:.3f}', ha='center', va='bottom', fontsize=8)
        ax1.text(i, r + 0.02, f'{r:.3f}', ha='center', va='bottom', fontsize=8)
        ax1.text(i + width, f + 0.02, f'{f:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Subplot 2: Support (number of samples per class)
    ax2 = axes[0, 1]
    colors = plt.cm.viridis(np.linspace(0, 1, num_classes))
    bars = ax2.bar(class_names, support, color=colors, alpha=0.8)
    ax2.set_xlabel('Class', fontsize=12)
    ax2.set_ylabel('Number of Samples', fontsize=12)
    ax2.set_title('Number of Samples per Class', fontsize=13, fontweight='bold')
    ax2.set_xticklabels(class_names, rotation=45, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, support):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(val)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Subplot 3: Overall metrics (text summary)
    ax3 = axes[1, 0]
    ax3.axis('off')
    
    # Calculate additional metrics
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    
    # Weighted metrics
    weighted_precision = np.average(precision, weights=support)
    weighted_recall = np.average(recall, weights=support)
    weighted_f1 = np.average(f1, weights=support)
    
    metrics_text = f"""
OVERALL METRICS

Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)

Macro-Averaged Metrics:
  Precision: {macro_precision:.4f} ({macro_precision*100:.2f}%)
  Recall:    {macro_recall:.4f} ({macro_recall*100:.2f}%)
  F1-Score:  {macro_f1:.4f} ({macro_f1*100:.2f}%)

Weighted-Averaged Metrics:
  Precision: {weighted_precision:.4f} ({weighted_precision*100:.2f}%)
  Recall:    {weighted_recall:.4f} ({weighted_recall*100:.2f}%)
  F1-Score:  {weighted_f1:.4f} ({weighted_f1*100:.2f}%)

Total Samples: {len(all_true_labels)}
Average Confidence: {np.mean(all_confidences):.4f}
    """
    
    ax3.text(0.1, 0.5, metrics_text, fontsize=12, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Subplot 4: Per-class detailed metrics (table)
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create table data
    table_data = []
    for i, class_name in enumerate(class_names):
        table_data.append([
            class_name,
            f'{precision[i]:.4f}',
            f'{recall[i]:.4f}',
            f'{f1[i]:.4f}',
            f'{int(support[i])}'
        ])
    
    table = ax4.table(cellText=table_data,
                     colLabels=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0, 0, 1, 1])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style the header
    for i in range(5):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style alternating rows
    for i in range(1, len(table_data) + 1):
        for j in range(5):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
    
    ax4.set_title('Per-Class Detailed Metrics', fontsize=13, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    metrics_path = output_path / 'evaluation_metrics.png'
    plt.savefig(metrics_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved evaluation metrics to: {metrics_path}")
    plt.close()
    
    # Print classification report to console
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(all_true_labels, all_pred_labels, 
                              target_names=class_names, digits=4))
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Macro-Averaged F1-Score: {macro_f1:.4f} ({macro_f1*100:.2f}%)")
    print(f"Weighted-Averaged F1-Score: {weighted_f1:.4f} ({weighted_f1*100:.2f}%)")
    print(f"Total Samples: {len(all_true_labels)}")
    print(f"Average Confidence: {np.mean(all_confidences):.4f}")
    print(f"\nAll visualizations saved to: {output_path.absolute()}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate model predictions on test dataset and generate evaluation visualizations',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python evaluate_test_dataset.py --model model.pt --dataset "C:\\path\\to\\dataset"
  python evaluate_test_dataset.py -m model.pt -d "C:\\path with spaces\\dataset" -o results
        '''
    )
    parser.add_argument('--model', '-m', type=str, required=True,
                        help='Path to the model checkpoint file')
    parser.add_argument('--dataset', '-d', type=str, required=True,
                        help='Path to test dataset directory (quote paths with spaces, e.g., "C:\\path with spaces\\dataset")')
    parser.add_argument('--output', '-o', type=str, default='evaluation_results',
                        help='Output directory for visualization images (default: evaluation_results)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Auto-detect if not specified')
    
    args = parser.parse_args()
    
    # Validate paths
    if not Path(args.model).exists():
        print(f"Error: Model file not found: {args.model}")
        return
    
    if not Path(args.dataset).exists():
        print(f"Error: Dataset directory not found: {args.dataset}")
        print("Note: If your path contains spaces, make sure to quote it, e.g., \"C:\\path with spaces\\dataset\"")
        return
    
    evaluate_test_dataset(args.model, args.dataset, args.output, args.device)


if __name__ == '__main__':
    main()

