"""Analyze predictions on test set to understand class confusion patterns."""
import torch
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from PIL import Image
from inference import RetCLIPInference


def analyze_test_predictions(model_path, test_dir='combined_data/test'):
    """Analyze predictions on test set and create confusion matrix.
    
    Args:
        model_path: Path to the model checkpoint file
        test_dir: Path to test dataset directory (default: combined_data/test)
    """
    
    # Load model
    checkpoint_path = Path(model_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model path not found: {checkpoint_path}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("Loading model...")
    print(f"Loading model from {checkpoint_path}...")
    inference = RetCLIPInference(str(checkpoint_path), device=device)
    
    # Test dataset path
    test_root = Path(test_dir)
    if not test_root.exists():
        raise FileNotFoundError(f"Test directory not found: {test_root}")
    
    # Collect all predictions and store image paths for visualization
    all_true_labels = []
    all_pred_labels = []
    all_confidences = []
    class_predictions = {i: [] for i in range(5)}  # Store (img_path, pred_class, confidence) for each class
    
    print("\nCollecting predictions...")
    for class_idx in range(5):
        class_dir = test_root / str(class_idx)
        
        if not class_dir.exists():
            continue
        
        # Get all images
        image_files = sorted(list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpg')) + 
                            list(class_dir.glob('*.jpeg')))
        
        print(f"  Class {class_idx}: {len(image_files)} images")
        
        for img_path in image_files:
            result = inference.predict_image(img_path)
            if 'error' not in result:
                all_true_labels.append(class_idx)
                all_pred_labels.append(result['predicted_class'])
                all_confidences.append(result['confidence'])
                # Store for visualization
                class_predictions[class_idx].append({
                    'path': img_path,
                    'predicted_class': result['predicted_class'],
                    'confidence': result['confidence'],
                    'predicted_label': result['predicted_label']
                })
    
    # Generate per-class prediction visualizations
    print("\nGenerating per-class prediction visualizations...")
    output_dir = Path('test_visualizations')
    output_dir.mkdir(exist_ok=True)
    
    for class_idx in range(5):
        if len(class_predictions[class_idx]) == 0:
            continue
        
        class_name = inference.class_names[class_idx]
        predictions = class_predictions[class_idx]
        
        # Show all images (not limited to 16)
        num_samples = len(predictions)
        samples = predictions
        
        # Create figure with 5 columns (adjusts rows automatically)
        cols = 5
        rows = (num_samples + cols - 1) // cols  # Ceiling division
        fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
        
        # Flatten axes array (matplotlib returns 2D array for multiple rows, 1D for single row)
        if isinstance(axes, np.ndarray):
            axes = axes.flatten()
        else:
            # Single subplot case
            axes = np.array([axes])
        
        fig.suptitle(f'Class {class_idx}: {class_name} - All {num_samples} Predictions', 
                     fontsize=16, fontweight='bold')
        
        for idx, pred_info in enumerate(samples):
            ax = axes[idx]
            img_path = pred_info['path']
            pred_class = pred_info['predicted_class']
            confidence = pred_info['confidence']
            pred_label = pred_info['predicted_label']
            
            # Load and display image
            try:
                img = Image.open(img_path).convert('RGB')
                ax.imshow(img)
                ax.axis('off')
                
                # Determine color based on correctness
                is_correct = pred_class == class_idx
                color = 'green' if is_correct else 'red'
                status = '✓' if is_correct else '✗'
                
                # Add text overlay
                title = f"{status} {pred_label}\n{confidence:.2f}"
                ax.set_title(title, fontsize=9, color=color, fontweight='bold')
            except Exception as e:
                ax.text(0.5, 0.5, f"Error:\n{str(e)}", 
                       ha='center', va='center', transform=ax.transAxes, fontsize=8)
                ax.axis('off')
        
        # Hide unused subplots
        for idx in range(num_samples, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        # Save figure
        output_path = output_dir / f'class_{class_idx}_predictions.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_path} ({num_samples} images)")
        plt.close()
    
    # Create confusion matrix
    cm = confusion_matrix(all_true_labels, all_pred_labels)
    
    # Print classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    class_names = [inference.class_names[i] for i in range(5)]
    print(classification_report(all_true_labels, all_pred_labels, 
                              target_names=class_names, digits=3))
    
    # Create confusion matrix visualization
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Test Set Predictions', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    # Save confusion matrix
    output_path = Path('test_visualizations/confusion_matrix.png')
    output_path.parent.mkdir(exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nConfusion matrix saved to: {output_path}")
    plt.close()
    
    # Analyze per-class performance
    print("\n" + "="*60)
    print("PER-CLASS ANALYSIS")
    print("="*60)
    
    for class_idx in range(5):
        class_mask = np.array(all_true_labels) == class_idx
        if not np.any(class_mask):
            continue
        
        class_preds = np.array(all_pred_labels)[class_mask]
        class_confs = np.array(all_confidences)[class_mask]
        
        correct = np.sum(class_preds == class_idx)
        total = len(class_preds)
        accuracy = correct / total if total > 0 else 0
        
        # Find most common misclassification
        misclassifications = class_preds[class_preds != class_idx]
        if len(misclassifications) > 0:
            unique, counts = np.unique(misclassifications, return_counts=True)
            most_common_misclass = unique[np.argmax(counts)]
            misclass_count = counts[np.argmax(counts)]
            misclass_name = inference.class_names[most_common_misclass]
        else:
            misclass_name = "None"
            misclass_count = 0
        
        print(f"\n{class_names[class_idx]}:")
        print(f"  Accuracy: {correct}/{total} ({accuracy:.1%})")
        print(f"  Average Confidence: {np.mean(class_confs):.3f}")
        if misclass_count > 0:
            print(f"  Most Common Misclassification: {misclass_name} ({misclass_count} times)")
    
    # Overall statistics
    overall_acc = np.mean(np.array(all_true_labels) == np.array(all_pred_labels))
    avg_confidence = np.mean(all_confidences)
    
    print("\n" + "="*60)
    print("OVERALL STATISTICS")
    print("="*60)
    print(f"Overall Accuracy: {overall_acc:.1%}")
    print(f"Average Confidence: {avg_confidence:.3f}")
    print(f"Total Test Images: {len(all_true_labels)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze predictions on test set')
    parser.add_argument('--model', '-m', type=str, required=True,
                        help='Path to the model checkpoint file')
    parser.add_argument('--test-dir', '-t', type=str, default='combined_data/test',
                        help='Path to test dataset directory (default: combined_data/test)')
    
    args = parser.parse_args()
    
    analyze_test_predictions(args.model, args.test_dir)

