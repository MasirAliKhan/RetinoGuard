"""Inference script for RetCLIP diabetic retinopathy detection."""
import torch
import torch.nn.functional as F
from PIL import Image
import argparse
from pathlib import Path
import json
from torchvision import transforms

from model import load_retclip_model


class RetCLIPInference:
    """Inference class for RetCLIP model."""
    
    def __init__(self, checkpoint_path, device='cpu', num_classes=5):
        """
        Args:
            checkpoint_path: Path to model checkpoint (best_model.pt or checkpoint file)
            device: Device to run inference on
            num_classes: Number of classes
        """
        self.device = torch.device(device)
        self.num_classes = num_classes
        
        # Load checkpoint
        print(f"Loading model from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Load model architecture
        if 'config' in checkpoint:
            config = checkpoint['config']
            pretrained_path = config.get('pretrained_path', 'ret-clip.pt')
            num_classes = config.get('num_classes', 5)
        else:
            pretrained_path = None
            num_classes = 5
        
        # Load model
        self.model = load_retclip_model(
            num_classes=num_classes,
            pretrained_path=pretrained_path,
            device=self.device
        )
        
        # Load trained weights
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("Loaded model_state_dict from checkpoint")
        elif 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'], strict=False)
            print("Loaded state_dict from checkpoint")
        else:
            # Try loading directly
            self.model.load_state_dict(checkpoint, strict=False)
            print("Loaded checkpoint directly")
        
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Class names
        self.class_names = {
            0: "No DR",
            1: "Mild DR",
            2: "Moderate DR",
            3: "Severe DR",
            4: "Proliferative DR"
        }
    
    def predict_image(self, image_path):
        """Predict class for a single image.
        
        Args:
            image_path: Path to image file
            
        Returns:
            dict with predictions
        """
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            return {"error": f"Failed to load image: {e}"}
        
        # Preprocess
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = F.softmax(logits, dim=1)
            pred_class = torch.argmax(logits, dim=1).item()
            confidence = probs[0][pred_class].item()
        
        # Get probabilities for all classes
        all_probs = {self.class_names[i]: probs[0][i].item() 
                    for i in range(self.num_classes)}
        
        return {
            "predicted_class": pred_class,
            "predicted_label": self.class_names[pred_class],
            "confidence": confidence,
            "all_probabilities": all_probs,
            "image_path": str(image_path)
        }
    
    def predict_batch(self, image_paths):
        """Predict classes for multiple images.
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for img_path in image_paths:
            result = self.predict_image(img_path)
            results.append(result)
        return results
    
    def predict_from_directory(self, directory_path, num_samples=None):
        """Predict classes for all images in a directory.
        
        Args:
            directory_path: Path to directory containing images
            num_samples: Number of images to process (None for all)
            
        Returns:
            List of prediction dictionaries
        """
        directory = Path(directory_path)
        image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        
        # Find all images
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(list(directory.glob(f'*{ext}')))
            image_paths.extend(list(directory.glob(f'*{ext.upper()}')))
        
        if num_samples:
            image_paths = image_paths[:num_samples]
        
        print(f"Found {len(image_paths)} images in {directory_path}")
        
        return self.predict_batch(image_paths)


def main():
    parser = argparse.ArgumentParser(description='RetCLIP Inference for Diabetic Retinopathy Detection')
    
    parser.add_argument('--checkpoint', type=str, 
                        default=r'C:\Users\mohid\Desktop\fyp\outputs\retclip_train\best_model.pt',
                        help='Path to model checkpoint (best_model.pt)')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image file')
    parser.add_argument('--directory', type=str, default=None,
                        help='Path to directory containing images')
    parser.add_argument('--class_dir', type=str, default=None,
                        help='Path to class directory (e.g., dataset/sorted_test/0)')
    parser.add_argument('--num_samples', type=int, default=None,
                        help='Number of samples to process from directory')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Auto-detect if not specified')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file to save predictions (JSON)')
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Load model
    inference = RetCLIPInference(args.checkpoint, device=device)
    
    # Run inference
    results = []
    
    if args.image:
        # Single image
        print(f"\nPredicting on single image: {args.image}")
        result = inference.predict_image(args.image)
        results.append(result)
        print(f"Prediction: {result.get('predicted_label')} (confidence: {result.get('confidence'):.4f})")
        print(f"All probabilities: {result.get('all_probabilities')}")
    
    elif args.directory:
        # Directory of images
        print(f"\nPredicting on images in directory: {args.directory}")
        results = inference.predict_from_directory(args.directory, args.num_samples)
        print(f"\nProcessed {len(results)} images")
        for i, result in enumerate(results[:5]):  # Show first 5
            if 'error' not in result:
                print(f"{i+1}. {Path(result['image_path']).name}: "
                      f"{result['predicted_label']} ({result['confidence']:.4f})")
    
    elif args.class_dir:
        # Class directory (for testing on specific class)
        print(f"\nPredicting on class directory: {args.class_dir}")
        results = inference.predict_from_directory(args.class_dir, args.num_samples)
        
        # Get true class from directory name
        true_class = int(Path(args.class_dir).name)
        correct = sum(1 for r in results if r.get('predicted_class') == true_class)
        total = len([r for r in results if 'error' not in r])
        
        print(f"\nResults for class {true_class} ({inference.class_names[true_class]}):")
        print(f"  Correct: {correct}/{total} ({100*correct/total:.1f}%)")
        
        # Show some examples
        for i, result in enumerate(results[:5]):
            if 'error' not in result:
                is_correct = "✓" if result['predicted_class'] == true_class else "✗"
                print(f"  {is_correct} {Path(result['image_path']).name}: "
                      f"{result['predicted_label']} ({result['confidence']:.4f})")
    
    else:
        print("Error: Please specify --image, --directory, or --class_dir")
        return
    
    # Save results if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()

