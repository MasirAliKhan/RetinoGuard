import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path


class APOTS2019Dataset(Dataset):
    """Dataset loader for APOTS 2019 diabetic retinopathy detection dataset.
    
    The dataset should be organized as (supports both formats):
    New format:
    - train/0/, train/1/, ..., train/4/
    - val/0/, val/1/, ..., val/4/
    - test/0/, test/1/, ..., test/4/
    
    Old format:
    - sorted_train/0/, sorted_train/1/, ..., sorted_train/4/
    - sorted_val/0/, sorted_val/1/, ..., sorted_val/4/
    - sorted_test/0/, sorted_test/1/, ..., sorted_test/4/
    """
    
    def __init__(self, root_dir, split='train', transform=None, image_size=224):
        """
        Args:
            root_dir: Root directory containing sorted_train, sorted_val, sorted_test
            split: One of 'train', 'val', 'test'
            transform: Optional transform to be applied on images
            image_size: Size to resize images to
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.num_classes = 5
        
        # Default transforms
        if transform is None:
            if split == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])
                ])
            else:  # val or test
                self.transform = transforms.Compose([
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])
                ])
        else:
            self.transform = transform
        
        # Load image paths and labels
        self.samples = []
        self._load_samples()
    
    def _load_samples(self):
        """Load all image paths and their corresponding labels."""
        # Try new format first (train/val/test), then old format (sorted_train/sorted_val/sorted_test)
        split_dir = self.root_dir / self.split
        if not split_dir.exists():
            # Fall back to old format
            split_dir = self.root_dir / f'sorted_{self.split}'
        
        if not split_dir.exists():
            raise ValueError(f"Split directory not found. Tried: {self.root_dir / self.split} and {self.root_dir / f'sorted_{self.split}'}")
        
        # Iterate through class directories (0-4)
        for class_idx in range(self.num_classes):
            class_dir = split_dir / str(class_idx)
            if not class_dir.exists():
                continue
            
            # Get all images in this class directory (supports png, jpg, jpeg)
            image_files = (list(class_dir.glob('*.png')) + 
                          list(class_dir.glob('*.jpg')) + 
                          list(class_dir.glob('*.jpeg')))
            
            for img_path in image_files:
                self.samples.append((img_path, class_idx))
        
        print(f"Loaded {len(self.samples)} samples from {self.split} split")
        # Print class distribution
        class_counts = {}
        for _, label in self.samples:
            class_counts[label] = class_counts.get(label, 0) + 1
        print(f"Class distribution: {class_counts}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (self.image_size, self.image_size))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)


def get_dataloaders(data_root, batch_size=32, num_workers=4, image_size=224):
    """Create train and validation dataloaders.
    
    Args:
        data_root: Root directory containing train/val (or sorted_train/sorted_val)
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        image_size: Size to resize images to
    
    Returns:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
    """
    train_dataset = APOTS2019Dataset(
        root_dir=data_root,
        split='train',
        image_size=image_size
    )
    
    val_dataset = APOTS2019Dataset(
        root_dir=data_root,
        split='val',
        image_size=image_size
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test the dataset loader
    data_root = "dataset"
    
    print("Testing dataset loader...")
    train_loader, val_loader = get_dataloaders(data_root, batch_size=8, num_workers=0)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Test a batch
    for images, labels in train_loader:
        print(f"\nBatch shape: {images.shape}")
        print(f"Labels: {labels}")
        break

