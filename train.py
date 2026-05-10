import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import os
import argparse
from pathlib import Path
import json
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from datetime import datetime

from dataset_loader import get_dataloaders
from model import load_retclip_model


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance and hard examples.
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    
    Where:
    - α_t: class weight (balances class importance)
    - γ: focusing parameter (focuses on hard examples)
    - p_t: predicted probability for true class
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class Trainer:
    """Trainer class for RetCLIP diabetic retinopathy detection model."""
    
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config['device']
        self.model = self.model.to(self.device)
        
        # Loss function with optional class weights or focal loss
        loss_type = config.get('loss_type', 'ce')  # 'ce' or 'focal'
        
        if loss_type == 'focal':
            # Focal loss for hard examples (Classes 3 & 4)
            alpha = None
            if config.get('use_class_weights', False) and 'class_weights' in config:
                alpha = torch.tensor(config['class_weights'], dtype=torch.float32).to(self.device)
            gamma = config.get('focal_gamma', 2.0)
            self.criterion = FocalLoss(alpha=alpha, gamma=gamma)
            self.log(f"Using Focal Loss (gamma={gamma})")
            if alpha is not None:
                self.log(f"  with class weights: {config['class_weights']}")
        elif config.get('use_class_weights', False) and 'class_weights' in config:
            class_weights = torch.tensor(config['class_weights'], dtype=torch.float32).to(self.device)
            self.criterion = nn.CrossEntropyLoss(weight=class_weights)
            self.log(f"Using CrossEntropyLoss with class weights: {config['class_weights']}")
        else:
            self.criterion = nn.CrossEntropyLoss()
            self.log("Using standard CrossEntropyLoss")
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler
        if config['scheduler'] == 'reduce_on_plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5,
                verbose=True
            )
        elif config['scheduler'] == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=config['epochs'],
                eta_min=config['learning_rate'] * 0.01
            )
        else:
            self.scheduler = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_path = None
        self.best_epoch = 0
        
        # Early stopping
        self.early_stopping_patience = config.get('early_stopping_patience', None)
        self.early_stopping_counter = 0
        self.early_stopping_enabled = self.early_stopping_patience is not None and self.early_stopping_patience > 0
        
        if self.early_stopping_enabled:
            self.log(f"Early stopping enabled with patience: {self.early_stopping_patience}")
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create log file in the same directory as weights
        self.log_file = self.output_dir / 'training_log.txt'
        self.log_file_handle = open(self.log_file, 'w', encoding='utf-8')
        
        # Write header to log file
        self.log(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log("="*50)
    
    def log(self, message):
        """Log message to both console and log file."""
        print(message)
        if hasattr(self, 'log_file_handle') and self.log_file_handle:
            self.log_file_handle.write(message + '\n')
            self.log_file_handle.flush()  # Ensure immediate write
    
    def close_log(self):
        """Close the log file."""
        if hasattr(self, 'log_file_handle') and self.log_file_handle:
            self.log_file_handle.close()
            self.log_file_handle = None
    
    def __del__(self):
        """Close log file when trainer is destroyed."""
        self.close_log()
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        if self.config.get('unfreeze_encoder', False):
            self.model.unfreeze_encoder()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model."""
        self.model.eval()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Statistics
                running_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        # Calculate F1 score
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        return epoch_loss, epoch_acc, f1, cm
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'config': self.config,
            'best_val_acc': self.best_val_acc
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save regular checkpoint
        checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pt'
        torch.save(checkpoint, checkpoint_path)
        
            # Save best model
        if is_best:
            best_path = self.output_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            self.best_model_path = best_path
            self.log(f"Saved best model with validation accuracy: {self.best_val_acc:.4f}")
    
    def train(self):
        """Main training loop."""
        self.log(f"Starting training for {self.config['epochs']} epochs...")
        self.log(f"Device: {self.device}")
        self.log(f"Training samples: {len(self.train_loader.dataset)}")
        self.log(f"Validation samples: {len(self.val_loader.dataset)}")
        self.log(f"Output directory: {self.output_dir}")
        self.log(f"Log file: {self.log_file}")
        
        for epoch in range(1, self.config['epochs'] + 1):
            self.log(f"\n{'='*50}")
            self.log(f"Epoch {epoch}/{self.config['epochs']}")
            self.log(f"{'='*50}")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_f1, cm = self.validate()
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_f1)
            
            # Print epoch results
            self.log(f"\nEpoch {epoch} Results:")
            self.log(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            self.log(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            self.log(f"\nConfusion Matrix:")
            self.log(str(cm))
            
            # Save checkpoint
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.early_stopping_counter = 0  # Reset counter on improvement
            else:
                # Increment counter if no improvement
                if self.early_stopping_enabled:
                    self.early_stopping_counter += 1
            
            if epoch % self.config.get('save_freq', 1) == 0 or is_best:
                self.save_checkpoint(epoch, is_best=is_best)
            
            # Save history
            history_path = self.output_dir / 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump(self.history, f, indent=2)
            
            # Early stopping check
            if self.early_stopping_enabled:
                if self.early_stopping_counter >= self.early_stopping_patience:
                    self.log(f"\n{'='*50}")
                    self.log(f"Early stopping triggered!")
                    self.log(f"No improvement for {self.early_stopping_patience} epochs")
                    self.log(f"Best validation accuracy: {self.best_val_acc:.4f} at epoch {self.best_epoch}")
                    self.log(f"Stopping training at epoch {epoch}")
                    break
                else:
                    self.log(f"Early stopping: {self.early_stopping_counter}/{self.early_stopping_patience} epochs without improvement")
        
        self.log(f"\n{'='*50}")
        self.log("Training completed!")
        self.log(f"Best validation accuracy: {self.best_val_acc:.4f}")
        self.log(f"Best model saved at: {self.best_model_path}")
        self.log(f"Training ended at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Close log file
        self.close_log()


def main():
    parser = argparse.ArgumentParser(description='Train RetCLIP for Diabetic Retinopathy Detection')
    
    # Data arguments
    parser.add_argument('--data_root', type=str, default='dataset',
                        help='Root directory containing sorted_train and sorted_val')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--image_size', type=int, default=224,
                        help='Input image size')
    
    # Model arguments
    parser.add_argument('--pretrained_path', type=str, default='ret-clip.pt',
                        help='Path to pretrained RetCLIP weights')
    parser.add_argument('--num_classes', type=int, default=5,
                        help='Number of classes')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='reduce_on_plateau',
                        choices=['reduce_on_plateau', 'cosine', 'none'],
                        help='Learning rate scheduler')
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping value (0 to disable)')
    parser.add_argument('--unfreeze_encoder', action='store_true',
                        help='Unfreeze encoder for fine-tuning')
    parser.add_argument('--use_class_weights', action='store_true',
                        help='Use class weights to handle class imbalance')
    parser.add_argument('--loss_type', type=str, default='ce',
                        choices=['ce', 'focal'],
                        help='Loss function type: ce (CrossEntropy) or focal (Focal Loss)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma parameter (focusing parameter, default: 2.0)')
    parser.add_argument('--early_stopping_patience', type=int, default=None,
                        help='Early stopping patience (epochs without improvement). Set to None to disable (default: None)')
    parser.add_argument('--boost_severe_classes', action='store_true',
                        help='Boost Classes 3 & 4 weights even if data is balanced (for addressing confusion issues)')
    
    # Output arguments
    parser.add_argument('--output_dir', type=str, default='outputs',
                        help='Output directory for checkpoints and logs')
    parser.add_argument('--save_freq', type=int, default=5,
                        help='Frequency of saving checkpoints (in epochs)')
    
    # Device
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Auto-detect if not specified')
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Create output directory with counter
    output_base = Path(args.output_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Find existing training directories and get the highest counter
    existing_dirs = [d for d in output_base.iterdir() 
                     if d.is_dir() and d.name.startswith('retclip_train_')]
    
    counter = 1
    if existing_dirs:
        # Extract numbers from existing directory names
        numbers = []
        for d in existing_dirs:
            # Try to extract number from directory name (e.g., "retclip_train_1" -> 1)
            name = d.name.replace('retclip_train_', '')
            try:
                # If it's a number, use it
                num = int(name)
                numbers.append(num)
            except ValueError:
                # If it's not a number (old timestamp format), skip it
                continue
        
        if numbers:
            counter = max(numbers) + 1
    
    output_dir = output_base / f"retclip_train_{counter}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    config = vars(args)
    config['device'] = str(device)
    config['output_dir'] = str(output_dir)
    
    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # Load data
    print("\nLoading datasets...")
    train_loader, val_loader = get_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size
    )
    
    # Compute class weights if requested
    if args.use_class_weights:
        print("\nComputing class weights from training dataset...")
        from collections import Counter
        all_labels = []
        for _, labels in train_loader:
            all_labels.extend(labels.numpy())
        
        class_counts = Counter(all_labels)
        total_samples = len(all_labels)
        num_classes = len(class_counts)
        
        # Compute inverse frequency weights
        class_weights = []
        for i in range(num_classes):
            count = class_counts.get(i, 1)  # Avoid division by zero
            weight = total_samples / (num_classes * count)
            class_weights.append(weight)
        
        # Normalize weights
        class_weights = np.array(class_weights)
        class_weights = class_weights / class_weights.sum() * num_classes
        
        # Only boost Classes 3 & 4 if explicitly requested via --boost_severe_classes flag
        boost_severe_classes = config.get('boost_severe_classes', False)
        
        if boost_severe_classes:
            # Boost weights for Classes 3 & 4 (Severe and Proliferative DR)
            # These are the hardest classes that confuse each other
            if num_classes >= 5:
                class_weights[3] *= 1.5  # Boost Severe DR
                class_weights[4] *= 1.5  # Boost Proliferative DR
                # Renormalize after boosting
                class_weights = class_weights / class_weights.sum() * num_classes
                print(f"  (Classes 3 & 4 boosted by 1.5x to help with confusion)")
        
        config['class_weights'] = class_weights.tolist()
        config['use_class_weights'] = True
        
        print(f"Class distribution: {dict(class_counts)}")
        print(f"Computed class weights: {class_weights}")
    else:
        config['use_class_weights'] = False
    
    # Add loss type to config
    config['loss_type'] = args.loss_type
    config['focal_gamma'] = args.focal_gamma
    
    # Load model
    print("\nLoading model...")
    model = load_retclip_model(
        num_classes=args.num_classes,
        pretrained_path=args.pretrained_path,
        device=device
    )
    
    # Create trainer (this will create the log file)
    trainer = Trainer(model, train_loader, val_loader, config)
    
    # Log configuration
    trainer.log("="*50)
    trainer.log("RetCLIP Training Configuration")
    trainer.log("="*50)
    for key, value in config.items():
        trainer.log(f"  {key}: {value}")
    trainer.log("="*50)
    
    # Also print to console for immediate feedback
    print("="*50)
    print("RetCLIP Training Configuration")
    print("="*50)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("="*50)
    
    # Train
    try:
        trainer.train()
    except Exception as e:
        trainer.log(f"\n{'='*50}")
        trainer.log(f"Training failed with error: {str(e)}")
        trainer.log(f"Error occurred at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        trainer.close_log()
        raise


if __name__ == '__main__':
    main()

