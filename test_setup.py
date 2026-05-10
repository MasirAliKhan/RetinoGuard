"""Test script to verify the training setup works correctly."""
import torch
from dataset_loader import get_dataloaders
from model import load_retclip_model


def test_dataset_loader():
    """Test dataset loading."""
    print("="*50)
    print("Testing Dataset Loader")
    print("="*50)
    
    try:
        train_loader, val_loader = get_dataloaders(
            data_root='dataset',
            batch_size=4,
            num_workers=0,
            image_size=224
        )
        
        print(f"✓ Train batches: {len(train_loader)}")
        print(f"✓ Val batches: {len(val_loader)}")
        
        # Test a batch
        for images, labels in train_loader:
            print(f"✓ Batch shape: {images.shape}")
            print(f"✓ Labels: {labels.tolist()}")
            break
        
        return True
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_loading():
    """Test model loading."""
    print("\n" + "="*50)
    print("Testing Model Loading")
    print("="*50)
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        model = load_retclip_model(
            num_classes=5,
            pretrained_path='ret-clip.pt',
            device=device
        )
        
        print(f"✓ Model loaded successfully")
        print(f"✓ Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"✓ Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        # Test forward pass
        dummy_input = torch.randn(2, 3, 224, 224).to(device)
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"✓ Forward pass successful")
        print(f"✓ Output shape: {output.shape}")
        print(f"✓ Expected shape: (2, 5)")
        
        if output.shape == (2, 5):
            print("✓ Output shape matches expected!")
        
        return True
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_step():
    """Test a single training step."""
    print("\n" + "="*50)
    print("Testing Training Step")
    print("="*50)
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load data
        train_loader, _ = get_dataloaders(
            data_root='dataset',
            batch_size=4,
            num_workers=0,
            image_size=224
        )
        
        # Load model
        model = load_retclip_model(
            num_classes=5,
            pretrained_path='ret-clip.pt',
            device=device
        )
        
        # Test training step
        model.train()
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        
        images, labels = next(iter(train_loader))
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        print(f"✓ Training step successful")
        print(f"✓ Loss: {loss.item():.4f}")
        
        return True
    except Exception as e:
        print(f"✗ Error in training step: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    print("RetCLIP Training Setup Test")
    print("="*50)
    
    results = []
    results.append(("Dataset Loader", test_dataset_loader()))
    results.append(("Model Loading", test_model_loading()))
    results.append(("Training Step", test_training_step()))
    
    print("\n" + "="*50)
    print("Test Summary")
    print("="*50)
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{name}: {status}")
    
    all_passed = all(result[1] for result in results)
    print("\n" + "="*50)
    if all_passed:
        print("✓ All tests passed! Ready to train.")
    else:
        print("✗ Some tests failed. Please fix the issues above.")
    print("="*50)

