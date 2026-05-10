"""Script to check model structure and compare with checkpoint."""
import torch
from model import RetCLIPVisionEncoder


def check_model_structure():
    """Check the actual structure of our model."""
    print("="*60)
    print("Model Structure")
    print("="*60)
    
    model = RetCLIPVisionEncoder()
    
    print("\nModel parameters:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.shape}")
    
    print("\n" + "="*60)
    print("Key patterns:")
    print("="*60)
    
    transformer_keys = [name for name in model.state_dict().keys() if 'transformer' in name]
    for key in transformer_keys[:20]:  # Show first 20
        print(f"  {key}")


def check_checkpoint_structure():
    """Check checkpoint structure."""
    print("\n" + "="*60)
    print("Checkpoint Structure (first 30 vision keys)")
    print("="*60)
    
    checkpoint = torch.load('ret-clip.pt', map_location='cpu', weights_only=False)
    
    vision_keys = [k for k in checkpoint.keys() if k.startswith('module.visual.')]
    for key in vision_keys[:30]:
        value = checkpoint[key]
        print(f"  {key}: {value.shape}")


if __name__ == '__main__':
    check_model_structure()
    check_checkpoint_structure()

