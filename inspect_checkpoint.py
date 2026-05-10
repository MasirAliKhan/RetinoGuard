"""Script to inspect the structure of the RetCLIP checkpoint file."""
import torch
import sys


def inspect_checkpoint(checkpoint_path):
    """Inspect the structure of a PyTorch checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        print("\n" + "="*50)
        print("Checkpoint Type:", type(checkpoint))
        print("="*50)
        
        if isinstance(checkpoint, dict):
            print("\nCheckpoint Keys:")
            for key in checkpoint.keys():
                value = checkpoint[key]
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: Tensor {value.shape} ({value.dtype})")
                elif isinstance(value, dict):
                    print(f"  {key}: Dict with {len(value)} keys")
                    if len(value) <= 10:
                        print(f"    Keys: {list(value.keys())[:10]}")
                elif isinstance(value, (list, tuple)):
                    print(f"  {key}: {type(value).__name__} with {len(value)} items")
                else:
                    print(f"  {key}: {type(value).__name__}")
            
            # If it's a state_dict or has model keys, show some sample keys
            if 'state_dict' in checkpoint:
                print("\n" + "="*50)
                print("State Dict Keys (first 20):")
                print("="*50)
                state_dict = checkpoint['state_dict']
                for i, key in enumerate(list(state_dict.keys())[:20]):
                    print(f"  {key}: {state_dict[key].shape if hasattr(state_dict[key], 'shape') else type(state_dict[key])}")
            
            if 'model' in checkpoint:
                model = checkpoint['model']
                if isinstance(model, dict):
                    print("\n" + "="*50)
                    print("Model Dict Keys (first 20):")
                    print("="*50)
                    for i, key in enumerate(list(model.keys())[:20]):
                        print(f"  {key}: {model[key].shape if hasattr(model[key], 'shape') else type(model[key])}")
        
        elif isinstance(checkpoint, dict) and all(isinstance(k, str) for k in checkpoint.keys()):
            # It's a state_dict directly
            print("\n" + "="*50)
            print("State Dict Keys (first 30):")
            print("="*50)
            for i, key in enumerate(list(checkpoint.keys())[:30]):
                value = checkpoint[key]
                if isinstance(value, torch.Tensor):
                    print(f"  {key}: {value.shape} ({value.dtype})")
                else:
                    print(f"  {key}: {type(value)}")
            
            # Check for vision/image encoder keys
            vision_keys = [k for k in checkpoint.keys() 
                          if any(term in k.lower() for term in ['visual', 'image', 'vision', 'encoder', 'backbone'])]
            
            if vision_keys:
                print("\n" + "="*50)
                print(f"Found {len(vision_keys)} potential vision encoder keys:")
                print("="*50)
                for key in vision_keys[:20]:
                    print(f"  {key}")
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else 'ret-clip.pt'
    inspect_checkpoint(checkpoint_path)

