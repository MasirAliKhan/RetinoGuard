import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math
import re


class MultiheadAttentionCompat(nn.Module):
    """Multi-head attention compatible with CLIP checkpoint structure."""
    
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        # Match checkpoint structure exactly
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.constant_(self.in_proj_bias, 0.)
        nn.init.constant_(self.out_proj.bias, 0.)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, 
                need_weights: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # query, key, value all have shape [seq_len, batch, embed_dim] (LND format)
        seq_len, batch_size, embed_dim = query.shape
        
        # Project to Q, K, V - qkv has shape [seq_len, batch, 3*embed_dim]
        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        
        # Reshape: [seq_len, batch, 3*embed_dim] -> [seq_len, batch, 3, num_heads, head_dim]
        qkv = qkv.view(seq_len, batch_size, 3, self.num_heads, self.head_dim)
        
        # Split into Q, K, V: [seq_len, batch, num_heads, head_dim] each
        q = qkv[:, :, 0, :, :].contiguous()
        k = qkv[:, :, 1, :, :].contiguous()
        v = qkv[:, :, 2, :, :].contiguous()
        
        # Rearrange for multi-head attention: [batch, num_heads, seq_len, head_dim]
        q = q.permute(1, 2, 0, 3).contiguous()
        k = k.permute(1, 2, 0, 3).contiguous()
        v = v.permute(1, 2, 0, 3).contiguous()
        
        # Flatten batch and heads for batch matrix multiplication
        q = q.view(batch_size * self.num_heads, seq_len, self.head_dim)
        k = k.view(batch_size * self.num_heads, seq_len, self.head_dim)
        v = v.view(batch_size * self.num_heads, seq_len, self.head_dim)
        
        # Scaled dot-product attention
        scale = math.sqrt(float(self.head_dim))
        attn_scores = torch.bmm(q, k.transpose(1, 2)) / scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_output = torch.bmm(attn_probs, v)  # [batch*heads, seq_len, head_dim]
        
        # Reshape back: [batch, num_heads, seq_len, head_dim]
        attn_output = attn_output.view(batch_size, self.num_heads, seq_len, self.head_dim)
        
        # Combine heads: [seq_len, batch, embed_dim]
        attn_output = attn_output.permute(2, 0, 1, 3).contiguous()
        attn_output = attn_output.view(seq_len, batch_size, embed_dim)
        
        # Output projection
        attn_output = self.out_proj(attn_output)
        
        if need_weights:
            attn_weights = attn_probs.view(batch_size, self.num_heads, seq_len, seq_len)
            return attn_output, attn_weights
        return attn_output, None


class ResidualAttentionBlock(nn.Module):
    """Residual attention block matching CLIP architecture."""
    
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = MultiheadAttentionCompat(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model)
        
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
    
    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln_1(x), self.ln_1(x), self.ln_1(x), need_weights=False)[0]
        x = x + self.mlp(self.ln_2(x))
        return x


class RetCLIPVisionEncoder(nn.Module):
    """RetCLIP Vision Encoder that matches the checkpoint structure exactly."""
    
    def __init__(self, input_resolution: int = 224, patch_size: int = 16, width: int = 768, 
                 layers: int = 12, heads: int = 12, output_dim: int = 512):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)
        
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        
        self.transformer = nn.ModuleList([
            ResidualAttentionBlock(width, heads) for _ in range(layers)
        ])
        
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))
    
    def forward(self, x: torch.Tensor):
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1)  # shape = [*, width, grid ** 2]
        x = x.permute(0, 2, 1)  # shape = [*, grid ** 2, width]
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        x = x + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # NLD -> LND for attention
        
        for block in self.transformer:
            x = block(x)
        
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_post(x[:, 0, :])
        
        if self.proj is not None:
            x = x @ self.proj
        
        return x


class RetCLIPClassifier(nn.Module):
    """RetCLIP-based classifier for diabetic retinopathy detection."""
    
    def __init__(self, num_classes=5, pretrained_path: Optional[str] = None, feature_dim=512):
        super(RetCLIPClassifier, self).__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        
        # Create vision encoder
        self.vision_encoder = RetCLIPVisionEncoder(
            input_resolution=224,
            patch_size=16,
            width=768,
            layers=12,
            heads=12,
            output_dim=512
        )
        
        # Load pretrained weights
        if pretrained_path:
            self._load_pretrained_weights(pretrained_path)
            # Freeze encoder initially
            self.freeze_encoder()
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def _load_pretrained_weights(self, checkpoint_path):
        """Load pretrained RetCLIP weights with careful key mapping."""
        print(f"Loading pretrained weights from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        # Get model's state dict to check shapes
        model_state = self.vision_encoder.state_dict()
        
        # Build mapping from checkpoint keys to model keys
        vision_state_dict = {}
        
        for ckpt_key, ckpt_value in checkpoint.items():
            if not ckpt_key.startswith('module.visual.'):
                continue
            
            # Remove 'module.visual.' prefix
            base_key = ckpt_key.replace('module.visual.', '')
            
            # Handle transformer blocks - map resblocks.X to transformer.X
            if 'transformer.resblocks' in base_key:
                # Extract block number
                match = re.match(r'transformer\.resblocks\.(\d+)\.(.+)', base_key)
                if match:
                    block_idx = match.group(1)
                    remainder = match.group(2)
                    
                    # Map specific components
                    if remainder.startswith('ln_1.'):
                        new_key = f'transformer.{block_idx}.ln_1.{remainder.split(".", 1)[1]}'
                    elif remainder.startswith('ln_2.'):
                        new_key = f'transformer.{block_idx}.ln_2.{remainder.split(".", 1)[1]}'
                    elif remainder.startswith('attn.'):
                        # Attention layer - map directly
                        attn_part = remainder.split('.', 1)[1]
                        new_key = f'transformer.{block_idx}.attn.{attn_part}'
                    elif remainder.startswith('mlp.c_fc.'):
                        # MLP first linear layer -> mlp.0
                        mlp_part = remainder.split('.', 2)[2]
                        new_key = f'transformer.{block_idx}.mlp.0.{mlp_part}'
                    elif remainder.startswith('mlp.c_proj.'):
                        # MLP second linear layer -> mlp.2
                        mlp_part = remainder.split('.', 2)[2]
                        new_key = f'transformer.{block_idx}.mlp.2.{mlp_part}'
                    else:
                        new_key = f'transformer.{block_idx}.{remainder}'
                    
                    base_key = new_key
            
            # Check if this key exists in model and shapes match
            if base_key in model_state:
                model_shape = model_state[base_key].shape
                ckpt_shape = ckpt_value.shape
                
                if model_shape == ckpt_shape:
                    vision_state_dict[base_key] = ckpt_value
                else:
                    print(f"  Shape mismatch: {base_key} - model {model_shape} vs checkpoint {ckpt_shape}")
            elif base_key not in model_state:
                # Try without checking - might be a buffer
                pass
        
        # Load weights
        print(f"\nLoading {len(vision_state_dict)} parameters...")
        missing_keys, unexpected_keys = self.vision_encoder.load_state_dict(vision_state_dict, strict=False)
        
        print(f"\nWeight loading summary:")
        print(f"  Loaded: {len(vision_state_dict)} parameters")
        
        if missing_keys:
            print(f"  Missing keys: {len(missing_keys)}")
            if len(missing_keys) <= 15:
                for key in missing_keys[:10]:
                    print(f"    - {key}")
        
        if unexpected_keys:
            print(f"  Unexpected keys: {len(unexpected_keys)}")
            if len(unexpected_keys) <= 5:
                for key in unexpected_keys:
                    print(f"    + {key}")
        
        # Calculate coverage
        total_params = sum(p.numel() for p in self.vision_encoder.parameters())
        loaded_params = sum(v.numel() for k, v in vision_state_dict.items() if k in model_state)
        if total_params > 0:
            print(f"  Parameter coverage: {loaded_params:,}/{total_params:,} ({100*loaded_params/total_params:.1f}%)")
    
    def freeze_encoder(self):
        """Freeze the vision encoder parameters."""
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
        print("Vision encoder frozen")
    
    def unfreeze_encoder(self):
        """Unfreeze the vision encoder parameters for fine-tuning."""
        for param in self.vision_encoder.parameters():
            param.requires_grad = True
        print("Vision encoder unfrozen for fine-tuning")
    
    def forward(self, x):
        """Forward pass through the model."""
        features = self.vision_encoder(x)
        logits = self.classifier(features)
        return logits


def load_retclip_model(num_classes=5, pretrained_path='ret-clip.pt', device='cpu'):
    """Load RetCLIP model with pretrained weights."""
    model = RetCLIPClassifier(
        num_classes=num_classes,
        pretrained_path=pretrained_path,
        feature_dim=512
    )
    model = model.to(device)
    return model


if __name__ == "__main__":
    print("Testing RetCLIP model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = load_retclip_model(num_classes=5, pretrained_path='ret-clip.pt', device=device)
    
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"Model output shape: {output.shape}")
    print(f"Expected shape: (2, 5)")
