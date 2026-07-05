"""
=============================================================================
 ChessWala — AlphaZero Neural Network
=============================================================================
 Deep Residual Network with dual heads (Policy + Value).
 
 Architecture (following AlphaZero paper):
   - 1 initial convolution block
   - N residual blocks (default 19, each with 256 filters)
   - Policy head: outputs 4,672 move probabilities
   - Value head: outputs scalar evaluation in [-1, 1]
 
 Optimized for RTX 5070 TI with mixed precision training.
=============================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    NUM_RESIDUAL_BLOCKS, NUM_FILTERS, INPUT_PLANES,
    POLICY_OUTPUT_SIZE, VALUE_FC_SIZE
)


class ConvBlock(nn.Module):
    """Initial convolution block: Conv → BN → ReLU"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class ResidualBlock(nn.Module):
    """
    Residual block: two convolutions with skip connection.
    Conv → BN → ReLU → Conv → BN → Skip → ReLU
    """
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + residual
        return F.relu(out, inplace=True)


class PolicyHead(nn.Module):
    """
    Policy head: predicts move probabilities.
    Conv(1×1, 73 filters) → BN → ReLU → Flatten → 4,672
    """
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 73, 1, bias=False)
        self.bn = nn.BatchNorm2d(73)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        # Flatten: batch × 73 × 8 × 8 → batch × 4672
        return x.view(x.size(0), -1)


class ValueHead(nn.Module):
    """
    Value head: predicts position evaluation.
    Conv(1×1, 1 filter) → BN → ReLU → FC(64, fc_size) → ReLU → FC(fc_size, 1) → tanh
    """
    
    def __init__(self, in_channels: int, fc_size: int = 256):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(1)
        self.fc1 = nn.Linear(8 * 8, fc_size)
        self.fc2 = nn.Linear(fc_size, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)), inplace=True)
        x = x.view(x.size(0), -1)  # Flatten to batch × 64
        x = F.relu(self.fc1(x), inplace=True)
        return torch.tanh(self.fc2(x)).squeeze(-1)


class AlphaZeroNetwork(nn.Module):
    """
    Complete AlphaZero neural network.
    
    Args:
        in_channels: Number of input planes (default: 18)
        num_filters: Number of filters in residual tower (default: 256)
        num_blocks: Number of residual blocks (default: 19)
        policy_size: Size of policy output (default: 4672)
        value_fc_size: Hidden size of value head FC layer (default: 256)
    """
    
    def __init__(
        self,
        in_channels: int = INPUT_PLANES,
        num_filters: int = NUM_FILTERS,
        num_blocks: int = NUM_RESIDUAL_BLOCKS,
        policy_size: int = POLICY_OUTPUT_SIZE,
        value_fc_size: int = VALUE_FC_SIZE
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.num_filters = num_filters
        self.num_blocks = num_blocks
        
        # Initial convolution
        self.input_block = ConvBlock(in_channels, num_filters)
        
        # Residual tower
        self.residual_tower = nn.Sequential(
            *[ResidualBlock(num_filters) for _ in range(num_blocks)]
        )
        
        # Dual heads
        self.policy_head = PolicyHead(num_filters)
        self.value_head = ValueHead(num_filters, value_fc_size)
    
    def forward(self, x: torch.Tensor):
        """
        Forward pass.
        
        Args:
            x: Board tensor of shape (batch, in_channels, 8, 8)
            
        Returns:
            policy_logits: Raw logits of shape (batch, 4672)
            value: Evaluation of shape (batch,) in range [-1, 1]
        """
        # Shared trunk
        x = self.input_block(x)
        x = self.residual_tower(x)
        
        # Dual heads
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        
        return policy_logits, value
    
    def predict(self, x: torch.Tensor):
        """
        Predict with softmax applied to policy.
        Returns (policy_probs, value) — both as numpy arrays.
        """
        self.eval()
        with torch.no_grad():
            policy_logits, value = self.forward(x)
            policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_probs.cpu().numpy(), value.cpu().numpy()
    
    def get_param_count(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def summary(self) -> str:
        """Return a human-readable model summary."""
        total_params = self.get_param_count()
        lines = [
            "═" * 60,
            "  AlphaZero Chess Network",
            "═" * 60,
            f"  Input planes:      {self.in_channels}",
            f"  Filters:           {self.num_filters}",
            f"  Residual blocks:   {self.num_blocks}",
            f"  Policy outputs:    4,672",
            f"  Value output:      1 (tanh)",
            f"  Total parameters:  {total_params:,}",
            f"  Model size:        ~{total_params * 4 / 1024 / 1024:.1f} MB (FP32)",
            "═" * 60,
        ]
        return "\n".join(lines)


def create_model(device=None) -> AlphaZeroNetwork:
    """Create and return a new AlphaZero network, moved to device."""
    if device is None:
        import config
        device = config.DEVICE
    
    model = AlphaZeroNetwork()
    model = model.to(device)
    return model


def load_model(path: str, device=None) -> AlphaZeroNetwork:
    """Load a model from checkpoint."""
    if device is None:
        import config
        device = config.DEVICE
    
    model = AlphaZeroNetwork()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    return model


if __name__ == "__main__":
    # Quick test
    model = AlphaZeroNetwork()
    print(model.summary())
    
    # Test forward pass
    dummy_input = torch.randn(1, INPUT_PLANES, 8, 8)
    policy, value = model(dummy_input)
    print(f"\nTest forward pass:")
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Policy shape: {policy.shape}")
    print(f"  Value shape:  {value.shape}")
    print(f"  Value:        {value.item():.4f}")
