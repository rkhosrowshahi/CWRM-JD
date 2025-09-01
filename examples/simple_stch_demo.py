#!/usr/bin/env python3
"""
Simple demonstration of the STCH (Smooth Tchebychev Scalarization) algorithm.

This script shows how to use STCH for multi-objective optimization in a simple scenario.
"""

import torch
import torch.nn as nn
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from jd import STCH
from torchjd import backward


def simple_stch_demo():
    """Demonstrate basic STCH usage."""
    print("=== STCH Algorithm Demonstration ===\n")
    
    # Create a simple model
    model = nn.Linear(10, 3)  # 3 outputs for 3 tasks
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    # Create STCH aggregator
    stch = STCH(alpha=10.0, verbose=True)
    
    print("STCH Configuration:")
    print(f"  Alpha: {stch.alpha}")
    print(f"  Adaptive Alpha: {stch.use_adaptive_alpha}")
    print(f"  Current Alpha: {stch.get_current_alpha()}")
    print()
    
    # Simulate training for a few steps
    for step in range(5):
        print(f"--- Training Step {step + 1} ---")
        
        # Generate synthetic data
        x = torch.randn(32, 10)  # 32 samples, 10 features
        targets = torch.randint(0, 3, (32,))  # 3 classes
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(x)
        
        # Compute per-task losses (simulating multi-task scenario)
        task_losses = []
        for task in range(3):
            # Simple cross-entropy loss for each task
            task_output = outputs[:, task].unsqueeze(1)
            task_target = (targets == task).float().unsqueeze(1)
            loss = nn.BCEWithLogitsLoss(reduction='mean')(task_output, task_target)
            task_losses.append(loss)
        
        print(f"  Task losses: {[f'{loss.item():.4f}' for loss in task_losses]}")
        
        # Use STCH for backward pass
        try:
            backward(task_losses, aggregator=stch)
            optimizer.step()
            print(f"  ✓ STCH backward successful")
        except Exception as e:
            print(f"  ✗ STCH backward failed: {e}")
        
        # Show current alpha if using adaptive mode
        if stch.use_adaptive_alpha:
            print(f"  Current alpha: {stch.get_current_alpha():.3f}")
        
        print()


def stch_comparison():
    """Compare different STCH configurations."""
    print("=== STCH Configuration Comparison ===\n")
    
    # Create a simple gramian matrix for demonstration
    gramian = torch.tensor([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.4],
        [0.3, 0.4, 1.0]
    ], dtype=torch.float32)
    
    print("Gramian matrix:")
    print(gramian)
    print()
    
    # Test different configurations
    configs = [
        ("STCH (α=5)", STCH(alpha=5.0, verbose=False)),
        ("STCH (α=10)", STCH(alpha=10.0, verbose=False)),
        ("STCH (α=20)", STCH(alpha=20.0, verbose=False)),
        ("STCH Adaptive", STCH(alpha=10.0, use_adaptive_alpha=True, verbose=False)),
    ]
    
    for name, stch in configs:
        try:
            # Get weights using the weighting function
            weighting = stch.weighting
            weights = weighting(gramian)
            
            print(f"{name}:")
            print(f"  Weights: {weights.detach().numpy()}")
            print(f"  Weight sum: {weights.sum().item():.6f}")
            print(f"  Max weight: {weights.max().item():.6f}")
            print(f"  Min weight: {weights.min().item():.6f}")
            
            if stch.use_adaptive_alpha:
                print(f"  Current alpha: {stch.get_current_alpha():.3f}")
            
            print()
            
        except Exception as e:
            print(f"{name}: Failed - {e}")
            print()


def main():
    """Run the STCH demonstration."""
    print("STCH Algorithm Simple Demonstration")
    print("=" * 50)
    
    # Basic demonstration
    simple_stch_demo()
    
    # Configuration comparison
    stch_comparison()
    
    print("=" * 50)
    print("Demonstration completed!")
    print("\nKey Features of STCH:")
    print("1. Smooth approximation of Tchebychev scalarization")
    print("2. Configurable smoothing parameter (alpha)")
    print("3. Optional adaptive alpha adjustment")
    print("4. Integration with torchjd framework")
    print("5. Ensures weights always sum to 1")


if __name__ == "__main__":
    main()
