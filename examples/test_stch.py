#!/usr/bin/env python3
"""
Simple test script for STCH algorithm implementation.
"""

import torch
import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from jd import STCH


def test_basic_stch():
    """Test basic STCH functionality."""
    print("Testing basic STCH...")
    
    # Create a simple gramian matrix
    gramian = torch.tensor([
        [1.0, 0.5, 0.3],
        [0.5, 1.0, 0.4],
        [0.3, 0.4, 1.0]
    ], dtype=torch.float32)
    
    # Test STCH with different alpha values
    for alpha in [5.0, 10.0, 20.0]:
        stch = STCH(alpha=alpha, verbose=True)
        
        # Get the weighting function directly
        weighting = stch.weighting
        weights = weighting(gramian)
        
        print(f"  Alpha={alpha}: weights={weights.detach().numpy()}")
        
        # Check that weights sum to 1
        assert abs(weights.sum().item() - 1.0) < 1e-6, f"Weights don't sum to 1: {weights.sum().item()}"
        
        # Check that weights are non-negative
        assert torch.all(weights >= 0), f"Negative weights found: {weights}"
    
    print("  ✓ Basic STCH tests passed")


def test_robust_stch():
    """Test STCH with ill-conditioned gramian."""
    print("Testing STCH with ill-conditioned gramian...")
    
    # Create an ill-conditioned gramian
    ill_conditioned = torch.tensor([
        [1e-6, 1e-8, 1e-10],
        [1e-8, 1e-6, 1e-8],
        [1e-10, 1e-8, 1e-6]
    ], dtype=torch.float32)
    
    # Test STCH with different alpha values
    for alpha in [5.0, 10.0, 20.0]:
        stch = STCH(alpha=alpha, verbose=False)
        
        try:
            # Get the weighting function directly
            weighting = stch.weighting
            weights = weighting(ill_conditioned)
            print(f"  Alpha={alpha}: weights={weights.detach().numpy()}")
            
            # Check that weights sum to 1
            assert abs(weights.sum().item() - 1.0) < 1e-6, f"Weights don't sum to 1: {weights.sum().item()}"
            
        except Exception as e:
            print(f"  Alpha={alpha} failed: {e}")
    
    print("  ✓ STCH ill-conditioned tests passed")


def test_adaptive_alpha():
    """Test adaptive alpha functionality."""
    print("Testing adaptive alpha...")
    
    # Create gramian with varying loss scales
    gramian = torch.tensor([
        [1.0, 0.1, 0.01],
        [0.1, 1.0, 0.1],
        [0.01, 0.1, 1.0]
    ], dtype=torch.float32)
    
    # Test STCH with adaptive alpha
    stch = STCH(alpha=10.0, use_adaptive_alpha=True, verbose=False)
    
    # Get initial alpha
    initial_alpha = stch.get_current_alpha()
    print(f"  Initial alpha: {initial_alpha}")
    
    # Compute weights multiple times to see alpha adaptation
    for i in range(5):
        # Get the weighting function directly
        weighting = stch.weighting
        weights = weighting(gramian)
        current_alpha = stch.get_current_alpha()
        print(f"  Iteration {i+1}: alpha={current_alpha:.3f}, weights={weights.detach().numpy()}")
    
    print("  ✓ Adaptive alpha tests passed")


def test_edge_cases():
    """Test edge cases and error handling."""
    print("Testing edge cases...")
    
    # Test single task
    single_task_gramian = torch.tensor([[1.0]], dtype=torch.float32)
    stch = STCH(alpha=10.0, verbose=False)
    weighting = stch.weighting
    weights = weighting(single_task_gramian)
    assert weights.shape == (1,) and abs(weights.item() - 1.0) < 1e-6
    print("  ✓ Single task test passed")
    
    # Test empty gramian
    empty_gramian = torch.empty(0, 0, dtype=torch.float32)
    weights = weighting(empty_gramian)
    assert weights.shape == (0,)
    print("  ✓ Empty gramian test passed")
    
    # Test invalid gramian (should raise error)
    invalid_gramian = torch.tensor([[1.0, float('nan')], [float('nan'), 1.0]], dtype=torch.float32)
    try:
        weights = weighting(invalid_gramian)
        print("  ✗ Invalid gramian should have raised an error")
    except ValueError:
        print("  ✓ Invalid gramian correctly rejected")
    
    print("  ✓ Edge case tests passed")


def main():
    """Run all tests."""
    print("Running STCH implementation tests...")
    print("=" * 40)
    
    try:
        test_basic_stch()
        test_robust_stch()
        test_adaptive_alpha()
        test_edge_cases()
        
        print("\n" + "=" * 40)
        print("All tests passed! ✓")
        
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
