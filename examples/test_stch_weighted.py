#!/usr/bin/env python3
"""
Clean test script for the STCH (Smooth Tchebycheff Scalarization) implementation.

This script demonstrates the usage of the STCH aggregator from scratch,
following the TorchJD WeightedAggregator pattern.
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add the src directory to the path to import our modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from jd import STCH
from torchjd import backward


def test_basic_import():
    """Test that STCH can be imported and instantiated."""
    print("Testing basic STCH import and instantiation...")

    try:
        # Test import
        from jd import STCH
        print("✓ STCH imported successfully")

        # Test instantiation with default parameters
        stch_default = STCH()
        print(f"✓ STCH with defaults: {stch_default}")

        # Test instantiation with custom parameters
        stch_custom = STCH(mu=0.5, warmup_epochs=3, eps=1e-10)
        print(f"✓ STCH with custom params: {stch_custom}")

        # Test string representations
        print(f"✓ String representation: {str(stch_custom)}")
        print(f"✓ Repr representation: {repr(stch_custom)}")

        return True
    except Exception as e:
        print(f"✗ Basic import test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_three_phase_behavior():
    """Test the three-phase behavior of STCH (warmup, transition, main)."""
    print("\nTesting STCH three-phase behavior...")

    try:
        stch = STCH(mu=1.0, warmup_epochs=2, eps=1e-20)
        n_tasks = 3
        n_params = 5

        # Create dummy gradient matrices and losses for each epoch
        test_cases = [
            (0, torch.tensor([2.5, 1.8, 3.2])),  # Epoch 0 (warmup)
            (1, torch.tensor([2.3, 1.9, 3.0])),  # Epoch 1 (warmup)
            (2, torch.tensor([2.1, 2.0, 2.8])),  # Epoch 2 (transition)
            (3, torch.tensor([1.9, 2.1, 2.6])),  # Epoch 3 (main STCH)
            (4, torch.tensor([1.7, 2.2, 2.4])),  # Epoch 4 (main STCH)
        ]

        for epoch, losses in test_cases:
            print(f"\n--- Epoch {epoch} ---")

            # Set epoch and losses
            stch.set_epoch(epoch)
            stch.set_losses(losses)

            # Create dummy gradient matrix
            gradients = torch.randn(n_tasks, n_params)

            # Compute weights using the weighting function
            weights = stch.weighting(gradients)

            print(f"Losses: {losses}")
            print(f"Weights: {weights}")
            print(f"Weights sum: {weights.sum():.4f}")

            # Check phase-specific behavior
            if epoch < 2:
                print(f"Phase: Warmup (epoch {epoch} < 2)")
                # In warmup, weights should be uniform
                expected_uniform = torch.ones(n_tasks) / n_tasks
                assert torch.allclose(weights, expected_uniform, atol=1e-6), \
                    f"Expected uniform weights {expected_uniform}, got {weights}"
                print("✓ Uniform weights in warmup phase")
            elif epoch == 2:
                print(f"Phase: Transition (epoch {epoch} == 2)")
                # Should still have uniform weights but nadir vector initialized
                expected_uniform = torch.ones(n_tasks) / n_tasks
                assert torch.allclose(weights, expected_uniform, atol=1e-6), \
                    f"Expected uniform weights {expected_uniform}, got {weights}"
                assert stch.nadir_vector is not None, "Nadir vector should be initialized"
                print(f"✓ Nadir vector initialized: {stch.nadir_vector}")
            else:
                print(f"Phase: STCH active (epoch {epoch} > 2)")
                # In main phase, weights should be based on STCH algorithm
                assert not torch.allclose(weights, torch.ones(n_tasks) / n_tasks, atol=1e-3), \
                    "Weights should not be uniform in main phase"
                print("✓ Non-uniform weights in main STCH phase")

        print("✓ Three-phase behavior test passed")
        return True

    except Exception as e:
        print(f"✗ Three-phase behavior test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_torchjd_integration():
    """Test STCH integration with TorchJD's backward function."""
    print("\nTesting STCH integration with TorchJD...")

    try:
        # Create a simple multi-task model
        shared_layers = nn.Sequential(
            nn.Linear(10, 8),
            nn.ReLU(),
            nn.Linear(8, 5)
        )

        task_heads = nn.ModuleList([
            nn.Linear(5, 1),  # Task 1
            nn.Linear(5, 1),  # Task 2
            nn.Linear(5, 1),  # Task 3
        ])

        # Initialize STCH aggregator
        stch = STCH(mu=1.0, warmup_epochs=2, eps=1e-20)

        # Test over multiple epochs
        for epoch in range(4):
            print(f"\n--- Epoch {epoch} ---")

            # Set epoch for STCH
            stch.set_epoch(epoch)

            # Generate batch data
            torch.manual_seed(42 + epoch)  # Different seed per epoch
            batch_size = 4
            input_dim = 10

            x = torch.randn(batch_size, input_dim)
            targets = [torch.randn(batch_size, 1) for _ in range(3)]

            # Forward pass
            shared_features = shared_layers(x)
            outputs = [head(shared_features) for head in task_heads]

            # Compute losses
            criterion = nn.MSELoss()
            losses = [criterion(output, target) for output, target in zip(outputs, targets)]
            losses_tensor = torch.stack(losses)

            print(f"Losses: {losses_tensor.detach()}")

            # Set losses for STCH
            stch.set_losses(losses_tensor)

            # Zero gradients
            shared_layers.zero_grad()
            for head in task_heads:
                head.zero_grad()

            # Use TorchJD backward with STCH aggregator
            backward(
                losses,
                stch,
                inputs=list(shared_layers.parameters()) + [p for head in task_heads for p in head.parameters()]
            )

            # Check if gradients were computed
            has_grads = any(p.grad is not None for p in shared_layers.parameters())
            print(f"Gradients computed: {has_grads}")

            if has_grads:
                # Show some gradient norms
                grad_norms = [p.grad.norm().item() for p in shared_layers.parameters() if p.grad is not None]
                print(f"Gradient norms: {grad_norms[:3]}...")  # Show first 3

        print("✓ TorchJD integration test passed")
        return True

    except Exception as e:
        print(f"✗ TorchJD integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_weighting_function_directly():
    """Test the STCH weighting function directly."""
    print("\nTesting STCH weighting function directly...")

    try:
        stch = STCH(mu=0.5, warmup_epochs=1, eps=1e-20)

        # Test data
        losses = torch.tensor([1.5, 2.0, 3.0])
        gradients = torch.randn(3, 10)  # 3 tasks, 10 parameters

        # Test warmup phase
        stch.set_epoch(0)
        stch.set_losses(losses)
        weights_warmup = stch.weighting(gradients)
        print(f"Warmup weights: {weights_warmup}")

        # Test main phase
        stch.set_epoch(2)  # After warmup
        stch.set_losses(losses)
        weights_main = stch.weighting(gradients)
        print(f"Main phase weights: {weights_main}")

        # Verify properties
        assert torch.all(weights_warmup >= 0), "Weights should be non-negative"
        assert torch.allclose(weights_warmup.sum(), torch.tensor(1.0), atol=1e-6), "Weights should sum to 1"

        assert torch.all(weights_main >= 0), "Weights should be non-negative"
        assert torch.allclose(weights_main.sum(), torch.tensor(1.0), atol=1e-6), "Weights should sum to 1"

        print("✓ Weighting function test passed")
        return True

    except Exception as e:
        print(f"✗ Weighting function test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_edge_cases():
    """Test edge cases and error handling."""
    print("\nTesting edge cases...")

    try:
        stch = STCH(mu=1.0, warmup_epochs=1, eps=1e-20)

        # Test with no losses set (should fallback to uniform)
        stch.set_epoch(0)
        gradients = torch.randn(3, 5)
        weights = stch.weighting(gradients)
        expected_uniform = torch.ones(3) / 3
        assert torch.allclose(weights, expected_uniform, atol=1e-6), \
            "Should fallback to uniform weights when no losses provided"
        print("✓ Fallback to uniform weights when losses not set")

        # Test with extreme loss values
        stch.set_epoch(2)  # Main phase
        extreme_losses = torch.tensor([1e-10, 1.0, 1e10])
        stch.set_losses(extreme_losses)
        weights_extreme = stch.weighting(gradients)
        assert torch.all(weights_extreme >= 0), "Weights should be non-negative even with extreme losses"
        assert torch.allclose(weights_extreme.sum(), torch.tensor(1.0), atol=1e-6), "Weights should sum to 1"
        print("✓ Handles extreme loss values correctly")

        # Test with zero losses (should not crash due to eps)
        stch.set_epoch(2)
        zero_losses = torch.tensor([0.0, 0.0, 0.0])
        stch.set_losses(zero_losses)
        weights_zero = stch.weighting(gradients)
        assert torch.all(torch.isfinite(weights_zero)), "Weights should be finite even with zero losses"
        print("✓ Handles zero losses correctly")

        print("✓ Edge cases test passed")
        return True

    except Exception as e:
        print(f"✗ Edge cases test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dynamic_objectives():
    """Test STCH handling of changing number of objectives (progressive sampling)."""
    print("\nTesting STCH with dynamic objectives...")

    try:
        stch = STCH(mu=1.0, warmup_epochs=2, eps=1e-20)
        n_params = 5

        # Phase 1: Start with 3 objectives
        print("Phase 1: 3 objectives")
        stch.set_epoch(0)
        losses_3 = torch.tensor([2.5, 1.8, 3.2])
        stch.set_losses(losses_3)
        gradients_3 = torch.randn(3, n_params)
        weights_3 = stch.weighting(gradients_3)
        print(f"3 objectives - weights: {weights_3}")

        # Phase 2: Add 2 more objectives (5 total)
        print("\nPhase 2: Adding 2 more objectives (5 total)")
        stch.set_epoch(2)  # Simulate reaching a milestone
        losses_5 = torch.tensor([2.5, 1.8, 3.2, 1.5, 2.8])  # 5 objectives now
        stch.set_losses(losses_5)  # This should trigger reset
        gradients_5 = torch.randn(5, n_params)
        weights_5 = stch.weighting(gradients_5)
        print(f"5 objectives - weights: {weights_5}")

        # Verify reset occurred
        assert stch.nadir_vector is None or len(stch.nadir_vector) == 5, \
            f"Nadir vector should be reset for 5 objectives, got {stch.nadir_vector}"

        # Phase 3: Continue with 5 objectives
        print("\nPhase 3: Continuing with 5 objectives")
        stch.set_epoch(3)
        stch.set_losses(losses_5)
        weights_5_main = stch.weighting(gradients_5)
        print(f"5 objectives (main phase) - weights: {weights_5_main}")

        print("✓ Dynamic objectives test passed")
        return True

    except Exception as e:
        print(f"✗ Dynamic objectives test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_parameter_validation():
    """Test parameter validation and different configurations."""
    print("\nTesting parameter configurations...")

    try:
        # Test different mu values
        for mu in [0.1, 0.5, 1.0, 2.0]:
            stch = STCH(mu=mu, warmup_epochs=1)
            print(f"✓ STCH with mu={mu}: {stch}")

        # Test different warmup epochs
        for warmup_epochs in [1, 5, 10, 20]:
            stch = STCH(mu=1.0, warmup_epochs=warmup_epochs)
            print(f"✓ STCH with warmup_epochs={warmup_epochs}: {stch}")

        # Test different eps values
        for eps in [1e-10, 1e-20, 1e-30]:
            stch = STCH(mu=1.0, warmup_epochs=1, eps=eps)
            print(f"✓ STCH with eps={eps}: {stch}")

        print("✓ Parameter validation test passed")
        return True

    except Exception as e:
        print(f"✗ Parameter validation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("STCH Implementation Test Suite")
    print("="*60)

    tests = [
        test_basic_import,
        test_three_phase_behavior,
        test_torchjd_integration,
        test_weighting_function_directly,
        test_edge_cases,
        test_dynamic_objectives,
        test_parameter_validation,
    ]

    passed = 0
    failed = 0

    for test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"✗ Test {test_func.__name__} crashed: {e}")
            failed += 1

    print("\n" + "="*60)
    print(f"Test Results: {passed} passed, {failed} failed")

    if failed == 0:
        print("🎉 All tests passed successfully!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1


if __name__ == "__main__":
    exit(main())
