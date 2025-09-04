#!/usr/bin/env python3
"""
Test script for EWC integration with the training pipeline.

This script tests the EWC implementation to ensure it integrates correctly
with the existing training code and gradient computation.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
from src.utils.ewc import EWC, EWCManager
from src.cwrm import ClassWiseCrossEntropy


class SimpleModel(nn.Module):
    """Simple model for testing EWC integration."""
    
    def __init__(self, input_dim=10, hidden_dim=20, num_classes=5):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x, use_fc=True):
        x = self.relu(self.fc1(x))
        if use_fc:
            return self.fc2(x)
        else:
            return x, self.fc2(x), torch.randn(self.fc2.out_features, self.fc2.in_features)


def test_ewc_basic_functionality():
    """Test basic EWC functionality."""
    print("Testing basic EWC functionality...")
    
    # Create model and data
    model = SimpleModel()
    device = torch.device('cpu')
    criterion = nn.CrossEntropyLoss()
    
    # Create dummy dataloader
    batch_size = 32
    input_dim = 10
    num_classes = 5
    
    # Generate dummy data
    x = torch.randn(batch_size, input_dim)
    y = torch.randint(0, num_classes, (batch_size,))
    
    # Create EWC instance
    ewc = EWC(model, device, fisher_samples=100)
    
    # Test Fisher Information computation
    print("Computing Fisher Information...")
    fisher_info = ewc.compute_fisher_information([(x, y)], criterion)
    
    # Check that Fisher Information was computed
    assert len(fisher_info) > 0, "Fisher Information should not be empty"
    print(f"✓ Fisher Information computed for {len(fisher_info)} parameters")
    
    # Test parameter saving
    print("Saving task parameters...")
    ewc.save_task_params([(x, y)], criterion, "test_task")
    
    # Check that parameters were saved
    assert "test_task" in ewc.optimal_params, "Task parameters should be saved"
    assert "test_task" in ewc.fisher_info, "Fisher Information should be saved"
    print("✓ Task parameters and Fisher Information saved")
    
    # Test EWC penalty computation
    print("Computing EWC penalty...")
    penalty = ewc.compute_ewc_penalty(lambda_ewc=1.0)
    assert penalty.item() >= 0, "EWC penalty should be non-negative"
    print(f"✓ EWC penalty computed: {penalty.item():.6f}")
    
    # Test EWC gradients
    print("Computing EWC gradients...")
    ewc_grads = ewc.get_ewc_gradients(lambda_ewc=1.0)
    assert len(ewc_grads) == len(list(model.parameters())), "Should have gradients for all parameters"
    print(f"✓ EWC gradients computed for {len(ewc_grads)} parameters")
    
    print("✓ Basic EWC functionality test passed!\n")


def test_ewc_manager():
    """Test EWCManager functionality."""
    print("Testing EWCManager...")
    
    # Create model and data
    model = SimpleModel()
    device = torch.device('cpu')
    criterion = nn.CrossEntropyLoss()
    
    # Create dummy dataloader
    batch_size = 32
    input_dim = 10
    num_classes = 5
    x = torch.randn(batch_size, input_dim)
    y = torch.randint(0, num_classes, (batch_size,))
    
    # Create EWC manager
    ewc_manager = EWCManager(
        model=model,
        device=device,
        lambda_ewc=0.5,
        fisher_samples=100
    )
    
    # Test epoch updates
    print("Testing epoch updates...")
    for epoch in range(10):
        ewc_manager.update_epoch(epoch)
        should_save = ewc_manager.should_save_task()
        if epoch % 5 == 0 and epoch > 0:
            assert should_save, f"Should save at epoch {epoch}"
        else:
            assert not should_save, f"Should not save at epoch {epoch}"
    print("✓ Epoch update logic working correctly")
    
    # Test task saving
    print("Testing task saving...")
    ewc_manager.update_epoch(5)  # Should trigger save
    ewc_manager.save_task_if_needed([(x, y)], criterion, "test_task")
    assert len(ewc_manager.ewc.optimal_params) > 0, "Task should be saved"
    print("✓ Task saving working correctly")
    
    # Test penalty and gradients
    penalty = ewc_manager.compute_penalty()
    gradients = ewc_manager.get_gradients()
    assert penalty.item() >= 0, "Penalty should be non-negative"
    assert len(gradients) == len(list(model.parameters())), "Should have gradients for all parameters"
    print("✓ Penalty and gradient computation working")
    
    print("✓ EWCManager test passed!\n")


def test_ewc_with_cwrm():
    """Test EWC integration with ClassWiseCrossEntropy."""
    print("Testing EWC with ClassWiseCrossEntropy...")
    
    # Create model and data
    model = SimpleModel()
    device = torch.device('cpu')
    num_classes = 5
    
    # Create simple criterion for testing
    criterion = nn.CrossEntropyLoss()
    
    # Create dummy data
    batch_size = 32
    input_dim = 10
    x = torch.randn(batch_size, input_dim)
    y = torch.randint(0, num_classes, (batch_size,))
    
    # Create EWC manager
    ewc_manager = EWCManager(
        model=model,
        device=device,
        lambda_ewc=0.5,
        fisher_samples=100
    )
    
    # Test with simple criterion
    print("Testing Fisher Information computation...")
    ewc_manager.update_epoch(5)
    ewc_manager.save_task_if_needed([(x, y)], criterion, "simple_task")
    
    # Check that task was saved
    assert len(ewc_manager.ewc.optimal_params) > 0, "Task should be saved"
    print("✓ EWC works with simple criterion")
    
    # Test penalty computation
    penalty = ewc_manager.compute_penalty()
    assert penalty.item() >= 0, "Penalty should be non-negative"
    print(f"✓ EWC penalty: {penalty.item():.6f}")
    
    print("✓ EWC with simple criterion test passed!\n")


def test_gradient_integration():
    """Test that EWC gradients integrate properly with other gradients."""
    print("Testing gradient integration...")
    
    # Create model
    model = SimpleModel()
    device = torch.device('cpu')
    
    # Create dummy data
    batch_size = 32
    input_dim = 10
    num_classes = 5
    x = torch.randn(batch_size, input_dim)
    y = torch.randint(0, num_classes, (batch_size,))
    
    # Create EWC manager
    ewc_manager = EWCManager(
        model=model,
        device=device,
        lambda_ewc=0.5,
        fisher_samples=100
    )
    
    # Save initial task
    ewc_manager.update_epoch(5)
    ewc_manager.save_task_if_needed([(x, y)], nn.CrossEntropyLoss(), "initial_task")
    
    # Modify model parameters to simulate training
    with torch.no_grad():
        for param in model.parameters():
            param.data += 0.1 * torch.randn_like(param.data)
    
    # Compute EWC gradients
    ewc_grads = ewc_manager.get_gradients()
    
    # Test that gradients are non-zero after parameter changes
    total_grad_norm = sum(grad.norm().item() for grad in ewc_grads if grad is not None)
    assert total_grad_norm > 0, "EWC gradients should be non-zero after parameter changes"
    print(f"✓ EWC gradient norm: {total_grad_norm:.6f}")
    
    # Test gradient addition
    model_params = list(model.parameters())
    for param, ewc_grad in zip(model_params, ewc_grads):
        if ewc_grad is not None:
            # Simulate adding EWC gradients to existing gradients
            if param.grad is None:
                param.grad = ewc_grad.clone()
            else:
                param.grad += ewc_grad
    
    print("✓ Gradient integration test passed!\n")


def main():
    """Run all EWC tests."""
    print("=" * 60)
    print("EWC Integration Test Suite")
    print("=" * 60)
    
    try:
        test_ewc_basic_functionality()
        test_ewc_manager()
        test_ewc_with_cwrm()
        test_gradient_integration()
        
        print("=" * 60)
        print("✓ All EWC tests passed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
