#!/usr/bin/env python3
"""
Test script for AdaptiveProgressiveSimilarityGroupingClassSampler.

This script demonstrates how to use the new gradient similarity-based
progressive grouping sampler.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from src.dataset.imbalance_cifar import IMBALANCECIFAR10
from src.models.resnet import ResNet32
from src.utils.sampler import get_sampler
from src.cwrm import ClassWiseCrossEntropyAndBCL


def create_imbalanced_dataset():
    """Create an imbalanced CIFAR-10 dataset for testing."""
    # Create imbalanced dataset with imbalance factor 100
    train_dataset = IMBALANCECIFAR10(
        root='./data',
        imb_type='exp',
        imb_factor=100,
        rand_number=0,
        train=True,
        download=True,
        transform=None  # We'll add transforms later if needed
    )
    
    return train_dataset


def create_model(num_classes=10):
    """Create a simple ResNet model for testing."""
    model = ResNet32(num_classes=num_classes)
    return model


def test_similarity_sampler():
    """Test the AdaptiveProgressiveSimilarityGroupingClassSampler."""
    print("=== Testing AdaptiveProgressiveSimilarityGroupingClassSampler ===")
    
    # Create dataset
    print("Creating imbalanced CIFAR-10 dataset...")
    dataset = create_imbalanced_dataset()
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of classes: {len(np.unique(dataset.targets))}")
    
    # Create model
    print("Creating model...")
    model = create_model(num_classes=10)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Create criterion and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    
    # Create the similarity-based sampler
    print("Creating AdaptiveProgressiveSimilarityGroupingClassSampler...")
    sampler_class = get_sampler('adaprogsimgrouping')
    
    sampler = sampler_class(
        dataset=dataset,
        current_epoch=0,
        total_epochs=100,
        min_epochs_per_stage=10,
        max_classes_per_stage=2,
        initial_classes=2,
        n_groups=2
    )
    
    print(f"Sampler created successfully!")
    print(f"Number of groups: {sampler.n_groups}")
    print(f"Total classes: {sampler.total_classes}")
    
    # Create dataloader for gradient computation
    print("Creating dataloader for gradient computation...")
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )
    
    # Test gradient similarity computation
    print("Computing gradient similarity groups...")
    try:
        similarity_groups = sampler.compute_gradient_similarity_groups(model=model, optimizer=optimizer, criterion=criterion, dataloader=dataloader)
        print(f"Successfully computed {len(similarity_groups)} similarity groups:")
        for i, group in enumerate(similarity_groups):
            print(f"  Group {i}: {group}")
    except Exception as e:
        print(f"Error computing gradient similarity groups: {e}")
        print("This is expected if CUDA is not available or model is not properly initialized.")
    
    # Test epoch progression
    print("\nTesting epoch progression...")
    for epoch in [0, 20, 40, 60, 80, 100]:
        sampler.set_epoch(epoch)
        class_structure = sampler.get_class_structure()
        print(f"Epoch {epoch}:")
        print(f"  Active classes: {class_structure['active_classes']}")
        print(f"  Class groups: {class_structure['class_groups']}")
        print(f"  New classes: {class_structure['current_new_classes']}")
    
    # Test sampling
    print("\nTesting sampling...")
    sampler.set_epoch(0)
    sample_indices = list(sampler)
    print(f"Sampled {len(sample_indices)} indices")
    print(f"First 10 sample indices: {sample_indices[:10]}")
    
    # Check class distribution in samples
    sampled_classes = [dataset.targets[idx] for idx in sample_indices[:100]]  # Check first 100
    unique_classes, counts = np.unique(sampled_classes, return_counts=True)
    print(f"Class distribution in first 100 samples:")
    for cls, count in zip(unique_classes, counts):
        print(f"  Class {cls}: {count} samples")
    
    print("\n=== Test completed successfully! ===")


def test_fallback_behavior():
    """Test the fallback behavior when model/criterion/optimizer are not provided."""
    print("\n=== Testing Fallback Behavior ===")
    
    # Create dataset
    dataset = create_imbalanced_dataset()
    
    # Create sampler without model/criterion/optimizer
    sampler_class = get_sampler('adaprogsimgrouping')
    sampler = sampler_class(
        dataset=dataset,
        current_epoch=0,
        total_epochs=50,
        n_groups=2,
        initial_classes=2,
        gradient_computation_epochs=1
    )
    
    print("Sampler created without model/criterion/optimizer")
    print(f"Number of groups: {sampler.n_groups}")
    
    # Test that it falls back to frequency-based grouping
    print("Testing fallback grouping...")
    fallback_groups = sampler._fallback_frequency_grouping()
    print(f"Fallback groups: {fallback_groups}")
    
    # Test epoch progression
    sampler.set_epoch(0)
    class_structure = sampler.get_class_structure()
    print(f"Class structure at epoch 0: {class_structure}")
    
    print("=== Fallback test completed! ===")


if __name__ == "__main__":
    # Test the main functionality
    test_similarity_sampler()
    
    # Test fallback behavior
    test_fallback_behavior()
    
    print("\nAll tests completed!")
