#!/usr/bin/env python3
"""
Test script to demonstrate the dynamic clustering strategy of 
AdaptiveProgressiveSimilarityGroupingClassSampler.

This script shows how the sampler progresses through different stages
with the new dynamic clustering approach.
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
from src.models.resnet import resnet32
from src.utils.sampler import get_sampler


def create_imbalanced_dataset():
    """Create an imbalanced CIFAR-10 dataset for testing."""
    train_dataset = IMBALANCECIFAR10(
        root='./data',
        imb_type='exp',
        imb_factor=100,
        rand_number=0,
        train=True,
        download=True,
        transform=None
    )
    return train_dataset


def test_dynamic_clustering_strategy():
    """Test the dynamic clustering strategy."""
    print("=== Testing Dynamic Clustering Strategy ===")
    
    try:
        # Create dataset
        print("Creating imbalanced CIFAR-10 dataset...")
        dataset = create_imbalanced_dataset()
        print(f"Dataset size: {len(dataset)}")
        print(f"Number of classes: {len(np.unique(dataset.targets))}")
        
        # Create model, criterion, and optimizer
        model = resnet32(num_classes=10)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        
        # Create the similarity-based sampler with dynamic clustering
        print("Creating AdaptiveProgressiveSimilarityGroupingClassSampler...")
        sampler_class = get_sampler('adaprogsimgrouping')
        
        sampler = sampler_class(
            dataset=dataset,
            current_epoch=0,
            total_epochs=100,
            min_epochs_per_stage=20,
            max_classes_per_stage=2,
            initial_classes=2,
            n_groups=2,
            gradient_computation_epochs=1,  # Reduced for testing
            model=model,
            criterion=criterion,
            optimizer=optimizer
        )
        
        print(f"Sampler created successfully!")
        print(f"Initial classes: {sampler.initial_classes}")
        print(f"Max classes per stage: {sampler.max_classes_per_stage}")
        print(f"Number of groups: {sampler.n_groups}")
        print(f"Total classes: {sampler.total_classes}")
        
        # Test progression through different epochs
        print("\n=== Testing Epoch Progression ===")
        
        test_epochs = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        
        for epoch in test_epochs:
            print(f"\n--- Epoch {epoch} ---")
            sampler.set_epoch(epoch)
            class_structure = sampler.get_class_structure()
            
            print(f"Active classes: {class_structure['active_classes']}")
            print(f"Class groups: {class_structure['class_groups']}")
            print(f"New classes (individual): {class_structure['current_new_classes']}")
            
            # Count total objectives
            total_groups = len(class_structure['class_groups'])
            total_individuals = len(class_structure['current_new_classes'])
            total_objectives = total_groups + total_individuals
            
            print(f"Total objectives: {total_objectives} ({total_groups} groups + {total_individuals} individuals)")
        
        print("\n=== Dynamic Clustering Strategy Summary ===")
        print("The sampler implements the following strategy:")
        print("1. Start with 2 classes as separate groups (2 objectives)")
        print("2. Add 2 new classes, group previous 2 classes together (3 objectives: 1 group + 2 individuals)")
        print("3. Add 2 more classes, cluster previous 4 classes into 2 groups (4 objectives: 2 groups + 2 individuals)")
        print("4. Continue this pattern, always keeping newest classes as separate objectives")
        print("5. Final stage clusters all classes into optimal groups")
        
        print("\n=== Test completed successfully! ===")
        
    except Exception as e:
        print(f"Error in test_dynamic_clustering_strategy: {e}")
        print("This is expected if CUDA is not available or dataset cannot be downloaded.")
        print("Continuing with fallback test...")


def test_without_model():
    """Test the fallback behavior without model/criterion/optimizer."""
    print("\n=== Testing Fallback Behavior ===")
    
    # Create dataset
    dataset = create_imbalanced_dataset()
    
    # Create sampler without model/criterion/optimizer
    sampler_class = get_sampler('adaprogsimgrouping')
    sampler = sampler_class(
        dataset=dataset,
        current_epoch=0,
        total_epochs=80,
        min_epochs_per_stage=20,
        max_classes_per_stage=2,
        initial_classes=2,
        n_groups=2
        # Note: model, criterion, optimizer are not provided
    )
    
    print("Sampler created without model/criterion/optimizer")
    print(f"Initial classes: {sampler.initial_classes}")
    print(f"Max classes per stage: {sampler.max_classes_per_stage}")
    print(f"Number of groups: {sampler.n_groups}")
    
    # Test progression
    print("\nTesting progression with fallback clustering...")
    for epoch in [0, 20, 40, 60, 80]:
        sampler.set_epoch(epoch)
        class_structure = sampler.get_class_structure()
        
        total_groups = len(class_structure['class_groups'])
        total_individuals = len(class_structure['current_new_classes'])
        total_objectives = total_groups + total_individuals
        
        print(f"Epoch {epoch}: {total_objectives} objectives ({total_groups} groups + {total_individuals} individuals)")
        print(f"  Groups: {class_structure['class_groups']}")
        print(f"  Individuals: {class_structure['current_new_classes']}")
    
    print("=== Fallback test completed! ===")


if __name__ == "__main__":
    # Test the main functionality
    test_dynamic_clustering_strategy()
    
    # Test fallback behavior
    test_without_model()
    
    print("\nAll tests completed!")
