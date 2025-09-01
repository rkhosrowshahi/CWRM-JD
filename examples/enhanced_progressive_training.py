#!/usr/bin/env python3
"""
Example script demonstrating Enhanced Progressive Class Training

This script shows how to use the enhanced progressive sampler that:
1. Starts with head classes (largest sizes)
2. Adds K new classes at each stage
3. Consolidates previous classes into one loss term L_p
4. Uses MOO to optimize [L_p, L_1, ..., L_K]

Usage:
    python examples/enhanced_progressive_training.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.sampler import EnhancedProgressiveClassSampler
from src.cwrm import ProgressiveClassWiseCrossEntropy
from src.dataset.dataloader import get_dataset
import torch
import torch.nn as nn

def demonstrate_enhanced_progressive_sampler():
    """Demonstrate the enhanced progressive sampler functionality"""
    
    print("=== Enhanced Progressive Class Training Demonstration ===\n")
    
    # Load a small dataset for demonstration
    print("Loading CIFAR-10 dataset with imbalance factor 100...")
    train_dataset, _, num_classes, class_names, _ = get_dataset(
        dataset_name='cifar10-lt',
        data_dir='./data',
        imbalance_factor=100
    )
    
    print(f"Dataset: {len(train_dataset)} samples, {num_classes} classes")
    
    # Get class distribution
    targets = train_dataset.targets
    class_counts = {}
    for i in range(num_classes):
        class_counts[i] = targets.count(i)
    
    print("\nClass distribution (original class order):")
    for i in range(num_classes):
        print(f"  Class {i}: {class_counts[i]} samples")
    
    # Create enhanced progressive sampler
    print("\n=== Enhanced Progressive Sampler Configuration ===")
    milestones = [10, 20, 30, 40]  # Add classes at these epochs
    classes_per_stage = 2  # Add 2 classes per stage
    initial_classes = 3    # Start with 3 head classes
    
    print(f"Milestones: {milestones}")
    print(f"Classes per stage (K): {classes_per_stage}")
    print(f"Initial classes: {initial_classes}")
    
    sampler = EnhancedProgressiveClassSampler(
        dataset=train_dataset,
        milestones=milestones,
        classes_per_stage=classes_per_stage,
        initial_classes=initial_classes
    )
    
    print("\n=== Progressive Training Simulation ===")
    
    # Create progressive criterion
    objective = nn.CrossEntropyLoss(reduction='none')
    criterion = ProgressiveClassWiseCrossEntropy(objective=objective, num_classes=num_classes)
    
    # Simulate training epochs
    epochs_to_simulate = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    
    for epoch in epochs_to_simulate:
        print(f"\n--- Epoch {epoch} ---")
        sampler.set_epoch(epoch)
        
        # Get class structure
        structure = sampler.get_class_structure()
        previous_classes = structure['previous_classes']
        current_new_classes = structure['current_new_classes']
        active_classes = structure['active_classes']
        
        print(f"Previous classes (consolidated): {previous_classes}")
        print(f"Current new classes (individual): {current_new_classes}")
        print(f"Active classes: {active_classes}")
        
        # Demonstrate loss structure
        if previous_classes and current_new_classes:
            num_objectives = 1 + len(current_new_classes)  # L_p + L_1, ..., L_K
            print(f"MOO objectives: {num_objectives} (1 consolidated + {len(current_new_classes)} individual)")
        elif current_new_classes:
            print(f"MOO objectives: {len(current_new_classes)} (all individual, first stage)")
        else:
            print("No active classes")
        
        # Show sampler length
        sampler_length = len(sampler)
        print(f"Sampler length: {sampler_length} samples")
    
    print("\n=== Training Algorithm Summary ===")
    print("""
The Enhanced Progressive Training Algorithm:

1. **Stage 0 (epochs 0-9)**: Train on {initial_classes} head classes
   - All classes treated as individual objectives: [L_0, L_1, L_2]
   - Use MOO aggregator to balance these objectives

2. **Stage 1 (epochs 10-19)**: Add {classes_per_stage} new classes
   - Previous classes consolidated: L_p = mean(L_0, L_1, L_2)
   - New classes individual: L_3, L_4
   - MOO objectives: [L_p, L_3, L_4]

3. **Stage 2 (epochs 20-29)**: Add {classes_per_stage} more classes
   - Previous classes consolidated: L_p = mean(L_0, L_1, L_2, L_3, L_4)
   - New classes individual: L_5, L_6
   - MOO objectives: [L_p, L_5, L_6]

4. **Continue** until all classes are included

**Benefits:**
- Reduces number of objectives from M to 1+K (much smaller)
- Maintains knowledge of previous classes through consolidation
- Allows focused learning on new classes with individual objectives
- Scalable to datasets with many classes
""".format(initial_classes=initial_classes, classes_per_stage=classes_per_stage))

if __name__ == '__main__':
    demonstrate_enhanced_progressive_sampler()
