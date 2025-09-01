#!/usr/bin/env python3
"""
Comparison between Original and Enhanced Progressive Samplers

This script demonstrates the differences between:
1. Original Progressive Sampler (3 fixed stages)
2. Enhanced Progressive Sampler (K classes per stage with consolidation)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.sampler import ProgressiveClassSampler, EnhancedProgressiveClassSampler
from src.dataset.dataloader import get_dataset

def compare_progressive_samplers():
    """Compare original and enhanced progressive samplers"""
    
    print("=== Progressive Sampler Comparison ===\n")
    
    # Load dataset
    train_dataset, _, num_classes, _, _ = get_dataset(
        dataset_name='cifar10-lt',
        data_dir='./data',
        imbalance_factor=100
    )
    
    print(f"Dataset: {len(train_dataset)} samples, {num_classes} classes\n")
    
    # Original Progressive Sampler
    print("=== Original Progressive Sampler ===")
    original_sampler = ProgressiveClassSampler(
        dataset=train_dataset,
        milestones=[50, 100]  # 3 stages: 0-49, 50-99, 100+
    )
    
    print("Configuration:")
    print("- Fixed 3 stages")
    print("- Stage 1: classes [0, M/3]")
    print("- Stage 2: classes [0, 2M/3]") 
    print("- Stage 3: all classes [0, M]")
    print("- All active classes treated as individual objectives")
    
    # Enhanced Progressive Sampler
    print("\n=== Enhanced Progressive Sampler ===")
    enhanced_sampler = EnhancedProgressiveClassSampler(
        dataset=train_dataset,
        milestones=[20, 40, 60, 80],  # 5 stages
        classes_per_stage=2,          # Add 2 classes per stage
        initial_classes=2             # Start with 2 head classes
    )
    
    print("Configuration:")
    print("- Configurable stages (5 stages)")
    print("- Start with 2 head classes")
    print("- Add 2 classes per stage")
    print("- Previous classes consolidated into L_p")
    print("- New classes get individual objectives L_1, ..., L_K")
    
    # Compare progression
    print("\n=== Progression Comparison ===")
    
    epochs_to_compare = [0, 20, 40, 60, 80, 100, 120]
    
    for epoch in epochs_to_compare:
        print(f"\n--- Epoch {epoch} ---")
        
        # Original sampler
        original_sampler.set_epoch(epoch)
        original_active = original_sampler._get_active_classes()
        original_objectives = len(original_active)
        
        # Enhanced sampler  
        enhanced_sampler.set_epoch(epoch)
        structure = enhanced_sampler.get_class_structure()
        previous_classes = structure['previous_classes']
        current_new_classes = structure['current_new_classes']
        enhanced_objectives = (1 if previous_classes else 0) + len(current_new_classes)
        
        print(f"Original: {len(original_active)} active classes -> {original_objectives} objectives")
        print(f"  Classes: {original_active}")
        
        print(f"Enhanced: {len(previous_classes + current_new_classes)} active classes -> {enhanced_objectives} objectives")
        print(f"  Previous (consolidated): {previous_classes}")
        print(f"  New (individual): {current_new_classes}")
    
    print("\n=== Key Differences ===")
    print("""
1. **Number of Objectives:**
   - Original: Grows linearly with active classes (up to M objectives)
   - Enhanced: Stays small (1 + K objectives)

2. **Flexibility:**
   - Original: Fixed 3 stages, predetermined class splits
   - Enhanced: Configurable stages, customizable K and initial classes

3. **Learning Strategy:**
   - Original: All active classes compete equally as individual objectives
   - Enhanced: Previous knowledge consolidated, focused learning on new classes

4. **Scalability:**
   - Original: Becomes unwieldy with many classes (high-dimensional MOO)
   - Enhanced: Scales to any number of classes (low-dimensional MOO)

5. **Knowledge Retention:**
   - Original: No explicit mechanism to preserve previous learning
   - Enhanced: Explicit consolidation preserves previous class knowledge

6. **Class Selection:**
   - Original: Fixed order (class 0, 1, 2, ...)
   - Enhanced: Head classes first (sorted by frequency)
""")

if __name__ == '__main__':
    compare_progressive_samplers()
