#!/usr/bin/env python3
"""
Test script to demonstrate the new grouping stage behavior in AdaptiveProgressiveGroupingClassSampler.
This shows how the final stage maintains separate groups instead of consolidating all classes.
"""

import sys
import os
import numpy as np

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils.sampler import AdaptiveProgressiveGroupingClassSampler


def create_mock_dataset():
    """Create a mock dataset similar to CIFAR10-LT"""
    class MockDataset:
        def __init__(self):
            # Create 10 classes with decreasing frequency (similar to CIFAR10-LT)
            self.targets = []
            class_counts = [5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50]
            
            for i, count in enumerate(class_counts):
                self.targets.extend([i] * count)
            self.targets = np.array(self.targets)
        
        def __len__(self):
            return len(self.targets)
    
    return MockDataset()


def test_grouping_stages():
    """Test the new grouping stage behavior"""
    print("=== Testing AdaptiveProgressiveGroupingClassSampler Grouping Stages ===\n")
    
    # Create mock dataset
    dataset = create_mock_dataset()
    print(f"Mock dataset created with {len(dataset.targets)} samples")
    print(f"Class distribution: {np.bincount(dataset.targets)}")
    
    # Create sampler with 160 epochs (similar to your experiment)
    sampler = AdaptiveProgressiveGroupingClassSampler(
        dataset=dataset,
        total_epochs=160,
        min_epochs_per_stage=15,
        max_classes_per_stage=2,
        initial_classes=2
    )
    
    print("\n" + "="*80)
    print("Testing progression through different stages:")
    print("="*80)
    
    # Test different epochs to see the progression
    test_epochs = [0, 30, 45, 75, 105, 135, 150, 160]
    
    for epoch in test_epochs:
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}")
        print(f"{'='*60}")
        
        # Update sampler for current epoch
        sampler.set_epoch(epoch)
        
        # Get class structure
        class_structure = sampler.get_class_structure()
        
        print(f"Class groups: {class_structure['class_groups']}")
        print(f"Current new classes: {class_structure['current_new_classes']}")
        print(f"Active classes: {class_structure['active_classes']}")
        print(f"Total groups: {len(class_structure['class_groups'])}")
        print(f"Total active classes: {len(class_structure['active_classes'])}")
        
        # Show the loss structure that would be created
        if class_structure['class_groups']:
            print(f"\nLoss structure would be:")
            for i, group in enumerate(class_structure['class_groups']):
                print(f"  L_p_{i+1} = mean({group})")
        
        if class_structure['current_new_classes']:
            print(f"  L_1, L_2, ... = individual losses for {class_structure['current_new_classes']}")
    
    print(f"\n{'='*80}")
    print("Key Observation:")
    print("="*80)
    print("Notice that in the final stage (epochs 135-160), the sampler maintains")
    print("separate groups instead of consolidating all classes into one loss term.")
    print("This preserves the group identity throughout the entire training process.")
    print("\nExpected final stage structure:")
    print("  L_p_1 = mean([0, 1])      # Head classes")
    print("  L_p_2 = mean([2, 3])      # Medium classes") 
    print("  L_p_3 = mean([4, 5])      # Tail group 1")
    print("  L_p_4 = mean([6, 7])      # Tail group 2")
    print("  L_p_5 = mean([8, 9])      # Tail group 3")


if __name__ == "__main__":
    test_grouping_stages()
