#!/usr/bin/env python3
"""
Comparison script showing the differences between:
1. Original ProgressiveClassWiseCrossEntropy (consolidates all previous classes into L_p)
2. New ProgressiveGroupingClassWiseCrossEntropy (PGCWRM) - maintains separate groups

This script demonstrates how the loss structure differs between the two approaches.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from cwrm import ProgressiveClassWiseCrossEntropy, ProgressiveGroupingClassWiseCrossEntropy
from utils.sampler import AdaptiveProgressiveClassSampler, AdaptiveProgressiveGroupingClassSampler


def create_mock_dataset():
    """Create a mock dataset for demonstration"""
    class MockDataset:
        def __init__(self):
            # Create 10 classes with different sample counts
            self.targets = []
            for i in range(10):
                # Class i has 1000 - i*50 samples (decreasing frequency)
                num_samples = max(100, 1000 - i * 50)
                self.targets.extend([i] * num_samples)
            self.targets = np.array(self.targets)
    
    return MockDataset()


def demonstrate_loss_differences():
    """Demonstrate the key differences between the two approaches"""
    print("=== Progressive Learning Loss Comparison ===")
    print("Comparing original vs. grouping approaches\n")
    
    # Create mock dataset
    dataset = create_mock_dataset()
    print(f"Mock dataset created with {len(dataset.targets)} samples")
    print(f"Class distribution: {np.bincount(dataset.targets)}")
    
    # Create samplers
    print("\n1. Creating samplers...")
    
    # Original progressive sampler
    original_sampler = AdaptiveProgressiveClassSampler(
        dataset=dataset,
        total_epochs=200,
        min_epochs_per_stage=20,
        max_classes_per_stage=2,
        initial_classes=2
    )
    
    # New grouping sampler
    grouping_sampler = AdaptiveProgressiveGroupingClassSampler(
        dataset=dataset,
        total_epochs=200,
        min_epochs_per_stage=20,
        max_classes_per_stage=2,
        initial_classes=2
    )
    
    # Create criteria
    print("2. Creating criteria...")
    
    base_loss = nn.CrossEntropyLoss(reduction='none')
    
    original_criterion = ProgressiveClassWiseCrossEntropy(
        objective=base_loss,
        num_classes=10
    )
    
    grouping_criterion = ProgressiveGroupingClassWiseCrossEntropy(
        objective=base_loss,
        objective=base_loss,
        num_classes=10
    )
    
    # Demonstrate differences across epochs
    print("\n3. Demonstrating loss structure differences...")
    
    epochs_to_show = [0, 20, 40, 60, 80, 100]
    
    for epoch in epochs_to_show:
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}")
        print(f"{'='*60}")
        
        # Update samplers
        original_sampler.set_epoch(epoch)
        grouping_sampler.set_epoch(epoch)
        
        # Get class structures
        original_structure = original_sampler.get_class_structure()
        grouping_structure = grouping_sampler.get_class_structure()
        
        print(f"Original Progressive Sampler:")
        print(f"  Previous classes (consolidated): {original_structure['previous_classes']}")
        print(f"  Current new classes: {original_structure['current_new_classes']}")
        print(f"  Active classes: {original_structure['active_classes']}")
        
        print(f"\nGrouping Progressive Sampler:")
        print(f"  Class groups: {grouping_structure['class_groups']}")
        print(f"  Current new classes: {grouping_structure['current_new_classes']}")
        print(f"  Active classes: {grouping_structure['active_classes']}")
        
        # Create mock logits and targets
        batch_size = 32
        logits = torch.randn(batch_size, 10)
        targets = torch.randint(0, 10, (batch_size,))
        
        # Compute losses
        print(f"\nLoss Structure:")
        
        # Original approach
        try:
            _, original_progressive_losses, _, original_indices = original_criterion(
                logits, targets, sampler=original_sampler, return_present_only=True
            )
            print(f"  Original Progressive Losses: {[f'{l:.4f}' for l in original_progressive_losses]}")
            print(f"  Original Indices: {original_indices}")
        except Exception as e:
            print(f"  Original Criterion Error: {e}")
        
        # Grouping approach
        try:
            _, grouping_progressive_losses, _, grouping_indices = grouping_criterion(
                logits, targets, sampler=grouping_sampler, return_present_only=True
            )
            print(f"  Grouping Progressive Losses: {[f'{l:.4f}' for l in grouping_progressive_losses]}")
            print(f"  Grouping Indices: {grouping_indices}")
        except Exception as e:
            print(f"  Grouping Criterion Error: {e}")
        
        # Explain the key difference
        if epoch > 0:
            print(f"\nKey Difference at Epoch {epoch}:")
            if original_structure['previous_classes'] and grouping_structure['class_groups']:
                print(f"  Original: L_p = mean({original_structure['previous_classes']}) = single consolidated loss")
                print(f"  Grouping: L_p_1 = mean({grouping_structure['class_groups'][0]}) + L_p_2 = mean({grouping_structure['class_groups'][1]}) + ... = separate group losses")


def visualize_progression():
    """Visualize how the two approaches progress over time"""
    print("\n\n4. Visualizing progression over time...")
    
    # Create mock dataset
    dataset = create_mock_dataset()
    
    # Create samplers
    original_sampler = AdaptiveProgressiveClassSampler(
        dataset=dataset,
        total_epochs=200,
        min_epochs_per_stage=20,
        max_classes_per_stage=2,
        initial_classes=2
    )
    
    grouping_sampler = AdaptiveProgressiveGroupingClassSampler(
        dataset=dataset,
        total_epochs=200,
        min_epochs_per_stage=20,
        max_classes_per_stage=2,
        initial_classes=2
    )
    
    # Track progression
    epochs = list(range(0, 200, 10))
    original_class_counts = []
    grouping_group_counts = []
    
    for epoch in epochs:
        original_sampler.set_epoch(epoch)
        grouping_sampler.set_epoch(epoch)
        
        original_structure = original_sampler.get_class_structure()
        grouping_structure = grouping_sampler.get_class_structure()
        
        original_class_counts.append(len(original_structure['active_classes']))
        grouping_group_counts.append(len(grouping_structure['class_groups']))
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Active class counts
    ax1.plot(epochs, original_class_counts, 'b-o', label='Original Progressive', linewidth=2, markersize=6)
    ax1.plot(epochs, [len(grouping_sampler.get_class_structure()['active_classes']) for _ in epochs], 
             'r-s', label='Grouping Progressive', linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Number of Active Classes')
    ax1.set_title('Active Classes Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Number of groups
    ax2.plot(epochs, [0] * len(epochs), 'b-o', label='Original Progressive (Single L_p)', linewidth=2, markersize=6)
    ax2.plot(epochs, grouping_group_counts, 'r-s', label='Grouping Progressive (Multiple L_p)', linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Number of Loss Groups')
    ax2.set_title('Loss Group Structure Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../figures/progressive_grouping_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Progression visualization saved to ../figures/progressive_grouping_comparison.png")


def main():
    """Main function"""
    print("=== Progressive Learning Approaches Comparison ===")
    print("This script demonstrates the key differences between:")
    print("1. Original ProgressiveClassWiseCrossEntropy")
    print("2. New ProgressiveGroupingClassWiseCrossEntropy (PGCWRM)")
    print("")
    
    # Demonstrate loss differences
    demonstrate_loss_differences()
    
    # Visualize progression
    visualize_progression()
    
    print("\n" + "="*60)
    print("Comparison completed!")
    print("="*60)
    print("\nKey Takeaways:")
    print("1. Original approach consolidates all previous classes into one L_p loss")
    print("2. Grouping approach maintains separate L_p_1, L_p_2, ... for each group")
    print("3. This provides better control over optimization of different class groups")
    print("4. Each group can be optimized independently before being combined")


if __name__ == "__main__":
    main()
