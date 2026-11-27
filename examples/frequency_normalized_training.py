#!/usr/bin/env python3
"""
Example: Using Frequency-Normalized CWRM for Long-Tailed Classification

This example demonstrates how to use the improved frequency-normalized CWRM
implementation to address the issues with the original approach.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
from src.facwrm import (
    FrequencyNormalizedCWRM, 
    ConsistentFrequencyNormalizedCWRM,
    compute_class_frequencies_from_dataset,
    create_frequency_normalized_cwrm
)
from src.dataset.dataloader import get_dataset
from src.utils.utils import get_class_sample_counts
from torchjd.autojac import backward, jac_to_grad
from torchjd.aggregation import UPGrad, AlignedMTL, Mean


def demonstrate_integration():
    """Demonstrate integration with existing training pipeline."""
    
    # Load a long-tailed dataset
    print("Loading CIFAR-10 Long-Tail dataset...")
    train_dataset, test_dataset, num_classes, class_names, input_size = get_dataset(
        dataset_name='cifar10-lt', 
        data_dir='./data',
        imbalance_factor=100  # Create strong imbalance
    )
    
    # Get class frequencies from training dataset
    class_frequencies = get_class_sample_counts(train_dataset, num_classes)
    print(f"Class frequencies: {class_frequencies}")
    
    # Create different loss variants
    objective = nn.CrossEntropyLoss(reduction='none')
    
    # 1. Standard frequency-normalized CWRM (variable dimension)
    standard_cwrm = FrequencyNormalizedCWRM(
        objective=objective,
        num_classes=num_classes,
        class_frequencies=class_frequencies,
        normalization_strategy='inverse_sqrt',
        clip_weights=True,
        max_weight_ratio=100.0  # Prevent extreme weights
    )
    
    # 2. Consistent frequency-normalized CWRM (fixed dimension)
    consistent_cwrm = ConsistentFrequencyNormalizedCWRM(
        objective=objective,
        num_classes=num_classes,
        class_frequencies=class_frequencies,
        normalization_strategy='inverse_sqrt',
        momentum=0.9,
        warmup_batches=50
    )
    
    # 3. Factory function approach
    factory_cwrm = create_frequency_normalized_cwrm(
        objective=objective,
        num_classes=num_classes,
        class_frequencies=class_frequencies,
        loss_type='standard',
        normalization_strategy='balanced'
    )
    
    print("\nFrequency normalization weights:")
    stats = standard_cwrm.get_weight_stats()
    print(f"Weight ratio: {stats['weight_ratio']:.2f}")
    for i, (freq, weight) in enumerate(zip(class_frequencies, stats['weights'])):
        print(f"Class {i}: frequency={freq:4d}, weight={weight:.3f}")
    
    # Simulate training batch
    print("\nSimulating training batch...")
    batch_size = 32
    
    # Create a mock batch with only some classes present (realistic scenario)
    mock_logits = torch.randn(batch_size, num_classes)
    mock_targets = torch.tensor([0, 0, 1, 1, 2, 3, 0, 1] * 4)  # Only classes 0,1,2,3 present
    
    print(f"Batch contains classes: {sorted(set(mock_targets.tolist()))}")
    
    # Compare different approaches
    approaches = {
        'Standard CWRM': standard_cwrm,
        'Consistent CWRM': consistent_cwrm,
        'Factory CWRM': factory_cwrm
    }
    
    for name, model in approaches.items():
        print(f"\n{name}:")
        
        if isinstance(model, ConsistentFrequencyNormalizedCWRM):
            # Consistent CWRM always returns full dimension
            losses = model(mock_logits, mock_targets, training=True)
            print(f"  Output dimension: {losses.shape[0]} (always full)")
            print(f"  Present class losses: {losses[[0,1,2,3]].tolist()}")
            print(f"  Absent class losses: {losses[[4,5,6,7,8,9]].tolist()}")
        else:
            # Standard CWRM can return present-only or full
            all_losses, present_losses, total_loss, present_indices = model(
                mock_logits, mock_targets, return_present_only=True
            )
            print(f"  Present classes: {present_indices}")
            print(f"  Present losses dimension: {present_losses.shape[0]}")
            print(f"  Present losses: {present_losses.tolist()}")
            print(f"  Total loss: {total_loss.item():.4f}")


def demonstrate_multi_objective_optimization():
    """Demonstrate how to use with TorchJD aggregators."""
    
    print("\n" + "="*60)
    print("MULTI-OBJECTIVE OPTIMIZATION DEMONSTRATION")
    print("="*60)
    
    # Setup
    num_classes = 5
    class_frequencies = [1000, 500, 100, 50, 10]  # Highly imbalanced
    objective = nn.CrossEntropyLoss(reduction='none')
    
    # Create consistent CWRM for stable multi-objective optimization
    cwrm = ConsistentFrequencyNormalizedCWRM(
        objective=objective,
        num_classes=num_classes,
        class_frequencies=class_frequencies,
        normalization_strategy='inverse_sqrt'
    )
    
    # Mock model and optimizer
    model = nn.Linear(10, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Different aggregators
    aggregators = {
        'Mean': Mean(),
        'UPGrad': UPGrad(),
        'AlignedMTL': AlignedMTL()
    }
    
    # Simulate training steps
    for agg_name, aggregator in aggregators.items():
        print(f"\nTesting {agg_name} aggregator:")
        
        # Reset model state
        model = nn.Linear(10, num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        success_count = 0
        total_steps = 10
        
        for step in range(total_steps):
            # Create random batch
            batch_size = 16
            inputs = torch.randn(batch_size, 10)
            targets = torch.randint(0, num_classes, (batch_size,))
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # Get consistent class-wise losses
            class_losses = cwrm(outputs, targets, training=True)
            
            try:
                # Use TorchJD backward
                backward(class_losses)
                jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
                optimizer.step()
                success_count += 1
                
            except Exception as e:
                print(f"  Step {step}: Failed with {str(e)[:50]}...")
        
        print(f"  Success rate: {success_count}/{total_steps} ({100*success_count/total_steps:.1f}%)")


def compare_normalization_strategies():
    """Compare different normalization strategies on imbalanced data."""
    
    print("\n" + "="*60)
    print("NORMALIZATION STRATEGY COMPARISON")
    print("="*60)
    
    # Extreme imbalance scenario
    num_classes = 10
    class_frequencies = [10000, 5000, 2500, 1000, 500, 100, 50, 25, 10, 5]
    
    strategies = ['none', 'inverse_sqrt', 'inverse', 'balanced', 'effective_numbers', 'log_balanced']
    
    objective = nn.CrossEntropyLoss(reduction='none')
    
    print(f"Class frequencies: {class_frequencies}")
    print(f"Imbalance ratio: {max(class_frequencies)/min(class_frequencies):.1f}:1")
    
    for strategy in strategies:
        cwrm = FrequencyNormalizedCWRM(
            objective=objective,
            num_classes=num_classes,
            class_frequencies=class_frequencies,
            normalization_strategy=strategy,
            clip_weights=True,
            max_weight_ratio=1000.0
        )
        
        stats = cwrm.get_weight_stats()
        print(f"\nStrategy: {strategy}")
        print(f"  Weight ratio: {stats['weight_ratio']:.2f}")
        print(f"  Min weight: {stats['min_weight']:.4f}")
        print(f"  Max weight: {stats['max_weight']:.4f}")
        print(f"  Weight std: {stats['std_weight']:.4f}")


if __name__ == "__main__":
    print("Frequency-Normalized CWRM Demonstration")
    print("="*50)
    
    try:
        demonstrate_integration()
        demonstrate_multi_objective_optimization()
        compare_normalization_strategies()
        
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print("✓ Frequency normalization addresses class imbalance issues")
        print("✓ Consistent CWRM solves variable dimension optimization problems")
        print("✓ Multiple normalization strategies available for different scenarios")
        print("✓ Compatible with TorchJD aggregators")
        print("✓ Numerical stability improvements included")
        
    except Exception as e:
        print(f"Error during demonstration: {e}")
        print("Note: Some features require the full dataset to be available")
        
        # Fallback: simple demonstration without dataset loading
        print("\nRunning simplified demonstration...")
        compare_normalization_strategies()
