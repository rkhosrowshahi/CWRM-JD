#!/usr/bin/env python3
"""
Example script demonstrating Adaptive Progressive Class Training

This script shows how the adaptive progressive sampler intelligently adjusts:
1. Class progression based on difficulty (class sizes)
2. Epoch allocation based on budget constraints
3. Automatic staging without manual milestone configuration

Usage:
    python examples/adaptive_progressive_training.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.sampler import AdaptiveProgressiveClassSampler
from src.cwrm import ProgressiveClassWiseCrossEntropy
from src.dataset.dataloader import get_dataset
import torch
import torch.nn as nn

def demonstrate_adaptive_progressive_sampler(dataset_name):
    """Demonstrate the adaptive progressive sampler functionality"""
    
    print("=== Adaptive Progressive Class Training Demonstration ===\n")
    
    # Load a long-tailed dataset for demonstration
    print("Loading CIFAR-100-LT dataset with imbalance factor 100...")
    train_dataset, _, num_classes, class_names, _ = get_dataset(
        dataset_name=dataset_name,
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
    
    # Demonstrate different adaptive configurations
    configurations = [
        {
            'name': 'Conservative (More time for tail)',
            'total_epochs': 200,
            'min_epochs_per_stage': 15,
            'max_classes_per_stage': 2
        },
        {
            'name': 'Balanced',
            'total_epochs': 200,
            'min_epochs_per_stage': 10,
            'max_classes_per_stage': 3
        },
        {
            'name': 'Aggressive (Fast progression)',
            'total_epochs': 200,
            'min_epochs_per_stage': 8,
            'max_classes_per_stage': 4
        }
    ]
    
    for config in configurations:
        print(f"\n{'='*60}")
        print(f"Configuration: {config['name']}")
        print(f"{'='*60}")
        
        sampler = AdaptiveProgressiveClassSampler(
            dataset=train_dataset,
            total_epochs=config['total_epochs'],
            min_epochs_per_stage=config['min_epochs_per_stage'],
            max_classes_per_stage=config['max_classes_per_stage'],
            initial_classes=3  # Start with 3 classes
        )
        
        # Show the adaptive plan
        print(f"\nAdaptive Plan Summary:")
        for i, stage in enumerate(sampler.adaptive_stages):
            stage_duration = stage['end_epoch'] - stage['start_epoch']
            print(f"  Stage {i} ({stage['stage_type']}): "
                  f"epochs {stage['start_epoch']}-{stage['end_epoch']} ({stage_duration} epochs), "
                  f"classes {stage['classes']}")
        
        # Simulate key epochs
        key_epochs = []
        for stage in sampler.adaptive_stages:
            key_epochs.extend([stage['start_epoch'], stage['start_epoch'] + 5])
        key_epochs = sorted(set(key_epochs))[:8]  # Limit output
        
        print(f"\nProgression Simulation (key epochs):")
        for epoch in key_epochs:
            if epoch >= config['total_epochs']:
                continue
                
            sampler.set_epoch(epoch)
            structure = sampler.get_class_structure()
            
            previous_classes = structure['previous_classes']
            current_new_classes = structure['current_new_classes']
            
            objectives = (1 if previous_classes else 0) + len(current_new_classes)
            
            print(f"  Epoch {epoch:3d}: {len(previous_classes):2d} previous + "
                  f"{len(current_new_classes):2d} new = {objectives} objectives")

def compare_adaptive_vs_enhanced(dataset_name):
    """Compare adaptive vs enhanced progressive samplers"""
    
    print("\n" + "="*80)
    print("COMPARISON: Adaptive vs Enhanced Progressive Samplers")
    print("="*80)
    
    # Load dataset
    train_dataset, _, num_classes, _, _ = get_dataset(
        dataset_name=dataset_name,
        data_dir='./data', 
        imbalance_factor=100
    )
    
    print(f"Dataset: {dataset_name} with {num_classes} classes")
    
    # Configuration
    total_epochs = 200
    
    print(f"\nComparison for {total_epochs} epochs:\n")
    
    # Enhanced Progressive Sampler (manual configuration)
    print("Enhanced Progressive (Manual Configuration):")
    print("- Fixed milestones: [20, 40, 60, 80, 100]")
    print("- Fixed 2 classes per stage")
    print("- Manual milestone selection")
    
    enhanced_milestones = [20, 40, 60, 80, 100]
    enhanced_stages = []
    current_classes = 3  # initial
    
    for i, milestone in enumerate([0] + enhanced_milestones + [total_epochs]):
        if i == 0:
            enhanced_stages.append(f"Stage {i}: epochs 0-{enhanced_milestones[0]}, classes: {list(range(3))}")
        elif i <= len(enhanced_milestones):
            start_epoch = enhanced_milestones[i-1] if i > 1 else enhanced_milestones[0]
            end_epoch = enhanced_milestones[i] if i < len(enhanced_milestones) else total_epochs
            new_classes = list(range(current_classes, min(current_classes + 2, num_classes)))
            current_classes += 2
            enhanced_stages.append(f"Stage {i}: epochs {start_epoch}-{end_epoch}, new classes: {new_classes}")
    
    for stage in enhanced_stages:
        print(f"  {stage}")
    
    # Adaptive Progressive Sampler (automatic configuration)
    print(f"\nAdaptive Progressive (Automatic Configuration):")
    print("- Analyzes class distribution automatically")
    print("- Allocates epochs based on difficulty")
    print("- Adjusts staging to fit epoch budget")
    
    adaptive_sampler = AdaptiveProgressiveClassSampler(
        dataset=train_dataset,
        total_epochs=total_epochs,
        min_epochs_per_stage=10,
        max_classes_per_stage=3,
        initial_classes=3  # Start with 3 classes
    )
    
    print(f"\nAdaptive Plan:")
    for i, stage in enumerate(adaptive_sampler.adaptive_stages):
        stage_duration = stage['end_epoch'] - stage['start_epoch']
        print(f"  Stage {i}: epochs {stage['start_epoch']}-{stage['end_epoch']} "
              f"({stage_duration} epochs), classes: {stage['classes']}")
    
    print(f"\nKey Differences:")
    print(f"1. **Configuration**: Enhanced requires manual milestones, Adaptive is automatic")
    print(f"2. **Epoch Allocation**: Enhanced uses fixed intervals, Adaptive allocates based on difficulty")
    print(f"3. **Class Grouping**: Enhanced uses fixed K classes, Adaptive adjusts based on remaining budget")
    print(f"4. **Tail Class Handling**: Enhanced treats all stages equally, Adaptive gives more time to tail classes")

def demonstrate_epoch_budget_adaptation(dataset_name):
    """Show how adaptive sampler handles different epoch budgets"""
    
    print("\n" + "="*80)
    print("EPOCH BUDGET ADAPTATION DEMONSTRATION")
    print("="*80)
    
    # Load dataset
    train_dataset, _, num_classes, _, _ = get_dataset(
        dataset_name=dataset_name,
        data_dir='./data',
        imbalance_factor=100
    )
    
    epoch_budgets = [200]
    
    for budget in epoch_budgets:
        print(f"\n{'='*40}")
        print(f"Epoch Budget: {budget}")
        print(f"{'='*40}")
        
        sampler = AdaptiveProgressiveClassSampler(
            dataset=train_dataset,
            total_epochs=budget-40,
            min_epochs_per_stage=5,
            max_classes_per_stage=3,  # Keep this small for proper progressive learning
            initial_classes=3  # Start with 3 classes
        )
        
        print(f"Generated {len(sampler.adaptive_stages)} stages:")
        
        total_stage_epochs = 0
        for i, stage in enumerate(sampler.adaptive_stages):
            stage_duration = stage['end_epoch'] - stage['start_epoch']
            total_stage_epochs += stage_duration
            
            # Analyze stage content
            head_classes = sum(1 for c in stage['classes'] if c in sampler.head_classes)
            medium_classes = sum(1 for c in stage['classes'] if c in sampler.medium_classes)
            tail_classes = sum(1 for c in stage['classes'] if c in sampler.tail_classes)
            
            print(f"  Stage {i}: {stage_duration:2d} epochs, "
                  f"H:{head_classes} M:{medium_classes} T:{tail_classes} classes")
        
        print(f"Total allocated epochs: {total_stage_epochs}/{budget}")
        print(f"Efficiency: {total_stage_epochs/budget*100:.1f}%")
        
        # Show adaptation strategy
        if budget <= 80:
            print("Strategy: Aggressive - fewer epochs per stage, more classes per stage")
        elif budget >= 200:
            print("Strategy: Conservative - more epochs per stage, especially for tail classes")
        else:
            print("Strategy: Balanced - moderate epochs and classes per stage")

if __name__ == '__main__':
    dataset_name = 'cifar100-lt'
    # demonstrate_adaptive_progressive_sampler(dataset_name)
    # compare_adaptive_vs_enhanced(dataset_name)
    demonstrate_epoch_budget_adaptation(dataset_name)
    dataset_name = 'cifar10-lt'
    demonstrate_epoch_budget_adaptation(dataset_name)
