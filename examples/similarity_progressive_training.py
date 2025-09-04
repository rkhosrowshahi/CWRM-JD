#!/usr/bin/env python3
"""
Example training script using AdaptiveProgressiveSimilarityGroupingClassSampler.

This script demonstrates how to integrate the new gradient similarity-based
progressive grouping sampler with the existing training pipeline.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

from src.dataset.imbalance_cifar import IMBALANCECIFAR10
from src.models.resnet import resnet32
from src.utils.sampler import get_sampler
from src.cwrm import ClassWiseCrossEntropyAndBCL, ProgressiveGroupingClassWiseCrossEntropyAndBCL, ProgressiveGroupingClassWiseCrossEntropy, BalSCL
from src.jd.stch import STCH


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Similarity-based Progressive Training')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='cifar10', help='Dataset name')
    parser.add_argument('--imb_type', type=str, default='exp', help='Imbalance type')
    parser.add_argument('--imb_factor', type=int, default=100, help='Imbalance factor')
    parser.add_argument('--rand_number', type=int, default=0, help='Random seed for imbalance')
    
    # Model arguments
    parser.add_argument('--arch', type=str, default='resnet32', help='Model architecture')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of classes')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=200, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay')
    
    # Sampler arguments
    parser.add_argument('--sampler', type=str, default='adaprogsimgrouping', help='Sampler type')
    parser.add_argument('--n_groups', type=int, default=2, help='Number of groups for clustering')
    parser.add_argument('--gradient_epochs', type=int, default=5, help='Epochs for gradient computation')
    parser.add_argument('--min_epochs_per_stage', type=int, default=20, help='Minimum epochs per stage')
    parser.add_argument('--max_classes_per_stage', type=int, default=2, help='Maximum classes per stage')
    parser.add_argument('--initial_classes', type=int, default=2, help='Number of initial classes')
    
    # Criterion arguments
    parser.add_argument('--criterion', type=str, default='pgcwrm', help='Loss criterion')
    parser.add_argument('--use_bcl', action='store_true', help='Use BCL loss')
    parser.add_argument('--bcl_beta', type=float, default=0.9, help='BCL beta parameter')
    
    # STCH arguments
    parser.add_argument('--use_stch', action='store_true', help='Use STCH aggregator')
    parser.add_argument('--stch_lr', type=float, default=0.01, help='STCH learning rate')
    
    # Other arguments
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--print_freq', type=int, default=50, help='Print frequency')
    
    return parser.parse_args()


def create_dataset(args):
    """Create the imbalanced dataset."""
    if args.dataset == 'cifar10':
        train_dataset = IMBALANCECIFAR10(
            root='./data',
            imb_type=args.imb_type,
            imb_factor=args.imb_factor,
            rand_number=args.rand_number,
            train=True,
            download=True,
            transform=None  # Add transforms as needed
        )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    return train_dataset


def create_model(args):
    """Create the model."""
    if args.arch == 'resnet32':
        model = resnet32(num_classes=args.num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {args.arch}")
    
    return model


def create_criterion(args, num_classes):
    """Create the loss criterion."""
    if args.criterion == 'pgcwrm':
        # Base cross-entropy loss
        ce_objective = nn.CrossEntropyLoss(reduction='none')
        
        if args.use_bcl:
            # Create BCL objective
            bcl_objective = BalSCL(temperature=0.1)
            criterion = ProgressiveGroupingClassWiseCrossEntropyAndBCL(
                ce_objective=ce_objective,
                bcl_objective=bcl_objective,
                num_classes=num_classes
            )
        else:
            # Use simpler version without BCL
            criterion = ProgressiveGroupingClassWiseCrossEntropy(
                objective=ce_objective,
                num_classes=num_classes
            )
    elif args.criterion == 'cwrm':
        # Base cross-entropy loss
        ce_objective = nn.CrossEntropyLoss(reduction='none')
        
        if args.use_bcl:
            # Create BCL objective
            bcl_objective = BalSCL(temperature=0.1)
            criterion = ClassWiseCrossEntropyAndBCL(
                ce_objective=ce_objective,
                bcl_objective=bcl_objective,
                num_classes=num_classes
            )
        else:
            # Fallback to regular cross-entropy
            criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    
    return criterion


def create_sampler(args, dataset, model, criterion, optimizer):
    """Create the sampler."""
    sampler_class = get_sampler(args.sampler)
    
    if args.sampler == 'adaprogsimgrouping':
        sampler = sampler_class(
            dataset=dataset,
            current_epoch=0,
            total_epochs=args.epochs,
            min_epochs_per_stage=args.min_epochs_per_stage,
            max_classes_per_stage=args.max_classes_per_stage,
            initial_classes=args.initial_classes,
            n_groups=args.n_groups,
            gradient_computation_epochs=args.gradient_epochs,
            model=model,
            criterion=criterion,
            optimizer=optimizer
        )
    else:
        sampler = sampler_class(
            dataset=dataset,
            current_epoch=0,
            total_epochs=args.epochs,
            min_epochs_per_stage=args.min_epochs_per_stage,
            max_classes_per_stage=args.max_classes_per_stage
        )
    
    return sampler


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, sampler, aggregator=None):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Update sampler epoch
    sampler.set_epoch(epoch)
    
    # Update aggregator epoch if using STCH
    if aggregator is not None and hasattr(aggregator, 'set_epoch'):
        aggregator.set_epoch(epoch)
    
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Forward pass
        if hasattr(model, 'use_fc'):
            _, outputs, _ = model(inputs, use_fc=True)
        else:
            _, outputs, _ = model(inputs)
        
        # Compute loss
        if hasattr(criterion, 'forward') and 'return_present_only' in criterion.forward.__code__.co_varnames:
            # Progressive grouping criterion
            class_structure = sampler.get_class_structure()
            loss = criterion(outputs, targets, class_structure=class_structure)
        else:
            # Standard criterion
            loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        if batch_idx % 50 == 0:
            print(f'Epoch {epoch}, Batch {batch_idx}: Loss {loss.item():.4f}, '
                  f'Acc {100.*correct/total:.2f}%')
    
    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc


def main():
    """Main training function."""
    args = parse_args()
    
    print("=== Similarity-based Progressive Training ===")
    print(f"Arguments: {args}")
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    print("Creating dataset...")
    dataset = create_dataset(args)
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of classes: {len(np.unique(dataset.targets))}")
    
    # Create model
    print("Creating model...")
    model = create_model(args)
    model = model.to(device)
    
    # Create criterion
    print("Creating criterion...")
    criterion = create_criterion(args, args.num_classes)
    
    # Create optimizer
    print("Creating optimizer...")
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    # Create sampler
    print("Creating sampler...")
    sampler = create_sampler(args, dataset, model, criterion, optimizer)
    
    # Create dataloader
    print("Creating dataloader...")
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # Create aggregator if using STCH
    aggregator = None
    if args.use_stch:
        print("Creating STCH aggregator...")
        aggregator = STCH(
            model=model,
            lr=args.stch_lr,
            device=device
        )
    
    # Compute gradient similarity groups if using similarity sampler
    if args.sampler == 'adaprogsimgrouping':
        print("Computing gradient similarity groups...")
        try:
            similarity_groups = sampler.compute_gradient_similarity_groups(model, optimizer, dataloader)
            print(f"Computed {len(similarity_groups)} similarity groups")
        except Exception as e:
            print(f"Warning: Could not compute gradient similarity groups: {e}")
            print("Continuing with fallback grouping...")
    
    # Training loop
    print("Starting training...")
    best_acc = 0.0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train for one epoch
        train_loss, train_acc = train_epoch(
            model, dataloader, criterion, optimizer, device, epoch, sampler, aggregator
        )
        
        print(f'Epoch {epoch+1}: Train Loss {train_loss:.4f}, Train Acc {train_acc:.2f}%')
        
        # Update best accuracy
        if train_acc > best_acc:
            best_acc = train_acc
            print(f'New best accuracy: {best_acc:.2f}%')
    
    print(f"\nTraining completed! Best accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
