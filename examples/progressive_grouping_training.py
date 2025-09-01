#!/usr/bin/env python3
"""
Example script demonstrating ProgressiveGroupingClassWiseCrossEntropy (PGCWRM) 
and AdaptiveProgressiveGroupingClassSampler (adagprogressive).

This script shows how to use the new progressive grouping strategy where:
1. Each addition of new classes becomes a separate group
2. Each group maintains its own L_p loss term instead of consolidating all previous classes
3. Groups are optimized separately before being combined

Key differences from the original progressive approach:
- Instead of L_p = mean({0,1,2,3,4,5}), we get L_p_1 = mean({0,1,2}) and L_p_2 = mean({3,4,5})
- Each group is tracked separately for better optimization control
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from cwrm import ProgressiveGroupingClassWiseCrossEntropy
from utils.sampler import AdaptiveProgressiveGroupingClassSampler
from dataset.imbalance_cifar import IMBALANCECIFAR10
from models.resnet import ResNet32
from utils.scheduler import CosineAnnealingWarmupRestarts


def create_imbalanced_dataset():
    """Create imbalanced CIFAR-10 dataset"""
    print("Creating imbalanced CIFAR-10 dataset...")
    
    # Create imbalanced dataset with imbalance factor 100
    dataset = IMBALANCECIFAR10(
        root='../data',
        imb_type='exp',
        imb_factor=100,
        rand_number=0,
        train=True,
        download=True,
        transform=None
    )
    
    print(f"Dataset created with {len(dataset)} samples")
    print(f"Class distribution: {np.bincount(dataset.targets)}")
    
    return dataset


def create_model(num_classes):
    """Create ResNet-32 model"""
    model = ResNet32(num_classes=num_classes)
    return model


def create_sampler(dataset, total_epochs=200):
    """Create the AdaptiveProgressiveGroupingClassSampler"""
    print(f"Creating AdaptiveProgressiveGroupingClassSampler with {total_epochs} total epochs...")
    
    sampler = AdaptiveProgressiveGroupingClassSampler(
        dataset=dataset,
        total_epochs=total_epochs,
        min_epochs_per_stage=15,
        max_classes_per_stage=2,
        initial_classes=2
    )
    
    return sampler


def create_criterion(num_classes):
    """Create the ProgressiveGroupingClassWiseCrossEntropy criterion"""
    print("Creating ProgressiveGroupingClassWiseCrossEntropy criterion...")
    
    # Base cross-entropy loss
    base_loss = nn.CrossEntropyLoss(reduction='none')
    
    # Progressive grouping criterion
    criterion = ProgressiveGroupingClassWiseCrossEntropy(
        objective=base_loss,
        num_classes=num_classes
    )
    
    return criterion


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, sampler):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    # Update sampler for current epoch
    sampler.set_epoch(epoch)
    
    # Get class structure for this epoch
    class_structure = sampler.get_class_structure()
    print(f"\nEpoch {epoch} - Class Structure:")
    print(f"  Class groups: {class_structure['class_groups']}")
    print(f"  Current new classes: {class_structure['current_new_classes']}")
    print(f"  Active classes: {class_structure['active_classes']}")
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, (data, target) in enumerate(progress_bar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        output = model(data)
        
        # Compute progressive grouping losses
        all_losses, progressive_group_losses, total_loss, progressive_indices = criterion(
            output, target, sampler=sampler, return_present_only=True
        )
        
        # Backward pass
        total_loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += total_loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f'{total_loss.item():.4f}',
            'Acc': f'{100. * correct / total:.2f}%',
            'Groups': len(class_structure['class_groups']),
            'New': len(class_structure['current_new_classes'])
        })
        
        # Print detailed loss breakdown every 100 batches
        if batch_idx % 100 == 0:
            print(f"\n  Batch {batch_idx} - Loss breakdown:")
            print(f"    Total loss: {total_loss.item():.4f}")
            print(f"    Progressive group losses: {[f'{l:.4f}' for l in progressive_group_losses]}")
            print(f"    Progressive indices: {progressive_indices}")
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def evaluate(model, dataloader, criterion, device):
    """Evaluate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            
            # Compute losses
            all_losses, progressive_group_losses, total_loss, progressive_indices = criterion(
                output, target, return_present_only=True
            )
            
            # Statistics
            total_loss += total_loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def plot_training_curves(train_losses, train_accuracies, val_losses, val_accuracies):
    """Plot training curves"""
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy curves
    ax2.plot(epochs, train_accuracies, 'b-', label='Training Accuracy')
    ax2.plot(epochs, val_accuracies, 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('../figures/progressive_grouping_training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()


def main():
    """Main training function"""
    print("=== Progressive Grouping Training Example ===")
    print("This example demonstrates PGCWRM with adagprogressive sampler")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Hyperparameters
    total_epochs = 200
    batch_size = 128
    learning_rate = 0.1
    weight_decay = 5e-4
    
    # Create dataset
    dataset = create_imbalanced_dataset()
    num_classes = len(np.unique(dataset.targets))
    
    # Create sampler
    sampler = create_sampler(dataset, total_epochs)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True
    )
    
    # Create validation dataloader (no sampling)
    val_dataset = IMBALANCECIFAR10(
        root='../data',
        imb_type='exp',
        imb_factor=100,
        rand_number=0,
        train=False,
        download=True,
        transform=None
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Create model
    model = create_model(num_classes).to(device)
    
    # Create criterion
    criterion = create_criterion(num_classes)
    
    # Create optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=0.9,
        weight_decay=weight_decay
    )
    
    # Create scheduler
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer,
        first_cycle_steps=total_epochs,
        cycle_mult=1,
        max_lr=learning_rate,
        min_lr=1e-6,
        warmup_steps=10,
        gamma=1
    )
    
    # Training loop
    print(f"\nStarting training for {total_epochs} epochs...")
    
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    
    for epoch in range(1, total_epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{total_epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, dataloader, criterion, optimizer, device, epoch, sampler
        )
        
        # Evaluate
        val_loss, val_acc = evaluate(model, val_dataloader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        # Store metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Training Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")
        print(f"  Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save checkpoint every 50 epochs
        if epoch % 50 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
            }
            torch.save(checkpoint, f'../checkpoints/progressive_grouping_epoch_{epoch}.pth')
            print(f"  Checkpoint saved: epoch_{epoch}.pth")
    
    # Final evaluation
    print(f"\n{'='*50}")
    print("Training completed!")
    print(f"{'='*50}")
    
    final_val_loss, final_val_acc = evaluate(model, val_dataloader, criterion, device)
    print(f"Final Validation Loss: {final_val_loss:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.2f}%")
    
    # Save final model
    torch.save(model.state_dict(), '../checkpoints/progressive_grouping_final.pth')
    print("Final model saved!")
    
    # Plot training curves
    plot_training_curves(train_losses, train_accuracies, val_losses, val_accuracies)
    
    print("\nTraining example completed successfully!")


if __name__ == "__main__":
    main()
