import torch
import torch.nn as nn
from typing import Tuple, List, Optional, Union


def class_wise_loss_reduction(sample_losses: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """
    Compute class-wise loss for each class using vectorized operations.
    """
    device = sample_losses.device
    
    # Use vectorized approach for better performance and stability
    # Create one-hot encoding for targets to enable vectorized operations
    targets_one_hot = torch.zeros(sample_losses.size(0), num_classes, device=device)
    targets_one_hot.scatter_(1, targets.unsqueeze(1), 1.0)  # [batch_size, num_classes]
        
    # Expand losses to match targets_one_hot shape
    sample_losses_expanded = sample_losses.unsqueeze(1)  # [batch_size, 1]
        
    # Mask losses by class membership
    class_losses_matrix = targets_one_hot * sample_losses_expanded  # [batch_size, num_classes]
        
    # Count samples per class
    class_counts = targets_one_hot.sum(dim=0)  # [num_classes]
        
    # Sum losses per class
    class_loss_sums = class_losses_matrix.sum(dim=0)  # [num_classes]

    class_loss_means = class_loss_sums / torch.clamp(class_counts, min=1e-8)
        
    class_wise_losses = torch.where(class_counts > 0, class_loss_means, torch.zeros_like(class_loss_means))
    
    # Get indices of classes that are present in this batch
    present_class_indices = torch.nonzero(class_counts > 0, as_tuple=False).flatten().tolist()

    return class_wise_losses, present_class_indices



class ClassWiseRiskMinimizationLoss(nn.Module):
    """
    Multi-objective loss where each objective is the cross-entropy loss for each class.
    Instead of computing a single cross-entropy over all classes, we compute separate
    cross-entropy losses for each class and treat them as multiple objectives.
    
    This is useful for multi-objective optimization where you want to balance
    performance across all classes individually.
    """
    
    def __init__(self, objective: nn.Module, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.objective = objective
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor, 
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute per-class cross-entropy losses efficiently using vectorized operations.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            reduction: Override default reduction ('mean', 'sum', or 'none')
            return_present_only: If True, return only losses for classes present in batch (training mode).
                               If False, return losses for all classes with zeros for absent ones (evaluation mode).
            
        Returns:
            If return_present_only=False: Tensor with class-wise losses [num_classes] (full size)
            If return_present_only=True: Tuple of (class_wise_losses[present_classes], present_class_indices) (reduced size)
        """
        batch_loss = self.objective(logits, targets)  # [batch_size]

        batch_size = batch_loss.size(0)
        total_loss = batch_loss.sum() / max(batch_size, 1)  # Avoid division by zero
        
        class_wise_losses, present_class_indices = class_wise_loss_reduction(batch_loss, targets, self.num_classes)
        
        if return_present_only:
            present_class_losses = class_wise_losses[present_class_indices]
            return class_wise_losses, present_class_losses, total_loss, present_class_indices
        
        return class_wise_losses


class EmpiricalRiskMinimizationLoss(nn.Module):
    """
    Standard Empirical Risk Minimization (ERM) loss using cross-entropy.
    Computes cross-entropy loss across all samples with equal weights,
    which is the traditional approach for single-objective optimization.
    
    This is useful as a baseline comparison against multi-objective approaches
    like ClassWiseRiskMinimizationLoss. 
    """
    
    def __init__(self, objective: nn.Module, num_classes: int):
        super().__init__()
        self.objective = objective
        self.num_classes = num_classes
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor, 
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute standard cross-entropy loss with equal weights for all samples.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            return_present_only: If True, return only losses for classes present in batch (training mode).
                               If False, return losses for all classes with zeros for absent ones (evaluation mode).
        Returns:
            Scalar loss value (if reduction='mean' or 'sum') or 
            per-sample losses [batch_size] (if reduction='none')
        """
        batch_size = logits.size(0)
        batch_loss = self.objective(logits, targets) # [batch_size]

        total_loss = batch_loss.sum() / max(batch_size, 1)  # Avoid division by zero
        class_wise_losses, present_class_indices = class_wise_loss_reduction(batch_loss, targets, self.num_classes)

        if return_present_only:
            present_class_losses = class_wise_losses[present_class_indices]
            return class_wise_losses, present_class_losses, total_loss, present_class_indices
        else:
            return class_wise_losses
