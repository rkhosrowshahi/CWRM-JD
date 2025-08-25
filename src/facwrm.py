import torch
import torch.nn as nn
from typing import Tuple, List, Optional, Union
import numpy as np
from collections import Counter


def class_wise_loss_reduction(sample_losses: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """
    Compute class-wise loss for each class using vectorized operations.
    
    Args:
        sample_losses: Per-sample losses [batch_size]
        targets: Ground truth labels [batch_size]
        num_classes: Total number of classes
        
    Returns:
        class_wise_losses: Mean loss per class [num_classes]
        present_class_indices: List of class indices present in batch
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

    # Compute mean losses (avoid division by zero)
    class_loss_means = torch.where(class_counts > 0, 
                                 class_loss_sums / class_counts, 
                                 torch.zeros_like(class_loss_sums))
        
    # Get indices of classes that are present in this batch
    present_class_indices = torch.nonzero(class_counts > 0, as_tuple=False).flatten().tolist()

    return class_loss_means, present_class_indices


class FrequencyNormalizedCWRM(nn.Module):
    """
    Frequency-Normalized Class-Wise Risk Minimization Loss.
    
    This implementation addresses the key issues with the original CWRM approach:
    1. Normalizes losses based on global class frequencies to prevent rare class amplification
    2. Provides multiple normalization strategies for different imbalance scenarios
    3. Maintains numerical stability through proper scaling and regularization
    4. Supports both present-only and consistent multi-objective optimization
    
    Normalization strategies:
    - 'inverse_sqrt': 1/√freq - balanced approach, less aggressive than inverse
    - 'inverse': 1/freq - strong emphasis on rare classes
    - 'balanced': total_samples/(num_classes * freq) - sklearn-style balanced weighting
    - 'effective_numbers': Uses effective number of samples with beta parameter
    - 'log_balanced': log(max_freq + 1) / log(freq + 1) - logarithmic scaling
    - 'none': No frequency normalization
    
    Args:
        objective: Base loss function (e.g., nn.CrossEntropyLoss(reduction='none'))
        num_classes: Total number of classes
        class_frequencies: Global class frequencies from training dataset [num_classes]
        normalization_strategy: Strategy for frequency normalization
        temperature: Temperature for weight smoothing (higher = more uniform)
        eps: Small value to prevent division by zero
        beta: Beta parameter for effective number calculation (when using 'effective_numbers')
        clip_weights: Whether to clip extreme weights
        max_weight_ratio: Maximum ratio between highest and lowest weight
    """
    
    def __init__(self, 
                 objective: nn.Module, 
                 num_classes: int,
                 class_frequencies: Optional[Union[List[int], np.ndarray, torch.Tensor]] = None,
                 normalization_strategy: str = 'inverse_sqrt',
                 temperature: float = 1.0,
                 eps: float = 1e-8,
                 beta: float = 0.9999,
                 clip_weights: bool = True,
                 max_weight_ratio: float = 1000.0):
        super().__init__()
        self.num_classes = num_classes
        self.objective = objective
        self.normalization_strategy = normalization_strategy
        self.temperature = temperature
        self.eps = eps
        self.beta = beta
        self.clip_weights = clip_weights
        self.max_weight_ratio = max_weight_ratio
        
        # Initialize class frequency weights
        if class_frequencies is not None:
            self.register_buffer('class_frequencies', self._process_class_frequencies(class_frequencies))
            self.register_buffer('frequency_weights', self._compute_frequency_weights())
        else:
            # Default to uniform weights if no frequencies provided
            self.register_buffer('class_frequencies', torch.ones(num_classes))
            self.register_buffer('frequency_weights', torch.ones(num_classes))
    
    def _process_class_frequencies(self, class_frequencies: Union[List[int], np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert class frequencies to torch tensor and ensure proper format."""
        if isinstance(class_frequencies, (list, np.ndarray)):
            frequencies = torch.tensor(class_frequencies, dtype=torch.float32)
        else:
            frequencies = class_frequencies.float()
        
        # Ensure all frequencies are positive (add small epsilon to zero frequencies)
        frequencies = torch.clamp(frequencies, min=self.eps)
        
        return frequencies
    
    def _compute_frequency_weights(self) -> torch.Tensor:
        """Compute class weights based on frequencies and normalization strategy."""
        frequencies = self.class_frequencies
        
        if self.normalization_strategy == 'inverse':
            # Inverse frequency: 1/freq - strong emphasis on rare classes
            weights = 1.0 / frequencies
            
        elif self.normalization_strategy == 'inverse_sqrt':
            # Inverse square root: 1/sqrt(freq) - balanced approach
            weights = 1.0 / torch.sqrt(frequencies)
            
        elif self.normalization_strategy == 'balanced':
            # Balanced: total_samples / (num_classes * class_freq) - sklearn style
            total_samples = frequencies.sum()
            weights = total_samples / (self.num_classes * frequencies)
            
        elif self.normalization_strategy == 'effective_numbers':
            # Effective number of samples approach from "Class-Balanced Loss Based on Effective Number of Samples"
            effective_num = 1.0 - torch.pow(self.beta, frequencies)
            weights = (1.0 - self.beta) / effective_num
            
        elif self.normalization_strategy == 'log_balanced':
            # Logarithmic normalization: log(max_freq + 1) / log(freq + 1)
            max_freq = frequencies.max()
            weights = torch.log(max_freq + 1) / torch.log(frequencies + 1)
            
        elif self.normalization_strategy == 'none':
            # No normalization
            weights = torch.ones_like(frequencies)
            
        else:
            raise ValueError(f"Unknown normalization strategy: {self.normalization_strategy}")
        
        # Apply temperature scaling for smoother weighting
        if self.temperature != 1.0:
            weights = torch.pow(weights, 1.0 / self.temperature)
        
        # Clip extreme weights to prevent numerical instability
        if self.clip_weights:
            min_weight = weights.min()
            max_weight = weights.max()
            if max_weight / min_weight > self.max_weight_ratio:
                # Scale down the weights to respect the max ratio
                clip_max = min_weight * self.max_weight_ratio
                weights = torch.clamp(weights, max=clip_max)
        
        # Normalize weights to sum to num_classes (maintains expected scale)
        weights = weights * self.num_classes / weights.sum()
        
        return weights
    
    def update_class_frequencies(self, new_frequencies: Union[List[int], np.ndarray, torch.Tensor]):
        """Update class frequencies and recompute weights."""
        self.class_frequencies = self._process_class_frequencies(new_frequencies)
        self.frequency_weights = self._compute_frequency_weights()
    
    def get_weight_stats(self) -> dict:
        """Get statistics about the computed frequency weights."""
        weights = self.frequency_weights
        return {
            'min_weight': weights.min().item(),
            'max_weight': weights.max().item(),
            'mean_weight': weights.mean().item(),
            'std_weight': weights.std().item(),
            'weight_ratio': (weights.max() / weights.min()).item(),
            'weights': weights.cpu().numpy().tolist()
        }
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor, 
                return_present_only: bool = False,
                apply_frequency_weighting: bool = True
                ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Compute frequency-normalized per-class cross-entropy losses.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            return_present_only: If True, return only losses for classes present in batch
            apply_frequency_weighting: Whether to apply frequency-based weighting
            
        Returns:
            If return_present_only=False: Tensor with class-wise losses [num_classes]
            If return_present_only=True: Tuple of (all_class_losses, present_class_losses, 
                                                   total_loss, present_class_indices)
        """
        # Compute per-sample losses
        batch_loss = self.objective(logits, targets)  # [batch_size]
        batch_size = batch_loss.size(0)
        
        # Compute class-wise losses
        class_wise_losses, present_class_indices = class_wise_loss_reduction(
            batch_loss, targets, self.num_classes)
        
        # Apply frequency weighting if requested
        if apply_frequency_weighting:
            weighted_class_losses = class_wise_losses * self.frequency_weights.to(class_wise_losses.device)
        else:
            weighted_class_losses = class_wise_losses
        
        # Compute total loss for logging/fallback
        total_loss = batch_loss.sum() / max(batch_size, 1)
        
        if return_present_only:
            # Return losses only for present classes (for multi-objective optimization)
            present_class_losses = weighted_class_losses[present_class_indices]
            return weighted_class_losses, present_class_losses, total_loss, present_class_indices
        else:
            # Return losses for all classes (for evaluation)
            return weighted_class_losses


class ConsistentFrequencyNormalizedCWRM(nn.Module):
    """
    Consistent Frequency-Normalized CWRM that maintains full dimensionality across batches.
    
    This version addresses the fundamental issue of variable-dimension optimization
    by maintaining running estimates for all classes at all times, ensuring the
    multi-objective problem has consistent dimensionality.
    
    Key features:
    1. Uses running averages to estimate losses for absent classes
    2. Always returns full num_classes dimensional loss vector
    3. Applies frequency normalization to balance class importance
    4. Includes warmup period for stability
    
    Args:
        objective: Base loss function
        num_classes: Total number of classes
        class_frequencies: Global class frequencies from training dataset
        momentum: Momentum for running average updates (higher = more stable)
        warmup_batches: Number of batches for warmup before using running averages
        min_loss_value: Minimum loss value for absent classes to prevent numerical issues
        normalization_strategy: Strategy for frequency normalization
        update_strategy: How to update running averages ('ema' or 'mean')
    """
    
    def __init__(self, 
                 objective: nn.Module, 
                 num_classes: int,
                 class_frequencies: Optional[Union[List[int], np.ndarray, torch.Tensor]] = None,
                 momentum: float = 0.9,
                 warmup_batches: int = 100,
                 min_loss_value: float = 1e-6,
                 normalization_strategy: str = 'inverse_sqrt',
                 eps: float = 1e-8,
                 update_strategy: str = 'ema',
                 clip_weights: bool = True,
                 max_weight_ratio: float = 1000.0):
        super().__init__()
        self.num_classes = num_classes
        self.objective = objective
        self.momentum = momentum
        self.warmup_batches = warmup_batches
        self.min_loss_value = min_loss_value
        self.normalization_strategy = normalization_strategy
        self.eps = eps
        self.update_strategy = update_strategy
        self.clip_weights = clip_weights
        self.max_weight_ratio = max_weight_ratio
        
        # Initialize running averages for all classes
        self.register_buffer('running_class_losses', torch.zeros(num_classes))
        self.register_buffer('class_update_counts', torch.zeros(num_classes))
        self.register_buffer('batch_count', torch.zeros(1))
        
        # Initialize frequency weights
        if class_frequencies is not None:
            self.register_buffer('class_frequencies', self._process_class_frequencies(class_frequencies))
            self.register_buffer('frequency_weights', self._compute_frequency_weights())
        else:
            self.register_buffer('class_frequencies', torch.ones(num_classes))
            self.register_buffer('frequency_weights', torch.ones(num_classes))
    
    def _process_class_frequencies(self, class_frequencies: Union[List[int], np.ndarray, torch.Tensor]) -> torch.Tensor:
        """Convert class frequencies to torch tensor."""
        if isinstance(class_frequencies, (list, np.ndarray)):
            frequencies = torch.tensor(class_frequencies, dtype=torch.float32)
        else:
            frequencies = class_frequencies.float()
        return torch.clamp(frequencies, min=self.eps)
    
    def _compute_frequency_weights(self) -> torch.Tensor:
        """Compute frequency-based weights using the same logic as FrequencyNormalizedCWRM."""
        frequencies = self.class_frequencies
        
        if self.normalization_strategy == 'inverse_sqrt':
            weights = 1.0 / torch.sqrt(frequencies)
        elif self.normalization_strategy == 'inverse':
            weights = 1.0 / frequencies
        elif self.normalization_strategy == 'balanced':
            total_samples = frequencies.sum()
            weights = total_samples / (self.num_classes * frequencies)
        elif self.normalization_strategy == 'effective_numbers':
            beta = 0.9999
            effective_num = 1.0 - torch.pow(beta, frequencies)
            weights = (1.0 - beta) / effective_num
        elif self.normalization_strategy == 'log_balanced':
            max_freq = frequencies.max()
            weights = torch.log(max_freq + 1) / torch.log(frequencies + 1)
        else:
            weights = torch.ones_like(frequencies)
        
        # Clip extreme weights
        if self.clip_weights:
            min_weight = weights.min()
            max_weight = weights.max()
            if max_weight / min_weight > self.max_weight_ratio:
                clip_max = min_weight * self.max_weight_ratio
                weights = torch.clamp(weights, max=clip_max)
        
        # Normalize to maintain scale
        weights = weights * self.num_classes / weights.sum()
        return weights
    
    def get_running_loss_stats(self) -> dict:
        """Get statistics about running losses and update counts."""
        return {
            'running_losses': self.running_class_losses.cpu().numpy().tolist(),
            'update_counts': self.class_update_counts.cpu().numpy().tolist(),
            'batch_count': self.batch_count.item(),
            'classes_seen': (self.class_update_counts > 0).sum().item()
        }
    
    def reset_running_stats(self):
        """Reset running statistics (useful for evaluation or new training runs)."""
        self.running_class_losses.zero_()
        self.class_update_counts.zero_()
        self.batch_count.zero_()
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor, 
                training: bool = True
                ) -> torch.Tensor:
        """
        Compute consistent class-wise losses using running averages for absent classes.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            training: Whether in training mode (affects running average updates)
            
        Returns:
            Tensor with frequency-normalized class-wise losses [num_classes] - always full dimensionality
        """
        # Compute per-sample losses
        batch_loss = self.objective(logits, targets)  # [batch_size]
        
        # Compute class-wise losses for present classes
        current_class_losses, present_class_indices = class_wise_loss_reduction(
            batch_loss, targets, self.num_classes)
        
        if training:
            # Update batch count
            self.batch_count += 1
            
            # Update running averages for present classes
            for class_idx in present_class_indices:
                current_loss = current_class_losses[class_idx].item()
                
                if self.update_strategy == 'ema':
                    # Exponential moving average
                    if self.class_update_counts[class_idx] == 0:
                        # First update for this class
                        self.running_class_losses[class_idx] = current_loss
                    else:
                        # EMA update
                        self.running_class_losses[class_idx] = (
                            self.momentum * self.running_class_losses[class_idx] + 
                            (1 - self.momentum) * current_loss
                        )
                elif self.update_strategy == 'mean':
                    # Running mean
                    count = self.class_update_counts[class_idx]
                    self.running_class_losses[class_idx] = (
                        (self.running_class_losses[class_idx] * count + current_loss) / (count + 1)
                    )
                
                self.class_update_counts[class_idx] += 1
        
        # Construct full loss vector
        if training and self.batch_count > self.warmup_batches:
            # Use running averages for absent classes after warmup
            full_class_losses = self.running_class_losses.clone()
            # Update with current batch losses for present classes
            full_class_losses[present_class_indices] = current_class_losses[present_class_indices]
        else:
            # During warmup or evaluation, use current losses for present classes
            # and minimum values for absent classes
            full_class_losses = torch.full((self.num_classes,), self.min_loss_value, 
                                         device=current_class_losses.device,
                                         dtype=current_class_losses.dtype)
            full_class_losses[present_class_indices] = current_class_losses[present_class_indices]
        
        # Apply frequency weighting
        weighted_class_losses = full_class_losses * self.frequency_weights.to(full_class_losses.device)
        
        return weighted_class_losses


# Utility functions for easy integration
def create_frequency_normalized_cwrm(objective: nn.Module, 
                                    num_classes: int, 
                                    class_frequencies: Optional[Union[List[int], np.ndarray, torch.Tensor]] = None,
                                    loss_type: str = 'standard',
                                    **kwargs) -> nn.Module:
    """
    Factory function to create frequency-normalized CWRM loss.
    
    Args:
        objective: Base loss function (e.g., nn.CrossEntropyLoss(reduction='none'))
        num_classes: Total number of classes
        class_frequencies: Global class frequencies from training dataset
        loss_type: 'standard' for variable dimension, 'consistent' for fixed dimension
        **kwargs: Additional arguments for specific loss types
        
    Returns:
        Configured loss module
    """
    if loss_type == 'standard':
        return FrequencyNormalizedCWRM(objective, num_classes, class_frequencies, **kwargs)
    elif loss_type == 'consistent':
        return ConsistentFrequencyNormalizedCWRM(objective, num_classes, class_frequencies, **kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}. Use 'standard' or 'consistent'.")


def compute_class_frequencies_from_dataset(dataset, num_classes: int) -> torch.Tensor:
    """
    Compute class frequencies from a dataset.
    
    Args:
        dataset: PyTorch dataset with targets/labels attribute or iterable
        num_classes: Total number of classes
        
    Returns:
        Tensor of class frequencies [num_classes]
    """
    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    elif hasattr(dataset, 'labels'):
        targets = dataset.labels
    else:
        # Fallback: iterate through dataset
        targets = []
        for _, label in dataset:
            targets.append(label)
    
    # Count occurrences of each class
    if isinstance(targets, torch.Tensor):
        targets = targets.numpy()
    
    counter = Counter(targets)
    class_counts = [counter.get(i, 0) for i in range(num_classes)]
    
    return torch.tensor(class_counts, dtype=torch.float32)


# Example usage and testing function
def demonstrate_frequency_normalization():
    """Demonstrate the frequency normalization approaches."""
    # Example: CIFAR-10 with long-tail distribution
    num_classes = 10
    # Simulate imbalanced dataset (exponential decay)
    class_frequencies = [5000, 2500, 1250, 625, 312, 156, 78, 39, 19, 10]
    
    print("Class Frequencies:", class_frequencies)
    
    # Test different normalization strategies
    strategies = ['inverse_sqrt', 'inverse', 'balanced', 'effective_numbers', 'log_balanced', 'none']
    
    objective = nn.CrossEntropyLoss(reduction='none')
    
    for strategy in strategies:
        cwrm = FrequencyNormalizedCWRM(
            objective=objective,
            num_classes=num_classes,
            class_frequencies=class_frequencies,
            normalization_strategy=strategy
        )
        
        stats = cwrm.get_weight_stats()
        print(f"\nStrategy: {strategy}")
        print(f"Weight ratio (max/min): {stats['weight_ratio']:.2f}")
        print(f"Weights: {[f'{w:.3f}' for w in stats['weights']]}")


if __name__ == "__main__":
    demonstrate_frequency_normalization()
