from typing import Literal, Optional

import torch
from torch import Tensor

from torchjd.aggregation._aggregator_bases import GramianWeightedAggregator
from torchjd.aggregation._weighting_bases import PSDMatrix, Weighting
from torchjd.aggregation._utils.gramian import regularize
from torchjd.aggregation._utils.non_differentiable import raise_non_differentiable_error


class STCH(GramianWeightedAggregator):
    """
    Smooth Tchebychev Scalarization (STCH) aggregator for multi-objective optimization.
    
    STCH is a smooth approximation of the Tchebychev scalarization method that provides
    a differentiable way to optimize the worst-case objective while maintaining smoothness.
    
    The algorithm minimizes the maximum objective value using a smooth approximation:
    max_i(L_i) ≈ log(sum_i(exp(α * L_i))) / α
    
    where α is a smoothing parameter that controls the approximation quality.
    Higher α values provide better approximation but may cause numerical instability.
    
    :param alpha: Smoothing parameter for the softmax approximation (higher = better approximation)
    :param reg_eps: Regularization epsilon for numerical stability
    :param normalize_weights: Whether to normalize the computed weights
    :param use_adaptive_alpha: Whether to adaptively adjust alpha based on gradient magnitudes
    :param min_alpha: Minimum alpha value when using adaptive adjustment
    :param max_alpha: Maximum alpha value when using adaptive adjustment
    :param verbose: Whether to print debug information
    """
    
    def __init__(self, 
                 alpha: float = 10.0,
                 reg_eps: float = 1e-6,
                 normalize_weights: bool = True,
                 use_adaptive_alpha: bool = False,
                 min_alpha: float = 1.0,
                 max_alpha: float = 100.0,
                 verbose: bool = False):
        """
        Initialize the STCH aggregator.
        
        Args:
            alpha: Smoothing parameter for softmax approximation
            reg_eps: Regularization epsilon for numerical stability
            normalize_weights: Whether to normalize computed weights
            use_adaptive_alpha: Whether to adaptively adjust alpha
            min_alpha: Minimum alpha value for adaptive adjustment
            max_alpha: Maximum alpha value for adaptive adjustment
            verbose: Whether to print debug information
        """
        self.alpha = alpha
        self.reg_eps = reg_eps
        self.normalize_weights = normalize_weights
        self.use_adaptive_alpha = use_adaptive_alpha
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.verbose = verbose
        
        # Track adaptive alpha adjustments
        self.current_alpha = alpha
        self.alpha_adjustment_count = 0
        
        # Initialize the STCH weighting wrapper
        super().__init__(
            _STCHWeighting(
                alpha=alpha,
                reg_eps=reg_eps,
                normalize_weights=normalize_weights,
                use_adaptive_alpha=use_adaptive_alpha,
                min_alpha=min_alpha,
                max_alpha=max_alpha,
                verbose=verbose
            )
        )
        
        # This prevents running into a RuntimeError due to modifying stored tensors in place.
        self.register_full_backward_pre_hook(raise_non_differentiable_error)
    
    def get_current_alpha(self) -> float:
        """Get the current alpha value (useful when using adaptive alpha)."""
        return self.current_alpha
    
    def reset_alpha(self):
        """Reset alpha to the initial value."""
        self.current_alpha = self.alpha
        self.alpha_adjustment_count = 0


class _STCHWeighting(Weighting[PSDMatrix]):
    """
    Wrapper that implements STCH weighting functionality.
    
    :param alpha: Smoothing parameter for softmax approximation
    :param reg_eps: Regularization epsilon for numerical stability
    :param normalize_weights: Whether to normalize computed weights
    :param use_adaptive_alpha: Whether to adaptively adjust alpha
    :param min_alpha: Minimum alpha value for adaptive adjustment
    :param max_alpha: Maximum alpha value for adaptive adjustment
    :param verbose: Whether to print debug information
    """
    
    def __init__(self,
                 alpha: float,
                 reg_eps: float,
                 normalize_weights: bool,
                 use_adaptive_alpha: bool,
                 min_alpha: float,
                 max_alpha: float,
                 verbose: bool):
        super().__init__()
        self.alpha = alpha
        self.reg_eps = reg_eps
        self.normalize_weights = normalize_weights
        self.use_adaptive_alpha = use_adaptive_alpha
        self.min_alpha = min_alpha
        self.max_alpha = max_alpha
        self.verbose = verbose
        
        # Current alpha for adaptive adjustment
        self.current_alpha = alpha
    
    def forward(self, gramian: Tensor) -> Tensor:
        """
        Forward pass implementing STCH weighting algorithm.
        
        Args:
            gramian: Gramian matrix of shape [n_tasks, n_tasks]
            
        Returns:
            Weight vector of shape [n_tasks]
        """
        # Input validation
        if not torch.isfinite(gramian).all():
            raise ValueError("Gramian contains non-finite values")
        
        # Get the number of tasks
        n_tasks = gramian.shape[0]
        
        if n_tasks == 0:
            return torch.empty(0, device=gramian.device, dtype=gramian.dtype)
        if n_tasks == 1:
            return torch.ones(1, device=gramian.device, dtype=gramian.dtype)
        
        # Regularize the gramian for numerical stability
        gramian_reg = regularize(gramian, self.reg_eps)
        
        # Compute task-wise losses (diagonal elements of gramian)
        task_losses = torch.diag(gramian_reg)
        
        # Apply adaptive alpha adjustment if enabled
        if self.use_adaptive_alpha:
            self.current_alpha = self._adjust_alpha(task_losses)
        
        # Compute STCH weights using smooth approximation
        weights = self._compute_stch_weights(task_losses)
        
        # Ensure weights sum to 1
        weight_sum = weights.sum()
        if abs(weight_sum - 1.0) > 1e-6:
            weights = weights / weight_sum
        
        if self.verbose:
            print(f"STCH: alpha={self.current_alpha:.3f}, "
                  f"max_loss={task_losses.max().item():.6f}, "
                  f"weights={weights.detach().cpu().numpy()}")
            print(f"STCH: weight_sum={weights.sum().item():.6f}")
        
        return weights
    
    def _compute_stch_weights(self, task_losses: Tensor) -> Tensor:
        """
        Compute STCH weights using smooth approximation.
        
        Args:
            task_losses: Task-wise losses of shape [n_tasks]
            
        Returns:
            STCH weights of shape [n_tasks]
        """
        # Scale losses by alpha for numerical stability
        scaled_losses = self.current_alpha * task_losses
        
        # Apply softmax approximation: exp(α * L_i) / sum_j(exp(α * L_j))
        # This approximates the argmax operation smoothly
        exp_losses = torch.exp(scaled_losses - scaled_losses.max())  # Subtract max for numerical stability
        sum_exp_losses = exp_losses.sum()
        
        # Compute weights as normalized exponential - ensure they sum to 1
        weights = exp_losses / sum_exp_losses
        
        return weights
    
    def _adjust_alpha(self, task_losses: Tensor) -> float:
        """
        Adaptively adjust alpha based on gradient magnitudes.
        
        Args:
            task_losses: Task-wise losses
            
        Returns:
            Adjusted alpha value
        """
        # Compute loss statistics
        loss_range = task_losses.max() - task_losses.min()
        loss_std = task_losses.std()
        
        # Adjust alpha based on loss variability
        if loss_range > 0:
            # Higher variability -> higher alpha for better approximation
            target_alpha = min(self.max_alpha, self.alpha * (1.0 + loss_std / loss_range))
        else:
            # Low variability -> lower alpha for stability
            target_alpha = max(self.min_alpha, self.alpha * 0.5)
        
        # Smooth transition
        adjusted_alpha = 0.9 * self.current_alpha + 0.1 * target_alpha
        adjusted_alpha = max(self.min_alpha, min(self.max_alpha, adjusted_alpha))
        
        if self.verbose and abs(adjusted_alpha - self.current_alpha) > 0.1:
            print(f"STCH: Adjusting alpha from {self.current_alpha:.3f} to {adjusted_alpha:.3f}")
        
        return adjusted_alpha

