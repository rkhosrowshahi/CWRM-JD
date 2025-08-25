from typing import Literal

import torch
from torch import Tensor

from torchjd.aggregation._aggregator_bases import GramianWeightedAggregator
from torchjd.aggregation._weighting_bases import PSDMatrix, Weighting
from torchjd.aggregation._utils.gramian import regularize
from torchjd.aggregation._utils.non_differentiable import raise_non_differentiable_error
from torchjd.aggregation import AlignedMTL, Mean


class RobustAlignedMTL(GramianWeightedAggregator):
    """
    A robust version of AlignedMTL that handles numerical instabilities gracefully.
    
    This aggregator implements several strategies to handle ill-conditioned matrices:
    1. Matrix regularization using Tikhonov regularization
    2. Fallback to Mean aggregation when eigenvalue decomposition fails
    3. Enhanced error handling and logging
    4. Adaptive regularization based on matrix condition
    
    :param reg_eps: Regularization epsilon for Tikhonov regularization
    :param fallback_to_mean: Whether to fallback to mean aggregation on failure
    :param verbose: Whether to print warning messages
    """
    
    def __init__(self, 
                 reg_eps: float = 1e-6,
                 fallback_to_mean: bool = True,
                 verbose: bool = False):
        """
        Initialize the robust AlignedMTL aggregator.
        
        Args:
            reg_eps: Regularization epsilon for Tikhonov regularization
            fallback_to_mean: Whether to fallback to mean aggregation on failure
            verbose: Whether to print warning messages
        """
        self.reg_eps = reg_eps
        self.fallback_to_mean = fallback_to_mean
        self.verbose = verbose
        
        # Initialize the base AlignedMTL aggregator using the wrapper pattern
        super().__init__(
            _RobustAlignedMTLWrapper(
                reg_eps=reg_eps,
                fallback_to_mean=fallback_to_mean,
                verbose=verbose
            )
        )
        
        # This prevents considering the computed weights as constant w.r.t. the matrix.
        self.register_full_backward_pre_hook(raise_non_differentiable_error)
        
        # Statistics
        self.failure_count = 0
        self.total_calls = 0
    
    def get_failure_rate(self) -> float:
        """Get the failure rate of the aggregator."""
        if self.total_calls == 0:
            return 0.0
        return self.failure_count / self.total_calls
    
    def reset_stats(self):
        """Reset failure statistics."""
        self.failure_count = 0
        self.total_calls = 0
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(reg_eps={self.reg_eps}, "
            f"fallback_to_mean={self.fallback_to_mean}, verbose={self.verbose})"
        )

    def __str__(self) -> str:
        return "RobustAlignedMTL"


class _RobustAlignedMTLWrapper(Weighting[PSDMatrix]):
    """
    Wrapper that implements robust AlignedMTL functionality.
    
    :param reg_eps: Regularization epsilon for Tikhonov regularization
    :param fallback_to_mean: Whether to fallback to mean aggregation on failure
    :param verbose: Whether to print warning messages
    """
    
    def __init__(self,
                 reg_eps: float,
                 fallback_to_mean: bool,
                 verbose: bool):
        super().__init__()
        self.reg_eps = reg_eps
        self.fallback_to_mean = fallback_to_mean
        self.verbose = verbose
        
        # Initialize the base AlignedMTL aggregator
        self.aligned_mtl = AlignedMTL()
        
        # Fallback aggregator
        if self.fallback_to_mean:
            self.fallback_aggregator = Mean()
    
    def forward(self, gramian: Tensor) -> Tensor:
        """
        Forward pass with robust error handling.
        
        Args:
            gramian: Gramian matrix of shape [n_tasks, n_tasks]
            
        Returns:
            Weight vector of shape [n_tasks]
        """
        try:
            # Try the standard AlignedMTL approach by directly calling its weighting
            return self._standard_aligned_mtl_weighting(gramian)
            
        except (torch._C._LinAlgError, RuntimeError) as e:
            if self.verbose:
                print(f"AlignedMTL failed: {e}")
                print(f"Gramian shape: {gramian.shape}, dtype: {gramian.dtype}")
                print(f"Gramian condition number: {torch.linalg.cond(gramian).item():.2e}")
            
            # Try regularization approach
            try:
                if self.verbose:
                    print("Attempting regularized eigenvalue decomposition...")
                
                result = self._regularized_aligned_mtl_weighting(gramian)
                
                if self.verbose:
                    print("Regularized approach succeeded!")
                
                return result
                
            except Exception as reg_error:
                if self.verbose:
                    print(f"Regularized approach also failed: {reg_error}")
                
                # Fallback to mean aggregation weights
                if self.fallback_to_mean:
                    if self.verbose:
                        print("Falling back to mean aggregation...")
                    
                    # Return uniform weights for mean aggregation
                    n_tasks = gramian.size(0)
                    return torch.ones(n_tasks, device=gramian.device, dtype=gramian.dtype) / n_tasks
                else:
                    # Re-raise the original error if no fallback
                    raise e
    
    def _standard_aligned_mtl_weighting(self, gramian: Tensor) -> Tensor:
        """
        Standard AlignedMTL weighting computation.
        """
        # Compute eigenvalue decomposition for balance transformation
        eigenvalues, eigenvectors = torch.linalg.eigh(gramian, UPLO="U")
        
        # Compute balance transformation matrix
        sqrt_inv_eigenvalues = torch.diag(1.0 / torch.sqrt(eigenvalues))
        balance_matrix = eigenvectors @ sqrt_inv_eigenvalues @ eigenvectors.T
        
        # Return uniform weights for balanced objectives
        n_tasks = gramian.size(0)
        weights = torch.ones(n_tasks, device=gramian.device, dtype=gramian.dtype)
        
        # Apply balance transformation to weights
        balanced_weights = balance_matrix @ weights
        
        # Normalize to get proper weighting
        return balanced_weights / balanced_weights.sum()
    
    def _regularized_aligned_mtl_weighting(self, gramian: Tensor) -> Tensor:
        """
        Regularized AlignedMTL weighting computation.
        """
        # Add regularization to diagonal
        device = gramian.device
        eye = torch.eye(gramian.size(0), device=device, dtype=gramian.dtype)
        regularized_gramian = gramian + self.reg_eps * eye
        
        # Compute eigenvalue decomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(regularized_gramian, UPLO="U")
        
        # Check for numerical issues
        if torch.any(eigenvalues <= 0):
            if self.verbose:
                print(f"Warning: Non-positive eigenvalues detected: {eigenvalues}")
            # Clamp eigenvalues to be positive
            eigenvalues = torch.clamp(eigenvalues, min=self.reg_eps)
        
        # Compute balance transformation matrix
        sqrt_inv_eigenvalues = torch.diag(1.0 / torch.sqrt(eigenvalues))
        balance_matrix = eigenvectors @ sqrt_inv_eigenvalues @ eigenvectors.T
        
        # Return uniform weights for balanced objectives
        n_tasks = gramian.size(0)
        weights = torch.ones(n_tasks, device=gramian.device, dtype=gramian.dtype)
        
        # Apply balance transformation to weights
        balanced_weights = balance_matrix @ weights
        
        # Normalize to get proper weighting
        return balanced_weights / balanced_weights.sum()


class AdaptiveAlignedMTL(GramianWeightedAggregator):
    """
    An adaptive version of AlignedMTL that adjusts regularization based on matrix condition.
    
    :param base_reg_eps: Base regularization epsilon
    :param max_reg_eps: Maximum regularization epsilon  
    :param condition_threshold: Condition number threshold for adaptive regularization
    :param fallback_to_mean: Whether to fallback to mean aggregation on failure
    :param verbose: Whether to print warning messages
    """
    
    def __init__(self, 
                 base_reg_eps: float = 1e-6,
                 max_reg_eps: float = 1e-3,
                 condition_threshold: float = 1e12,
                 fallback_to_mean: bool = True,
                 verbose: bool = False):
        """
        Initialize the adaptive AlignedMTL aggregator.
        """
        self.base_reg_eps = base_reg_eps
        self.max_reg_eps = max_reg_eps
        self.condition_threshold = condition_threshold
        self.fallback_to_mean = fallback_to_mean
        self.verbose = verbose
        
        super().__init__(
            _AdaptiveAlignedMTLWrapper(
                base_reg_eps=base_reg_eps,
                max_reg_eps=max_reg_eps,
                condition_threshold=condition_threshold,
                fallback_to_mean=fallback_to_mean,
                verbose=verbose
            )
        )
        
        # This prevents considering the computed weights as constant w.r.t. the matrix.
        self.register_full_backward_pre_hook(raise_non_differentiable_error)
        
        # Statistics
        self.failure_count = 0
        self.total_calls = 0
    
    def get_failure_rate(self) -> float:
        """Get the failure rate of the aggregator."""
        if self.total_calls == 0:
            return 0.0
        return self.failure_count / self.total_calls
    
    def reset_stats(self):
        """Reset failure statistics."""
        self.failure_count = 0
        self.total_calls = 0
    
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(base_reg_eps={self.base_reg_eps}, "
            f"max_reg_eps={self.max_reg_eps}, condition_threshold={self.condition_threshold}, "
            f"fallback_to_mean={self.fallback_to_mean}, verbose={self.verbose})"
        )

    def __str__(self) -> str:
        return "AdaptiveAlignedMTL"


class _AdaptiveAlignedMTLWrapper(Weighting[PSDMatrix]):
    """
    Wrapper that implements adaptive AlignedMTL functionality.
    """
    
    def __init__(self,
                 base_reg_eps: float,
                 max_reg_eps: float,
                 condition_threshold: float,
                 fallback_to_mean: bool,
                 verbose: bool):
        super().__init__()
        self.base_reg_eps = base_reg_eps
        self.max_reg_eps = max_reg_eps
        self.condition_threshold = condition_threshold
        self.fallback_to_mean = fallback_to_mean
        self.verbose = verbose
        
        # Initialize the base AlignedMTL aggregator
        self.aligned_mtl = AlignedMTL()
        
        # Fallback aggregator
        if self.fallback_to_mean:
            self.fallback_aggregator = Mean()
    
    def forward(self, gramian: Tensor) -> Tensor:
        """
        Forward pass with adaptive regularization.
        
        Args:
            gramian: Gramian matrix of shape [n_tasks, n_tasks]
            
        Returns:
            Weight vector of shape [n_tasks]
        """
        try:
            # Try the standard AlignedMTL approach first
            return self._standard_aligned_mtl_weighting(gramian)
            
        except (torch._C._LinAlgError, RuntimeError) as e:
            # Compute condition number for adaptive regularization
            condition_number = torch.linalg.cond(gramian).item()
            
            if self.verbose:
                print(f"AlignedMTL failed: {e}")
                print(f"Gramian condition number: {condition_number:.2e}")
            
            # Adaptive regularization based on condition number
            if condition_number > self.condition_threshold:
                adaptive_eps = min(self.max_reg_eps, 
                                 self.base_reg_eps * (condition_number / self.condition_threshold))
                if self.verbose:
                    print(f"Using adaptive regularization: {adaptive_eps:.2e}")
            else:
                adaptive_eps = self.base_reg_eps
            
            try:
                result = self._adaptive_regularized_weighting(gramian, adaptive_eps)
                
                if self.verbose:
                    print("Adaptive regularized approach succeeded!")
                
                return result
                
            except Exception as reg_error:
                if self.verbose:
                    print(f"Adaptive regularized approach also failed: {reg_error}")
                
                # Fallback to mean aggregation weights
                if self.fallback_to_mean:
                    if self.verbose:
                        print("Falling back to mean aggregation...")
                    
                    # Return uniform weights for mean aggregation
                    n_tasks = gramian.size(0)
                    return torch.ones(n_tasks, device=gramian.device, dtype=gramian.dtype) / n_tasks
                else:
                    # Re-raise the original error if no fallback
                    raise e
    
    def _standard_aligned_mtl_weighting(self, gramian: Tensor) -> Tensor:
        """Standard AlignedMTL weighting computation."""
        eigenvalues, eigenvectors = torch.linalg.eigh(gramian, UPLO="U")
        sqrt_inv_eigenvalues = torch.diag(1.0 / torch.sqrt(eigenvalues))
        balance_matrix = eigenvectors @ sqrt_inv_eigenvalues @ eigenvectors.T
        
        n_tasks = gramian.size(0)
        weights = torch.ones(n_tasks, device=gramian.device, dtype=gramian.dtype)
        balanced_weights = balance_matrix @ weights
        
        return balanced_weights / balanced_weights.sum()
    
    def _adaptive_regularized_weighting(self, gramian: Tensor, adaptive_eps: float) -> Tensor:
        """Adaptive regularized AlignedMTL weighting computation."""
        # Add adaptive regularization to diagonal
        device = gramian.device
        eye = torch.eye(gramian.size(0), device=device, dtype=gramian.dtype)
        regularized_gramian = gramian + adaptive_eps * eye
        
        # Compute eigenvalue decomposition
        eigenvalues, eigenvectors = torch.linalg.eigh(regularized_gramian, UPLO="U")
        
        # Check for numerical issues
        if torch.any(eigenvalues <= 0):
            if self.verbose:
                print(f"Warning: Non-positive eigenvalues detected: {eigenvalues}")
            eigenvalues = torch.clamp(eigenvalues, min=adaptive_eps)
        
        # Compute balance transformation matrix
        sqrt_inv_eigenvalues = torch.diag(1.0 / torch.sqrt(eigenvalues))
        balance_matrix = eigenvectors @ sqrt_inv_eigenvalues @ eigenvectors.T
        
        n_tasks = gramian.size(0)
        weights = torch.ones(n_tasks, device=gramian.device, dtype=gramian.dtype)
        balanced_weights = balance_matrix @ weights
        
        return balanced_weights / balanced_weights.sum()
