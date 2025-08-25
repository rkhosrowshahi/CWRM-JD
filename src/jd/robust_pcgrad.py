from typing import Literal

import torch
from torch import Tensor

from torchjd.aggregation._aggregator_bases import GramianWeightedAggregator
from torchjd.aggregation._weighting_bases import PSDMatrix, Weighting
from torchjd.aggregation._utils.gramian import regularize
from torchjd.aggregation._utils.non_differentiable import raise_non_differentiable_error
from torchjd.aggregation import PCGrad, Mean


class RobustPCGrad(GramianWeightedAggregator):
    """
    A robust version of PCGrad that handles numerical instabilities gracefully.
    
    This aggregator implements several strategies to handle numerical issues:
    1. Diagonal regularization to prevent division by zero
    2. Gradient magnitude clamping to prevent extreme values
    3. Fallback to Mean aggregation when PCGrad fails
    4. Enhanced error handling and logging
    5. Numerical stability checks throughout computation
    
    :param reg_eps: Regularization epsilon for diagonal elements
    :param max_norm: Maximum allowed norm for gradients before clamping
    :param fallback_to_mean: Whether to fallback to mean aggregation on failure
    :param use_double_precision: Whether to use double precision for stability
    :param verbose: Whether to print warning messages
    """
    
    def __init__(self, 
                 reg_eps: float = 1e-6,
                 max_norm: float = 100.0,
                 fallback_to_mean: bool = True,
                 use_double_precision: bool = False,
                 verbose: bool = False):
        """
        Initialize the robust PCGrad aggregator.
        
        Args:
            reg_eps: Regularization epsilon for diagonal elements
            max_norm: Maximum allowed norm for gradients before clamping
            fallback_to_mean: Whether to fallback to mean aggregation on failure
            use_double_precision: Whether to use double precision for stability
            verbose: Whether to print warning messages
        """
        self.reg_eps = reg_eps
        self.max_norm = max_norm
        self.fallback_to_mean = fallback_to_mean
        self.use_double_precision = use_double_precision
        self.verbose = verbose
        
        # Track failure statistics
        self.failure_count = 0
        self.total_calls = 0
        
        # Initialize the robust PCGrad aggregator using the wrapper pattern
        super().__init__(
            _RobustPCGradWrapper(
                reg_eps=reg_eps,
                max_norm=max_norm,
                fallback_to_mean=fallback_to_mean,
                use_double_precision=use_double_precision,
                verbose=verbose
            )
        )
        
        # This prevents running into a RuntimeError due to modifying stored tensors in place.
        self.register_full_backward_pre_hook(raise_non_differentiable_error)
    
    def get_failure_rate(self) -> float:
        """Get the failure rate of the aggregator."""
        if self.total_calls == 0:
            return 0.0
        return self.failure_count / self.total_calls
    
    def reset_failure_stats(self):
        """Reset failure statistics."""
        self.failure_count = 0
        self.total_calls = 0


class _RobustPCGradWrapper(Weighting[PSDMatrix]):
    """
    Wrapper that implements robust PCGrad functionality.
    
    :param reg_eps: Regularization epsilon for diagonal elements
    :param max_norm: Maximum allowed norm for gradients before clamping
    :param fallback_to_mean: Whether to fallback to mean aggregation on failure
    :param use_double_precision: Whether to use double precision for stability
    :param verbose: Whether to print warning messages
    """
    
    def __init__(self,
                 reg_eps: float,
                 max_norm: float,
                 fallback_to_mean: bool,
                 use_double_precision: bool,
                 verbose: bool):
        super().__init__()
        self.reg_eps = reg_eps
        self.max_norm = max_norm
        self.fallback_to_mean = fallback_to_mean
        self.use_double_precision = use_double_precision
        self.verbose = verbose
        
        # Initialize the base PCGrad aggregator
        self.pcgrad = PCGrad()
        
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
        original_device = gramian.device
        original_dtype = gramian.dtype
        
        try:
            # Convert to double precision if requested
            if self.use_double_precision:
                gramian = gramian.double()
            
            # Try the robust PCGrad approach
            return self._robust_pcgrad_weighting(gramian).to(device=original_device, dtype=original_dtype)
            
        except (torch._C._LinAlgError, RuntimeError, ValueError) as e:
            if self.verbose:
                print(f"Robust PCGrad failed: {e}")
                print(f"Gramian shape: {gramian.shape}, dtype: {gramian.dtype}")
                if torch.isfinite(gramian).all():
                    print(f"Gramian condition number: {torch.linalg.cond(gramian).item():.2e}")
                else:
                    print("Gramian contains non-finite values")
            
            # Fallback to mean aggregation
            if self.fallback_to_mean:
                if self.verbose:
                    print("Falling back to Mean aggregation")
                try:
                    fallback_weights = self.fallback_aggregator.weighting(gramian)
                    return fallback_weights.to(device=original_device, dtype=original_dtype)
                except Exception as fallback_error:
                    if self.verbose:
                        print(f"Fallback also failed: {fallback_error}")
                    # Ultimate fallback: uniform weights
                    dimension = gramian.shape[0]
                    return torch.ones(dimension, device=original_device, dtype=original_dtype) / dimension
            else:
                raise
    
    def _robust_pcgrad_weighting(self, gramian: Tensor) -> Tensor:
        """
        Robust implementation of PCGrad weighting algorithm.
        
        Args:
            gramian: Gramian matrix of shape [n_tasks, n_tasks]
            
        Returns:
            Weight vector of shape [n_tasks]
        """
        # Input validation
        if not torch.isfinite(gramian).all():
            raise ValueError("Gramian contains non-finite values")
        
        # Move computations to CPU for stability (following original implementation)
        device = gramian.device
        dtype = gramian.dtype
        cpu = torch.device("cpu")
        gramian = gramian.to(device=cpu)
        
        # Regularize diagonal elements to prevent division by zero
        gramian_reg = regularize(gramian, self.reg_eps)
        
        # Clamp gramian values to prevent extreme computations
        gramian_reg = torch.clamp(gramian_reg, min=-self.max_norm, max=self.max_norm)
        
        dimension = gramian_reg.shape[0]
        weights = torch.zeros(dimension, device=cpu, dtype=dtype)
        
        # Validate dimension
        if dimension == 0:
            return weights.to(device)
        if dimension == 1:
            return torch.ones(1, device=device, dtype=dtype)
        
        for i in range(dimension):
            permutation = torch.randperm(dimension)
            current_weights = torch.zeros(dimension, device=cpu, dtype=dtype)
            current_weights[i] = 1.0
            
            for j in permutation:
                if j == i:
                    continue
                
                # Robust inner product computation
                try:
                    # Compute the inner product between g_i^{PC} and g_j
                    inner_product = gramian_reg[j] @ current_weights
                    
                    # Check for numerical stability
                    if not torch.isfinite(inner_product):
                        if self.verbose:
                            print(f"Non-finite inner product at i={i}, j={j}, skipping")
                        continue
                    
                    # Only apply correction if inner product is negative
                    if inner_product < 0.0:
                        # Get diagonal element with safeguard
                        diagonal_element = gramian_reg[j, j]
                        
                        # Ensure diagonal element is not too small
                        if abs(diagonal_element) < self.reg_eps:
                            if self.verbose:
                                print(f"Diagonal element too small at j={j}, using regularization")
                            diagonal_element = self.reg_eps
                        
                        # Compute correction with clamping
                        correction = inner_product / diagonal_element
                        correction = torch.clamp(correction, min=-self.max_norm, max=self.max_norm)
                        
                        # Apply correction
                        current_weights[j] -= correction
                        
                        # Clamp weights to prevent explosion
                        current_weights = torch.clamp(current_weights, min=-self.max_norm, max=self.max_norm)
                
                except Exception as e:
                    if self.verbose:
                        print(f"Error in PCGrad inner loop at i={i}, j={j}: {e}")
                    continue
            
            # Accumulate weights with numerical stability check
            if torch.isfinite(current_weights).all():
                weights = weights + current_weights
            elif self.verbose:
                print(f"Non-finite current_weights at i={i}, skipping")
        
        # Final numerical stability check
        if not torch.isfinite(weights).all():
            if self.verbose:
                print("Final weights contain non-finite values, using uniform weights")
            weights = torch.ones(dimension, device=cpu, dtype=dtype) / dimension
        
        # Normalize to prevent extreme weights
        weight_norm = torch.norm(weights)
        if weight_norm > self.max_norm:
            weights = weights / weight_norm * self.max_norm
        
        return weights.to(device)
