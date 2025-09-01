#!/usr/bin/env python3
"""
Example script demonstrating the Smooth Tchebychev Scalarization (STCH) algorithm.

This script shows how to use the STCH aggregator for multi-objective optimization
in the context of class-imbalanced learning and multi-task learning scenarios.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

# Add src to path for imports
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from jd import STCH, RobustSTCH
from torchjd import backward


def create_synthetic_losses(n_tasks: int, n_samples: int, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create synthetic task losses and gradients for demonstration.
    
    Args:
        n_tasks: Number of tasks/objectives
        n_samples: Number of samples
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (losses, gradients) where losses shape is [n_samples, n_tasks]
        and gradients shape is [n_samples, n_tasks, feature_dim]
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create synthetic losses with different scales and correlations
    base_losses = torch.randn(n_samples, n_tasks) * 0.5 + 1.0
    
    # Add some correlation between tasks
    correlation_matrix = torch.eye(n_tasks) * 0.8 + torch.ones(n_tasks, n_tasks) * 0.2
    correlation_matrix = correlation_matrix / correlation_matrix.sum(dim=1, keepdim=True)
    
    # Apply correlation
    correlated_losses = base_losses @ correlation_matrix.T
    
    # Add task-specific scaling
    task_scales = torch.tensor([1.0, 2.0, 0.5, 1.5, 0.8])[:n_tasks]
    scaled_losses = correlated_losses * task_scales.unsqueeze(0)
    
    # Create synthetic gradients (simplified)
    feature_dim = 10
    gradients = torch.randn(n_samples, n_tasks, feature_dim) * 0.1
    
    return scaled_losses, gradients


def compute_gramian_matrix(gradients: torch.Tensor) -> torch.Tensor:
    """
    Compute the Gramian matrix from gradients.
    
    Args:
        gradients: Gradient tensor of shape [n_samples, n_tasks, feature_dim]
        
    Returns:
        Gramian matrix of shape [n_tasks, n_tasks]
    """
    n_samples, n_tasks, feature_dim = gradients.shape
    
    # Compute Gramian matrix: G_ij = sum_k (g_i^k)^T g_j^k
    gramian = torch.zeros(n_tasks, n_tasks, device=gradients.device, dtype=gradients.dtype)
    
    for i in range(n_tasks):
        for j in range(n_tasks):
            # Compute inner product between gradients of tasks i and j
            inner_products = torch.sum(gradients[:, i, :] * gradients[:, j, :], dim=1)
            gramian[i, j] = torch.sum(inner_products)
    
    return gramian


def compare_aggregators(gramian: torch.Tensor, losses: torch.Tensor) -> dict:
    """
    Compare different STCH configurations and other aggregators.
    
    Args:
        gramian: Gramian matrix
        losses: Task losses
        
    Returns:
        Dictionary with comparison results
    """
    results = {}
    
    # Test different STCH configurations
    stch_configs = [
        ('STCH (α=5)', STCH(alpha=5.0, verbose=False)),
        ('STCH (α=10)', STCH(alpha=10.0, verbose=False)),
        ('STCH (α=20)', STCH(alpha=20.0, verbose=False)),
        ('STCH Adaptive', STCH(alpha=10.0, use_adaptive_alpha=True, verbose=False)),
        ('RobustSTCH', RobustSTCH(alpha=10.0, verbose=False)),
        ('RobustSTCH Adaptive', RobustSTCH(alpha=10.0, use_adaptive_alpha=True, verbose=False)),
    ]
    
    for name, aggregator in stch_configs:
        try:
            # Compute weights
            weights = aggregator(gramian)
            
            # Compute weighted loss
            weighted_loss = torch.sum(weights * losses.mean(dim=0))
            
            # Compute max loss (what STCH aims to minimize)
            max_loss = losses.max().item()
            
            results[name] = {
                'weights': weights.detach().cpu().numpy(),
                'weighted_loss': weighted_loss.item(),
                'max_loss': max_loss,
                'weight_entropy': -torch.sum(weights * torch.log(weights + 1e-8)).item(),
                'success': True
            }
            
            # Get current alpha if available
            if hasattr(aggregator, 'get_current_alpha'):
                results[name]['current_alpha'] = aggregator.get_current_alpha()
                
        except Exception as e:
            results[name] = {
                'weights': None,
                'weighted_loss': float('nan'),
                'max_loss': losses.max().item(),
                'weight_entropy': float('nan'),
                'success': False,
                'error': str(e)
            }
    
    return results


def plot_comparison(results: dict, save_path: str = None):
    """
    Plot comparison of different STCH configurations.
    
    Args:
        results: Results dictionary from compare_aggregators
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('STCH Algorithm Comparison', fontsize=16)
    
    # Extract data for plotting
    names = list(results.keys())
    weighted_losses = [results[name]['weighted_loss'] for name in names]
    max_losses = [results[name]['max_loss'] for name in names]
    entropies = [results[name]['weight_entropy'] for name in names]
    successes = [results[name]['success'] for name in names]
    
    # Plot 1: Weighted Loss vs Max Loss
    ax1 = axes[0, 0]
    colors = ['green' if s else 'red' for s in successes]
    ax1.scatter(max_losses, weighted_losses, c=colors, s=100, alpha=0.7)
    ax1.set_xlabel('Max Loss')
    ax1.set_ylabel('Weighted Loss')
    ax1.set_title('STCH Performance: Weighted vs Max Loss')
    ax1.grid(True, alpha=0.3)
    
    # Add diagonal line (ideal case)
    min_val = min(min(weighted_losses), min(max_losses))
    max_val = max(max(weighted_losses), max(max_losses))
    ax1.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Ideal (y=x)')
    ax1.legend()
    
    # Plot 2: Weight Distribution
    ax2 = axes[0, 1]
    successful_results = {k: v for k, v in results.items() if v['success']}
    if successful_results:
        weight_data = np.array([v['weights'] for v in successful_results.values()])
        im = ax2.imshow(weight_data, cmap='viridis', aspect='auto')
        ax2.set_xlabel('Task Index')
        ax2.set_ylabel('Configuration')
        ax2.set_title('Weight Distribution Across Tasks')
        ax2.set_yticks(range(len(successful_results)))
        ax2.set_yticklabels(list(successful_results.keys()))
        plt.colorbar(im, ax=ax2, label='Weight Value')
    
    # Plot 3: Weight Entropy (diversity)
    ax3 = axes[1, 0]
    valid_entropies = [e for e, s in zip(entropies, successes) if s and not np.isnan(e)]
    valid_names = [n for n, s in zip(names, successes) if s]
    
    if valid_entropies:
        bars = ax3.bar(range(len(valid_entropies)), valid_entropies, color='skyblue', alpha=0.7)
        ax3.set_xlabel('Configuration')
        ax3.set_ylabel('Weight Entropy')
        ax3.set_title('Weight Distribution Diversity')
        ax3.set_xticks(range(len(valid_names)))
        ax3.set_xticklabels(valid_names, rotation=45, ha='right')
        ax3.grid(True, alpha=0.3)
    
    # Plot 4: Success Rate and Alpha Values
    ax4 = axes[1, 1]
    success_rate = np.mean(successes) * 100
    ax4.bar(['Success Rate'], [success_rate], color='lightgreen', alpha=0.7)
    ax4.set_ylabel('Success Rate (%)')
    ax4.set_title(f'Overall Success Rate: {success_rate:.1f}%')
    ax4.set_ylim(0, 100)
    
    # Add alpha values for successful configurations
    alpha_values = []
    alpha_names = []
    for name, result in results.items():
        if result['success'] and 'current_alpha' in result:
            alpha_values.append(result['current_alpha'])
            alpha_names.append(name)
    
    if alpha_values:
        ax4_twin = ax4.twinx()
        ax4_twin.bar(range(1, len(alpha_values) + 1), alpha_values, 
                     color='orange', alpha=0.7, label='Alpha Values')
        ax4_twin.set_ylabel('Alpha Value')
        ax4_twin.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def demonstrate_stch_usage():
    """
    Demonstrate basic usage of STCH algorithm.
    """
    print("=== STCH Algorithm Demonstration ===\n")
    
    # Create synthetic data
    n_tasks = 5
    n_samples = 100
    print(f"Creating synthetic data: {n_tasks} tasks, {n_samples} samples")
    
    losses, gradients = create_synthetic_losses(n_tasks, n_samples)
    gramian = compute_gramian_matrix(gradients)
    
    print(f"Losses shape: {losses.shape}")
    print(f"Gradients shape: {gradients.shape}")
    print(f"Gramian shape: {gramian.shape}")
    print(f"Task losses: {losses.mean(dim=0).numpy()}")
    print()
    
    # Compare different configurations
    print("Comparing STCH configurations...")
    results = compare_aggregators(gramian, losses)
    
    # Print results
    print("\n=== Results Summary ===")
    for name, result in results.items():
        print(f"\n{name}:")
        if result['success']:
            print(f"  Weights: {result['weights']}")
            print(f"  Weighted Loss: {result['weighted_loss']:.6f}")
            print(f"  Max Loss: {result['max_loss']:.6f}")
            print(f"  Weight Entropy: {result['weight_entropy']:.6f}")
            if 'current_alpha' in result:
                print(f"  Current Alpha: {result['current_alpha']:.3f}")
        else:
            print(f"  Failed: {result.get('error', 'Unknown error')}")
    
    # Plot comparison
    print("\nGenerating comparison plots...")
    plot_comparison(results, save_path='figures/stch_comparison.png')
    
    return results


def demonstrate_robust_stch():
    """
    Demonstrate the robust features of RobustSTCH.
    """
    print("\n=== RobustSTCH Demonstration ===\n")
    
    # Create a problematic gramian matrix (ill-conditioned)
    n_tasks = 3
    torch.manual_seed(123)
    
    # Create an ill-conditioned gramian
    ill_conditioned_gramian = torch.tensor([
        [1e-6, 1e-8, 1e-10],
        [1e-8, 1e-6, 1e-8],
        [1e-10, 1e-8, 1e-6]
    ], dtype=torch.float32)
    
    print("Testing RobustSTCH with ill-conditioned gramian:")
    print(f"Gramian:\n{ill_conditioned_gramian}")
    print(f"Condition number: {torch.linalg.cond(ill_conditioned_gramian):.2e}")
    
    # Test different fallback strategies
    fallback_strategies = ['uniform', 'mean', 'last_valid']
    
    for strategy in fallback_strategies:
        print(f"\nTesting RobustSTCH with fallback strategy: {strategy}")
        
        try:
            robust_stch = RobustSTCH(
                alpha=10.0,
                fallback_strategy=strategy,
                verbose=True
            )
            
            weights = robust_stch(ill_conditioned_gramian)
            print(f"  Success! Weights: {weights.detach().numpy()}")
            print(f"  Failure rate: {robust_stch.get_failure_rate():.2f}")
            
        except Exception as e:
            print(f"  Failed: {e}")


def main():
    """
    Main function to run all demonstrations.
    """
    print("STCH Algorithm Implementation and Demonstration")
    print("=" * 50)
    
    # Basic demonstration
    results = demonstrate_stch_usage()
    
    # Robust features demonstration
    demonstrate_robust_stch()
    
    print("\n" + "=" * 50)
    print("Demonstration completed!")
    print("\nKey Features of STCH:")
    print("1. Smooth approximation of Tchebychev scalarization")
    print("2. Configurable smoothing parameter (alpha)")
    print("3. Adaptive alpha adjustment based on loss variability")
    print("4. Robust version with fallback mechanisms")
    print("5. Integration with torchjd framework")
    
    return results


if __name__ == "__main__":
    main()
