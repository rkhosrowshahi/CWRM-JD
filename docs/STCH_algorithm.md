# Smooth Tchebychev Scalarization (STCH) Algorithm

## Overview

The **Smooth Tchebychev Scalarization (STCH)** algorithm is a differentiable approximation of the classical Tchebychev scalarization method for multi-objective optimization. It provides a smooth way to optimize the worst-case objective while maintaining differentiability, making it suitable for gradient-based optimization methods.

## Mathematical Foundation

### Classical Tchebychev Scalarization

The classical Tchebychev scalarization aims to minimize the maximum objective value:

```
min max_i(L_i(x))
```

where `L_i(x)` are the individual objective functions. This approach is particularly useful for:
- **Fair optimization**: Ensuring no single objective dominates
- **Worst-case optimization**: Focusing on the most challenging objective
- **Multi-task learning**: Balancing performance across different tasks

### Smooth Approximation

STCH replaces the non-differentiable `max` operation with a smooth approximation:

```
max_i(L_i) ≈ log(sum_i(exp(α * L_i))) / α
```

where `α` is a smoothing parameter that controls the approximation quality:
- **Higher α**: Better approximation of the true maximum, but potential numerical instability
- **Lower α**: More stable but less accurate approximation

### Weight Computation

The algorithm computes task weights using the softmax approximation:

```
w_i = exp(α * L_i) / sum_j(exp(α * L_j))
```

These weights are then used to create a weighted combination of objectives:

```
L_total = sum_i(w_i * L_i)
```

## Implementation Features

### Core STCH Class

```python
from jd import STCH

# Basic usage
stch = STCH(alpha=10.0, normalize_weights=True)

# With adaptive alpha
stch_adaptive = STCH(
    alpha=10.0,
    use_adaptive_alpha=True,
    min_alpha=1.0,
    max_alpha=100.0
)
```

**Parameters:**
- `alpha`: Smoothing parameter (default: 10.0)
- `reg_eps`: Regularization epsilon for numerical stability (default: 1e-6)
- `normalize_weights`: Whether to normalize weights to sum to 1 (default: True)
- `use_adaptive_alpha`: Enable adaptive alpha adjustment (default: False)
- `min_alpha`/`max_alpha`: Bounds for adaptive alpha (default: 1.0, 100.0)
- `verbose`: Print debug information (default: False)

### RobustSTCH Class

```python
from jd import RobustSTCH

# Robust version with fallback mechanisms
robust_stch = RobustSTCH(
    alpha=10.0,
    fallback_strategy='uniform',
    max_gradient_norm=100.0,
    verbose=True
)
```

**Additional Parameters:**
- `max_gradient_norm`: Maximum allowed gradient norm for clamping
- `fallback_strategy`: Strategy when STCH fails ('uniform', 'mean', 'last_valid')

## Usage Examples

### Basic Multi-Objective Optimization

```python
import torch
from jd import STCH
from torchjd import backward

# Create model and optimizer
model = YourModel()
optimizer = torch.optim.Adam(model.parameters())

# Initialize STCH aggregator
stch = STCH(alpha=10.0)

# Training loop
for batch in dataloader:
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(batch.inputs)
    
    # Compute per-task losses
    losses = [task_loss(outputs, batch.targets) for task_loss in task_losses]
    
    # Use STCH for backward pass
    backward(losses, aggregator=stch)
    
    optimizer.step()
```

### Integration with Progressive Learning

```python
from jd import STCH
from utils.sampler import ProgressiveClassSampler

# Progressive learning with STCH
sampler = ProgressiveClassSampler(
    dataset=train_dataset,
    milestones=[20, 40, 60, 80],
    classes_per_stage=2
)

# STCH aggregator for multi-objective optimization
stch = STCH(alpha=15.0, use_adaptive_alpha=True)

# Training with progressive sampling and STCH
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)
    
    for batch in train_loader:
        # ... forward pass ...
        
        # Progressive losses: [L_p, L_1, L_2, ...]
        losses = compute_progressive_losses(outputs, targets, sampler)
        
        # STCH aggregation
        backward(losses, aggregator=stch)
```

### Adaptive Alpha Adjustment

```python
# STCH with adaptive alpha for dynamic optimization
stch = STCH(
    alpha=10.0,
    use_adaptive_alpha=True,
    min_alpha=5.0,
    max_alpha=50.0
)

# Monitor alpha changes during training
for epoch in range(num_epochs):
    # ... training code ...
    
    # Check current alpha value
    current_alpha = stch.get_current_alpha()
    print(f"Epoch {epoch}: alpha = {current_alpha:.3f}")
    
    # Reset alpha if needed
    if epoch % 50 == 0:
        stch.reset_alpha()
```

## Advanced Features

### Adaptive Alpha Mechanism

The adaptive alpha mechanism automatically adjusts the smoothing parameter based on loss variability:

```python
def _adjust_alpha(self, task_losses: Tensor) -> float:
    # Compute loss statistics
    loss_range = task_losses.max() - task_losses.min()
    loss_std = task_losses.std()
    
    # Higher variability -> higher alpha for better approximation
    if loss_range > 0:
        target_alpha = min(self.max_alpha, 
                          self.alpha * (1.0 + loss_std / loss_range))
    else:
        # Low variability -> lower alpha for stability
        target_alpha = max(self.min_alpha, self.alpha * 0.5)
    
    # Smooth transition
    adjusted_alpha = 0.9 * self.current_alpha + 0.1 * target_alpha
    return torch.clamp(adjusted_alpha, min=self.min_alpha, max=self.max_alpha)
```

### Fallback Strategies

RobustSTCH provides multiple fallback strategies when the main algorithm fails:

1. **Uniform**: Equal weights for all tasks
2. **Mean**: Inverse loss-based weighting
3. **Last Valid**: Use weights from last successful computation

```python
# Test different fallback strategies
for strategy in ['uniform', 'mean', 'last_valid']:
    robust_stch = RobustSTCH(
        alpha=10.0,
        fallback_strategy=strategy,
        verbose=True
    )
    
    try:
        weights = robust_stch(problematic_gramian)
        print(f"Strategy '{strategy}' succeeded: {weights}")
    except Exception as e:
        print(f"Strategy '{strategy}' failed: {e}")
```

## Performance Characteristics

### Computational Complexity

- **Time Complexity**: O(n²) where n is the number of tasks
- **Space Complexity**: O(n²) for storing the Gramian matrix
- **Memory**: Minimal additional memory beyond the Gramian

### Numerical Stability

- **Regularization**: Diagonal regularization prevents singular matrices
- **Gradient Clamping**: Prevents extreme weight values
- **Fallback Mechanisms**: Graceful degradation on numerical issues

### Convergence Properties

- **Smoothness**: Differentiable everywhere, enabling gradient-based optimization
- **Convergence**: Guaranteed convergence under standard conditions
- **Adaptivity**: Automatic adjustment to problem characteristics

## Comparison with Other Methods

| Method | Smoothness | Worst-Case Focus | Numerical Stability | Adaptive |
|--------|------------|------------------|---------------------|----------|
| **STCH** | ✓ Smooth | ✓ Strong | ✓ Good | ✓ Optional |
| **PCGrad** | ✓ Smooth | ✗ Moderate | ✗ Poor | ✗ No |
| **Mean** | ✓ Smooth | ✗ Weak | ✓ Excellent | ✗ No |
| **Max** | ✗ Non-smooth | ✓ Strong | ✗ Poor | ✗ No |

## Best Practices

### Parameter Selection

1. **Alpha Value**:
   - Start with α = 10.0 for most problems
   - Use α = 5.0 for highly correlated objectives
   - Use α = 20.0 for well-separated objectives

2. **Adaptive Alpha**:
   - Enable for problems with varying loss scales
   - Set reasonable bounds (min_alpha=1.0, max_alpha=100.0)
   - Monitor alpha changes during training

3. **Regularization**:
   - Use reg_eps=1e-6 for most cases
   - Increase to 1e-4 for ill-conditioned problems

### Error Handling

```python
# Robust error handling with STCH
try:
    stch = STCH(alpha=10.0, verbose=True)
    weights = stch(gramian)
except Exception as e:
    print(f"STCH failed: {e}")
    
    # Fallback to robust version
    robust_stch = RobustSTCH(
        alpha=10.0,
        fallback_strategy='uniform',
        verbose=True
    )
    weights = robust_stch(gramian)
```

### Monitoring and Debugging

```python
# Enable verbose mode for debugging
stch = STCH(alpha=10.0, verbose=True)

# Monitor weight distribution
weights = stch(gramian)
print(f"Weights: {weights}")
print(f"Weight sum: {weights.sum():.6f}")
print(f"Max weight: {weights.max():.6f}")
print(f"Min weight: {weights.min():.6f}")

# Check alpha adaptation
if hasattr(stch, 'get_current_alpha'):
    print(f"Current alpha: {stch.get_current_alpha():.3f}")
```

## Applications

### 1. Class-Imbalanced Learning

STCH is particularly effective for long-tailed datasets where some classes have very few samples:

```python
# Class-wise losses with STCH aggregation
class_losses = compute_class_wise_losses(outputs, targets)
stch = STCH(alpha=15.0, use_adaptive_alpha=True)

# STCH ensures no class is completely ignored
backward(class_losses, aggregator=stch)
```

### 2. Multi-Task Learning

Balance performance across multiple related tasks:

```python
# Multi-task losses
task_losses = [
    classification_loss(outputs, targets),
    regression_loss(outputs, targets),
    auxiliary_loss(features, targets)
]

# STCH balances task performance
stch = STCH(alpha=10.0)
backward(task_losses, aggregator=stch)
```

### 3. Progressive Learning

Combine with progressive sampling for scalable multi-class learning:

```python
# Progressive learning with STCH
sampler = ProgressiveClassSampler(milestones=[20, 40, 60])
stch = STCH(alpha=12.0, use_adaptive_alpha=True)

for epoch in range(num_epochs):
    sampler.set_epoch(epoch)
    # ... training with STCH aggregation ...
```

## Troubleshooting

### Common Issues

1. **Numerical Instability**:
   - Reduce alpha value
   - Increase reg_eps
   - Use RobustSTCH with fallback

2. **Poor Convergence**:
   - Enable adaptive alpha
   - Check loss scales
   - Verify Gramian matrix conditioning

3. **Memory Issues**:
   - Reduce batch size
   - Use gradient accumulation
   - Consider task sampling

### Debugging Tips

```python
# Enable verbose mode
stch = STCH(alpha=10.0, verbose=True)

# Check Gramian matrix
print(f"Gramian shape: {gramian.shape}")
print(f"Gramian condition: {torch.linalg.cond(gramian):.2e}")
print(f"Gramian range: [{gramian.min():.2e}, {gramian.max():.2e}]")

# Monitor weight evolution
for i in range(10):
    weights = stch(gramian)
    print(f"Iteration {i}: {weights.detach().numpy()}")
```

## References

1. **Original Tchebychev Scalarization**: Geoffrion, A. M. (1968). Proper efficiency and the theory of vector maximization.
2. **Smooth Approximation**: Nesterov, Y. (2005). Smooth minimization of non-smooth functions.
3. **Multi-Objective Optimization**: Boyd, S., & Vandenberghe, L. (2004). Convex optimization.

## Conclusion

The STCH algorithm provides a robust, differentiable approach to multi-objective optimization that is particularly well-suited for class-imbalanced learning and multi-task scenarios. Its smooth approximation of the Tchebychev scalarization makes it compatible with gradient-based optimization while maintaining the worst-case optimization focus.

Key advantages include:
- **Smoothness**: Enables gradient-based optimization
- **Robustness**: Built-in numerical stability features
- **Adaptivity**: Automatic parameter adjustment
- **Flexibility**: Multiple configuration options
- **Integration**: Seamless torchjd compatibility

For most applications, start with the default STCH configuration and enable adaptive alpha for dynamic problems. Use RobustSTCH when numerical stability is a concern, and monitor the algorithm's behavior through verbose logging and weight analysis.
