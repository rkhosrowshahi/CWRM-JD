# Smooth Tchebycheff Scalarization (STCH) Implementation

## Overview

This document describes the implementation of the Smooth Tchebycheff Scalarization (STCH) method for multi-objective optimization in the TorchJD framework. STCH was proposed in "Smooth Tchebycheff Scalarization for Multi-Objective Optimization (ICML 2024)" and provides an effective way to balance multiple objectives during training.

## Implementation Details

### Files Created

1. **`src/jd/stch.py`** - Main implementation containing:
   - `STCH` class: TorchJD-compatible aggregator for gradient aggregation
   - `STCHLossAggregator` class: Direct loss aggregation (closer to original LibMTL implementation)

2. **`src/jd/__init__.py`** - Updated to export STCH classes

3. **`train.py`** - Updated to support STCH aggregator with proper epoch tracking

## Usage

### Basic Usage with TorchJD

```python
from src.jd import STCH
from torchjd import backward

# Create STCH aggregator
aggregator = STCH(mu=1.0, warmup_epochs=4)

# In training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        # ... forward pass ...
        
        # Set epoch and losses for STCH
        aggregator.set_epoch(epoch)
        aggregator.set_losses(losses)
        
        # Aggregate gradients and backward
        backward(losses, aggregator=aggregator)
        
        optimizer.step()
```

### Command Line Usage

```bash
# Train with STCH aggregator
python train.py --agg stch --epochs 50 --dataset cifar10
```

### Direct Loss Aggregation

```python
from src.jd import STCHLossAggregator

# Create loss aggregator
loss_aggregator = STCHLossAggregator(mu=1.0, warmup_epochs=4)

# In training loop
for epoch in range(num_epochs):
    loss_aggregator.set_epoch(epoch)
    
    for batch in dataloader:
        # ... forward pass to get individual losses ...
        
        # Compute scalarized loss
        scalarized_loss = loss_aggregator(losses)
        scalarized_loss.backward()
        
        optimizer.step()
```

## Algorithm Details

### Three Phases of Training

1. **Warmup Phase (epochs < warmup_epochs)**:
   - Uses uniform weighting with log-sum approach
   - Formula: `loss = Σ log(loss_i + ε)`
   - Accumulates loss statistics for nadir vector estimation

2. **Transition Phase (epoch == warmup_epochs)**:
   - Continues uniform weighting
   - Finalizes nadir vector computation from accumulated losses
   - Formula: `nadir_vector = average_loss / average_loss_count`

3. **Main STCH Phase (epochs > warmup_epochs)**:
   - Uses smooth Tchebycheff scalarization
   - Normalizes losses by nadir vector
   - Applies exponential smoothing for numerical stability
   - Formula: `loss = μ * log(Σ exp((log(loss_i/nadir_i) - max_term)/μ)) * n_tasks`

### Key Parameters

- **`mu`** (float, default=1.0): Smoothing parameter
  - Lower values → sharper scalarization (more like max operation)
  - Higher values → smoother scalarization (more like sum operation)
  
- **`warmup_epochs`** (int, default=10): Number of warmup epochs
  - Allows loss statistics to stabilize before applying STCH
  - Should be tuned based on dataset and problem complexity
  
- **`eps`** (float, default=1e-20): Small value for numerical stability
  - Prevents log(0) issues
  - Should be small enough to not affect optimization

## Integration with Existing Framework

### Automatic Integration

The implementation automatically integrates with the existing training framework:

1. **Epoch Tracking**: Uses `set_epoch()` method called from training loop
2. **Loss Information**: Uses `set_losses()` method to provide current batch losses
3. **State Management**: Maintains internal state for nadir vector and warmup tracking
4. **Fallback Behavior**: Falls back to uniform weighting if loss information not provided

### Progressive Sampling Compatibility

STCH works seamlessly with all progressive sampling strategies:

#### Supported Samplers
- **`ProgressiveClassSampler`**: Fixed milestones (e.g., [50, 100])
- **`AdaptiveProgressiveClassSampler`**: Adaptive stages with computed milestones
- **`AdaptiveProgressiveGroupingClassSampler`**: Grouping strategy with auto-computed milestones

#### Implementation
```python
# All progressive samplers now have milestones attribute
if args.agg == 'stch' and epoch in sampler.milestones:
    # Recreate STCH with state preservation
    old_aggregator = current_aggregator
    current_aggregator = STCH(mu=1.0, warmup_epochs=adaptive_warmup)
    
    # Transfer learned nadir vector and extend for new classes
    if old_aggregator.nadir_vector is not None:
        extended_nadir = extend_nadir_vector(old_nadir, new_classes)
        current_aggregator.nadir_vector = extended_nadir
```

#### Adaptive Milestones
For adaptive samplers (`AdaptiveProgressiveGroupingClassSampler`), milestones are automatically computed from the adaptive progression plan:

```python
# Milestones extracted from adaptive stages
self.milestones = [stage['start_epoch'] for stage in self.adaptive_stages if stage['start_epoch'] > 0]
```

## Numerical Stability

The implementation includes several numerical stability features:

1. **Max Term Subtraction**: Subtracts maximum term before exponentiation to prevent overflow
2. **Epsilon Regularization**: Adds small epsilon to prevent log(0)
3. **Device/Dtype Consistency**: Ensures weights match gradient matrix device and dtype
4. **Finite Checks**: Implementation tested with extreme loss values

## Comparison with Original LibMTL Implementation

### Similarities
- Same mathematical formulation of smooth Tchebycheff scalarization
- Three-phase training approach (warmup → transition → main)
- Nadir vector estimation from accumulated losses
- Numerical stability through max-term subtraction

### Differences
- **Framework Integration**: Adapted for TorchJD's Aggregator interface
- **Gradient-based**: Works with gradient aggregation rather than direct loss scalarization
- **State Management**: More explicit epoch and loss tracking
- **Flexibility**: Provides both gradient aggregator and loss aggregator variants

## Performance Considerations

### Memory Usage
- Minimal additional memory overhead
- Stores only nadir vector and running averages during warmup
- No large matrix operations or storage

### Computational Complexity
- O(n) where n is number of objectives/tasks
- Efficient exponential operations with max-term normalization
- Comparable to other gradient aggregation methods

### Recommended Settings
- **Small datasets (CIFAR-10/100)**: `mu=1.0, warmup_epochs=4`
- **Large datasets (ImageNet)**: `mu=0.5, warmup_epochs=10`
- **Many objectives (>50 classes)**: `mu=2.0, warmup_epochs=5`

## Troubleshooting

### Common Issues

1. **NaN/Inf values**: Check epsilon value and loss magnitudes
2. **Poor convergence**: Try adjusting mu parameter or warmup epochs
3. **Memory issues**: Ensure proper device placement and dtype consistency

### Debug Information

The implementation prints nadir vector initialization:
```
STCH: Initialized nadir vector: tensor([1.2345, 0.9876, ...])
```

Use this to verify that warmup phase completed successfully and nadir vector is reasonable.

## Future Extensions

Potential improvements for future versions:

1. **Adaptive Mu**: Automatically adjust smoothing parameter during training
2. **Online Nadir Update**: Continuously update nadir vector instead of fixing after warmup
3. **Weighted Objectives**: Support for importance weighting of different objectives
4. **Constraint Handling**: Integration with constrained optimization methods
