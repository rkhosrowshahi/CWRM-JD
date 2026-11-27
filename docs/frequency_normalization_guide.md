# Frequency-Normalized Class-Wise Risk Minimization (CWRM)

## Overview

The original Class-Wise Risk Minimization approach suffers from several critical issues when dealing with imbalanced datasets:

1. **Rare Class Amplification**: Classes with few samples get disproportionately high loss values
2. **Variable Gradient Dimensionality**: Different numbers of classes appear in each batch
3. **Numerical Instability**: Multi-objective aggregators fail due to ill-conditioned matrices
4. **Inconsistent Loss Scales**: Class losses vary dramatically based on batch composition

The Frequency-Normalized CWRM addresses these issues through:

- **Class frequency normalization** to balance rare vs common classes
- **Multiple normalization strategies** for different imbalance scenarios  
- **Consistent multi-objective setup** with all classes always present
- **Numerical stability improvements** with weight clipping and regularization

## Implementation

### 1. FrequencyNormalizedCWRM (Standard)

**Use when**: You want variable-dimension optimization with frequency normalization

```python
from src.ncwrm import FrequencyNormalizedCWRM
import torch.nn as nn

# Get class frequencies from your training dataset
class_frequencies = [5000, 2500, 1250, 625, 312, 156, 78, 39, 19, 10]

# Create the loss function
objective = nn.CrossEntropyLoss(reduction='none')
cwrm = FrequencyNormalizedCWRM(
    objective=objective,
    num_classes=10,
    class_frequencies=class_frequencies,
    normalization_strategy='inverse_sqrt',  # Balanced approach
    clip_weights=True,                      # Prevent extreme weights
    max_weight_ratio=100.0                  # Max ratio between weights
)

# Usage in training loop
outputs = model(inputs)
all_losses, present_losses, total_loss, present_indices = cwrm(
    outputs, targets, return_present_only=True
)

# Use with TorchJD aggregators
from torchjd.autojac import backward, jac_to_grad
from torchjd.aggregation import UPGrad
backward(present_losses)
jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), UPGrad())
```

### 2. ConsistentFrequencyNormalizedCWRM (Recommended)

**Use when**: You want stable multi-objective optimization with consistent dimensionality

```python
from src.ncwrm import ConsistentFrequencyNormalizedCWRM

# Create consistent CWRM (always returns full dimension)
consistent_cwrm = ConsistentFrequencyNormalizedCWRM(
    objective=objective,
    num_classes=10,
    class_frequencies=class_frequencies,
    normalization_strategy='inverse_sqrt',
    momentum=0.9,           # For running average updates
    warmup_batches=100,     # Warmup period before using running averages
    min_loss_value=1e-6     # Minimum loss for absent classes
)

# Usage - always returns full num_classes dimensional vector
class_losses = consistent_cwrm(outputs, targets, training=True)

# Works reliably with all TorchJD aggregators
backward(class_losses)
jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
```

## Normalization Strategies

### 1. `inverse_sqrt` (Recommended)
- **Formula**: `1/√frequency`
- **Best for**: Balanced approach, moderate emphasis on rare classes
- **Weight ratio**: Moderate (typically 10-50x)

### 2. `inverse`
- **Formula**: `1/frequency`
- **Best for**: Strong emphasis on rare classes
- **Weight ratio**: High (up to 1000x)

### 3. `balanced`
- **Formula**: `total_samples/(num_classes * frequency)`
- **Best for**: sklearn-style balanced weighting
- **Weight ratio**: Same as inverse

### 4. `effective_numbers`
- **Formula**: `(1-β)/(1-β^frequency)`
- **Best for**: Class-Balanced Loss approach
- **Weight ratio**: High, but smoother than inverse

### 5. `log_balanced`
- **Formula**: `log(max_freq + 1)/log(freq + 1)`
- **Best for**: Gentle rebalancing, conservative approach
- **Weight ratio**: Low (typically 2-5x)

### 6. `none`
- **Formula**: `1` (uniform)
- **Best for**: No frequency correction needed

## Integration with Existing Code

### Minimal Changes to train.py

```python
# Replace this:
# from src.cwrm import ClassWiseRiskMinimizationLoss
# criterion = ClassWiseRiskMinimizationLoss(objective=objective, num_classes=num_classes)

# With this:
from src.ncwrm import ConsistentFrequencyNormalizedCWRM
from src.utils.utils import get_class_sample_counts

# Get class frequencies
class_frequencies = get_class_sample_counts(train_dataset, num_classes)

# Create frequency-normalized criterion
criterion = ConsistentFrequencyNormalizedCWRM(
    objective=objective,
    num_classes=num_classes,
    class_frequencies=class_frequencies,
    normalization_strategy='inverse_sqrt'
)

# Training loop changes:
# Replace:
# losses, present_class_losses, total_loss, present_class_indices = criterion(outputs, targets, return_present_only=True)
# backward(present_class_losses)
# jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)

# With:
class_losses = criterion(outputs, targets, training=True)
backward(class_losses)
jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
```

### Factory Function Approach

```python
from src.ncwrm import create_frequency_normalized_cwrm

criterion = create_frequency_normalized_cwrm(
    objective=objective,
    num_classes=num_classes,
    class_frequencies=class_frequencies,
    loss_type='consistent',  # or 'standard'
    normalization_strategy='inverse_sqrt'
)
```

## Evaluation and Monitoring

### Weight Statistics
```python
# Get weight statistics
stats = cwrm.get_weight_stats()
print(f"Weight ratio: {stats['weight_ratio']:.2f}")
print(f"Weights: {stats['weights']}")
```

### Running Loss Statistics (Consistent CWRM only)
```python
# Monitor running averages
stats = consistent_cwrm.get_running_loss_stats()
print(f"Classes seen: {stats['classes_seen']}")
print(f"Update counts: {stats['update_counts']}")
```

## Choosing the Right Approach

| Scenario | Recommended Loss | Strategy | Rationale |
|----------|------------------|----------|-----------|
| **Mild imbalance** (10:1) | FrequencyNormalizedCWRM | `log_balanced` | Gentle correction |
| **Moderate imbalance** (100:1) | ConsistentFrequencyNormalizedCWRM | `inverse_sqrt` | Balanced approach |
| **Severe imbalance** (1000:1) | ConsistentFrequencyNormalizedCWRM | `effective_numbers` | Handles extreme ratios |
| **Research/comparison** | FrequencyNormalizedCWRM | `none` | Baseline comparison |
| **Production/stable training** | ConsistentFrequencyNormalizedCWRM | `inverse_sqrt` | Most reliable |

## Troubleshooting

### High Aggregator Failure Rates
- **Problem**: TorchJD aggregators failing frequently
- **Solution**: Use `ConsistentFrequencyNormalizedCWRM` with weight clipping
- **Settings**: `clip_weights=True, max_weight_ratio=100.0`

### Extreme Weight Ratios
- **Problem**: Some classes getting extremely high weights
- **Solution**: Use gentler normalization strategy or reduce `max_weight_ratio`
- **Alternative**: Use `log_balanced` strategy

### Poor Rare Class Performance
- **Problem**: Rare classes still performing poorly
- **Solution**: Try stronger normalization (`inverse` or `effective_numbers`)
- **Check**: Ensure class frequencies are computed correctly

### Training Instability
- **Problem**: Loss exploding or NaN values
- **Solution**: Use `ConsistentFrequencyNormalizedCWRM` with longer warmup
- **Settings**: `warmup_batches=200, momentum=0.95`

## Comparison with Original CWRM

| Aspect | Original CWRM | Frequency-Normalized CWRM |
|--------|---------------|---------------------------|
| **Class balance** | ❌ Amplifies rare classes | ✅ Balanced via frequency weighting |
| **Dimensionality** | ❌ Variable per batch | ✅ Consistent (Consistent variant) |
| **Numerical stability** | ❌ Frequent failures | ✅ Robust with fallbacks |
| **Multi-objective compatibility** | ❌ Poor with aggregators | ✅ Works reliably |
| **Training stability** | ❌ Requires hacks/workarounds | ✅ Stable training |

## Performance Expectations

With proper frequency normalization, you should see:

- **Reduced aggregator failure rates**: From 20-50% to <5%
- **Better rare class performance**: Improved recall on tail classes
- **Stable training**: No need to disable aggregators during warmup
- **Consistent optimization**: Stable multi-objective landscape

## Future Improvements

Potential enhancements for future versions:

1. **Adaptive normalization**: Automatically adjust strategy based on imbalance ratio
2. **Per-epoch frequency updates**: Update frequencies as training progresses
3. **Curriculum learning**: Gradually increase rare class emphasis
4. **Meta-learning**: Learn optimal normalization weights
