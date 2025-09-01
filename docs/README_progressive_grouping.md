# ProgressiveGroupingClassWiseCrossEntropy (PGCWRM)

## Overview

The `ProgressiveGroupingClassWiseCrossEntropy` (PGCWRM) is a novel loss function that implements a **progressive grouping strategy** for class-wise cross-entropy loss. Unlike the traditional progressive approach that consolidates all previously trained classes into a single loss term, PGCWRM maintains separate loss groups for each stage of progressive learning.

## Key Concept

### Traditional Progressive Approach
In the original `ProgressiveClassWiseCrossEntropy`, all previously trained classes are consolidated into a single loss term:

```
L_p = mean({0,1,2,3,4,5})  # Single consolidated loss for all previous classes
L_1, L_2, L_3 = individual losses for new classes {6,7,8}
```

### PGCWRM Approach
PGCWRM maintains separate loss groups for each stage:

```
L_p_1 = mean({0,1,2})       # Separate group for first stage
L_p_2 = mean({3,4,5})       # Separate group for second stage  
L_1, L_2, L_3 = individual losses for new classes {6,7,8}
```

## Benefits

1. **Better Optimization Control**: Each group can be optimized independently
2. **Preserved Group Identity**: Classes from different stages maintain their distinct loss terms
3. **Improved Convergence**: Separate optimization of groups can lead to better convergence
4. **Flexible Weighting**: Different groups can be weighted differently if needed

## Implementation

### Criterion: ProgressiveGroupingClassWiseCrossEntropy

```python
from src.cwrm import ProgressiveGroupingClassWiseCrossEntropy

# Base cross-entropy loss
base_loss = nn.CrossEntropyLoss(reduction='none')

# Progressive grouping criterion
criterion = ProgressiveGroupingClassWiseCrossEntropy(
    objective=base_loss,
    num_classes=num_classes
)

# Forward pass returns grouped losses
all_losses, progressive_group_losses, total_loss, progressive_indices = criterion(
    logits, targets, sampler=sampler, return_present_only=True
)
```

### Sampler: AdaptiveProgressiveGroupingClassSampler

```python
from src.utils.sampler import AdaptiveProgressiveGroupingClassSampler

sampler = AdaptiveProgressiveGroupingClassSampler(
    dataset=dataset,
    total_epochs=200,
    min_epochs_per_stage=15,
    max_classes_per_stage=2,
    initial_classes=2
)

# Get class structure
class_structure = sampler.get_class_structure()
print(f"Class groups: {class_structure['class_groups']}")
print(f"Current new classes: {class_structure['current_new_classes']}")
```

## Usage Example

### Complete Training Script

```python
#!/usr/bin/env python3
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.cwrm import ProgressiveGroupingClassWiseCrossEntropy
from src.utils.sampler import AdaptiveProgressiveGroupingClassSampler
from src.dataset.imbalance_cifar import IMBALANCECIFAR10

# Create dataset
dataset = IMBALANCECIFAR10(
    root='./data',
    imb_type='exp',
    imb_factor=100,
    train=True,
    download=True
)

# Create sampler
sampler = AdaptiveProgressiveGroupingClassSampler(
    dataset=dataset,
    total_epochs=200,
    min_epochs_per_stage=15,
    max_classes_per_stage=2,
    initial_classes=2
)

# Create dataloader
dataloader = DataLoader(
    dataset,
    batch_size=128,
    sampler=sampler,
    num_workers=4
)

# Create criterion
base_loss = nn.CrossEntropyLoss(reduction='none')
criterion = ProgressiveGroupingClassWiseCrossEntropy(
    objective=base_loss,
    num_classes=10
)

# Training loop
for epoch in range(200):
    sampler.set_epoch(epoch)
    
    for batch_idx, (data, target) in enumerate(dataloader):
        # Forward pass
        output = model(data)
        
        # Compute progressive grouping losses
        all_losses, progressive_group_losses, total_loss, progressive_indices = criterion(
            output, target, sampler=sampler, return_present_only=True
        )
        
        # Backward pass
        total_loss.backward()
        optimizer.step()
        
        # Print loss breakdown
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}:")
            print(f"  Total loss: {total_loss.item():.4f}")
            print(f"  Group losses: {[f'{l:.4f}' for l in progressive_group_losses]}")
            print(f"  Group indices: {progressive_indices}")
```

## Class Structure Evolution

### Epoch 0-15: Initial Stage
- **Active Classes**: {0, 1}
- **Class Groups**: []
- **Current New**: {0, 1}
- **Loss Structure**: L_1, L_2 (individual losses)

### Epoch 15-30: First Progressive Stage
- **Active Classes**: {0, 1, 2, 3}
- **Class Groups**: [{0, 1}]
- **Current New**: {2, 3}
- **Loss Structure**: L_p_1 (mean of {0,1}), L_1, L_2 (individual losses for {2,3})

### Epoch 30-45: Second Progressive Stage
- **Active Classes**: {0, 1, 2, 3, 4, 5}
- **Class Groups**: [{0, 1}, {2, 3}]
- **Current New**: {4, 5}
- **Loss Structure**: L_p_1 (mean of {0,1}), L_p_2 (mean of {2,3}), L_1, L_2 (individual losses for {4,5})

### Epoch 135-160: Final Grouping Stage
- **Active Classes**: {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
- **Class Groups**: [{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}]
- **Current New**: [] (no new classes)
- **Loss Structure**: L_p_1 (mean of {0,1}), L_p_2 (mean of {2,3}), L_p_3 (mean of {4,5}), L_p_4 (mean of {6,7}), L_p_5 (mean of {8,9})

## Comparison with Original Approach

| Aspect | Original Progressive | PGCWRM |
|--------|---------------------|---------|
| **Loss Consolidation** | All previous classes → single L_p | Each stage → separate L_p_1, L_p_2, ... |
| **Group Identity** | Lost after consolidation | Preserved throughout training |
| **Optimization Control** | Single objective for all previous | Independent optimization per group |
| **Flexibility** | Fixed structure | Adaptive group management |

## Files

- **Criterion**: `src/cwrm.py` - `ProgressiveGroupingClassWiseCrossEntropy`
- **Sampler**: `src/utils/sampler.py` - `AdaptiveProgressiveGroupingClassSampler`
- **Example**: `examples/progressive_grouping_training.py`
- **Comparison**: `examples/progressive_grouping_comparison.py`
- **Run Script**: `examples/run_progressive_grouping.sh`

## Running the Examples

### Training Example
```bash
cd examples
chmod +x run_progressive_grouping.sh
./run_progressive_grouping.sh
```

### Comparison Example
```bash
cd examples
python progressive_grouping_comparison.py
```

## Key Differences Summary

1. **Loss Structure**: 
   - Original: `[L_p, L_1, L_2, ...]` where L_p = mean(all previous classes)
   - PGCWRM: `[L_p_1, L_p_2, ..., L_1, L_2, ...]` where each L_p_i = mean(stage i classes)

2. **Class Management**:
   - Original: Consolidates all previous classes into one group
   - PGCWRM: Maintains separate groups for each progressive stage

3. **Optimization**:
   - Original: Single consolidated objective for all previous classes
   - PGCWRM: Separate objectives for each group, allowing independent optimization

4. **Final Stage Behavior**:
   - Original: Final stage consolidates all classes into single L_p
   - PGCWRM: Final stage maintains all groups separately (L_p_1, L_p_2, ..., L_p_N)

This approach provides better control over the progressive learning process and can lead to improved performance by maintaining the distinct identity of different class groups throughout training.
