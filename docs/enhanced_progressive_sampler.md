# Enhanced Progressive Class Sampler

## Overview

The Enhanced Progressive Class Sampler is an improved version of the progressive learning strategy that addresses scalability issues with multi-objective optimization when dealing with many classes.

## Key Improvements

### Original Progressive Sampler Limitations
- Fixed 3 stages with predetermined class splits (M/3, 2M/3, M)
- All active classes treated as individual objectives
- Number of objectives grows linearly with classes (up to M objectives)
- Not scalable for datasets with many classes
- No explicit knowledge retention mechanism

### Enhanced Progressive Sampler Benefits
- **Configurable stages**: Specify any number of stages via milestones
- **Controlled objectives**: Always 1+K objectives (1 consolidated + K new)
- **Head-first approach**: Start with most frequent classes first
- **Knowledge consolidation**: Previous classes consolidated into single loss term L_p
- **Scalable**: Works with any number of classes
- **Focused learning**: New classes get individual attention

## Algorithm

```
Suppose there are M classes and K classes added per stage:

1. Sort classes by frequency (head classes first)
2. Start with initial_classes head classes
3. At each milestone epoch:
   - Previous classes: Consolidate into L_p = mean(previous losses)
   - New classes: Individual objectives L_1, ..., L_K
   - Use MOO to optimize [L_p, L_1, ..., L_K]
4. Continue until all classes are included
```

## Configuration Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `milestones` | Epochs at which to add new classes | `[20, 40, 60, 80, 100]` |
| `classes_per_stage` | Number of classes K to add per stage | `2` |
| `initial_classes` | Number of head classes to start with | `3` |

## Usage

### Command Line
```bash
python train.py \
  --sampler enhanced_progressive \
  --sampler_milestones "20,40,60,80,100" \
  --classes_per_stage 2 \
  --initial_classes 3 \
  --criterion progressive_cwrm \
  --agg pcgrad
```

### Programmatic
```python
from src.utils.sampler import EnhancedProgressiveClassSampler
from src.cwrm import ProgressiveClassWiseRiskMinimization

# Create sampler
sampler = EnhancedProgressiveClassSampler(
    dataset=train_dataset,
    milestones=[20, 40, 60, 80],
    classes_per_stage=2,
    initial_classes=3
)

# Create criterion
criterion = ProgressiveClassWiseRiskMinimization(
    objective=nn.CrossEntropyLoss(reduction='none'),
    num_classes=num_classes
)

# In training loop
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    # ... training code
```

## Example Progression

For CIFAR-10 with `classes_per_stage=2`, `initial_classes=3`:

| Epoch Range | Previous Classes | New Classes | Objectives | Description |
|-------------|------------------|-------------|------------|-------------|
| 0-19 | [] | [0, 1, 2] | 3 | L_0, L_1, L_2 |
| 20-39 | [0, 1, 2] | [3, 4] | 3 | L_p, L_3, L_4 |
| 40-59 | [0, 1, 2, 3, 4] | [5, 6] | 3 | L_p, L_5, L_6 |
| 60-79 | [0, 1, 2, 3, 4, 5, 6] | [7, 8] | 3 | L_p, L_7, L_8 |
| 80+ | [0, 1, 2, 3, 4, 5, 6, 7, 8] | [9] | 2 | L_p, L_9 |

Where L_p = mean(losses of previous classes present in batch)

## Class Ordering

Classes are sorted by frequency (descending) to prioritize:
1. **Head classes** (most samples) - easier to learn, good foundation
2. **Medium classes** - moderate difficulty
3. **Tail classes** (fewest samples) - hardest to learn, added last

## Multi-Objective Optimization

The enhanced sampler works with any MOO aggregator:
- **PCGrad**: Projects conflicting gradients
- **AlignedMTL**: Aligns gradient directions
- **Mean**: Simple averaging
- **UPGrad**: Uncertainty-weighted gradients

## Implementation Details

### EnhancedProgressiveClassSampler
- Tracks class progression automatically
- Provides class structure to criterion via `get_class_structure()`
- Updates sampling weights based on active classes
- Handles epoch transitions smoothly

### ProgressiveClassWiseRiskMinimization
- Accepts sampler parameter for class structure
- Consolidates previous class losses into single objective
- Returns structured losses for MOO aggregation
- Falls back gracefully if no sampler provided

## Benefits Demonstrated

1. **Reduced Complexity**: 3 objectives instead of 10 for CIFAR-10
2. **Better Scalability**: Works for ImageNet (1000 classes) 
3. **Knowledge Retention**: Explicit consolidation prevents forgetting
4. **Flexible Configuration**: Adaptable to different datasets and strategies
5. **Improved Performance**: Focused learning on challenging tail classes

## Files Modified

- `src/utils/sampler.py`: Added `EnhancedProgressiveClassSampler`
- `src/cwrm.py`: Added `ProgressiveClassWiseRiskMinimization`
- `train.py`: Updated to support new sampler and criterion
- `examples/`: Added demonstration and comparison scripts

## Comparison with Original

| Aspect | Original | Enhanced |
|--------|----------|----------|
| Objectives | Up to M | Always 1+K |
| Stages | Fixed 3 | Configurable |
| Class Order | Sequential (0,1,2...) | Frequency-based |
| Knowledge Retention | None | Explicit consolidation |
| Scalability | Poor (high-dim MOO) | Excellent (low-dim MOO) |
| Flexibility | Low | High |
