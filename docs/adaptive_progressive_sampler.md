# Adaptive Progressive Class Sampler

## Overview

The Adaptive Progressive Class Sampler is an intelligent extension of the enhanced progressive sampler that automatically determines class progression strategy based on:

1. **Class Difficulty**: Estimated from class sizes (smaller classes are harder)
2. **Epoch Budget**: Total training epochs available
3. **Adaptive Staging**: Automatically determines milestones and classes per stage

## Key Features

### Automatic Configuration
- **No manual milestones**: Automatically generates optimal progression plan
- **Intelligent epoch allocation**: Distributes training time based on class difficulty
- **Budget-aware staging**: Adapts to available epoch budget

### Difficulty-Based Learning
- **Class categorization**: Automatically separates head, medium, and tail classes
- **Adaptive weighting**: More training time for harder (tail) classes
- **Progressive complexity**: Starts with easy classes, gradually adds harder ones

### Scalable Design
- **Works with any dataset size**: From CIFAR-10 to ImageNet
- **Efficient MOO**: Maintains 1+K objectives regardless of total classes
- **Budget optimization**: Maximizes learning efficiency within time constraints

## Algorithm

```python
1. Analyze class distribution and categorize by difficulty:
   - Head classes: Top 33% by sample count (easy)
   - Medium classes: Middle 33% (moderate)  
   - Tail classes: Bottom 33% (hard)

2. Estimate training difficulty for each group:
   - Difficulty ∝ 1/average_class_size
   - Apply difficulty_factor multiplier to tail classes

3. Allocate epoch budget proportionally:
   - More epochs for tail classes
   - Minimum epochs per stage constraint
   - Reserve epochs for final training

4. Generate adaptive stages:
   - Start with head classes
   - Add classes progressively based on difficulty
   - Adjust classes per stage to fit budget
   - Consolidate previous classes into L_p
```

## Configuration Parameters

| Parameter | Description | Default | Impact |
|-----------|-------------|---------|---------|
| `total_epochs` | Total training epochs available | 200 | Controls overall budget |
| `difficulty_factor` | Multiplier for tail class training time | 2.0 | Higher = more time for tail classes |
| `min_epochs_per_stage` | Minimum epochs to spend per stage | 10 | Prevents too rapid progression |
| `max_classes_per_stage` | Maximum classes to add per stage | 3 | Controls objective count |
| `initial_classes` | Head classes to start with | Auto | None = automatic selection |

## Usage Examples

### Basic Usage
```bash
python train.py \
  --sampler adaptive_progressive \
  --difficulty_factor 2.0 \
  --min_epochs_per_stage 10 \
  --criterion progressive_cwrm \
  --epochs 120
```

### Conservative (More Time for Tail Classes)
```bash
python train.py \
  --sampler adaptive_progressive \
  --difficulty_factor 3.0 \
  --min_epochs_per_stage 15 \
  --classes_per_stage 2 \
  --epochs 120
```

### Aggressive (Fast Progression)
```bash
python train.py \
  --sampler adaptive_progressive \
  --difficulty_factor 1.5 \
  --min_epochs_per_stage 8 \
  --classes_per_stage 4 \
  --epochs 120
```

## Adaptive Behavior Examples

### CIFAR-10-LT (IF=100) with 120 epochs

**Conservative Configuration** (difficulty_factor=3.0):
```
Stage 0: epochs 0-25 (25 epochs), classes: [0, 1, 2] (head)
Stage 1: epochs 25-45 (20 epochs), classes: [3, 4] (medium)  
Stage 2: epochs 45-70 (25 epochs), classes: [5, 6] (medium)
Stage 3: epochs 70-100 (30 epochs), classes: [7, 8] (tail)
Stage 4: epochs 100-120 (20 epochs), classes: [9] (tail)
```

**Balanced Configuration** (difficulty_factor=2.0):
```
Stage 0: epochs 0-20 (20 epochs), classes: [0, 1, 2] (head)
Stage 1: epochs 20-35 (15 epochs), classes: [3, 4, 5] (medium)
Stage 2: epochs 35-55 (20 epochs), classes: [6, 7] (tail)
Stage 3: epochs 55-120 (65 epochs), classes: [8, 9] (tail)
```

**Aggressive Configuration** (difficulty_factor=1.5):
```
Stage 0: epochs 0-15 (15 epochs), classes: [0, 1, 2] (head)
Stage 1: epochs 15-25 (10 epochs), classes: [3, 4, 5, 6] (medium)
Stage 2: epochs 25-120 (95 epochs), classes: [7, 8, 9] (tail)
```

## Comparison with Other Samplers

| Aspect | Original Progressive | Enhanced Progressive | Adaptive Progressive |
|--------|---------------------|---------------------|---------------------|
| **Configuration** | Fixed 3 stages | Manual milestones | Automatic |
| **Epoch Allocation** | Equal intervals | Fixed per stage | Difficulty-based |
| **Class Selection** | Sequential order | Frequency-based | Difficulty-aware |
| **Scalability** | Poor (high-dim MOO) | Good (low-dim MOO) | Excellent (intelligent staging) |
| **Adaptability** | None | Limited | High |
| **Tail Class Focus** | None | Limited | Strong |

## Benefits

### 1. **Zero Configuration**
- No need to manually set milestones
- Automatic parameter tuning
- Works out-of-the-box for any dataset

### 2. **Intelligent Resource Allocation**
- More training time for difficult classes
- Efficient use of epoch budget
- Balanced progression strategy

### 3. **Superior Scalability**
- Handles datasets with 10 to 1000+ classes
- Adapts staging to available resources
- Maintains computational efficiency

### 4. **Improved Performance**
- Better tail class performance
- Preserved head class accuracy
- Optimal learning progression

## Implementation Details

### Class Difficulty Estimation
```python
def _estimate_class_difficulty(self, class_list):
    avg_count = np.mean([self.class_counts[cls] for cls in class_list])
    max_count = max(self.class_counts.values())
    difficulty = 1.0 / (avg_count / max_count + 0.1)
    return difficulty
```

### Epoch Budget Allocation
```python
total_difficulty = (
    len(head_classes) * head_difficulty +
    len(medium_classes) * medium_difficulty + 
    len(tail_classes) * tail_difficulty * difficulty_factor
)

epoch_allocation = remaining_epochs * group_difficulty / total_difficulty
```

### Adaptive Staging
```python
while remaining_classes and current_epoch < total_epochs:
    # Determine optimal classes for this stage
    if contains_tail_classes(next_classes):
        epochs_for_stage = max(min_epochs_per_stage, 
                             tail_epochs // num_tail_classes)
    
    # Adjust based on remaining budget
    if budget_tight:
        classes_this_stage = increase_classes_per_stage()
    else:
        classes_this_stage = max_classes_per_stage
```

## Testing and Validation

Run the demonstration script to see adaptive behavior:

```bash
python examples/adaptive_progressive_training.py
```

This shows:
- Automatic class categorization
- Epoch budget allocation
- Adaptive staging plans
- Comparison with manual approaches

## Future Enhancements

1. **Dynamic Difficulty Adjustment**: Update difficulty estimates during training
2. **Performance-Based Adaptation**: Adjust progression based on validation metrics  
3. **Multi-Objective Integration**: Consider multiple difficulty factors simultaneously
4. **Transfer Learning**: Apply learned progression strategies across datasets
