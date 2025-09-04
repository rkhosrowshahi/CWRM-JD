# AdaptiveProgressiveSimilarityGroupingClassSampler

## Overview

The `AdaptiveProgressiveSimilarityGroupingClassSampler` is a novel progressive training sampler that groups classes based on gradient similarity rather than frequency. This approach addresses the limitations of frequency-based grouping by reducing gradient conflicts between dissimilar classes and preventing catastrophic forgetting.

## Key Features

### 1. Gradient Similarity-Based Grouping
- Computes class-specific gradients over multiple epochs
- Calculates cosine similarity between class gradients
- Uses spectral clustering to form optimal class groups
- Groups similar classes together to minimize gradient conflicts

### 2. Progressive Training Strategy
- Introduces class groups progressively during training
- Each group maintains its identity throughout training
- Supports both normal (head-to-tail) and reverse (tail-to-head) progression
- Adaptive epoch allocation based on group characteristics

### 3. Robust Fallback Mechanism
- Falls back to frequency-based grouping if gradient computation fails
- Handles edge cases gracefully (no samples for certain classes)
- Maintains compatibility with existing training pipelines

## Algorithm Details

### Dynamic Clustering Strategy

The sampler implements a novel dynamic clustering approach:

1. **Initial Stage**: Start with `initial_classes` (default: 2), each class is a separate group
2. **Progressive Stages**: 
   - Add `max_classes_per_stage` (default: 2) new classes as separate groups
   - When we have more than `n_groups` classes, cluster the previous classes
   - New classes are always kept as separate objectives initially
3. **Clustering Trigger**: Clustering occurs when `total_classes > n_groups`
4. **Final Stage**: Cluster all classes into optimal groups

### Example Progression (initial_classes=2, max_classes_per_stage=2, n_groups=2):

- **Epoch 0-20**: Classes [0, 1] as separate groups → 2 separate objectives
- **Epoch 20-40**: Add classes [2, 3] → Group [0, 1] together, [2, 3] separate → 3 objectives (1 group + 2 individuals)
- **Epoch 40-60**: Add classes [4, 5] → Cluster [0, 1, 2, 3] into 2 groups, [4, 5] separate → 4 objectives (2 groups + 2 individuals)
- **Epoch 60-80**: Add classes [6, 7] → Cluster [0, 1, 2, 3, 4, 5] into 2 groups, [6, 7] separate → 4 objectives (2 groups + 2 individuals)

### Gradient Similarity Computation

1. **Gradient Collection**: For each class, compute gradients over multiple epochs
2. **Gradient Averaging**: Average gradients across epochs for stability
3. **Similarity Matrix**: Compute cosine similarity between class gradients
4. **Spectral Clustering**: Use spectral clustering to group similar classes

### Progressive Training Stages

1. **Initial Stage**: Each class is a separate group (e.g., 2 classes = 2 separate groups)
2. **Progressive Stages**: 
   - Add new classes as separate groups
   - Cluster previous classes when needed (when we have more than n_groups classes)
   - Example: After adding 2 more classes, cluster the 2 previous classes into 1 group, keep 2 new classes separate
3. **Consolidation Stage**: Cluster all classes into optimal groups

## Usage

### Basic Usage

```python
from src.utils.sampler import get_sampler

# Create the sampler
sampler_class = get_sampler('adaprogsimgrouping')
sampler = sampler_class(
    dataset=dataset,
    current_epoch=0,
    total_epochs=200,
    initial_classes=2,
    max_classes_per_stage=2,
    n_groups=2,
    gradient_computation_epochs=5,
    model=model,
    criterion=criterion,
    optimizer=optimizer
)

# Compute gradient similarity groups
similarity_groups = sampler.compute_gradient_similarity_groups(dataloader)

# Use in training loop
for epoch in range(total_epochs):
    sampler.set_epoch(epoch)
    # ... training code ...
```

### Integration with Training Pipeline

```python
# Create dataloader with sampler
dataloader = DataLoader(
    dataset,
    batch_size=128,
    sampler=sampler,
    num_workers=4
)

# Training loop
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        # Forward pass
        outputs = model(inputs)
        
        # Get class structure for progressive grouping criterion
        class_structure = sampler.get_class_structure()
        
        # Compute loss
        loss = criterion(outputs, targets, class_structure=class_structure)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## Parameters

### Required Parameters
- `dataset`: Training dataset
- `current_epoch`: Current epoch number
- `total_epochs`: Total training epochs

### Optional Parameters
- `initial_classes`: Number of initial classes (default: 2)
- `max_classes_per_stage`: Maximum classes per stage (default: 2)
- `n_groups`: Number of groups for clustering (default: 2)
- `gradient_computation_epochs`: Epochs for gradient computation (default: 5)
- `min_epochs_per_stage`: Minimum epochs per stage (default: 10)
- `reverse`: Use reverse progression order (default: False)

### Model Parameters (for gradient computation)
- `model`: Neural network model
- `criterion`: Loss criterion
- `optimizer`: Optimizer

## Advantages

### 1. Reduced Gradient Conflicts
- Groups similar classes together
- Minimizes interference between dissimilar classes
- Improves learning efficiency

### 2. Better Catastrophic Forgetting Prevention
- Similar classes support each other's learning
- Reduces forgetting of previously learned classes
- Maintains class relationships

### 3. Adaptive Grouping
- Automatically determines optimal class groupings
- Adapts to dataset characteristics
- No manual tuning required

### 4. Robust Implementation
- Fallback mechanisms for edge cases
- Compatible with existing training pipelines
- Handles various dataset sizes and imbalances

## Comparison with Other Samplers

| Sampler | Grouping Strategy | Advantages | Disadvantages |
|---------|------------------|------------|---------------|
| `adaproggrouping` | Frequency-based | Simple, fast | May group conflicting classes |
| `adaprogsimgrouping` | Gradient similarity | Optimal grouping, reduced conflicts | Requires gradient computation |
| `prog` | Sequential | Simple progression | Fixed ordering |
| `adaprog` | Adaptive frequency | Adaptive progression | Still frequency-based |

## Implementation Details

### Gradient Computation
- Excludes classifier layers from gradient computation
- Uses retain_graph=True for multiple backward passes
- Accumulates gradients across epochs for stability

### Spectral Clustering
- Uses scikit-learn's SpectralClustering
- Precomputed affinity matrix
- QR-based label assignment for stability

### Memory Management
- Efficient gradient storage and computation
- Handles large models and datasets
- Minimal memory overhead

## Examples

### CIFAR-10 with Imbalance Factor 100
```python
# Create imbalanced dataset
dataset = IMBALANCECIFAR10(
    root='./data',
    imb_type='exp',
    imb_factor=100,
    train=True
)

# Create sampler
sampler = AdaptiveProgressiveSimilarityGroupingClassSampler(
    dataset=dataset,
    total_epochs=200,
    initial_classes=2,
    max_classes_per_stage=2,
    n_groups=2,
    gradient_computation_epochs=5,
    model=model,
    criterion=criterion,
    optimizer=optimizer
)
```

### Integration with PGCWRM Criterion
```python
# Create progressive grouping criterion
criterion = ProgressiveGroupingClassWiseCrossEntropyAndBCL(
    num_classes=10,
    use_bcl=True
)

# In training loop
class_structure = sampler.get_class_structure()
loss = criterion(outputs, targets, class_structure=class_structure)
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or gradient_computation_epochs
2. **Spectral Clustering Fails**: Check if affinity matrix is valid
3. **No Samples for Class**: Sampler handles this automatically with fallback
4. **Model Not Provided**: Sampler falls back to frequency-based grouping

### Performance Tips

1. Use smaller gradient_computation_epochs for faster initialization
2. Reduce n_groups for smaller datasets
3. Use CPU for gradient computation if GPU memory is limited
4. Pre-compute similarity groups and save for reuse

## Future Enhancements

1. **Dynamic Grouping**: Update groups during training
2. **Hierarchical Clustering**: Multi-level class hierarchies
3. **Online Similarity**: Real-time similarity computation
4. **Memory-Efficient**: Gradient compression and storage optimization
