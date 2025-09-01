# Enhanced Progressive Class Training

## Summary

This implementation introduces a new **Enhanced Progressive Class Sampler** that improves upon the original progressive learning strategy by addressing scalability issues with multi-objective optimization for long-tailed learning.

## Key Innovation

Instead of treating all active classes as individual objectives (which can grow to M objectives), the enhanced approach:

1. **Consolidates** previously trained classes into a single loss term L_p
2. **Focuses** on K new classes with individual objectives L_1, ..., L_K  
3. **Optimizes** only 1+K objectives regardless of total classes

## Algorithm

```
Given M classes, K classes per stage:

1. Sort classes by frequency (head classes first)
2. Start training with initial_classes head classes
3. At each milestone:
   - Previous classes → L_p = mean(previous losses)
   - New K classes → individual objectives L_1, ..., L_K
   - Use MOO to optimize [L_p, L_1, ..., L_K]
4. Repeat until all classes included
```

## Benefits

| Aspect | Original | Enhanced |
|--------|----------|-----------|
| **Objectives** | Up to M | Always 1+K |
| **Scalability** | Poor (high-dim MOO) | Excellent (low-dim MOO) |
| **Knowledge Retention** | None | Explicit consolidation |
| **Flexibility** | Fixed 3 stages | Configurable stages |
| **Class Selection** | Sequential | Frequency-based |

## Usage Examples

### Basic Usage
```bash
python train.py \
  --sampler enhanced_progressive \
  --sampler_milestones "20,40,60,80" \
  --classes_per_stage 2 \
  --initial_classes 3 \
  --criterion progressive_cwrm \
  --agg pcgrad
```

### Configuration Parameters
- `milestones`: Epochs to add new classes (e.g., "20,40,60,80")
- `classes_per_stage`: Number K of classes added per stage (e.g., 2)  
- `initial_classes`: Number of head classes to start with (e.g., 3)

## Files Added/Modified

### New Files
- `examples/enhanced_progressive_training.py` - Demonstration script
- `examples/progressive_comparison.py` - Comparison with original
- `examples/run_enhanced_progressive.sh` - Example training command
- `docs/enhanced_progressive_sampler.md` - Detailed documentation

### Modified Files
- `src/utils/sampler.py` - Added `EnhancedProgressiveClassSampler`
- `src/cwrm.py` - Added `ProgressiveClassWiseRiskMinimization`
- `train.py` - Updated to support new sampler and criterion

## Example Results

For CIFAR-10 with K=2 classes per stage:

| Stage | Epochs | Previous Classes | New Classes | Objectives |
|-------|--------|------------------|-------------|------------|
| 0 | 0-19 | [] | [0,1,2] | 3 |
| 1 | 20-39 | [0,1,2] | [3,4] | 3 |
| 2 | 40-59 | [0,1,2,3,4] | [5,6] | 3 |
| 3 | 60-79 | [0,1,2,3,4,5,6] | [7,8] | 3 |
| 4 | 80+ | [0,1,2,3,4,5,6,7,8] | [9] | 2 |

**Result**: 3 objectives max instead of 10, while preserving knowledge through consolidation.

## Testing

Run the demonstration scripts to see the algorithm in action:

```bash
# See the enhanced progressive sampler in action
python examples/enhanced_progressive_training.py

# Compare original vs enhanced approaches  
python examples/progressive_comparison.py
```

## Impact

This enhancement makes progressive class training:
- **Scalable** to datasets with hundreds/thousands of classes
- **Efficient** with low-dimensional multi-objective optimization  
- **Effective** through explicit knowledge retention
- **Flexible** with configurable progression strategies

The approach is particularly valuable for large-scale long-tailed learning where traditional progressive methods become computationally intractable due to high-dimensional MOO.
