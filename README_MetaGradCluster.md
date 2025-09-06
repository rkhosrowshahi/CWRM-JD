# MetaGradCluster: Adaptive Gradient-Based Grouping with Fairness Regularization

This implementation provides the MetaGradCluster algorithm as described in the research paper. The algorithm performs adaptive gradient-based clustering of classes during training with fairness regularization to balance intra-cluster variance.

## Overview

The MetaGradCluster algorithm implements the following key components:

1. **EMA Gradient Prototypes**: Maintains exponential moving average prototypes for each class based on gradient information
2. **Adaptive Clustering**: Periodically clusters classes based on gradient similarity using k-means
3. **Split/Merge Operations**: Dynamically adjusts cluster structure based on dispersion and distance thresholds
4. **Fairness Regularization**: Adds a regularization term to minimize intra-cluster variance
5. **Multi-Objective Integration**: Works with existing multi-objective aggregators (PCGrad, AlignedMTL, etc.)

## Algorithm Components

### Gradient Prototype Updates

For each class `c` present in a batch, the algorithm computes:
```
g_c = (p_c - I{y=c}) * h(x)
```
where:
- `p_c` is the predicted probability for class `c`
- `I{y=c}` is the indicator function (1 if y=c, 0 otherwise)
- `h(x)` is the feature representation

The EMA prototype is updated as:
```
bar_g_c = (1-α) * bar_g_c + α * hat_g_c
```

### Adaptive Clustering

Every `T_c` training steps:
1. Normalize prototypes to unit vectors
2. Perform k-means clustering
3. Apply split operations for high-dispersion clusters (> `τ_split`)
4. Apply merge operations for close clusters (< `τ_merge`)

### Fairness Regularization

The fairness term minimizes intra-cluster variance:
```
R_fair = λ * Σ_k Var_c∈G_k(L_c)
```
where `L_c` is the loss for class `c` and `G_k` is cluster `k`.

## Usage

### Basic Usage

```bash
python train_meta.py --dataset cifar10 --agg pcgrad --epochs 200
```

### Using the Helper Script

For convenience, use the provided helper script:

```bash
# Run CIFAR-10 balanced experiment
python run_metagrad.py --experiment cifar10_balanced

# Run CIFAR-10 long-tail with imbalance factor 100
python run_metagrad.py --experiment cifar10_lt_100

# Custom configuration
python run_metagrad.py --dataset cifar100 --aggregator amtl --meta_initial_groups 8
```

### Available Experiments

The helper script provides predefined experiments:
- `cifar10_balanced`: CIFAR-10 with balanced classes
- `cifar10_lt_50/100/200`: CIFAR-10 long-tail with imbalance factors
- `cifar100_balanced`: CIFAR-100 with balanced classes  
- `cifar100_lt_50/100/200`: CIFAR-100 long-tail with imbalance factors

## Configuration Parameters

### MetaGradCluster Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--meta_alpha` | 0.9 | EMA factor for gradient prototypes |
| `--meta_clustering_interval` | 10 | How often to perform clustering (steps) |
| `--meta_initial_groups` | 4 | Initial number of clusters |
| `--meta_tau_split` | 0.8 | Threshold for splitting clusters |
| `--meta_tau_merge` | 0.3 | Threshold for merging clusters |
| `--meta_fairness_weight` | 0.1 | Weight for fairness regularization |
| `--meta_min_cluster_size` | 2 | Minimum allowed cluster size |

### Multi-Objective Aggregators

Supported aggregators:
- `pcgrad`: Projective Conflict Gradient
- `pcgrad_robust`: Robust version of PCGrad
- `amtl`: Aligned Multi-Task Learning
- `amtl_robust`: Robust version of AlignedMTL
- `upgrad`: Uncertainty-weighted PCGrad
- `mean`: Simple averaging
- `nupgrad`: Normalized UPGrad
- `pnupgrad`: Probabilistic Normalized UPGrad

### Training Parameters

Standard training parameters are inherited from the base training script:
- `--dataset`: Dataset choice (cifar10, cifar100, cifar10-lt, cifar100-lt)
- `--arch`: Model architecture (resnet18, resnet32, resnet50, etc.)
- `--batch_size`: Training batch size (default: 256)
- `--lr`: Learning rate (default: 0.1)
- `--epochs`: Number of training epochs (default: 200)
- `--optimizer`: Optimizer choice (sgd, adam, adamw)
- `--scheduler`: Learning rate scheduler

## Features

### Logging and Monitoring

The implementation logs comprehensive metrics to Weights & Biases:

**Training Metrics:**
- Per-cluster losses
- Fairness regularization loss
- Cluster sizes and compositions
- Number of active clusters

**Test Metrics:**
- Overall accuracy, balanced accuracy, F1 score
- Group-wise accuracies (Many/Medium/Few classes)
- Per-class accuracies and losses
- Hypervolume metrics for multi-objective performance

**Cluster Analysis:**
- Cluster evolution over time
- Split/merge operation history
- Cluster stability metrics

### Checkpointing

The implementation supports full checkpointing including:
- Model state
- Optimizer and scheduler state
- MetaGradCluster state (prototypes, clusters, history)
- WandB run information for seamless resuming

Resume training with:
```bash
python train_meta.py --resume path/to/checkpoint.pth --wandb_run_id your_run_id
```

## Implementation Details

### Gradient Prototype Computation

The implementation handles both BCL (Balanced Contrastive Learning) and standard models:
- For BCL models: Uses extracted features from the contrastive learning branch
- For standard models: Uses features from the penultimate layer

### Clustering Algorithm

The clustering uses scikit-learn's k-means with:
- Random initialization (seed=42 for reproducibility)
- Multiple initializations (n_init=10)
- Cosine distance for prototype similarity

### Adaptive Operations

**Splitting Criteria:**
- Cluster dispersion > `τ_split`
- Cluster size > `min_cluster_size`
- Successful k-means split into valid sub-clusters

**Merging Criteria:**
- Cluster centroid distance < `τ_merge`
- No conflicts with other merge operations

### Memory and Computational Efficiency

- Prototypes are stored only for seen classes
- Clustering is performed on CPU for stability
- Gradient computations use retain_graph for multi-objective optimization
- Optional double precision for numerical stability

## Expected Results

The MetaGradCluster algorithm should provide:

1. **Improved Long-Tail Performance**: Better accuracy on minority classes through adaptive grouping
2. **Fairness**: Reduced variance in per-class performance within clusters
3. **Adaptive Behavior**: Dynamic cluster structure that evolves during training
4. **Multi-Objective Benefits**: Enhanced gradient aggregation through informed grouping

## Troubleshooting

### Common Issues

1. **CUDA Memory Issues**: Reduce batch size or use gradient checkpointing
2. **Clustering Failures**: Adjust `τ_split` and `τ_merge` thresholds
3. **Empty Clusters**: Increase `min_cluster_size` or reduce `initial_groups`
4. **Numerical Instability**: Use robust aggregators (e.g., `pcgrad_robust`)

### Monitoring Cluster Quality

Watch these metrics in WandB:
- `MetaGrad/num_clusters`: Should stabilize after initial epochs
- `Train/batch_fairness_loss`: Should decrease over time
- `MetaGrad_Clusters/cluster_*_size`: Should remain reasonably balanced

## Comparison with Baseline

To compare with the baseline training:
```bash
# Run baseline (original train.py)
python train.py --dataset cifar10 --agg pcgrad --epochs 200

# Run MetaGradCluster
python train_meta.py --dataset cifar10 --agg pcgrad --epochs 200
```

Expected improvements:
- Better balanced accuracy on imbalanced datasets
- More stable training dynamics
- Improved few-shot class performance
- Enhanced gradient conflict resolution

## Future Extensions

Potential improvements and extensions:
1. **Hierarchical Clustering**: Multi-level cluster structures
2. **Learnable Thresholds**: Adaptive `τ_split` and `τ_merge` parameters
3. **Curriculum Learning**: Progressive cluster complexity
4. **Cross-Modal Applications**: Extension to vision-language tasks
5. **Theoretical Analysis**: Convergence guarantees and optimality conditions
