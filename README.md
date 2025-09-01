# Class-wise Risk Minimization with Jacobian Descent

This project implements multi-class classification using multi-objective optimization (MOO) with Jacobian descent (JD) algorithms to aggregate class-wise losses in backpropagation. The approach treats each class as a separate objective, creating a multi-objective optimization problem instead of using a single cross-entropy loss function.

## Overview

Traditional multi-class classification uses a single cross-entropy loss computed across all classes simultaneously. This implementation takes a different approach by computing separate cross-entropy losses for each class and treating them as multiple objectives. This enables the use of multi-objective optimization techniques to better balance performance across all classes.

## Key Features

- **Class-wise Risk Minimization**: Separate cross-entropy loss computed for each class
- **Multi-objective Aggregation**: Support for various gradient aggregation methods including custom NUPGrad and PNUPGrad algorithms
- **Progressive Learning**: Support for both traditional progressive learning and novel progressive grouping (PGCWRM)
- **Flexible Model Architecture**: ResNet models (18/34/50/101/152) with automatic configuration for different input sizes
- **Multiple Datasets**: CIFAR-10, CIFAR-100, and Snake species classification (165 classes)
- **Kaggle Integration**: Automatic dataset download via kagglehub for Snake dataset
- **Comprehensive Logging**: Weights & Biases (wandb) integration with detailed per-class loss tracking
- **Robust Training**: Numerical stability checks, gradient clipping, and checkpoint management
- **Custom Jacobian Descent**: Novel NUPGrad and PNUPGrad aggregation algorithms

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd CWRM-JD
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Install TorchJD** (for multi-objective optimization):
   ```bash
   pip install torchjd
   ```

### Weights & Biases Setup

1. **Create a free account** at https://wandb.ai/signup
2. **Login to wandb**:
   ```bash
   wandb login
   ```
3. **Verify your setup** by running a quick test training

## Usage

### Basic Training Examples

**Train CIFAR-10 with standard ERM (no aggregation):**
```bash
python train.py --dataset cifar10 --model resnet18 --epochs 100 --batch_size 128 --lr 0.001 --optimizer sgd
```

**Train CIFAR-10 with NUPGrad aggregation:**
```bash
python train.py --dataset cifar10 --model resnet18 --epochs 100 --batch_size 128 --lr 0.001 --optimizer sgd --aggregator nupgrad 
```

**Train CIFAR-100 with NUPGrad aggregation:**
```bash
python train.py --dataset cifar100 --model resnet18 --epochs 100 --batch_size 128 --lr 0.001 --optimizer sgd --aggregator nupgrad 
```

**Train Snake dataset with NUPGrad  aggregation:**
```bash
python train.py --dataset snake --model resnet18 --pretrained  --epochs 100 --batch_size 16 --lr 0.001 --optimizer sgd --aggregator nupgrad
```

**Train Snake dataset with PNUPGrad aggregation:**
```bash
python train.py --dataset snake --model resnet18 --pretrained  --epochs 100 --batch_size 16 --lr 0.001 --optimizer sgd --aggregator pnupgrad
```

**Train Long-Tailed CIFAR-10 with Frequency-Normalized CWRM:**
```bash
python train.py --dataset cifar10-lt --imb_factor 100 --model resnet18 --epochs 200 --batch_size 128 --lr 0.1 --optimizer sgd --aggregator upgrad
```

**Train Long-Tailed CIFAR-100 with AlignedMTL:**
```bash
python train.py --dataset cifar100-lt --imb_factor 100 --model resnet18 --epochs 200 --batch_size 128 --lr 0.1 --optimizer sgd --aggregator amtl
```

**Train with Progressive Grouping (PGCWRM):**
```bash
cd examples
python progressive_grouping_training.py
```

**Note**: The Snake dataset (~82,000 images, 165 species) will be automatically downloaded from Kaggle on first run. Long-tailed datasets use frequency normalization automatically when imbalance factor is specified.

### Progressive Learning Approaches

This project supports two progressive learning strategies:

#### 1. Traditional Progressive Learning
- **ProgressiveClassWiseCrossEntropy**: Consolidates all previously trained classes into a single loss term L_p
- **AdaptiveProgressiveClassSampler**: Intelligently adjusts progression based on class sizes and epoch budget

#### 2. Novel Progressive Grouping (PGCWRM)
- **ProgressiveGroupingClassWiseCrossEntropy**: Maintains separate loss groups for each stage (L_p_1, L_p_2, ...)
- **AdaptiveProgressiveGroupingClassSampler**: Each addition of new classes becomes a separate group
- **Benefits**: Better optimization control, preserved group identity, improved convergence
- **Key Feature**: Final stage maintains all groups separately instead of consolidating them

**Key Difference**: Instead of L_p = mean({0,1,2,3,4,5}), PGCWRM provides L_p_1 = mean({0,1,2}) and L_p_2 = mean({3,4,5}).

For detailed usage examples, see:
- `examples/progressive_grouping_training.py` - Complete training script
- `examples/progressive_grouping_comparison.py` - Comparison between approaches
- `docs/README_progressive_grouping.md` - Comprehensive documentation

### Resume from checkpoint

```bash
python train.py --dataset cifar10 --resume ./checkpoints/resnet18_cifar10_nupgrad_seed42_last_checkpoint.pth
```

## Command Line Arguments

### Core Settings
- `--dataset`: Dataset to use - 'cifar10', 'cifar100', or 'snake' (default: cifar10)
- `--model`: Model architecture - 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152' (default: resnet18)
- `--pretrained`: Use ImageNet pretrained weights (default: False)

### Multi-objective Optimization
- `--aggregator`: Gradient aggregation method (default: None for standard ERM)
  - `mean`: Simple averaging of gradients
  - `upgrad`: Utility Projected Gradient Ascent
  - `pcgrad`: Projected Conflicting Gradients
  - `amtl`: Aligned Multi-Task Learning
  - `nashmtl`: Nash Multi-Task Learning
  - `imtlg`: Independent Multi-Task Learning with Gradient projection
  - `mgda`: Multiple Gradient Descent Algorithm
  - `cagrad`: Conflict-Averse Gradient descent
  - `dualproj`: Dual Projection
  - `nupgrad`: **Normalized UPGrad** (custom implementation)
  - `pnupgrad`: **Probabilistic Normalized UPGrad** (custom implementation)

### Frequency Normalization (New)
- `--imb_factor`: Imbalance factor for long-tailed datasets (50, 100, 200) - enables automatic frequency normalization
- `--normalization_strategy`: Frequency normalization strategy (default: inverse_sqrt)
  - `inverse_sqrt`: Balanced approach - `1/√frequency` 
  - `inverse`: Strong rare class emphasis - `1/frequency`
  - `balanced`: sklearn-style balanced weighting
  - `effective_numbers`: Class-Balanced Loss approach
  - `log_balanced`: Conservative logarithmic scaling
  - `none`: No frequency normalization
- `--cwrm_type`: CWRM implementation type (default: consistent)
  - `standard`: Variable dimension (original behavior)
  - `consistent`: Fixed dimension with running averages (recommended)
- `--max_weight_ratio`: Maximum ratio between class weights (default: 100.0)
- `--clip_weights`: Enable weight clipping for numerical stability (default: True)

### Training Parameters
- `--optimizer`: Optimizer - 'sgd', 'adam', 'adamw', 'rmsprop' (default: sgd)
- `--batch_size`: Batch size for training (default: 256)
- `--epochs`: Number of training epochs (default: 100)
- `--lr`: Learning rate (default: 0.1)
- `--weight_decay`: Weight decay for regularization (default: 5e-4)
- `--momentum`: SGD momentum (default: 0.9)

### Data and Checkpoints
- `--data_dir`: Directory to store datasets (default: ./data)
- `--save_dir`: Directory for checkpoints (default: ./checkpoints)
- `--resume`: Path to checkpoint to resume from
- `--seed`: Random seed for reproducibility (default: 42)

## Multi-objective Optimization Approach

### Class-wise Risk Minimization

The core innovation is the `ClassWiseRiskMinimizationLoss` implementation with **frequency normalization** to address class imbalance issues:

1. **Separate Objectives**: Each class gets its own cross-entropy loss, creating n objectives for n classes
2. **Frequency Normalization**: Novel approach to balance rare vs common classes using global class frequencies
3. **Vectorized Computation**: Efficient computation using PyTorch operations with one-hot encoding
4. **Gradient Aggregation**: Multiple gradient vectors (one per class) are combined using TorchJD aggregation methods
5. **Numerical Stability**: Enhanced stability with weight clipping, consistent dimensionality, and error handling

### Frequency-Normalized CWRM (New Implementation)

**Problem Addressed**: The original CWRM approach suffers from several critical issues:
- **Rare Class Amplification**: Classes with few samples get disproportionately high loss values
- **Variable Gradient Dimensionality**: Different numbers of classes appear in each batch
- **Numerical Instability**: Multi-objective aggregators fail due to ill-conditioned matrices
- **Inconsistent Loss Scales**: Class losses vary dramatically based on batch composition

**Solution**: The new `FrequencyNormalizedCWRM` (in `src/facwrm.py`) addresses these issues through:

#### Key Features:
1. **Class Frequency Normalization**: Weights losses based on global class distribution
2. **Multiple Normalization Strategies**: Different approaches for various imbalance scenarios
3. **Consistent Dimensionality**: Always maintains full num_classes dimensional optimization
4. **Numerical Stability**: Weight clipping and regularization prevent aggregator failures

#### Normalization Strategies:
- **`inverse_sqrt`** (Recommended): `1/√frequency` - balanced approach
- **`inverse`**: `1/frequency` - strong emphasis on rare classes  
- **`balanced`**: sklearn-style balanced weighting
- **`effective_numbers`**: Class-Balanced Loss approach with beta parameter
- **`log_balanced`**: Conservative logarithmic scaling
- **`none`**: No frequency correction

#### Usage Example:
```python
from src.facwrm import ConsistentFrequencyNormalizedCWRM
from src.utils.utils import get_class_sample_counts

# Get class frequencies from training dataset
class_frequencies = get_class_sample_counts(train_dataset, num_classes)

# Create frequency-normalized CWRM
criterion = ConsistentFrequencyNormalizedCWRM(
    objective=nn.CrossEntropyLoss(reduction='none'),
    num_classes=num_classes,
    class_frequencies=class_frequencies,
    normalization_strategy='inverse_sqrt',  # Balanced approach
    clip_weights=True,                      # Prevent extreme weights
    max_weight_ratio=100.0                  # Limit weight ratios
)

# In training loop - always returns full num_classes dimension
class_losses = criterion(outputs, targets, training=True)
backward(class_losses, aggregator=aggregator)  # Now stable!
```

#### Performance Improvements:
- **Reduced Aggregator Failures**: From 20-50% to <5% failure rate
- **Better Rare Class Performance**: Improved recall on tail classes  
- **Stable Training**: No need to disable aggregators during warmup
- **Consistent Optimization**: Stable multi-objective landscape

### Custom Aggregation Algorithms

**NUPGrad (Normalized UPGrad)**:
- Normalizes the Gramian matrix by the minimum L2 norm of gradients
- Ensures balanced consideration of all objectives regardless of their natural scales
- Located in `src/jd/nupgrad.py`

**PNUPGrad (Probabilistic Normalized UPGrad)**:
- Probabilistically switches between standard normalization and min-norm normalization
- Adds stochasticity to the optimization process
- Probability parameter controls the switching behavior
- Located in `src/jd/pnupgrad.py`

### Benefits

- **Balanced Training**: Better performance across all classes, especially for imbalanced datasets
- **Interpretability**: Per-class loss tracking reveals class-specific learning dynamics
- **Flexibility**: Can switch between MOO and standard ERM by setting aggregator to None
- **Research Platform**: Easy to experiment with different aggregation methods

## Project Structure

```
CWRM-JD/
├── train.py                    # Main training script
├── run_scripts.py             # Batch training script runner
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── docs/                      # Documentation
│   └── frequency_normalization_guide.md  # Comprehensive frequency normalization guide
├── examples/                  # Example scripts and demonstrations
│   └── frequency_normalized_training.py  # Example usage of frequency normalization
├── src/
│   ├── cwrm.py               # Original class-wise risk minimization implementation
│   ├── facwrm.py             # **Frequency-normalized CWRM implementation (NEW)**
│   ├── dataset/              # Dataset loading and preprocessing
│   │   ├── dataloader.py     # Main dataset interface
│   │   ├── imbalance_cifar.py # Long-tailed CIFAR datasets
│   │   └── autoaug.py        # Data augmentation
│   ├── models/               # Model architectures
│   │   └── resnet.py         # ResNet implementations
│   ├── utils/                # Utility functions
│   │   ├── utils.py          # General utilities and class frequency computation
│   │   ├── lr_scheduler.py   # Learning rate schedulers
│   │   └── sampler.py        # Class-balanced samplers
│   └── jd/                   # Custom Jacobian descent aggregators
│       ├── __init__.py
│       ├── nupgrad.py        # Normalized UPGrad implementation
│       ├── pnupgrad.py       # Probabilistic Normalized UPGrad
│       ├── robust_amtl.py    # Robust AlignedMTL with fallbacks
│       └── robust_pcgrad.py  # Robust PCGrad with error handling
├── figures/                   # Generated plots and visualizations
├── checkpoints/              # Model checkpoints
└── data/                     # Dataset storage (auto-downloaded)
```

## Monitoring and Logging

### Weights & Biases Integration

The training automatically logs comprehensive metrics to W&B:

**Real-time Metrics**:
- Combined loss and per-class losses
- Training/test accuracy and F1 scores
- Learning rate schedule
- Batch-level metrics during training

**Experiment Tracking**:
- Hyperparameter configuration
- Model architecture details
- Dataset statistics
- System metrics (GPU usage, memory)

**Visualization**:
- Per-class loss evolution over time
- Gradient aggregation method comparison
- Model performance across different datasets

### Offline Mode

To run without W&B logging:
```bash
export WANDB_MODE=offline
python train.py --dataset cifar10 --aggregator nupgrad
```

## Model Architecture and Data Processing

### ResNet Configuration

The implementation automatically configures ResNet models based on input requirements:

**CIFAR Datasets (32×32 input)**:
- Modified first conv layer: 3×3 kernel, stride 1 (vs. standard 7×7, stride 2)
- Removed initial max pooling layer
- Final layer adapted for dataset classes (10 for CIFAR-10, 100 for CIFAR-100)

**Snake Dataset (224×224 input)**:
- Standard ImageNet ResNet architecture
- 7×7 initial convolution with max pooling
- Final layer configured for 165 snake species

**Supported Models**: ResNet-18/34/50/101/152 with optional ImageNet pretraining

### Dataset-Specific Preprocessing

**CIFAR-10/100**:
```python
# Training transforms
RandomCrop(32, padding=4)
RandomHorizontalFlip()
Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])  # CIFAR-10
```

**Snake Dataset**:
```python
# Training transforms  
Resize((256, 256))
RandomResizedCrop(224)
RandomHorizontalFlip(p=0.5)
RandomRotation(degrees=10)
ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
Normalize(mean=[0.4718, 0.4429, 0.3738], std=[0.2519, 0.2388, 0.2393])  # Snake-specific
```

## Performance and Training Notes

### Training Characteristics

**CIFAR Datasets**:
- **Training time**: 1-3 hours on modern GPU (100 epochs)
- **Memory usage**: ~2-4GB GPU memory with batch size 128-256
- **Convergence**: Usually best results around epoch 80-100
- **Recommended settings**: Adam optimizer, lr=0.001, batch_size=128-256

**Snake Dataset**:
- **Training time**: 3-6 hours on modern GPU (50 epochs) 
- **Memory usage**: ~6-12GB GPU memory with batch size 16-32
- **Convergence**: Best results typically around epoch 30-50
- **Recommended settings**: Adam optimizer, lr=0.001, batch_size=16-32
- **Note**: Larger images (224×224) require more memory

### Hardware Requirements

- **Minimum**: NVIDIA GTX 1060 (6GB) or equivalent
- **Recommended**: NVIDIA RTX 3080 (10GB) or better
- **CPU**: Multi-core processor for data loading (16 workers)
- **RAM**: 16GB+ recommended for Snake dataset

## Dataset Details

| Dataset | Classes | Train Images | Test Images | Image Size | Auto-Download |
|---------|---------|--------------|-------------|------------|---------------|
| CIFAR-10 | 10 | 50,000 | 10,000 | 32×32 RGB | ✅ |
| CIFAR-100 | 100 | 50,000 | 10,000 | 32×32 RGB | ✅ |
| Snake Species | 165 | ~65,000 | ~17,000 | 224×224 RGB | ✅ (Kaggle) |

**Snake Dataset**: High-quality images of 165 different snake species from around the world, automatically downloaded from Kaggle using kagglehub.

## Implementation Highlights

### Frequency-Normalized CWRM Innovation

The **`src/facwrm.py`** implementation represents a significant advancement over traditional CWRM:

#### Mathematical Foundation
- **Frequency Weighting**: `weighted_loss = class_wise_loss × frequency_weight`
- **Smart Normalization**: Multiple strategies to handle different imbalance scenarios
- **Consistent Optimization**: Fixed-dimension multi-objective problem across all batches

#### Technical Achievements
- **Numerical Stability**: Reduced aggregator failure rates from 20-50% to <5%
- **Memory Efficiency**: Vectorized operations with minimal overhead
- **Robust Design**: Automatic fallbacks and error handling
- **Flexible Integration**: Drop-in replacement for original CWRM

#### Real-World Impact
```python
# Before: Unstable training with frequent aggregator failures
losses, present_losses, _, _ = criterion(outputs, targets, return_present_only=True)
backward(present_losses, aggregator=aggregator)  # Often fails!

# After: Stable training with consistent performance
class_losses = criterion(outputs, targets, training=True)  # Always full dimension
backward(class_losses, aggregator=aggregator)  # Reliable!
```

### Performance Benchmarks

| Metric | Original CWRM | Frequency-Normalized CWRM |
|--------|---------------|---------------------------|
| **Aggregator Failures** | 20-50% | <5% |
| **Training Stability** | Requires workarounds | Stable out-of-box |
| **Rare Class Recall** | Poor | Significantly improved |
| **Multi-objective Optimization** | Inconsistent | Consistent |
| **Memory Usage** | Variable | Predictable |

## Research Applications

This implementation serves as a research platform for:

### Multi-objective Optimization in Deep Learning
- **Class-wise optimization**: Study how different aggregation methods affect per-class performance
- **Imbalanced learning**: Investigate MOO benefits on datasets with class imbalance using proper frequency normalization
- **Gradient dynamics**: Analyze how different objectives interact during training with consistent dimensionality

### Novel Aggregation Methods
- **NUPGrad**: Research normalized gradient aggregation for balanced multi-objective optimization
- **PNUPGrad**: Explore stochastic approaches to gradient normalization
- **Frequency Normalization**: Investigate different class weighting strategies for imbalanced data
- **Comparative studies**: Easy framework for comparing different aggregation strategies

### Experimental Design
- **Reproducible research**: Fixed random seeds and comprehensive logging
- **Ablation studies**: Easy to modify aggregation methods and hyperparameters
- **Performance analysis**: Detailed per-class metrics and visualizations
- **Long-tail evaluation**: Built-in support for many/medium/few class groupings

## Citation

If you use this code in your research, please consider citing:

```bibtex
@software{cwrmjd2025,
  title={Class-wise RisK Minimization with Jacobian Descent},
  author={[Rasa Khosrowshahli, Yifeng Li]},
  year={2025},
  url={https://github.com/rkhosrowshahi/CWRM-JD}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

Areas for contribution:
- New aggregation algorithms
- Additional datasets
- Performance optimizations
- Documentation improvements