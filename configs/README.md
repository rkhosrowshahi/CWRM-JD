# Configuration Files

This directory contains YAML configuration files for all experiment configurations.

## Directory Structure

```
configs/
├── cifar10/
│   ├── IF50/
│   │   ├── none/          # Baseline (no aggregator)
│   │   ├── mean/          # Mean aggregator
│   │   ├── upgrad/        # UPGrad aggregator
│   │   ├── amtl/          # AlignedMTL aggregator
│   │   ├── comfort/       # COMFORT (MGDA + UPGrad with beta schedule)
│   │   └── comfort_stable/ # COMFORT with stable MGDA branch
│   ├── IF100/
│   └── IF200/
├── cifar100/
│   └── (same structure)
├── snake12/
├── inat-lt/
├── places-lt/
└── imagenet-lt/
```

Each aggregator directory contains subdirectories for different seeds:
- `seed1/` (seed=1)
- `seed123/` (seed=123)
- `seed999/` (seed=999)
- `seed1234/` (seed=1234)
- `seed12345/` (seed=12345)

## Configuration Differences

### Baseline (none aggregator)
- `autoaug: false`
- `cutout: false`
- `sampler: none`
- Uses linear sum (empirical risk minimization)

### Non-baseline (mean, upgrad, amtl)
- `autoaug: true`
- `cutout: true`
- `sampler: cben`
- Uses class-wise risk minimization with aggregators

## Using Config Files

Each config file contains all parameters needed for training. To use a config file with `train.py`, you would need to either:

1. Manually convert YAML to command-line arguments
2. Use a config loader script (not included)
3. Reference the config values when running training commands

Example config location: `configs/cifar10/IF50/mean/seed123/config.yaml`

## WandB Configuration

- **Entity**: `rasa_research`
- **Project**: `mo-ltl-with-cwrm`
- **Name**: Format: `{DATASET}_{IF}_{AGGREGATOR}_{SEED}` (e.g., `CIFAR10_IF50_mean_seed123`)
- **Group**: Format: `{DATASET}_{IF}_{AGGREGATOR}` (same for all seeds in a group)
