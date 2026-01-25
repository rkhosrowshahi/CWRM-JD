# Running Experiments from Config Files

This directory contains configuration files and scripts to run experiments sequentially.

## Quick Start

### Run CIFAR10 IF200 seed1 for all methods:

```bash
python run_configs.py --config_file configs/run_configs.yaml
```

### Preview commands without running (dry run):

```bash
python run_configs.py --config_file configs/run_configs.yaml --dry_run
```

### Stop on first error:

```bash
python run_configs.py --config_file configs/run_configs.yaml --stop_on_error
```

## Configuration File Format

The `run_configs.yaml` file lists experiments to run:

```yaml
experiments:
  - name: "Experiment Name"
    config_path: "configs/DATASET/IF/AGGREGATOR/SEED/config.yaml"
```

## Creating Custom Run Configs

You can create your own YAML files with different experiment combinations:

1. Create a new YAML file (e.g., `configs/my_experiments.yaml`)
2. List the config paths you want to run
3. Run: `python run_configs.py --config_file configs/my_experiments.yaml`

## Script Options

- `--config_file`: Path to YAML file with experiment list (default: `configs/run_configs.yaml`)
- `--dry_run`: Preview commands without executing
- `--script`: Path to training script (default: `train.py`)
- `--stop_on_error`: Stop execution if an experiment fails
