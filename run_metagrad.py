"""
Helper script to run MetaGradCluster training with common configurations
"""

import subprocess
import sys
import argparse

def run_metagrad_experiment(dataset='cifar10', imb_factor=None, aggregator='pcgrad', 
                           epochs=200, seed=42, arch='resnet18', **kwargs):
    """
    Run a MetaGradCluster experiment with specified parameters
    
    Args:
        dataset: Dataset to use ('cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt')
        imb_factor: Imbalance factor for long-tail datasets (50, 100, 200)
        aggregator: Multi-objective aggregation method
        epochs: Number of training epochs
        seed: Random seed for reproducibility
        **kwargs: Additional arguments to pass to train_meta.py
    """
    
    cmd = [
        sys.executable, 'train_meta.py',
        '--dataset', dataset,
        '--agg', aggregator,
        '--epochs', str(epochs),
        '--seed', str(seed),
        '--arch', arch,
        '--batch_size', '256',
        '--lr', '0.1',
        '--optimizer', 'sgd',
        '--scheduler', 'warmup_multistep',
        '--milestones', '160,180',
        '--criterion', 'cwrm',
        '--num_workers', '0',
        '--save_dir', './checkpoints'
    ]
    
    # Add imbalance factor if specified
    if imb_factor is not None:
        cmd.extend(['--imb_factor', str(imb_factor)])
    
    # Add MetaGradCluster specific parameters with reasonable defaults
    meta_params = {
        'meta_alpha': kwargs.get('meta_alpha', 0.9),
        'meta_clustering_interval': kwargs.get('meta_clustering_interval', 10),
        'meta_initial_groups': kwargs.get('meta_initial_groups', 4),
        'meta_tau_split': kwargs.get('meta_tau_split', 0.8),
        'meta_tau_merge': kwargs.get('meta_tau_merge', 0.3),
        'meta_fairness_weight': kwargs.get('meta_fairness_weight', 0.1),
        'meta_min_cluster_size': kwargs.get('meta_min_cluster_size', 2),
    }
    
    for param, value in meta_params.items():
        cmd.extend([f'--{param}', str(value)])
    
    # Add any additional kwargs
    for key, value in kwargs.items():
        if key not in meta_params and not key.startswith('meta_'):
            cmd.extend([f'--{key}', str(value)])
    
    print(f"Running command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"Error running experiment: {e}")
        return e.returncode
    except KeyboardInterrupt:
        print("Experiment interrupted by user")
        return 1


def main():
    parser = argparse.ArgumentParser(description='Run MetaGradCluster experiments')
    
    # Predefined experiment configurations
    parser.add_argument('--experiment', type=str, choices=[
        'cifar10_balanced', 'cifar10_lt_50', 'cifar10_lt_100', 'cifar10_lt_200',
        'cifar100_balanced', 'cifar100_lt_50', 'cifar100_lt_100', 'cifar100_lt_200'
    ], help='Predefined experiment configuration')
    
    # Individual parameters
    parser.add_argument('--dataset', type=str, default='cifar10',
                       choices=['cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt'])
    parser.add_argument('--imb_factor', type=int, default=None)
    parser.add_argument('--agg', '--aggregator', type=str, default='pcgrad',
                       choices=['pcgrad', 'amtl', 'upgrad', 'mean'])
    parser.add_argument('--arch', type=str, default='resnet18',
                       choices=['resnet18', 'resnet32', 'resnet32_bcl', 'resnet34', 'resnet50', 
                                'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x8d', 'resnext101_64x4d'])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    
    # MetaGradCluster parameters
    parser.add_argument('--meta_alpha', type=float, default=0.9)
    parser.add_argument('--meta_clustering_interval', type=int, default=10)
    parser.add_argument('--meta_initial_groups', type=int, default=4)
    parser.add_argument('--meta_tau_split', type=float, default=0.8)
    parser.add_argument('--meta_tau_merge', type=float, default=0.3)
    parser.add_argument('--meta_fairness_weight', type=float, default=0.1)
    parser.add_argument('--meta_min_cluster_size', type=int, default=2)
    
    args = parser.parse_args()
    
    # Predefined experiments
    if args.experiment:
        exp_configs = {
            'cifar10_balanced': {'dataset': 'cifar10', 'imb_factor': None},
            'cifar10_lt_50': {'dataset': 'cifar10-lt', 'imb_factor': 50},
            'cifar10_lt_100': {'dataset': 'cifar10-lt', 'imb_factor': 100},
            'cifar10_lt_200': {'dataset': 'cifar10-lt', 'imb_factor': 200},
            'cifar100_balanced': {'dataset': 'cifar100', 'imb_factor': None},
            'cifar100_lt_50': {'dataset': 'cifar100-lt', 'imb_factor': 50},
            'cifar100_lt_100': {'dataset': 'cifar100-lt', 'imb_factor': 100},
            'cifar100_lt_200': {'dataset': 'cifar100-lt', 'imb_factor': 200},
        }
        
        config = exp_configs[args.experiment]
        config.update({
            'aggregator': args.aggregator,
            'arch': args.arch,
            'epochs': args.epochs,
            'seed': args.seed,
            'meta_alpha': args.meta_alpha,
            'meta_clustering_interval': args.meta_clustering_interval,
            'meta_initial_groups': args.meta_initial_groups,
            'meta_tau_split': args.meta_tau_split,
            'meta_tau_merge': args.meta_tau_merge,
            'meta_fairness_weight': args.meta_fairness_weight,
            'meta_min_cluster_size': args.meta_min_cluster_size,
        })
        
        return run_metagrad_experiment(**config)
    
    else:
        # Use individual parameters
        return run_metagrad_experiment(
            dataset=args.dataset,
            imb_factor=args.imb_factor,
            aggregator=args.aggregator,
            epochs=args.epochs,
            seed=args.seed,
            arch=args.arch,
            meta_alpha=args.meta_alpha,
            meta_clustering_interval=args.meta_clustering_interval,
            meta_initial_groups=args.meta_initial_groups,
            meta_tau_split=args.meta_tau_split,
            meta_tau_merge=args.meta_tau_merge,
            meta_fairness_weight=args.meta_fairness_weight,
            meta_min_cluster_size=args.meta_min_cluster_size,
        )


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
