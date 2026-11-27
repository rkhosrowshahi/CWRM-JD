"""
Helper script to run Class Clustering training with common configurations
"""

import subprocess
import sys
import argparse

def run_grouping_experiment(runs=5, dataset='cifar10', imb_factor=None, aggregator='pcgrad', 
                           epochs=200, batch_size=256, seed=42, arch='resnet32', **kwargs):
    """
    Run a Class Clustering experiment with specified parameters
    
    Args:
        runs: Number of runs
        dataset: Dataset to use ('cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt', etc.)
        imb_factor: Imbalance factor for long-tail datasets (50, 100, 200)
        aggregator: Multi-objective aggregation method
        epochs: Number of training epochs
        seed: Random seed for reproducibility
        arch: Model architecture
        **kwargs: Additional arguments to pass to train_grouping.py
    """
    
    cmd = [
        sys.executable, 'train_grouping.py',
        '--dataset', dataset,
        '--agg', aggregator,
        '--epochs', str(epochs),
        '--arch', arch,
        '--batch_size', str(batch_size),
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
    
    # Add Class Clustering specific parameters with reasonable defaults
    params = {
        'cluster_classes': kwargs.get('cluster_classes', True),
        'cluster_k': kwargs.get('cluster_k', 4),
        'bcl_temp': kwargs.get('bcl_temp', 0.1),
        'bcl_in_moo': kwargs.get('bcl_in_moo', False),
        'bcl_lambda': kwargs.get('bcl_lambda', 0.5),
        'weight_scheduler': kwargs.get('weight_scheduler', None),
        'norm_strategy': kwargs.get('norm_strategy', 'none'),
        'sampler': kwargs.get('sampler', 'none'),
        'autoaug': kwargs.get('autoaug', False),
        'cutout': kwargs.get('cutout', False),
        'sampler_milestones': kwargs.get('sampler_milestones', '50,100'),
        'use_js': kwargs.get('use_js', False),
        'js_in_moo': kwargs.get('js_in_moo', False),
        'js_temp': kwargs.get('js_temp', 1.0),
        'js_lambda': kwargs.get('js_lambda', 0.1),
    }

    boolean_params = ['cluster_classes', 'autoaug', 'cutout', 'use_js', 'bcl_in_moo', 'js_in_moo']
    
    # Add boolean flags
    for param in boolean_params:
        if params[param]:
            cmd.append(f'--{param}')
    
    # Add value parameters
    for param, value in params.items():
        if param not in boolean_params and value is not None:
            cmd.extend([f'--{param}', str(value)])
    
    # Add any additional kwargs
    for key, value in kwargs.items():
        if key not in params:
            if isinstance(value, bool) and value:
                cmd.append(f'--{key}')
            elif not isinstance(value, bool) and value is not None:
                cmd.extend([f'--{key}', str(value)])
    
    print(f"Running command: {' '.join(cmd)}")
    
    # Run the command
    for run in range(runs):
        print(f"Running run {run+1}/{runs}")
        try:
            result = subprocess.run(cmd, check=True)
            print(f"Run {run+1} completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"Error running experiment run {run+1}: {e}")
            return e.returncode
        except KeyboardInterrupt:
            print("Experiment interrupted by user")
            return 1
    
    print(f"All {runs} runs completed successfully")
    return 0


def main():
    parser = argparse.ArgumentParser(description='Run Class Clustering experiments')
    
    # Predefined experiment configurations
    parser.add_argument('--experiment', type=str, choices=[
        'cifar10_balanced', 'cifar10_lt_50', 'cifar10_lt_100', 'cifar10_lt_200',
        'cifar100_balanced', 'cifar100_lt_50', 'cifar100_lt_100', 'cifar100_lt_200',
        'snake12_balanced', 'snake135_balanced'
    ], help='Predefined experiment configuration', required=True)

    parser.add_argument('--runs', type=int, default=5,
                        help='Number of runs')
    
    # Individual parameters
    parser.add_argument('--dataset', type=str, default='cifar10-lt',
                       choices=['cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt', 
                               'snake', 'snake12', 'inat-lt', 'places-lt', 'imagenet-lt'])
    parser.add_argument('--imb_factor', type=int, default=None)
    parser.add_argument('--agg', '--aggregator', type=str, default='amtl',
                       choices=['none', 'mean', 'upgrad', 'pcgrad', 'pcgrad_robust', 'amtl', 'amtl_robust', 
                               'amtl_adaptive', 'nashmtl', 'imtlg', 'mgda', 'cagrad', 'dualproj', 'nupgrad', 'pnupgrad', 'svd_pga', 'osnmf_pga'])
    parser.add_argument('--arch', type=str, default='resnet32',
                       choices=['resnet18', 'resnet32', 'resnet32_bcl', 'resnet34', 'resnet50', 
                               'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x8d', 'resnext101_64x4d'])
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=256)
    
    # Class Clustering parameters
    parser.add_argument('--cluster_classes', default=False, action='store_true',
                       help='Whether to cluster classes')
    parser.add_argument('--cluster_k', type=int, default=4,
                       help='Initial number of clusters')
    
    # Loss and criterion parameters
    parser.add_argument('--criterion', type=str, default='cwrm',
                       choices=['cwrm', 'facwrm', 'cfacwrm'])
    parser.add_argument('--norm_strategy', type=str, default='none',
                       choices=['inverse_sqrt', 'inverse', 'balanced', 'effective_numbers', 'log_balanced', 'none'])
    
    # BCL parameters
    parser.add_argument('--bcl_temp', type=float, default=0.1)
    parser.add_argument('--bcl_in_moo', default=False, action='store_true')
    parser.add_argument('--bcl_lambda', type=float, default=0.5)
    
    # Weight scheduler
    parser.add_argument('--weight_scheduler', type=str, default=None,
                       choices=['afpw', 'acw', 'log', 'inverse', 'aifw'])
    
    # Data augmentation
    parser.add_argument('--autoaug', default=False, action='store_true')
    parser.add_argument('--cutout', default=False, action='store_true')
    
    # Sampling strategy
    parser.add_argument('--sampler', type=str, default='none',
                       choices=['none', 'ib', 'cb', 'en', 'cben', 'logcb', 'pw', 'ms'])
    
    parser.add_argument('--sampler_milestones', type=str, default='50,100',
                        help='Milestones for sampler')

    # Janson-Shannon Divergence
    parser.add_argument('--use_js', default=False, action='store_true',
                        help='Whether to use JS loss')
    parser.add_argument('--js_in_moo', default=False, action='store_true',
                        help='Whether to use JS in MOO or add to gradient aggregation')
    parser.add_argument('--js_temp', type=float, default=1.0,
                        help='JS temperature')
    parser.add_argument('--js_lambda', type=float, default=0.1,
                        help='JS lambda')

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
            'snake12_balanced': {'dataset': 'snake12', 'imb_factor': None},
            'snake135_balanced': {'dataset': 'snake', 'imb_factor': None},
        }
        
        config = exp_configs[args.experiment]
        config.update({
            'aggregator': args.agg,
            'arch': args.arch,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'cluster_classes': args.cluster_classes,
            'cluster_k': args.cluster_k,
            'criterion': args.criterion,
            'norm_strategy': args.norm_strategy,
            'bcl_temp': args.bcl_temp,
            'bcl_in_moo': args.bcl_in_moo,
            'bcl_lambda': args.bcl_lambda,
            'weight_scheduler': args.weight_scheduler,
            'autoaug': args.autoaug,
            'cutout': args.cutout,
            'sampler': args.sampler,
            'sampler_milestones': args.sampler_milestones,
            'use_js': args.use_js,
            'js_in_moo': args.js_in_moo,
            'js_temp': args.js_temp,
            'js_lambda': args.js_lambda,
            'runs': args.runs,
        })
        
        return run_grouping_experiment(**config)
    
    else:
        # Use individual parameters
        return run_grouping_experiment(
            dataset=args.dataset,
            imb_factor=args.imb_factor,
            aggregator=args.agg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            arch=args.arch,
            cluster_classes=args.cluster_classes,
            cluster_k=args.cluster_k,
            criterion=args.criterion,
            norm_strategy=args.norm_strategy,
            bcl_temp=args.bcl_temp,
            bcl_in_moo=args.bcl_in_moo,
            bcl_lambda=args.bcl_lambda,
            weight_scheduler=args.weight_scheduler,
            autoaug=args.autoaug,
            cutout=args.cutout,
            sampler=args.sampler,
            sampler_milestones=args.sampler_milestones,
            use_js=args.use_js,
            js_in_moo=args.js_in_moo,
            js_temp=args.js_temp,
            js_lambda=args.js_lambda,
            runs=args.runs,
        )


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
