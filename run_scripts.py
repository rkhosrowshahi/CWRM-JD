import argparse
import subprocess
import sys
import time
from datetime import datetime

def run_command(command, description=""):
    """
    Run a command and handle output/errors.
    
    Args:
        command: Shell command to execute
        description: Description of the command for logging
        
    Returns:
        Return code of the command
    """
    print(f"\n{'='*60}")
    print(f"Starting: {description}")
    print(f"Command: {command}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
    
    try:
        # Run the command
        result = subprocess.run(command, shell=True, capture_output=False, text=True)
        
        if result.returncode == 0:
            print(f"✅ Successfully completed: {description}")
        else:
            print(f"❌ Failed with return code {result.returncode}: {description}")
            
    except Exception as e:
        print(f"❌ Error running command: {e}")
    
    print(f"\nCompleted: {description} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    return result.returncode if 'result' in locals() else 1

def main(args):
    # Configuration
    config = {
        'dataset': args.dataset,
        'imb_factor': args.imb_factor,
        'arch': args.arch,
        'batch_size': 256,
        'optimizer': 'sgd',
        'lr': args.lr,
        'epochs': 200,
        'milestones': args.milestones,
        'autoaug': args.autoaug,
        'cutout': args.cutout,
        'scheduler': args.scheduler,
        'wd': args.wd,
        'num_workers': args.num_workers,
        'criterion': args.criterion,
        'norm_strategy': args.norm_strategy,
        'sampler_milestones': args.sampler_milestones,
        'classes_per_stage': args.classes_per_stage,
        'initial_classes': args.initial_classes,
        'min_epochs_per_stage': args.min_epochs_per_stage
    }
    
    # Define aggregators to test
    aggregators = args.aggs.split(',')

    sampler = args.sampler
    
    # Build base command
    base_cmd = (f"python train.py --dataset {config['dataset']} "
                f"--imb_factor {config['imb_factor']} "
                f"--arch {config['arch']} "
                f"--batch_size {config['batch_size']} "
                f"--pretrained --lr {config['lr']} --optimizer {config['optimizer']} "
                f"--epochs {config['epochs']} --sampler {sampler} --milestones {config['milestones']} --sampler_milestones {config['sampler_milestones']} --classes_per_stage {config['classes_per_stage']} --initial_classes {config['initial_classes']} --min_epochs_per_stage {config['min_epochs_per_stage']} "
                f"--scheduler {config['scheduler']} --wd {config['wd']} --num_workers {config['num_workers']} "
                f"--criterion {config['criterion']} --norm_strategy {config['norm_strategy']}")
                
    if config['autoaug']:
        base_cmd += " --autoaug"
    if config['cutout']:
        base_cmd += " --cutout"
    
    # Create commands for each aggregator
    commands = []
    for agg in aggregators:
        cmd = base_cmd
        desc = f"{config['dataset']} training with imbalance factor {config['imb_factor']}"
        
        if agg:
            cmd += f" --agg {agg}"
            desc += f" and {agg} aggregator"
        
        commands.append({"cmd": cmd, "desc": desc})
    
    # Additional seed values to try
    SEEDS = [42, 123, 456, 789, 1234]
    
    print("Starting sequential execution of training commands...")
    print(f"Total commands to run: {len(commands) * len(SEEDS)}")
    
    for seed_idx in range(args.start_idx, len(SEEDS)): # start_idx is the index of the seed to start with 
        seed = SEEDS[seed_idx]

        print(f"\n🌱 Starting experiments with seed {seed}")
        print("-" * 50)
        
        for i, command_info in enumerate(commands, 1):
            cmd_with_seed = command_info["cmd"] + f" --seed {seed}"
            desc = f"[Seed {seed}] [{i}/{len(commands)}] {command_info['desc']}"
            run_command(cmd_with_seed, desc)
    
    print("\n" + "="*80)
    print("🎉 ALL EXPERIMENTS COMPLETED!")
    print("="*80)

if __name__ == "__main__":
    start_time = datetime.now()
    print(f"🚀 Script started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    parser = argparse.ArgumentParser(description='Run training scripts')
    parser.add_argument('--arch', type=str, default='resnet32', help='Model architecture')
    parser.add_argument('--dataset', type=str, default='cifar10-lt', help='Dataset to use')
    parser.add_argument('--imb_factor', type=int, default=50, help='Imbalance factor')
    parser.add_argument('--sampler', type=str, default='none', help='Sampler name', 
                        choices=['none', 'ib', 'cb', 'en', 'cben', 'cbc', 'progressive', 'adaprogressive', 'adapg'])
    parser.add_argument('--sampler_milestones', type=str, default='50,100', help='Milestones for sampler')
    parser.add_argument('--classes_per_stage', type=int, default=3, help='Number of classes to add per stage (K) for enhanced progressive sampler')
    parser.add_argument('--initial_classes', type=int, default=3, help='Number of initial head classes for enhanced progressive sampler')
    parser.add_argument('--min_epochs_per_stage', type=int, default=5, help='Minimum epochs per stage for adaptive progressive sampler')
    parser.add_argument('--aggs', type=str, default="none, mean, upgrad, nupgrad, pnupgrad", 
                        help='The list of aggregator names, separated by commas')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--milestones', type=str, default="160,180", help='Milestones for learning rate scheduler')
    parser.add_argument('--autoaug', default=False, action='store_true', help='Use AutoAug')
    parser.add_argument('--cutout', default=False, action='store_true', help='Use Cutout')
    parser.add_argument('--scheduler', type=str, default='warmup_multistep', help='Scheduler name', 
                        choices=['none', 'cosine', 'cosine_warmrestarts', 'warmup10_cosine', 'warmup20_cosine', 'multistep', 'warmup_multistep', 'warmup_poly', 'warmup_ier'])
    parser.add_argument('--start_idx', type=int, default=0, help='Start seed index for random number generator')
    parser.add_argument('--wd', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of workers')
    parser.add_argument('--criterion', type=str, default='cwrm', help='Criterion name', 
                        choices=['cwrm', 'pcwrm', 'pgcwrm', 'facwrm', 'cfacwrm', 'cwrm_bcl'])
    parser.add_argument('--norm_strategy', type=str, default='none', help='Normalization strategy', 
                        choices=['none', 'inverse', 'inverse_sqrt', 'balanced', 'effective_numbers', 'log_balanced'])
    args = parser.parse_args()

    try:
        main(args)
    except KeyboardInterrupt:
        print("\n⚠️  Script interrupted by user")
    except Exception as e:
        print(f"\n❌ Script failed with error: {e}")
    finally:
        end_time = datetime.now()
        duration = end_time - start_time
        print(f"\n⏰ Total execution time: {duration}")
