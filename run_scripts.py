import argparse
import subprocess
import sys
import time
from datetime import datetime

def run_command(command, description=""):
    """Run a command and handle output/errors"""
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
    dataset = args.dataset
    # Active commands from scripts.bat (uncommented lines)
    base_commands = [
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200",
            "desc": f"{dataset} training with imbalance factor 50"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg mean",
            "desc": f"{dataset} training with imbalance factor 50 and mean aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg upgrad",
            "desc": f"{dataset} training with imbalance factor 50 and upgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg nupgrad",
            "desc": f"{dataset} training with imbalance factor 50 and nupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg pnupgrad",
            "desc": f"{dataset} training with imbalance factor 50 and pnupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 50 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg pnupgrad",
            "desc": f"{dataset} training with imbalance factor 50 and pnupgrad aggregator"
        }, # 100
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200",
            "desc": f"{dataset} training with imbalance factor 100"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg mean",
            "desc": f"{dataset} training with imbalance factor 100 and mean aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg mean",
            "desc": f"{dataset} training with imbalance factor 100 and mean aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg upgrad",
            "desc": f"{dataset} training with imbalance factor 100 and upgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg upgrad",
            "desc": f"{dataset} training with imbalance factor 100 and upgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg nupgrad",
            "desc": f"{dataset} training with imbalance factor 100 and nupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg nupgrad",
            "desc": f"{dataset} training with imbalance factor 100 and nupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg pnupgrad",
            "desc": f"{dataset} training with imbalance factor 100 and pnupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 100 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg pnupgrad",
            "desc": f"{dataset} training with imbalance factor 100 and pnupgrad aggregator"
        }, # 200
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200",
            "desc": f"{dataset} training with imbalance factor 200"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg mean",
            "desc": f"{dataset} training with imbalance factor 200 and mean aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg mean",
            "desc": f"{dataset} training with imbalance factor 200 and mean aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg upgrad",
            "desc": f"{dataset} training with imbalance factor 200 and upgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg upgrad",
            "desc": f"{dataset} training with imbalance factor 200 and upgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg nupgrad",
            "desc": f"{dataset} training with imbalance factor 200 and nupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg nupgrad",
            "desc": f"{dataset} training with imbalance factor 200 and nupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.1 --optimizer sgd --epoch 200 --agg pnupgrad",
            "desc": f"{dataset} training with imbalance factor 200 and pnupgrad aggregator"
        },
        {
            "cmd": f"python train.py --dataset {dataset} --imbalance_factor 200 --model resnet34 --batch_size 256 --pretrained --lr 0.001 --optimizer sgd --epoch 200 --agg pnupgrad",
            "desc": f"{dataset} training with imbalance factor 200 and pnupgrad aggregator"
        },
    ]
    
    # Additional seed values to try
    SEEDS = [42, 123, 456, 789, 1234]
    
    print("🚀 Starting sequential execution of training commands...")
    print(f"Total commands to run: {len(base_commands) * (1 + len(SEEDS))}")
    
    for seed in SEEDS:
        print(f"\n🌱 Starting experiments with seed {seed}")
        print("-" * 50)
        
        for i, command_info in enumerate(base_commands, 1):
            # Replace seed 42 with new seed
            new_cmd = command_info["cmd"] + f" --seed {seed}"
            desc = f"[Seed {seed}] [{i}/{len(base_commands)}] {command_info['desc']}"
            run_command(new_cmd, desc)
    
    print("\n" + "="*80)
    print("🎉 ALL EXPERIMENTS COMPLETED!")
    print("="*80)

if __name__ == "__main__":
    start_time = datetime.now()
    print(f"🚀 Script started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    parser = argparse.ArgumentParser(description='Run training scripts')
    parser.add_argument('--dataset', type=str, default='cifar100-lt', choices=['cifar10-lt', 'cifar100-lt'], help='Dataset to use')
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
