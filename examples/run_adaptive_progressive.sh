#!/bin/bash

# Example commands to run adaptive progressive training on different datasets
# This demonstrates the new adaptive progressive sampling strategy

echo "Running Adaptive Progressive Training Examples..."

# Example 1: CIFAR-10-LT with conservative settings (more time for tail classes)
echo "Example 1: Conservative adaptive training (difficulty_factor=3.0)"
python train.py \
  --dataset cifar10-lt \
  --imb_factor 100 \
  --sampler adaptive_progressive \
  --difficulty_factor 3.0 \
  --min_epochs_per_stage 15 \
  --classes_per_stage 2 \
  --criterion progressive_cwrm \
  --agg pcgrad \
  --arch resnet18 \
  --batch_size 128 \
  --epochs 120 \
  --lr 0.1 \
  --scheduler warmup_multistep \
  --milestones "80,100" \
  --seed 42 \
  --data_dir ./data \
  --save_dir ./checkpoints

echo ""
echo "Example 2: Balanced adaptive training (difficulty_factor=2.0)"
python train.py \
  --dataset cifar10-lt \
  --imb_factor 100 \
  --sampler adaptive_progressive \
  --difficulty_factor 2.0 \
  --min_epochs_per_stage 10 \
  --classes_per_stage 3 \
  --criterion progressive_cwrm \
  --agg pcgrad \
  --arch resnet18 \
  --batch_size 128 \
  --epochs 120 \
  --lr 0.1 \
  --scheduler warmup_multistep \
  --milestones "80,100" \
  --seed 42 \
  --data_dir ./data \
  --save_dir ./checkpoints

echo ""
echo "Example 3: Aggressive adaptive training (difficulty_factor=1.5)"
python train.py \
  --dataset cifar10-lt \
  --imb_factor 100 \
  --sampler adaptive_progressive \
  --difficulty_factor 1.5 \
  --min_epochs_per_stage 8 \
  --classes_per_stage 4 \
  --criterion progressive_cwrm \
  --agg pcgrad \
  --arch resnet18 \
  --batch_size 128 \
  --epochs 120 \
  --lr 0.1 \
  --scheduler warmup_multistep \
  --milestones "80,100" \
  --seed 42 \
  --data_dir ./data \
  --save_dir ./checkpoints

echo ""
echo "Example 4: CIFAR-100-LT (more classes, shows better scalability)"
python train.py \
  --dataset cifar100-lt \
  --imb_factor 100 \
  --sampler adaptive_progressive \
  --difficulty_factor 2.5 \
  --min_epochs_per_stage 12 \
  --classes_per_stage 5 \
  --criterion progressive_cwrm \
  --agg pcgrad \
  --arch resnet18 \
  --batch_size 128 \
  --epochs 200 \
  --lr 0.1 \
  --scheduler warmup_multistep \
  --milestones "140,170" \
  --seed 42 \
  --data_dir ./data \
  --save_dir ./checkpoints

echo "All adaptive progressive training examples completed!"
echo ""
echo "Key features demonstrated:"
echo "- Automatic epoch allocation based on class difficulty"
echo "- Intelligent staging without manual milestone configuration"
echo "- Adaptive progression that gives more time to tail classes"
echo "- Scalability to datasets with many classes (CIFAR-100)"
