#!/bin/bash

# Example command to run enhanced progressive training on CIFAR-10-LT
# This demonstrates the new enhanced progressive sampling strategy

echo "Running Enhanced Progressive Training on CIFAR-10-LT..."

python train.py \
  --dataset cifar10-lt \
  --imb_factor 100 \
  --sampler enhanced_progressive \
  --sampler_milestones "20,40,60,80,100" \
  --classes_per_stage 2 \
  --initial_classes 3 \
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

echo "Training completed!"
echo ""
echo "Configuration used:"
echo "- Enhanced Progressive Sampler with K=2 classes per stage"
echo "- Starting with 3 head classes"
echo "- Adding 2 classes at epochs: 20, 40, 60, 80, 100"
echo "- Progressive CWRM criterion (consolidates previous losses)"
echo "- PCGrad aggregator for multi-objective optimization"
