#!/bin/bash

# Progressive Grouping Training Script
# This script runs the ProgressiveGroupingClassWiseCrossEntropy (PGCWRM) 
# with AdaptiveProgressiveGroupingClassSampler (adagprogressive)

echo "=== Progressive Grouping Training Script ==="
echo "Running PGCWRM with adagprogressive sampler"
echo ""

# Check if CUDA is available
if python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    echo "CUDA is available - using GPU training"
    export CUDA_VISIBLE_DEVICES=0
else
    echo "CUDA not available - using CPU training"
fi

# Create checkpoints directory if it doesn't exist
mkdir -p ../checkpoints

# Create figures directory if it doesn't exist
mkdir -p ../figures

# Run the training script
echo "Starting progressive grouping training..."
python progressive_grouping_training.py

echo ""
echo "Training completed!"
echo "Checkpoints saved in ../checkpoints/"
echo "Training curves saved in ../figures/"
