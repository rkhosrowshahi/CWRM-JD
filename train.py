"""
Multi-Objective ResNet-18 Training on CIFAR with Intra-Class Cross-Entropy

This script trains a ResNet-18 model on CIFAR-10 or CIFAR-100 using multi-objective 
optimization where each objective is the intra-class cross-entropy loss.
"""

import argparse
from datetime import datetime
import os
import random
import time
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
import logging
from torch.utils.data import DataLoader
from torchjd.autojac import backward, jac_to_grad
from torchjd.aggregation import UPGrad, PCGrad, Mean, IMTLG, DualProj
from sklearn.metrics import f1_score
from src.objectives.bcl import BalSCL
from src.progressive import ProgressiveClassAddition
from src.dataset.dataloader import get_dataset
from src.jd import NUPGrad, PNUPGrad, OSNMFPGA, SVDPGA, AlignedMTL, MGDA, COMFORT
from src.cwrm import ClassWiseRiskMinimizationLoss, EmpiricalRiskMinimizationLoss
from src.facwrm import FrequencyNormalizedCWRM, ConsistentFrequencyNormalizedCWRM, compute_class_frequencies_from_dataset
from src.utils.utils import *
from src.utils.sampler import get_sampler
# Set environment variables for better CUDA error handling
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Enable synchronous CUDA error reporting
# os.environ['TORCH_USE_CUDA_DSA'] = '1'    # Enable device-side assertions


def cleanup_gpu_memory():
    """Clean up GPU memory after gradient computations."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def log_memory_usage(logger, stage=""):
    """Log current GPU memory usage for debugging."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        logger.debug(f"GPU Memory {stage}: Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")

# Global step for gradient_similarity / gradient_conflict hooks
_global_step = 0

def print_gd_similarity(module, inputs: tuple[torch.Tensor, ...], weights: torch.Tensor) -> None:
    """
    Hook function to compute and log cosine similarity between weighted and mean gradients.
    
    This function is registered as a forward hook to monitor how similar the weighted
    aggregated gradient (from multi-task learning) is to the simple average gradient.
    Higher similarity indicates the aggregator is producing gradients close to uniform
    averaging, while lower similarity suggests more task-specific weighting.
    
    Args:
        module: Weighting module instance (hook is registered on aggregator.weighting)
        inputs: Tuple containing gradient matrix of shape (num_tasks, num_params)
        weights: Tensor of shape (num_tasks,) containing task weights
        
    Returns:
        None
    """
    matrix = inputs[0]
    # Compute mean gradient (simple average across tasks)
    gd_output = matrix.mean(dim=0)
    # Compute weighted aggregated gradient
    # matrix shape: [num_tasks, num_params], weights shape: [num_tasks]
    weighted_grad = (matrix.T @ weights)  # Shape: [num_params]
    similarity = torch.nn.functional.cosine_similarity(weighted_grad, gd_output, dim=0)
    similarity_value = similarity.item()
    # print(f"Cosine similarity: {similarity_value:.4f}")
    if wandb.run is not None:
        wandb.log({"Train/gradient_similarity": similarity_value}, step=_global_step)


def print_gd_gradient_conflict(module, inputs: tuple[torch.Tensor, ...], weights: torch.Tensor) -> None:
    """
    Hook to measure multi-task gradient conflict via inner products between task gradients.

    For gradient rows g_0,...,g_{T-1}, logs the mean inner product over distinct pairs
    (i < j) and a conflict energy: mean of max(0, -(g_i · g_j)), which is zero when all
    pairwise dots are non-negative and grows when gradients oppose each other.

    Args:
        module: Weighting module (hook is registered on aggregator.weighting)
        inputs: Tuple whose first element is the gradient matrix of shape (num_tasks, num_params)
        weights: Task weights (unused; kept for forward hook signature compatibility)
    """
    del weights  # same signature as print_gd_similarity; not needed for pairwise task dots
    matrix = inputs[0]
    num_tasks = matrix.size(0)
    if num_tasks < 2:
        return
    gram = matrix @ matrix.T  # [T, T], gram[i, j] = g_i · g_j
    iu, ju = torch.triu_indices(num_tasks, num_tasks, offset=1, device=gram.device)
    pairwise = gram[iu, ju]
    mean_inner = pairwise.mean().item()
    conflict_energy = torch.nn.functional.relu(-pairwise).mean().item()
    if wandb.run is not None:
        wandb.log(
            {
                "Train/gradient_pairwise_inner_mean": mean_inner,
                "Train/gradient_conflict_energy": conflict_energy,
            },
            step=_global_step,
        )


def train_epoch(model, train_loader, criterion, bcl_criterion, optimizer, aggregator, progressive, num_classes, epoch, global_step, device, args):
    """Train for one epoch. Global step is incremented only here (per batch) and exposed as global_step."""
    global _global_step
    running_class_losses = np.zeros(num_classes)
    running_total_loss = 0.0
    model.train()
    running_accuracy = 0.0
    total_samples = 0
    num_batches = len(train_loader)

    # Track per-class correct predictions and totals for per-class accuracy calculation
    class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)
    bcl_loss = 0
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        batch_size = targets.size(0)
        # print(f'Targets: {targets}')
        # counter = Counter(targets.tolist())
        # class_counts = [counter.get(i, 0) for i in range(num_classes)]
        # print(f'Class counts: {class_counts}')
        # Forward pass
        optimizer.zero_grad()
        # Compute multi-objective losses and backward pass via torchjd
        if isinstance(inputs, list):
                inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
                batch_num_classes = torch.unique(targets).numel()
                inputs, targets = inputs.to(device), targets.to(device)
                
                # When using progressive learning, remap targets to contiguous range [0, num_classes-1]
                if progressive is not None:
                    unique_targets = torch.unique(targets)
                    # Create mapping from original target values to contiguous indices
                    target_mapping = {old_val.item(): new_val for new_val, old_val in enumerate(unique_targets)}
                    # Apply the mapping to targets
                    remapped_targets = torch.zeros_like(targets)
                    for old_val, new_val in target_mapping.items():
                        remapped_targets[targets == old_val] = new_val
                    targets = remapped_targets
                
                features, logits, centers = model(inputs)
                centers = centers[:batch_num_classes]
                _, f2, f3 = torch.split(features, [batch_size, batch_size, batch_size], dim=0)
                features = torch.cat([f2.unsqueeze(1), f3.unsqueeze(1)], dim=1)
                logits, _, __ = torch.split(logits, [batch_size, batch_size, batch_size], dim=0)

                bcl_loss = bcl_criterion(centers, features, targets, batch_num_classes)
                all_class_losses, present_class_losses, total_loss, present_class_indices = criterion(logits, targets, return_present_only=True) # for backward pass and logging
                losses = []
                if progressive is not None:
                    # Create mapping from absolute class indices to present_class_losses indices
                    present_class_indices_set = set(present_class_indices)
                    class_to_present_idx = {class_idx: i for i, class_idx in enumerate(present_class_indices)}
                    
                    for group in progressive.current_groups:
                        group_losses = []
                        for class_idx in group:
                            # Only include losses for classes that are present in this batch
                            if class_idx in present_class_indices_set:
                                present_idx = class_to_present_idx[class_idx]
                                group_losses.append(present_class_losses[present_idx])
                        
                        # Only add group loss if there are present classes in this group
                        if group_losses:
                            # Average the losses within the group for classes present in this batch
                            group_loss = torch.stack(group_losses).mean()
                            losses.append(group_loss)
                    
                    if losses:
                        losses = torch.stack(losses)
                    else:
                        # Fallback to present_class_losses if no groups have present classes
                        losses = present_class_losses
                else:
                    losses = present_class_losses

                if args.bcl_in_moo:
                    losses = torch.cat([losses, bcl_loss.unsqueeze(0)], dim=0)
                    # Set losses for MGDA aggregators that need it
                    if hasattr(aggregator, 'set_losses') and hasattr(aggregator, '_norm_type') and aggregator._norm_type in ('loss', 'loss+'):
                        aggregator.set_losses(losses.detach())
                    _global_step = global_step
                    backward(losses)
                    jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
                else:
                    # Compute BCL gradients
                    bcl_grads = torch.autograd.grad(bcl_loss, model.parameters(), create_graph=True, retain_graph=True, allow_unused=True)
                    # Set losses for MGDA aggregators that need it
                    if hasattr(aggregator, 'set_losses') and hasattr(aggregator, '_norm_type') and aggregator._norm_type in ('loss', 'loss+'):
                        aggregator.set_losses(losses.detach())
                    # Apply multi-objective optimization for other losses
                    _global_step = global_step
                    backward(losses)
                    jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
                    # Add BCL gradients to existing gradients
                    bcl_weight = 0.8
                    for param, bcl_g in zip(model.parameters(), bcl_grads):
                        if bcl_g is not None and param.grad is not None:
                            param.grad += bcl_weight * bcl_g
                        elif bcl_g is not None and param.grad is None:
                            param.grad = bcl_weight * bcl_g
                    
                    # Clean up gradient computation memory
                    del bcl_grads
                    # cleanup_gpu_memory()
                bcl_loss = bcl_loss.item()
        else:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs, return_logits=True)
                all_class_losses, present_class_losses, total_loss, present_class_indices = criterion(logits, targets, return_present_only=True) # for backward pass and logging
                
                losses = present_class_losses
                if aggregator is None:      
                    total_loss.backward() # torch default backward is faster than torchjd backward here only but no difference in results
                else:
                    # Set losses for MGDA aggregators that need it
                    if hasattr(aggregator, 'set_losses') and hasattr(aggregator, '_norm_type') and aggregator._norm_type in ('loss', 'loss+'):
                        aggregator.set_losses(losses.detach())
                    _global_step = global_step
                    backward(losses)
                    jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
                
        # Compute L2 norm of aggregated gradients (before optimizer.step) for logging
        agg_grad_l2_norm = None
        if aggregator is not None:
            agg_grad_l2_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float('inf')
            ).item()

        optimizer.step()
        # Clean up after optimizer step
        # cleanup_gpu_memory()
        
        running_class_losses += all_class_losses.detach().cpu().numpy()
        running_total_loss += total_loss.item()
        
        # Compute accuracy
        _, predicted = logits.max(1)
        correct = predicted.eq(targets).sum().item()
        running_accuracy += correct
        total_samples += targets.size(0)
        
        # Update per-class accuracy tracking
        for i in range(targets.size(0)):
            label = targets[i]
            class_total[label] += 1
            if predicted[i] == label:
                class_correct[label] += 1
        
        # Log every 100 batches
        if batch_idx % (num_batches // 10) == 0:
            current_loss = total_loss.item()
            current_acc = 100.0 * correct / targets.size(0)
            
            # Calculate F1 score
            predicted_cpu = predicted.cpu().numpy()
            targets_cpu = targets.cpu().numpy()
            current_f1 = f1_score(targets_cpu, predicted_cpu, average='weighted') * 100.0
            
            print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {current_loss:.4f}, Acc: {current_acc:.2f}%, F1: {current_f1:.2f}%')
            
            # Log to wandb every 100 batches (step is only incremented in this loop)
            global_step += 1
            log_dict = {
                'Train/batch_total_loss': current_loss,
                'Train/batch_class_avg_losses': all_class_losses.mean().item(),
                'Train/batch_accuracy': current_acc,
                'Train/batch_f1': current_f1,
                'global_step': global_step
            }
            
            # Add individual losses
            # for i, loss in enumerate(all_class_losses):
            #     log_dict[f'Train_Class/batch_loss_{i}'] = loss.item()
            
            # Log aggregator statistics if using robust aggregators
            if hasattr(aggregator, 'get_failure_rate'):
                log_dict['Train/aggregator_failure_rate'] = aggregator.get_failure_rate()

            # if hasattr(aggregator, 'weighting'):
            if isinstance(aggregator, MGDA):
                w = aggregator.mgda_weighting
                if w.convergence_count is not None:
                    log_dict['Train/mgda_convergence_count'] = w.convergence_count
                if w.gamma is not None:
                    g = w.gamma
                    log_dict['Train/mgda_gamma'] = g.item() if hasattr(g, 'item') else float(g)

            if agg_grad_l2_norm is not None:
                log_dict['Train/agg_grad_l2_norm'] = agg_grad_l2_norm
            
            wandb.log(log_dict, step=global_step)
    
    # Average losses over epoch
    running_class_losses /= num_batches
    running_total_loss /= num_batches
    
    epoch_accuracy = 100.0 * running_accuracy / total_samples
    
    train_per_class_accuracies = class_correct / class_total
    train_per_class_accuracies = train_per_class_accuracies.cpu().numpy()
    
    return {
        'class_losses': running_class_losses, 'total_loss': running_total_loss, 
        'total_accuracy': epoch_accuracy, 'class_accuracies': train_per_class_accuracies,
        'bcl_loss': bcl_loss, 'global_step': global_step
    }


def main(args):
    if args.seed is not None:
        # Set random seeds for reproducibility
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Device setup
    if torch.cuda.is_available() and args.gpu_id is not None and args.gpu_id >= 0:
        if args.gpu_id >= torch.cuda.device_count():
            raise ValueError(
                f"--gpu_id {args.gpu_id} is out of range. "
                f"Available CUDA devices: 0..{torch.cuda.device_count() - 1}"
            )
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f'cuda:{args.gpu_id}')
        logger.info(f'Using device: {device} ({torch.cuda.get_device_name(args.gpu_id)})')
    else:
        device = torch.device('cpu')
        logger.info('Using device: cpu')
    
    # Log initial memory usage
    log_memory_usage(logger, "Initial")
    
    # Load dataset
    logger.info(f'Loading {args.dataset.upper()} dataset...')
    train_dataset, train_dataset_noaug, test_dataset, num_classes, class_names, input_size = get_dataset(dataset_name=args.dataset, 
                                                                                    data_dir=args.data_dir, 
                                                                                    imbalance_factor=args.imb_factor,
                                                                                    autoaug=args.autoaug,
                                                                                    cutout=args.cutout,
                                                                                    arch=args.arch)
    
    if args.sampler == 'none' or args.sampler is None:
        sampler = None
    else:
        sampler = get_sampler(args.sampler)(train_dataset)
    
    train_loader = DataLoader(train_dataset, 
                        sampler=sampler, 
                        batch_size=args.batch_size, 
                        shuffle=sampler is None, 
                        num_workers=args.num_workers, 
                        pin_memory=True, 
                        drop_last=False)
    test_loader = DataLoader(test_dataset, 
                        batch_size=args.batch_size, 
                        shuffle=False, 
                        num_workers=args.num_workers, 
                        pin_memory=True, 
                        drop_last=False)

    progressive = None
    if args.progressive:
        progressive = ProgressiveClassAddition(dataset=train_dataset, num_classes=num_classes, milestones=args.prog_milestones, n_groups=args.prog_groups, n_k=args.prog_classes)
    
    logger.info(f'Dataset: {args.dataset.upper()}')
    logger.info(f'Number of classes: {num_classes}')
    logger.info(f'Training samples: {len(train_dataset)}')
    logger.info(f'Test samples: {len(test_dataset)}')
    
    # Get class sample counts from training dataset and categorize classes
    class_counts = get_class_sample_counts(train_dataset, num_classes)
    many_classes, medium_classes, few_classes = categorize_classes_by_sample_count(class_counts)
    
    logger.info(f'Class sample counts: {class_counts}')
    logger.info(f'Many classes (>100 samples): {len(many_classes)} classes - {many_classes}')
    logger.info(f'Medium classes (20-100 samples): {len(medium_classes)} classes - {medium_classes}')
    logger.info(f'Few classes (<20 samples): {len(few_classes)} classes - {few_classes}')
    
    # Create model
    logger.info(f'Creating {args.arch} model...')
    model = create_model(args.arch, num_classes, input_size, args.pretrained).to(device)

    ce_criterion = nn.CrossEntropyLoss(reduction='none')
    bcl_criterion = BalSCL(cls_num_list=class_counts, temperature=args.bcl_temp)
        
    # Setup optimizer and scheduler
    optimizer = get_optimizer(optimizer_type=args.optimizer, model=model, lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
    
    lr_milestones = list(map(int, args.milestones.split(',')))
    scheduler = get_scheduler(scheduler_type=args.scheduler, optimizer=optimizer, milestones=lr_milestones, epochs=int(args.epochs), lr_gamma=args.lr_gamma)
    if args.scheduler == 'cosine':
        args.milestones = 'none'
    # Setup criterion
    criterion = None
    if args.criterion == 'cwrm':    
        criterion = ClassWiseRiskMinimizationLoss(objective=ce_criterion, num_classes=num_classes)
    elif args.criterion == 'facwrm':
        criterion = FrequencyNormalizedCWRM(objective=ce_criterion, num_classes=num_classes, 
                                            class_frequencies=class_counts, normalization_strategy=args.norm_strategy)
    elif args.criterion == 'cfacwrm':
        criterion = ConsistentFrequencyNormalizedCWRM(objective=ce_criterion, num_classes=num_classes, 
                                                      class_frequencies=class_counts, normalization_strategy=args.norm_strategy)
    else:
        raise ValueError(f'Unsupported criterion: {args.criterion}')

    # Setup evaluation criterion for test set
    eval_criterion = ClassWiseRiskMinimizationLoss(objective=ce_criterion, num_classes=num_classes)
    
    if args.agg is None or args.agg == 'none':
        aggregator = None
        args.agg = 'none'
    else:
        if args.agg == 'mean':
            aggregator = Mean()
        elif args.agg == 'upgrad':
            aggregator = UPGrad()
        elif args.agg == 'pcgrad':
            aggregator = PCGrad()
        elif args.agg == 'amtl':
            aggregator = AlignedMTL()
        elif args.agg == 'amtl_median':
            aggregator = AlignedMTL(scale_mode='median')
        elif args.agg == 'amtl_rmse':
            aggregator = AlignedMTL(scale_mode='rmse')
        elif args.agg == 'imtlg':
            aggregator = IMTLG()
        elif args.agg == 'mgda':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters)
        elif args.agg == 'mgda_ln':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, norm_type='l2')
        elif args.agg == 'mgda_gn':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, norm_type='loss')
        elif args.agg == 'mgda_lgn':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, norm_type='loss+')
        elif args.agg == 'mgda_stable':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, stable=True, min_eigenvalue_eps=args.mgda_min_eigenvalue_eps)
        elif args.agg == 'mgda_stable_ln':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, norm_type='l2', stable=True, min_eigenvalue_eps=args.mgda_min_eigenvalue_eps)
        elif args.agg == 'mgda_stable_gn':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, norm_type='loss', stable=True, min_eigenvalue_eps=args.mgda_min_eigenvalue_eps)
        elif args.agg == 'mgda_stable_lgn':
            aggregator = MGDA(epsilon=args.mgda_epsilon, max_iters=args.mgda_max_iters, norm_type='loss+', stable=True, min_eigenvalue_eps=args.mgda_min_eigenvalue_eps)
        elif args.agg == 'dualproj':
            aggregator = DualProj()
        elif args.agg == 'nupgrad':
            aggregator = NUPGrad()
        elif args.agg == 'svd_pga':
            aggregator = SVDPGA()
        elif args.agg == 'osnmf_pga':
            aggregator = OSNMFPGA()
        elif args.agg == 'pnupgrad':
            aggregator = PNUPGrad(prob=0.5)
        elif args.agg == 'comfort':
            aggregator = COMFORT(
                mgda_epsilon=args.mgda_epsilon,
                mgda_max_iters=args.mgda_max_iters,
                mgda_stable=False,
                mgda_min_eigenvalue_eps=args.mgda_min_eigenvalue_eps,
                beta_k=args.comfort_beta_k,
                beta_a=args.comfort_beta_a,
                beta_l=args.comfort_beta_l,
                beta_u=args.comfort_beta_u,
            )
        elif args.agg == 'comfort_stable':
            aggregator = COMFORT(
                mgda_epsilon=args.mgda_epsilon,
                mgda_max_iters=args.mgda_max_iters,
                mgda_stable=True,
                mgda_min_eigenvalue_eps=args.mgda_min_eigenvalue_eps,
                beta_k=args.comfort_beta_k,
                beta_a=args.comfort_beta_a,
                beta_l=args.comfort_beta_l,
                beta_u=args.comfort_beta_u,
            )
        else:
            raise ValueError(f'Unsupported aggregator: {args.agg}')
    print(f'Using aggregator: {args.agg}', aggregator)

    if aggregator is not None:
        aggregator.weighting.register_forward_hook(print_gd_similarity)
        aggregator.weighting.register_forward_hook(print_gd_gradient_conflict)
    
    # Setup wandb - handle resuming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_kwargs = {
        "entity": args.wandb_entity,
        "project": args.wandb_project,
        "name": args.wandb_name,
        "group": args.wandb_group,
        "config": {
            "timestamp": timestamp,
            "dataset": args.dataset,
            "imbalance_factor": str(args.imb_factor),
            "autoaug": args.autoaug,
            "cutout": args.cutout,
            "sampler": args.sampler,
            "progressive": args.progressive,
            "prog_milestones": args.prog_milestones,
            "prog_groups": args.prog_groups,
            "prog_classes": args.prog_classes,
            "arch": args.arch,
            "criterion": args.criterion,
            "norm_strategy": args.norm_strategy,
            "batch_size": str(args.batch_size),
            "optimizer": args.optimizer,
            "epochs": str(args.epochs),
            "learning_rate": str(args.lr),
            "scheduler": args.scheduler,
            "lr_milestones": args.milestones,
            "weight_decay": str(args.wd),
            "momentum": str(args.momentum),
            "num_classes": str(num_classes),
            "seed": str(args.seed),
            "gpu_id": str(args.gpu_id),
            "aggregator": args.agg,
            "bcl_in_moo": args.bcl_in_moo,
            "bcl_temp": str(args.bcl_temp),
            "mgda_epsilon": str(args.mgda_epsilon),
            "mgda_max_iters": str(args.mgda_max_iters),
            "mgda_min_eigenvalue_eps": str(args.mgda_min_eigenvalue_eps),
        },
        "tags": [tag for tag in [args.dataset, args.arch, args.agg, args.sampler] if tag is not None]
    }
    
    # If resuming and we have a wandb run ID, use it
    if args.wandb_run_id:
        wandb_kwargs["id"] = args.wandb_run_id
        wandb_kwargs["resume"] = "must"
        logger.info(f'Resuming WandB run with ID: {args.wandb_run_id}')
    
    wandb.init(**wandb_kwargs)
    wandb_run_id = wandb.run.id if wandb.run is not None else None

    # Resume from checkpoint if specified
    start_epoch = 1
    global_step = 0
    best_acc = 0.0
    
    if args.resume:
        if os.path.isfile(args.resume):
            global _global_step
            logger.info(f'Loading checkpoint {args.resume}')
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            global_step = checkpoint['global_step'] if 'global_step' in checkpoint else start_epoch * len(train_loader)
            _global_step = global_step
            
            # If no wandb_run_id was provided as argument, try to get it from checkpoint
            if not args.wandb_run_id and 'wandb_run_id' in checkpoint:
                stored_run_id = checkpoint['wandb_run_id']
                logger.info(f'Found stored WandB run ID in checkpoint: {stored_run_id}')
                logger.info('To resume the WandB run, restart with: --wandb_run_id {}'.format(stored_run_id))
            
            logger.info(f'Resumed from epoch {start_epoch}')
        else:
            logger.error(f'No checkpoint found at {args.resume}')
    
    # Training loop
    logger.info('Starting training...')
    start_time = time.time()
    current_aggregator = aggregator
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f'\nEpoch {epoch}/{args.epochs}')
        logger.info(f'Learning rate: {scheduler.get_last_lr()[0]:.6f}')
        if hasattr(current_aggregator, 'set_epoch'):
            current_aggregator.set_epoch(epoch, args.epochs)

        if args.progressive:
            train_reduced_dataset = progressive.get_dataset(epoch)
            print(f'Epoch {epoch}: Progressive train_reduced_dataset: {train_reduced_dataset}')
            print(f'Epoch {epoch}: Progressive logger info, current classes: {progressive.current_classes}, current groups: {progressive.current_groups}')
            if progressive.should_update or len(progressive.current_groups) == 0:
                # When using progressive training with subset datasets, disable sampler to avoid index errors
                # The original sampler is designed for the full dataset, not the subset
                # reduced_sampler = get_sampler(args.sampler)(train_reduced_dataset)
                train_loader = DataLoader(train_reduced_dataset, 
                            sampler=None, 
                            batch_size=args.batch_size, 
                            shuffle=True, 
                            num_workers=args.num_workers, 
                            pin_memory=False, 
                            drop_last=False)
                progressive._cluster_class_to_groups(model=model, optimizer=optimizer, criterion=nn.CrossEntropyLoss(), dataloader=train_loader)
                print(f"Epoch {epoch}: Progressive change -> current classes: {progressive.current_classes}, current groups: {progressive.current_groups}")
                progressive.should_update = False
        # Train
        train_results = train_epoch(model, train_loader=train_loader, criterion=criterion, bcl_criterion=bcl_criterion, 
                            optimizer=optimizer, aggregator=current_aggregator, progressive=progressive, num_classes=num_classes, 
                            epoch=epoch, global_step=global_step, device=device, args=args)
        train_class_losses = train_results['class_losses']
        train_total_loss = train_results['total_loss']
        train_acc = train_results['total_accuracy']
        train_per_class_accuracies = train_results['class_accuracies']
        bcl_loss = train_results['bcl_loss']
        global_step = train_results['global_step']
        
        # Evaluate
        test_results = evaluate(
            model, test_loader, eval_criterion, device, num_classes, 
            many_classes, medium_classes, few_classes
        )
        test_class_losses = test_results['class_losses']
        test_total_loss = test_results['total_loss']
        test_acc = test_results['total_accuracy']
        test_many_acc = test_results['many_accuracy']
        test_medium_acc = test_results['medium_accuracy']
        test_few_acc = test_results['few_accuracy']
        test_balanced_acc = test_results['balanced_accuracy']
        test_f1 = test_results['f1']
        test_class_accuracies = test_results['class_accuracies']
        # Log results
        logger.info(f'Train Loss: {train_total_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.info(f'Test Loss: {test_total_loss:.4f}, Test Acc: {test_acc:.2f}%, Test Balanced Acc: {test_balanced_acc:.2f}%, Test F1: {test_f1:.2f}%')
        
        # Log group-wise accuracies if available
        if test_many_acc is not None and test_medium_acc is not None and test_few_acc is not None:
            logger.info(f'Group Accuracies - Many (>100): {test_many_acc:.2f}%, Medium (20-100): {test_medium_acc:.2f}%, Few (<20): {test_few_acc:.2f}%')
        
        # Calculate hypervolume metrics for multi-objective losses
        if epoch % 20 == 0 or epoch == 1:
            # train_loss_hypervolume = calculate_loss_hypervolume(train_losses)
            test_loss_hypervolume = calculate_loss_hypervolume(test_class_losses)
        
            # Calculate hypervolume metrics for multi-objective per-class accuracies
            # train_accuracy_hypervolume = calculate_accuracy_hypervolume(train_per_class_accuracies)
            test_accuracy_hypervolume = calculate_accuracy_hypervolume(test_class_accuracies)
        
        # Wandb logging
        log_dict = {
            'Epoch': epoch,
            'Train/total_loss': train_total_loss,
            'Train/class_avg_losses': train_class_losses.mean().item(),
            'Train/accuracy': train_acc,
            'Train/bcl_loss': bcl_loss,
            'Test/total_loss': test_total_loss,
            'Test/class_avg_losses': test_class_losses.mean().item(),
            'Test/accuracy': test_acc,
            'Test/many_accuracy': test_many_acc,
            'Test/medium_accuracy': test_medium_acc,
            'Test/few_accuracy': test_few_acc,
            'Test/balanced_accuracy': test_balanced_acc,
            'Test/f1': test_f1,
            'Test/loss_hypervolume': test_loss_hypervolume,
            'Test/accuracy_hypervolume': test_accuracy_hypervolume,
            'lr': scheduler.get_last_lr()[0],
        }
        
        # # Log per-class losses and accuracies
        # for i, l in enumerate(train_class_losses):
        #     log_dict[f'Train_Class/class_loss_{i}'] = l
        # for i, l in enumerate(test_class_losses):
        #     log_dict[f'Test_Class/class_loss_{i}'] = l
        
        # # Log per-class accuracies
        # for i, acc in enumerate(train_per_class_accuracies):
        #     log_dict[f'Train_Class/class_accuracy_{i}'] = acc
        # for i, acc in enumerate(test_class_accuracies):
        #     log_dict[f'Test_Class/class_accuracy_{i}'] = acc
        
        # Log aggregator performance metrics at end of epoch
        if hasattr(aggregator, 'get_failure_rate'):
            failure_rate = aggregator.get_failure_rate()
            log_dict['Train/epoch_aggregator_failure_rate'] = failure_rate
            logger.info(f'Aggregator failure rate this epoch: {failure_rate:.4f}')
        
        wandb.log(log_dict, step=global_step)
        
        # Save checkpoint
        is_best = test_results['total_accuracy'] > best_acc
        if is_best:
            best_acc = test_results['total_accuracy']
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'wandb_run_id': wandb_run_id,
            'global_step': global_step,
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, 
                   os.path.join(args.save_dir, 
                                f'{args.arch}_{args.dataset}_{args.agg}_seed{args.seed}_last_checkpoint.pth'))
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, 
                       os.path.join(args.save_dir, 
                                    f'{args.arch}_{args.dataset}_{args.agg}_seed{args.seed}_best_checkpoint.pth'))
            logger.info(f'New best accuracy: {best_acc:.2f}%')

        # Update scheduler
        
        if 'multistep' in args.scheduler:
            scheduler.step()
        elif epoch <= int(args.epochs * 0.8):
            scheduler.step()
        else:
            pass
    
    # Training finished
    total_time = time.time() - start_time
    logger.info(f'\nTraining completed in {total_time/3600:.2f} hours')
    logger.info(f'Best test accuracy: {best_acc:.2f}%')

    # Calculate hypervolume metrics (they may not be calculated if last epoch wasn't a multiple of 20)
    try:
        test_loss_hypervolume
    except NameError:
        test_loss_hypervolume = None
    
    try:
        test_accuracy_hypervolume
    except NameError:
        test_accuracy_hypervolume = None
    
    # Calculate if not already set
    if test_loss_hypervolume is None:
        try:
            test_loss_hypervolume = calculate_loss_hypervolume(test_class_losses)
        except:
            test_loss_hypervolume = None
    
    if test_accuracy_hypervolume is None:
        try:
            test_accuracy_hypervolume = calculate_accuracy_hypervolume(test_class_accuracies)
        except:
            test_accuracy_hypervolume = None

    # test_total_loss is already a number (not AverageMeter) from evaluate function
    test_total_loss_value = test_total_loss

    # Create dataframe with all metrics (single row)
    overall_metrics = {
        'run_name': args.wandb_name if args.wandb_name else getattr(getattr(wandb, "run", None), "name", None),
        'test_accuracy': best_acc,
        'test_balanced_accuracy': test_balanced_acc,
        'test_f1': test_f1,
        'test_many_accuracy': test_many_acc,
        'test_medium_accuracy': test_medium_acc,
        'test_few_accuracy': test_few_acc,
        'test_total_loss': test_total_loss_value,
        'test_class_avg_losses': np.mean(test_class_losses),
        'train_accuracy': train_acc,
        'train_total_loss': train_total_loss,
        'train_class_avg_losses': np.mean(train_class_losses),
        'test_loss_hypervolume': test_loss_hypervolume,
        'test_accuracy_hypervolume': test_accuracy_hypervolume,
        'epoch': epoch,
    }
    
    # Flatten per-class metrics into columns
    for class_id in range(num_classes):
        # Handle NaN values in accuracies (can occur if class has no samples)
        test_acc_val = test_class_accuracies[class_id]
        if np.isnan(test_acc_val):
            test_acc_val = 0.0
        elif test_acc_val <= 1.0:
            test_acc_val = test_acc_val * 100.0
        
        train_acc_val = train_per_class_accuracies[class_id]
        if np.isnan(train_acc_val):
            train_acc_val = 0.0
        elif train_acc_val <= 1.0:
            train_acc_val = train_acc_val * 100.0

        overall_metrics[f'test_accuracy_class_{class_id}'] = test_acc_val
        overall_metrics[f'train_accuracy_class_{class_id}'] = train_acc_val
        overall_metrics[f'test_loss_class_{class_id}'] = (
            test_class_losses[class_id] if not np.isnan(test_class_losses[class_id]) else 0.0
        )
        overall_metrics[f'train_loss_class_{class_id}'] = (
            train_class_losses[class_id] if not np.isnan(train_class_losses[class_id]) else 0.0
        )

    # Create DataFrame (single row)
    final_metrics_df = pd.DataFrame([overall_metrics])
    
    # Log dataframe to wandb as a table
    wandb.log({
        'Final/final_metrics_table': wandb.Table(dataframe=final_metrics_df)
    }, step=global_step)
    
    # Also log summary metrics for easy tracking
    final_log = {
        'Epoch': epoch,
        'Final/test_accuracy': best_acc,
        'Final/test_balanced_accuracy': test_balanced_acc,
        'Final/test_f1': test_f1,
        'Final/test_many_accuracy': test_many_acc,
        'Final/test_medium_accuracy': test_medium_acc,
        'Final/test_few_accuracy': test_few_acc,
        'Final/test_total_loss': test_total_loss_value,
        'Final/test_class_avg_losses': np.mean(test_class_losses),
        'Final/train_accuracy': train_acc,
        'Final/train_total_loss': train_total_loss,
        'Final/train_class_avg_losses': np.mean(train_class_losses),
        'Final/test_loss_hypervolume': test_loss_hypervolume,
        'Final/test_accuracy_hypervolume': test_accuracy_hypervolume,
    }
    wandb.log(final_log, step=global_step)
    
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multi-Objective ResNet Training with Class-Wise Risk Minimization')
    
    # ===== Dataset Configuration =====
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['cifar10', 'cifar10-lt', 'cifar100', 'cifar100-lt', 
                                'snake', 'snake12', 'inat-lt', 'places-lt', 'imagenet-lt'], 
                        help='Dataset to use for training')
    
    parser.add_argument('--imb_factor', type=int, default=None, 
                        help='Imbalance factor for long-tailed datasets (50, 100, 200 for cifar10/100-lt)')
    
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='Root directory containing datasets')
    
    # ===== Data Augmentation =====
    parser.add_argument('--autoaug', default=False, action='store_true',
                        help='Enable AutoAugment data augmentation')
    
    parser.add_argument('--cutout', default=False, action='store_true',
                        help='Enable Cutout data augmentation')
    
    # ===== Data Sampling Strategy =====
    parser.add_argument('--sampler', type=str, default='none',
                        choices=['none', 'ib', 'cb', 'en', 'cben', 'logcb'],
                        help='Data sampling strategy (none=random, ib=inverse, cb=class balanced, etc.)')
    
    # ===== Progressive Learning =====
    parser.add_argument('--progressive', default=False, action='store_true',
                        help='Enable progressive class addition during training')
    
    parser.add_argument('--prog_milestones', type=str, default=None,
                        help='Epoch milestones for progressive class addition (comma-separated)')
    
    parser.add_argument('--prog_groups', type=int, default=0,
                        help='Number of class groups for progressive learning')
    
    parser.add_argument('--prog_classes', type=int, default=0,
                        help='Number of classes to add at each progressive milestone')
    
    # ===== Model Architecture =====
    parser.add_argument('--arch', type=str, default='resnet32',
                        choices=['resnet18', 'resnet32', 'resnet32_bcl', 'resnet34', 'resnet50', 
                                'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x8d', 'resnext101_64x4d'],
                        help='Model architecture to use')
    
    parser.add_argument('--pretrained', default=False, action='store_true',
                        help='Use pretrained model weights (if available)')
    
    # ===== Loss Function & Criterion =====
    parser.add_argument('--criterion', type=str, default='cwrm',
                        choices=['cwrm', 'facwrm', 'cfacwrm'],
                        help='Loss criterion (cwrm=Class-Wise Risk Min, facwrm=Frequency Adjusted, cfacwrm=Consistent Freq Adjusted)')
    
    parser.add_argument('--norm_strategy', type=str, default='none',
                        choices=['inverse_sqrt', 'inverse', 'balanced', 'effective_numbers', 'log_balanced', 'none'],
                        help='Normalization strategy for frequency-based criteria')
    
    # ===== Multi-Objective Optimization =====
    parser.add_argument('--agg', type=str, default='none',
                        choices=['none', 'mean', 'upgrad', 'pcgrad', 'amtl', 'amtl_median', 'amtl_rmse',
                                'imtlg', 'mgda', 'mgda_ln', 'mgda_gn', 'mgda_lgn',
                                'mgda_stable', 'mgda_stable_ln', 'mgda_stable_gn', 'mgda_stable_lgn',
                                'dualproj', 'nupgrad', 'pnupgrad', 'svd_pga', 'osnmf_pga', 'comfort', 'comfort_stable'],
                        help='Multi-objective gradient aggregation method')
    
    parser.add_argument('--mgda_epsilon', type=float, default=1e-5,
                        help='Epsilon value for MGDA aggregator (convergence threshold)')
    
    parser.add_argument('--mgda_max_iters', type=int, default=250,
                        help='Maximum iterations for MGDA aggregator')
    
    parser.add_argument('--mgda_min_eigenvalue_eps', type=float, default=1e-6,
                        help='Min eigenvalue threshold for mgda_stable* (eigenvalues below this are clamped)')

    parser.add_argument('--comfort_beta_k', type=float, default=1.0,
                        help='COMFORT beta schedule steepness (default 1)')
    parser.add_argument('--comfort_beta_a', type=float, default=1.0,
                        help='COMFORT beta schedule progress power (default 1)')
    parser.add_argument('--comfort_beta_l', type=float, default=0.01,
                        help='COMFORT beta at start of training (default 0.01)')
    parser.add_argument('--comfort_beta_u', type=float, default=1.0,
                        help='COMFORT beta at end of training (default 1)')
    
    # ===== Optimization Parameters =====
    parser.add_argument('--optimizer', type=str, default='sgd',
                        choices=['sgd', 'adam', 'adamw', 'rmsprop'],
                        help='Optimizer algorithm')
    
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Initial learning rate')
    
    parser.add_argument('--wd', type=float, default=5e-4,
                        help='Weight decay (L2 regularization)')
    
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='Momentum for SGD optimizer')
    
    # ===== Learning Rate Scheduling =====
    parser.add_argument('--scheduler', type=str, default='warmup_multistep',
                        choices=['none', 'cosine', 'cosine_warmrestarts', 'warmup10_cosine', 'warmup20_cosine', 
                                'multistep', 'warmup_multistep', 'warmup_poly', 'warmup_ier'],
                        help='Learning rate scheduler')
    
    parser.add_argument('--milestones', type=str, default='160,180',
                        help='Learning rate decay milestones (comma-separated epochs)')
    parser.add_argument('--lr_gamma', type=float, default=None,
                        help='Gamma for multistep/warmup_multistep LR decay (default: 0.1 for warmup_multistep, 0.01 for multistep)')
    
    # ===== Training Configuration =====
    parser.add_argument('--gpu_id', '--gpu', type=int, default=0,
                        help='CUDA GPU id to use (e.g. 0). Use -1 for CPU.')

    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    
    parser.add_argument('--epochs', type=int, default=200,
                        help='Total number of training epochs')
    
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    # ===== Checkpointing & Resuming =====
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save model checkpoints')
    
    parser.add_argument('--resume', type=str, default='',
                        help='Path to checkpoint file to resume training from')
    
    parser.add_argument('--wandb_run_id', type=str, default='',
                        help='WandB run ID to resume logging (optional)')

    parser.add_argument('--wandb_entity', type=str, default='rasa_research',
                        help='WandB entity name')

    parser.add_argument('--wandb_project', type=str, default='mo-ltl-with-cwrm',
                        help='WandB project name')

    parser.add_argument('--wandb_name', type=str, default='',
                        help='WandB run name')

    parser.add_argument('--wandb_group', type=str, default='',
                        help='WandB group name')
    
    # ===== Reproducibility =====
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')

    # ===== BCL =====
    parser.add_argument('--bcl_temp', type=float, default=0.1,
                        help='BCL temperature')
    parser.add_argument('--bcl_in_moo', default=False, action='store_true',
                        help='Whether to use BCL in MOO or add to gradient aggregation')
    
    args = parser.parse_args()

    print(args)

    main(args)