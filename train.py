

import argparse
from datetime import datetime
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import wandb
import logging
from torchjd import backward
from torchjd.aggregation import UPGrad, PCGrad, Mean, AlignedMTL, NashMTL, IMTLG, MGDA, CAGrad, DualProj
from src.dataset.dataloader import get_dataset
from src.jd import NUPGrad, PNUPGrad, STCH
from sklearn.metrics import balanced_accuracy_score, f1_score
from src.cwrm import BalSCL, ClassWiseCrossEntropy, ClassWiseCrossEntropyAndBCL, ProgressiveClassWiseCrossEntropy, ProgressiveGroupingClassWiseCrossEntropy
from src.facwrm import FrequencyNormalizedCWRM, ConsistentFrequencyNormalizedCWRM, compute_class_frequencies_from_dataset
from src.utils.utils import *
from src.utils.sampler import get_sampler
from torch.utils.data import DataLoader
# Set environment variables for better CUDA error handling
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Enable synchronous CUDA error reporting
# os.environ['TORCH_USE_CUDA_DSA'] = '1'    # Enable device-side assertions


def train_epoch(model, train_loader, criterion, optimizer, aggregator, device, epoch, num_classes, sampler=None, start_epoch=1):
    """Train for one epoch."""

    running_class_losses = np.zeros(num_classes)
    running_total_loss = 0.0
    model.train()
    running_accuracy = 0.0
    total_samples = 0
    num_batches = len(train_loader)
    
    # Track per-class correct predictions and totals for per-class accuracy calculation
    class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        batch_size = targets.shape[0]
        # print(f'Targets: {targets}')
        # counter = Counter(targets.tolist())
        # class_counts = [counter.get(i, 0) for i in range(num_classes)]
        # print(f'Class counts: {class_counts}')
        
        # Forward pass
        optimizer.zero_grad()
            
        try:
            if isinstance(criterion, ClassWiseCrossEntropy):
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs, use_fc=True)
                class_losses, losses, total_loss, present_class_indices = criterion(logits, targets, return_present_only=True) # for backward pass and logging
            elif isinstance(criterion, ProgressiveClassWiseCrossEntropy) or isinstance(criterion, ProgressiveGroupingClassWiseCrossEntropy):
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs, use_fc=True)
                class_losses, losses, total_loss, present_class_indices = criterion(logits, targets, sampler=sampler, return_present_only=True) # for backward pass and logging
            elif isinstance(criterion, ClassWiseCrossEntropyAndBCL):
                inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
                inputs, targets = inputs.to(device), targets.to(device)
                features, logits, centers = model(inputs, use_fc=False)
                centers = centers[:num_classes]
                _, f2, f3 = torch.split(features, [batch_size, batch_size, batch_size], dim=0)
                features = torch.cat([f2.unsqueeze(1), f3.unsqueeze(1)], dim=1)
                logits, _, __ = torch.split(logits, [batch_size, batch_size, batch_size], dim=0)
                class_losses, losses, total_loss, present_class_indices = criterion(logits, centers, features, targets, return_present_only=True) # for backward pass and logging
        except ValueError as e:
            print(f"Warning: Error computing losses: {e}, skipping batch")
            continue
            
        # Compute multi-objective losses and backward pass via torchjd
        if aggregator is None:      
            total_loss.backward() # torch default backward is faster than torchjd backward here only but no difference in results
        else:
            try:
                backward(losses, aggregator=aggregator) # torchjd backward for multi-losses
            except (RuntimeError, torch._C._LinAlgError) as e:
                error_msg = str(e).lower()
                if ("nan" in error_msg or "inf" in error_msg or 
                    "failed to converge" in error_msg or 
                    "ill-conditioned" in error_msg or
                    "repeated eigenvalues" in error_msg):
                    print(f"Warning: Numerical instability in backward pass at batch {batch_idx}, skipping batch")
                    print(f"Error: {e}")
                    print(f"Loss values: {losses}")
                    print(f"Loss magnitudes: min={losses.min().item():.6f}, max={losses.max().item():.6f}")
                    continue
                else:
                    raise
                
        optimizer.step()
        
        running_class_losses += class_losses.detach().cpu().numpy()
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
            
            # Log to wandb every 100 batches - calculate proper global step accounting for resumed training
            global_step = (epoch - 1) * num_batches + batch_idx
            log_dict = {
                'Train/batch_total_loss': current_loss,
                'Train/batch_class_avg_losses': class_losses.mean().item(),
                'Train/batch_accuracy': current_acc,
                'Train/batch_f1': current_f1,
                'global_step': global_step
            }
            
            # Add individual losses
            for i, loss in enumerate(class_losses):
                log_dict[f'Train_Class/batch_loss_{i}'] = loss.item()
            
            # Log aggregator statistics if using robust aggregators
            if hasattr(aggregator, 'get_failure_rate'):
                log_dict['Train/aggregator_failure_rate'] = aggregator.get_failure_rate()
            
            wandb.log(log_dict)
    
    # Average losses over epoch
    running_class_losses /= num_batches
    running_total_loss /= num_batches
    
    epoch_accuracy = 100.0 * running_accuracy / total_samples
    
    train_per_class_accuracies = class_correct / class_total
    train_per_class_accuracies = train_per_class_accuracies.cpu().numpy()
    
    return running_class_losses, running_total_loss, epoch_accuracy, train_per_class_accuracies


def evaluate(model, test_loader, criterion, aggregator, device, num_classes, many_classes=None, medium_classes=None, few_classes=None):
    """Evaluate the model on test set."""
    model.eval()
    test_class_losses = torch.zeros(num_classes, device=device)
    test_total_loss = 0.0
    correct = 0
    total = 0
    num_batches = len(test_loader)
    
    # Collect all predictions and targets for F1 score calculation
    all_predictions = []
    all_targets = []
    
    # Track per-class correct predictions and totals for group-wise accuracy
    class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs, use_fc=True)
                
            try:
                losses = criterion(logits, targets)
            except (ValueError, RuntimeError) as e:
                print(f"Warning: Error computing losses: {e}, skipping batch")
                continue
            
            test_class_losses += losses
            test_total_loss += losses.sum().item()
            
            # Compute accuracy
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update per-class accuracy tracking with bounds checking
            for i in range(targets.size(0)):
                label = targets[i].item()  # Convert tensor to python int
                pred = predicted[i].item()  # Convert tensor to python int
                
                # Bounds checking to prevent CUDA memory access errors
                if 0 <= label < num_classes:
                    class_total[label] += 1
                    if pred == label:
                        class_correct[label] += 1
                else:
                    print(f"Warning: Invalid label {label} encountered, skipping...")
                    continue
            
            # Collect predictions and targets for F1 score with error handling
            # Convert to CPU with bounds checking
            pred_cpu = predicted.cpu().numpy()
            targets_cpu = targets.cpu().numpy()
                    
            all_predictions.extend(pred_cpu)
            all_targets.extend(targets_cpu)
    
    # Average losses with error handling
    test_class_losses /= num_batches
    test_total_loss /= num_batches
    try:
        test_class_losses = test_class_losses.cpu().numpy()
    except RuntimeError as e:
        print(f"Warning: Error converting final test losses to CPU: {e}")
        test_class_losses = np.zeros(num_classes)  # Fallback to zeros
    
    # accuracy = 100.0 * correct / total

    top1 = correct / total * 100.0

    balanced_top1 = balanced_accuracy_score(all_targets, all_predictions) * 100.0
    
    # Calculate F1 score
    f1 = f1_score(all_targets, all_predictions, average='weighted') * 100.0
    
    # Calculate group-wise accuracies if class categories are provided
    many_acc = medium_acc = few_acc = None
    
    if many_classes is not None and medium_classes is not None and few_classes is not None:
        try:
            # Convert to CPU
            class_correct_cpu = class_correct.cpu()
            class_total_cpu = class_total.cpu()
            
            # Calculate Many classes accuracy (>100 samples) with bounds checking
            if len(many_classes) > 0:
                many_correct = sum(class_correct_cpu[i] for i in many_classes if 0 <= i < num_classes)
                many_total = sum(class_total_cpu[i] for i in many_classes if 0 <= i < num_classes)
                many_acc = (many_correct / many_total * 100.0).item() if many_total > 0 else 0.0
            else:
                many_acc = 0.0
                
            # Calculate Medium classes accuracy (20-100 samples) with bounds checking
            if len(medium_classes) > 0:
                medium_correct = sum(class_correct_cpu[i] for i in medium_classes if 0 <= i < num_classes)
                medium_total = sum(class_total_cpu[i] for i in medium_classes if 0 <= i < num_classes)
                medium_acc = (medium_correct / medium_total * 100.0).item() if medium_total > 0 else 0.0
            else:
                medium_acc = 0.0
                
            # Calculate Few classes accuracy (<20 samples) with bounds checking
            if len(few_classes) > 0:
                few_correct = sum(class_correct_cpu[i] for i in few_classes if 0 <= i < num_classes)
                few_total = sum(class_total_cpu[i] for i in few_classes if 0 <= i < num_classes)
                few_acc = (few_correct / few_total * 100.0).item() if few_total > 0 else 0.0
            else:
                few_acc = 0.0
                
        except RuntimeError as e:
            print(f"Warning: Error calculating group accuracies: {e}")
            many_acc = medium_acc = few_acc = 0.0
    
    per_class_accuracies = class_correct / class_total
    per_class_accuracies = per_class_accuracies.cpu().numpy()
    
    return test_class_losses, test_total_loss, top1, many_acc, medium_acc, few_acc, balanced_top1, f1, per_class_accuracies


def main(args):
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    
    # Load dataset
    logger.info(f'Loading {args.dataset.upper()} dataset...')
    train_dataset, test_dataset, num_classes, class_names, input_size = get_dataset(dataset_name=args.dataset, 
                                                                                    data_dir=args.data_dir, 
                                                                                    imbalance_factor=args.imb_factor,
                                                                                    autoaug=args.autoaug,
                                                                                    cutout=args.cutout,
                                                                                    criterion=args.criterion)
    print(args.sampler)
    if args.sampler == 'none' or args.sampler is None:
        sampler = None
    else:
        sampler_milestones = list(map(int, args.sampler_milestones.split(',')))
        if args.sampler == 'progressive':
            # Enhanced progressive sampler with additional parameters
            sampler = get_sampler(args.sampler)(
                train_dataset, 
                milestones=sampler_milestones,
            )
        elif args.sampler == 'adaprogressive':
            # Adaptive progressive sampler with intelligent staging
            sampler = get_sampler(args.sampler)(
                train_dataset,
                total_epochs=getattr(args, 'epochs', 200) - 40,
                min_epochs_per_stage=getattr(args, 'min_epochs_per_stage', 5),
                max_classes_per_stage=getattr(args, 'classes_per_stage', 3),
                initial_classes=getattr(args, 'initial_classes', 3)
            )
        elif args.sampler == 'adapg':
            sampler = get_sampler(args.sampler)(
                train_dataset,
                total_epochs=getattr(args, 'epochs', 200) - 40,
                min_epochs_per_stage=getattr(args, 'min_epochs_per_stage', 5),
                max_classes_per_stage=getattr(args, 'classes_per_stage', 3),
                initial_classes=getattr(args, 'initial_classes', 3)
            )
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

    objective = nn.CrossEntropyLoss(reduction='none')
        
    # Setup optimizer and scheduler
    optimizer = get_optimizer(optimizer_type=args.optimizer, model=model, lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
    
    lr_milestones = list(map(int, args.milestones.split(',')))
    scheduler = get_scheduler(scheduler_type=args.scheduler, optimizer=optimizer, milestones=lr_milestones, epochs=int(args.epochs))
    if args.scheduler == 'cosine':
        args.milestones = 'none'
    # Setup criterion
    criterion = None
    if args.criterion == 'cwrm':    
        criterion = ClassWiseCrossEntropy(objective=objective, num_classes=num_classes)
    elif args.criterion == 'pcwrm':
        criterion = ProgressiveClassWiseCrossEntropy(objective=objective, num_classes=num_classes)
    elif args.criterion == 'pgcwrm':
        criterion = ProgressiveGroupingClassWiseCrossEntropy(objective=objective, num_classes=num_classes)
    elif args.criterion == 'cwrm_bcl':
        bcl_objective = BalSCL(cls_num_list=class_counts)
        criterion = ClassWiseCrossEntropyAndBCL(ce_objective=objective, bcl_objective=bcl_objective, num_classes=num_classes)
    elif args.criterion == 'facwrm':
        criterion = FrequencyNormalizedCWRM(objective=objective, num_classes=num_classes, 
                                            class_frequencies=class_counts, normalization_strategy=args.norm_strategy)
    elif args.criterion == 'cfacwrm':
        criterion = ConsistentFrequencyNormalizedCWRM(objective=objective, num_classes=num_classes, 
                                                      class_frequencies=class_counts, normalization_strategy=args.norm_strategy)
    else:
        raise ValueError(f'Unsupported criterion: {args.criterion}')

    # Setup evaluation criterion for test set
    eval_criterion = ClassWiseCrossEntropy(objective=objective, num_classes=num_classes)
    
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
        elif args.agg == 'nashmtl':
            aggregator = NashMTL(n_tasks=num_classes, 
                                 max_norm=1.0, 
                                 update_weights_every=100, 
                                 optim_niter=100) # TODO: Need to change n_tasks to current number of classes in training when using progressive sampler
        elif args.agg == 'imtlg':
            aggregator = IMTLG()
        elif args.agg == 'mgda':
            aggregator = MGDA()
        elif args.agg == 'cagrad':
            aggregator = CAGrad(c=0.5)
        elif args.agg == 'dualproj':
            aggregator = DualProj()
        elif args.agg == 'nupgrad':
            aggregator = NUPGrad()
        elif args.agg == 'pnupgrad':
            aggregator = PNUPGrad(prob=0.5)
        elif args.agg == 'stch':
            aggregator = STCH(alpha=10.0, normalize_weights=True)
        elif args.agg == 'stch_adaptive':
            aggregator = STCH(alpha=10.0, use_adaptive_alpha=True, min_alpha=5.0, max_alpha=50.0)
        else:
            raise ValueError(f'Unsupported aggregator: {args.agg}')
    print(f'Using aggregator: {args.agg}', aggregator)
    
    # Setup wandb - handle resuming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_kwargs = {
        "project": "mo-ltl-with-cwrm",
        "name": f"{args.dataset}_{args.arch}_{args.agg}_{timestamp}",
        "config": {
            "dataset": args.dataset,
            "imbalance_factor": str(args.imb_factor),
            "autoaug": args.autoaug,
            "cutout": args.cutout,
            "sampler": args.sampler,
            "sampler_milestones": args.sampler_milestones,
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
            "aggregator": args.agg,
        },
        "tags": [tag for tag in [args.dataset, args.arch, args.agg, args.sampler] if tag is not None]
    }
    
    # If resuming and we have a wandb run ID, use it
    if args.wandb_run_id:
        wandb_kwargs["id"] = args.wandb_run_id
        wandb_kwargs["resume"] = "must"
        logger.info(f'Resuming WandB run with ID: {args.wandb_run_id}')
    
    wandb.init(**wandb_kwargs)
    
    # Resume from checkpoint if specified
    start_epoch = 1
    best_acc = 0.0
    wandb_run_id = wandb.run.id  # Store the current run ID
    
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f'Loading checkpoint {args.resume}')
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            
            # If no wandb_run_id was provided as argument, try to get it from checkpoint
            if not args.wandb_run_id and 'wandb_run_id' in checkpoint:
                stored_run_id = checkpoint['wandb_run_id']
                logger.info(f'Found stored WandB run ID in checkpoint: {stored_run_id}')
                logger.info('To resume the WandB run, restart with: --wandb_run_id {}'.format(stored_run_id))
            
            logger.info(f'Resumed from epoch {start_epoch}')
        else:
            logger.error(f'No checkpoint found at {args.resume}')
    
    test_loss_hypervolume = 0.0
    test_accuracy_hypervolume = 0.0
    
    # Training loop
    logger.info('Starting training...')
    start_time = time.time()
    current_aggregator = aggregator
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f'\nEpoch {epoch}/{args.epochs}')
        logger.info(f'Learning rate: {scheduler.get_last_lr()[0]:.6f}')

        if args.sampler in ['progressive', 'adaprogressive', 'adapg']:
            sampler.set_epoch(epoch)

            train_loader = DataLoader(train_dataset, 
                        sampler=sampler, 
                        batch_size=args.batch_size, 
                        shuffle=False, 
                        num_workers=args.num_workers, 
                        pin_memory=False, 
                        drop_last=False)
        
        # Train
        train_class_losses, train_total_loss, train_acc, train_per_class_accuracies = train_epoch(model, train_loader, criterion, optimizer, current_aggregator, device, epoch, num_classes, sampler, start_epoch)
        
        # Evaluate
        test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc, test_balanced_acc, test_f1, test_per_class_accuracies = evaluate(
            model, test_loader, eval_criterion, current_aggregator, device, num_classes, many_classes, medium_classes, few_classes
        )
        
        # Log results
        logger.info(f'Train Loss: {train_total_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.info(f'Test Loss: {test_total_loss:.4f}, Test Acc: {test_acc:.2f}%, Test Balanced Acc: {test_balanced_acc:.2f}%, Test F1: {test_f1:.2f}%')
        
        # Log group-wise accuracies if available
        if many_acc is not None and medium_acc is not None and few_acc is not None:
            logger.info(f'Group Accuracies - Many (>100): {many_acc:.2f}%, Medium (20-100): {medium_acc:.2f}%, Few (<20): {few_acc:.2f}%')
        
        # Calculate hypervolume metrics for multi-objective losses
        if epoch % 20 == 0 or epoch == 1:
            # train_loss_hypervolume = calculate_loss_hypervolume(train_losses)
            test_loss_hypervolume = calculate_loss_hypervolume(test_class_losses)
        
            # Calculate hypervolume metrics for multi-objective per-class accuracies
            # train_accuracy_hypervolume = calculate_accuracy_hypervolume(train_per_class_accuracies)
            test_accuracy_hypervolume = calculate_accuracy_hypervolume(test_per_class_accuracies)
        
        # Wandb logging
        log_dict = {
            'Epoch': epoch,
            'Train/total_loss': train_total_loss,
            'Train/class_avg_losses': np.mean(train_class_losses),
            'Train/accuracy': train_acc,
            'Test/total_loss': test_total_loss,
            'Test/class_avg_losses': np.mean(test_class_losses),
            'Test/accuracy': test_acc,
            'Test/many_accuracy': many_acc,
            'Test/medium_accuracy': medium_acc,
            'Test/few_accuracy': few_acc,
            'Test/balanced_accuracy': test_balanced_acc,
            'Test/f1': test_f1,
            'Test/loss_hypervolume': test_loss_hypervolume,
            'Test/accuracy_hypervolume': test_accuracy_hypervolume,
            'lr': scheduler.get_last_lr()[0],
        }
        
        # Log per-class losses and accuracies
        for i, l in enumerate(train_class_losses):
            log_dict[f'Train_Class/class_loss_{i}'] = l
        for i, l in enumerate(test_class_losses):
            log_dict[f'Test_Class/class_loss_{i}'] = l
        
        # Log per-class accuracies
        for i, acc in enumerate(train_per_class_accuracies):
            log_dict[f'Train_Class/class_accuracy_{i}'] = acc
        for i, acc in enumerate(test_per_class_accuracies):
            log_dict[f'Test_Class/class_accuracy_{i}'] = acc
        
        # Log aggregator performance metrics at end of epoch
        if hasattr(aggregator, 'get_failure_rate'):
            failure_rate = aggregator.get_failure_rate()
            log_dict['Train/epoch_aggregator_failure_rate'] = failure_rate
            logger.info(f'Aggregator failure rate this epoch: {failure_rate:.4f}')
        
        wandb.log(log_dict)
        
        # Save checkpoint
        is_best = test_acc > best_acc
        if is_best:
            best_acc = test_acc
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'wandb_run_id': wandb_run_id,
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

    final_log = {
        'Epoch': epoch,
        'Final/test_accuracy': test_acc,
        'Final/test_balanced_accuracy': test_balanced_acc,
        'Final/test_f1': test_f1,
        'Final/test_many_accuracy': many_acc,
        'Final/test_medium_accuracy': medium_acc,
        'Final/test_few_accuracy': few_acc,
        'Final/test_loss': test_total_loss,
        'Final/test_class_avg_losses': np.mean(test_class_losses),
        'Final/train_accuracy': train_acc,
        'Final/train_loss': train_total_loss,
        'Final/train_class_avg_losses': np.mean(train_class_losses),
        'Final/test_loss_hypervolume': test_loss_hypervolume,
        'Final/test_accuracy_hypervolume': test_accuracy_hypervolume,
        'Final/many_accuracy': many_acc,
        'Final/medium_accuracy': medium_acc,
        'Final/few_accuracy': few_acc,
    }

    # Log per-class losses and accuracies
    for i, l in enumerate(test_class_losses):
        final_log[f'Final_Class/test_loss_{i}'] = l
        
    # Log per-class accuracies
    for i, acc in enumerate(test_per_class_accuracies):
        final_log[f'Final_Class/test_accuracy_{i}'] = acc

    wandb.log(final_log)
    
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multi-Objective ResNet-18 Training on CIFAR')
    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar10-lt', 'cifar100', 'cifar100-lt', 
                                                        'snake', 'snake12', 'inat-lt', 'places-lt', 'imagenet-lt'], 
                       default='cifar10', help='Dataset to use')
    parser.add_argument('--sampler', type=str, default='none', help='Sampler name', 
                        choices=['none', 'ib', 'cb', 'en', 'cben', 'cbc', 'progressive', 'adaprogressive', 'adapg'])
    parser.add_argument('--sampler_milestones', type=str, default='50,100', help='Milestones for sampler')
    parser.add_argument('--classes_per_stage', type=int, default=3, 
                            help='Number of classes to add per stage (K) for enhanced progressive sampler')
    parser.add_argument('--initial_classes', type=int, default=3, 
                            help='Number of initial head classes for enhanced progressive sampler')
    parser.add_argument('--min_epochs_per_stage', type=int, default=5, 
                            help='Minimum epochs per stage for adaptive progressive sampler')
    parser.add_argument('--autoaug', default=False, action='store_true', help='Use AutoAug')
    parser.add_argument('--cutout', default=False, action='store_true', help='Use Cutout')
    parser.add_argument('--imb_factor', type=int, default=None, 
                            help='Imbalance factor for long-tailed datasets: default is None for regular datasets and can use 50, 100, 200 for cifar10/100-lt')
    parser.add_argument('--arch', type=str, default='resnet18', help='Model name')
    parser.add_argument('--pretrained', default=False, action='store_true', help='Pretrained model')
    parser.add_argument('--agg', type=str, default=None, help='Aggregator name', 
                        choices=['none', 'mean', 'upgrad', 'pcgrad', 'amtl', 'nashmtl', 
                        'imtlg', 'mgda', 'cagrad', 'dualproj', 'nupgrad', 'pnupgrad', 
                        'stch', 'stch_adaptive'])
    parser.add_argument('--optimizer', type=str, default='adam', help='Optimizer name', 
                        choices=['sgd', 'adam', 'adamw', 'rmsprop'])
    parser.add_argument('--scheduler', type=str, default='warmup_multistep', help='Scheduler name', 
                        choices=['none', 'cosine', 'cosine_warmrestarts', 'warmup10_cosine', 'warmup20_cosine', 
                        'multistep', 'warmup_multistep', 'warmup_poly', 'warmup_ier'])
    parser.add_argument('--milestones', type=str, default='160,180', help='Milestones for scheduler')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--wd', type=float, default=5e-4, help='Weight decay')
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Save directory')
    parser.add_argument('--resume', type=str, default='', help='Resume from checkpoint')
    parser.add_argument('--wandb_run_id', type=str, default='', help='WandB run ID to resume (optional)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--criterion', type=str, default='cwrm', help='Criterion name', 
                        choices=['cwrm', 'pcwrm', 'pgcwrm', 'facwrm', 'cfacwrm', 'cwrm_bcl'])
    parser.add_argument('--norm_strategy', type=str, default='none', help='Normalization strategy for FACWRM or CFACWRM', 
                        choices=['inverse_sqrt', 'inverse', 'balanced', 'effective_numbers', 'log_balanced', 'none'])
    args = parser.parse_args()

    main(args)