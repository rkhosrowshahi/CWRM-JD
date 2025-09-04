

import argparse
from datetime import datetime
import itertools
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from src.cwrm import BalSCL, ClassWiseCrossEntropy, ClassWiseCrossEntropyAndBCL, ProgressiveClassWiseCrossEntropy, ProgressiveGroupingClassWiseCrossEntropy, ProgressiveGroupingClassWiseCrossEntropyAndBCL
from src.facwrm import FrequencyNormalizedCWRM, ConsistentFrequencyNormalizedCWRM, compute_class_frequencies_from_dataset
from src.utils.utils import *
from src.utils.sampler import get_sampler
from src.utils.ewc import EWCManager
from torch.utils.data import DataLoader
# Set environment variables for better CUDA error handling
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Enable synchronous CUDA error reporting
# os.environ['TORCH_USE_CUDA_DSA'] = '1'    # Enable device-side assertions


def train_epoch(model, train_loader, criterion, optimizer, aggregator, device, epoch, num_classes, sampler=None, ewc_manager=None, args=None):
    """Train for one epoch."""

    # Set epoch for STCH aggregator if applicable
    if aggregator is not None and hasattr(aggregator, 'set_epoch'):
        aggregator.set_epoch(epoch)
    
    # Update EWC manager epoch
    if ewc_manager is not None:
        ewc_manager.update_epoch(epoch)

    running_class_losses = np.zeros(num_classes)
    running_total_loss = 0.0
    model.train()
    running_accuracy = 0.0
    total_samples = 0
    num_batches = len(train_loader)
    num_batches = max(num_batches, 1)
    
    # Track per-class correct predictions and totals for per-class accuracy calculation
    class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        # full_inputs, full_targets = next(full_train_iter)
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
            elif isinstance(criterion, ClassWiseCrossEntropyAndBCL) or isinstance(criterion, ProgressiveGroupingClassWiseCrossEntropyAndBCL):
                # full_inputs, full_targets = next(full_train_iter) # new
                # batch_size_bcl = full_targets.shape[0]
                # full_inputs = torch.cat([full_inputs[0], full_inputs[1], full_inputs[2]], dim=0)
                # full_inputs, full_targets = full_inputs.to(device), full_targets.to(device)
                # features, _, centers = model(full_inputs, use_fc=False) # new
                # centers = centers[:num_classes]
                # _, f2, f3 = torch.split(features, [batch_size_bcl, batch_size_bcl, batch_size_bcl], dim=0)
                # features = torch.cat([f2.unsqueeze(1), f3.unsqueeze(1)], dim=1)
                # # Reduced Objectives Groups for Logits
                # # inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
                # inputs = inputs[0]
                # inputs, targets = inputs.to(device), targets.to(device)
                # logits = model(inputs, use_fc=True) # new
                # # logits, _, __ = torch.split(logits, [batch_size, batch_size, batch_size], dim=0)
                inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
                inputs, targets = inputs.to(device), targets.to(device)
                features, logits, centers = model(inputs, use_fc=False)
                centers = centers[:num_classes]
                _, f2, f3 = torch.split(features, [batch_size, batch_size, batch_size], dim=0)
                features = torch.cat([f2.unsqueeze(1), f3.unsqueeze(1)], dim=1)
                logits, _, __ = torch.split(logits, [batch_size, batch_size, batch_size], dim=0)

                class_losses, losses, total_loss, present_class_indices, bcl_loss = criterion(logits, targets, centers, features, targets, 
                                                                                                sampler=sampler, return_present_only=True) # for backward pass and logging
        except ValueError as e:
            print(f"Warning: Error computing losses: {e}, skipping batch")
            continue
            
        # Set losses for STCH aggregator if applicable
        if aggregator is not None and hasattr(aggregator, 'set_losses'):
            aggregator.set_losses(losses)

        # Compute multi-objective losses and backward pass via torchjd
        if aggregator is None:
            total_loss.backward() # torch default backward is faster than torchjd backward here only but no difference in results
        else:
            # Compute BCL gradients if using BCL criterion
            # Get model parameters for gradient computation
            model_params = list(model.parameters())
            if isinstance(criterion, ClassWiseCrossEntropyAndBCL) or isinstance(criterion, ProgressiveGroupingClassWiseCrossEntropyAndBCL):
                if not args.bcl_in_moo:
                    
                    # Compute BCL gradients
                    bcl_grads = torch.autograd.grad(bcl_loss, model_params, create_graph=True, retain_graph=True)
                    beta = 0.8
                    bcl_grads = [beta * grad for grad in bcl_grads]
                    
                    # Use torchjd backward for main losses
                    backward(losses, aggregator=aggregator) # torchjd backward for multi-losses
                    
                    # Add BCL gradients to the aggregated gradients from torchjd
                    for param, bcl_grad in zip(model_params, bcl_grads):
                        if param.grad is not None:
                            param.grad += bcl_grad
                else:
                    # Alternative way to add BCL is to add to MOO losses
                    losses = torch.cat([losses, bcl_loss.unsqueeze(0)], dim=0)
                    backward(losses, aggregator=aggregator) # torchjd backward for multi-losses
                # Add EWC gradients if EWC is enabled
                if ewc_manager is not None:
                    ewc_grads = ewc_manager.get_gradients(model)
                    for param, ewc_grad in zip(model_params, ewc_grads):
                        if ewc_grad is not None and param.grad is not None:
                            param.grad += ewc_grad
            else:
                # Standard torchjd backward for non-BCL criteria
                backward(losses, aggregator=aggregator) # torchjd backward for multi-losses
        
        

                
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
        
        # Log batch results using utility function
        should_log, log_dict = log_batch_results(epoch, batch_idx, total_loss, correct, targets, predicted, 
                                                class_losses, num_batches, aggregator)
        if should_log:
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
    
    test_total_loss = AverageMeter('CE_Loss', ':.4e')
    test_class_losses = torch.zeros(num_classes, device=device)
    top1 = AverageMeter('Acc@1', ':6.2f')

    all_preds = []
    all_targets = []
    
    num_batches = len(test_loader)
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            batch_size = targets.size(0)
            logits = model(inputs, use_fc=True)

            losses = criterion(logits, targets)
            
            test_total_loss.update(losses.mean().item(), batch_size)
            test_class_losses += losses
            
            # Compute accuracy
            _, pred = logits.max(1)
            
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
            top1.update(accuracy(logits, targets, topk=(1,))[0], targets.size(0))
    
    # Average losses over epoch
    test_class_losses /= num_batches

    cf = confusion_matrix(all_targets, all_preds).astype(float)
    cls_cnt = cf.sum(axis=1)
    cls_hit = np.diag(cf)
    cls_acc = cls_hit / cls_cnt

    balanced_top1 = float(balanced_accuracy_score(all_targets, all_preds) * 100.0)
    
    # Calculate F1 score
    f1 = float(f1_score(all_targets, all_preds, average='weighted') * 100.0)
    
    # Calculate group-wise accuracies if class categories are provided
    many_acc = medium_acc = few_acc = None
    
    if many_classes is not None and medium_classes is not None and few_classes is not None:
        try:
            # Calculate Many classes accuracy (>100 samples) with bounds checking
            if len(many_classes) > 0:
                many_accuracies = [cls_acc[i] for i in many_classes if 0 <= i < num_classes and not np.isnan(cls_acc[i])]
                many_acc = float(np.mean(many_accuracies) * 100.0) if len(many_accuracies) > 0 else 0.0
            else:
                many_acc = 0.0
                
            # Calculate Medium classes accuracy (20-100 samples) with bounds checking
            if len(medium_classes) > 0:
                medium_accuracies = [cls_acc[i] for i in medium_classes if 0 <= i < num_classes and not np.isnan(cls_acc[i])]
                medium_acc = float(np.mean(medium_accuracies) * 100.0) if len(medium_accuracies) > 0 else 0.0
            else:
                medium_acc = 0.0
                
            # Calculate Few classes accuracy (<20 samples) with bounds checking
            if len(few_classes) > 0:
                few_accuracies = [cls_acc[i] for i in few_classes if 0 <= i < num_classes and not np.isnan(cls_acc[i])]
                few_acc = float(np.mean(few_accuracies) * 100.0) if len(few_accuracies) > 0 else 0.0
            else:
                few_acc = 0.0
                
        except (RuntimeError, IndexError, ValueError) as e:
            print(f"Warning: Error calculating group accuracies: {e}")
            many_acc = medium_acc = few_acc = 0.0
    else:
        many_acc = medium_acc = few_acc = 0.0

    acc1 = float(top1.avg)
    
    return test_class_losses, test_total_loss.avg, acc1, many_acc, medium_acc, few_acc, balanced_top1, f1, cls_acc


def main(args):
    # Set random seeds for reproducibility
    if args.seed is not None:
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
    train_dataset, train_dataset_noaug, test_dataset, num_classes, class_names, input_size = get_dataset(dataset_name=args.dataset, 
                                                                                    data_dir=args.data_dir, 
                                                                                    imbalance_factor=args.imb_factor,
                                                                                    autoaug=args.autoaug,
                                                                                    cutout=args.cutout,
                                                                                    criterion=args.criterion)
    if args.sampler == 'none' or args.sampler is None:
        sampler = None
    else:
        sampler_milestones = list(map(int, args.sampler_milestones.split(',')))
        if args.sampler == 'progressive':
            # Enhanced progressive sampler with additional parameters
            sampler = get_sampler(args.sampler)(
                train_dataset, 
                milestones=sampler_milestones,
                reverse=args.reverse_progressive,
            )
        elif args.sampler == 'adaprog':
            # Adaptive progressive sampler with intelligent staging
            sampler = get_sampler(args.sampler)(
                train_dataset,
                total_epochs=getattr(args, 'epochs', 200) - 40,
                n_k=getattr(args, 'prog_k', 3),
                n_g=getattr(args, 'prog_g', 2),
                reverse=args.reverse_progressive,
            )
        elif args.sampler == 'adaproggrouping':
            sampler = get_sampler(args.sampler)(
                train_dataset,
                total_epochs=getattr(args, 'epochs', 200) - 40,
                n_k=getattr(args, 'prog_k', 3),
                n_g=getattr(args, 'prog_g', 2),
                reverse=args.reverse_progressive,
            )
        elif args.sampler == 'adaprogsimgrouping':
            sampler = get_sampler(args.sampler)(
                train_dataset,
                total_epochs=getattr(args, 'epochs', 200),
                n_k=getattr(args, 'prog_k', 2),
                n_g=getattr(args, 'prog_g', 2),
                reverse=args.reverse_progressive,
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
    train_noaug_loader = DataLoader(train_dataset_noaug, 
                        sampler=get_sampler("cben")(train_dataset_noaug), 
                        batch_size=args.batch_size, 
                        shuffle=False, 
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
    elif args.criterion == 'pgcwrm_bcl':
        print(f'Using progressive grouping class-wise cross entropy and balanced contrastive learning with dynamic weighting: {args.use_dynamic_weighting}')
        bcl_objective = BalSCL(cls_num_list=class_counts)
        criterion = ProgressiveGroupingClassWiseCrossEntropyAndBCL(ce_objective=objective, bcl_objective=bcl_objective, num_classes=num_classes, use_dynamic_weighting=args.use_dynamic_weighting)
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
    
    # Setup EWC manager if enabled
    ewc_manager = None
    if args.use_ewc:
        ewc_manager = EWCManager(
            device=device,
            lambda_ewc=args.ewc_lambda,
            fisher_samples=args.ewc_fisher_samples
        )
        logger.info(f'EWC enabled with lambda={args.ewc_lambda}, fisher_samples={args.ewc_fisher_samples}')
    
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
            aggregator = STCH(mu=args.stch_mu,
                             warmup_epochs=args.stch_warmup_epochs,
                             eps=args.stch_eps)

        else:
            raise ValueError(f'Unsupported aggregator: {args.agg}')
    print(f'Using aggregator: {args.agg}', aggregator)
    
    # Setup wandb - handle resuming
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_kwargs = {
        "project": "mo-ltl-with-cwrm",
        "name": f"{args.dataset}_{args.arch}_{args.agg}_{timestamp}",
        "config": {
            "timestamp": timestamp,
            "dataset": args.dataset,
            "imbalance_factor": str(args.imb_factor),
            "autoaug": args.autoaug,
            "cutout": args.cutout,
            "sampler": args.sampler,
            "sampler_milestones": args.sampler_milestones,
            "reverse_progressive": args.reverse_progressive,
            "prog_k": getattr(args, 'prog_k', None),
            "prog_g": getattr(args, 'prog_g', None),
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
            "use_ewc": str(args.use_ewc),
            "ewc_lambda": str(args.ewc_lambda),
            "ewc_fisher_samples": str(args.ewc_fisher_samples),
            "bcl_in_moo": str(args.bcl_in_moo),
            "use_dynamic_weighting": str(args.use_dynamic_weighting),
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

        if args.sampler in ['prog', 'adaprog', 'adaproggrouping', 'adaprogsimgrouping']:
            # sampler.set_epoch(epoch)

            if hasattr(sampler, 'milestones') and epoch in sampler.milestones and epoch > 1:
                # Save EWC task parameters
                if ewc_manager is not None:
                    # For BCL criteria, pass only the CE component to EWC
                    if isinstance(criterion, ClassWiseCrossEntropyAndBCL) or isinstance(criterion, ProgressiveGroupingClassWiseCrossEntropyAndBCL):
                        ewc_criterion = criterion.ce_objective
                    else:
                        ewc_criterion = criterion
                    ewc_manager.save_task(train_loader, ewc_criterion, f"epoch_{epoch}")
                
            if hasattr(sampler, 'cluster_classes'):
                sampler.update(epoch, model=model, optimizer=optimizer, criterion=nn.CrossEntropyLoss(), dataloader=train_noaug_loader)

            # Handle STCH reset when sampler milestones are reached (new classes added)
            if args.agg in ['stch', 'nashmtl'] and hasattr(sampler, 'milestones') and epoch in sampler.milestones:
                # Get the new number of active classes from the sampler
                if hasattr(sampler, '_get_active_classes'):
                    active_classes = sampler._get_active_classes()
                    new_num_objectives = len(active_classes)
                    print(f"STCH: Detected sampler milestone at epoch {epoch}, resetting for {new_num_objectives} objectives")
                    if args.agg == 'stch':
                        current_aggregator.reset_for_new_objectives(new_num_objectives)

                    if args.agg == 'nashmtl':
                        current_aggregator = NashMTL(n_tasks=new_num_objectives, 
                                                    max_norm=1.0, 
                                                    update_weights_every=100, 
                                                    optim_niter=100)

            train_loader = DataLoader(train_dataset,
                        sampler=sampler,
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=False,
                        drop_last=False)
        
        # Train
        train_class_losses, train_total_loss, train_acc, train_per_class_accuracies = train_epoch(model, train_loader, criterion, optimizer, current_aggregator, 
                                                                                                    device, epoch, num_classes, sampler, ewc_manager, args)
        
        # Evaluate
        test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc, test_balanced_acc, test_f1, test_per_class_accuracies = evaluate(
            model, test_loader, eval_criterion, current_aggregator, device, num_classes, many_classes, medium_classes, few_classes
        )
        
        # Calculate hypervolume metrics for multi-objective losses
        test_loss_hypervolume = None
        test_accuracy_hypervolume = None
        if epoch % 20 == 0 or epoch == 1:
            # train_loss_hypervolume = calculate_loss_hypervolume(train_losses)
            test_loss_hypervolume = calculate_loss_hypervolume(test_class_losses)
        
            # Calculate hypervolume metrics for multi-objective per-class accuracies
            # train_accuracy_hypervolume = calculate_accuracy_hypervolume(train_per_class_accuracies)
            test_accuracy_hypervolume = calculate_accuracy_hypervolume(test_per_class_accuracies)
        
        # Log results using utility functions
        log_epoch_results(logger, epoch, train_class_losses, train_total_loss, train_acc, train_per_class_accuracies,
                         test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc, 
                         test_balanced_acc, test_f1, test_per_class_accuracies, scheduler, aggregator)
        
        # Create and log wandb dictionary
        log_dict = create_wandb_log_dict(epoch, train_class_losses, train_total_loss, train_acc, train_per_class_accuracies,
                                       test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc,
                                       test_balanced_acc, test_f1, test_per_class_accuracies, scheduler, 
                                       test_loss_hypervolume, test_accuracy_hypervolume, aggregator)
        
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
    log_training_completion(logger, total_time, best_acc)

    # Create and log final wandb dictionary
    final_log = create_final_wandb_log_dict(epoch, train_class_losses, train_total_loss, train_acc, train_per_class_accuracies,
                                           test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc,
                                           test_balanced_acc, test_f1, test_per_class_accuracies, 
                                           test_loss_hypervolume, test_accuracy_hypervolume)

    wandb.log(final_log)
    
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multi-Objective ResNet-18 Training on CIFAR')
    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar10-lt', 'cifar100', 'cifar100-lt', 
                                                        'snake', 'snake12', 'inat-lt', 'places-lt', 'imagenet-lt'], 
                       default='cifar10', help='Dataset to use')
    parser.add_argument('--sampler', type=str, default='none', help='Sampler name', 
                        choices=['none', 'ib', 'cb', 'en', 'cben', 'cbc', 'prog', 
                                'adaprog', 'adaproggrouping', 'adaprogsimgrouping'])
    parser.add_argument('--sampler_milestones', type=str, default='50,100', help='Milestones for sampler')
    parser.add_argument('--prog_k', type=int, default=3, 
                            help='Number of classes to add per stage (K) for progressive sampler')
    parser.add_argument('--prog_g', type=int, default=2, 
                            help='Number of groups for progressive sampler')
    parser.add_argument('--reverse_progressive', default=False, action='store_true', 
                            help='Reverse progressive sampler order to start from tail classes')
    parser.add_argument('--autoaug', default=False, action='store_true', help='Use AutoAug')
    parser.add_argument('--cutout', default=False, action='store_true', help='Use Cutout')
    parser.add_argument('--imb_factor', type=int, default=None, 
                            help='Imbalance factor for long-tailed datasets: default is None for regular datasets and can use 50, 100, 200 for cifar10/100-lt')
    parser.add_argument('--arch', type=str, default='resnet18', help='Model name')
    parser.add_argument('--pretrained', default=False, action='store_true', help='Pretrained model')
    parser.add_argument('--agg', type=str, default=None, help='Aggregator name',
                        choices=['none', 'mean', 'upgrad', 'pcgrad', 'amtl', 'nashmtl',
                        'imtlg', 'mgda', 'cagrad', 'dualproj', 'nupgrad', 'pnupgrad', 'stch'])
    # STCH-specific parameters
    parser.add_argument('--stch_mu', type=float, default=1.0, help='STCH smoothing parameter (default: 1.0)')
    parser.add_argument('--stch_warmup_epochs', type=int, default=10, help='STCH warmup epochs (default: 10)')
    parser.add_argument('--stch_eps', type=float, default=1e-20, help='STCH epsilon for numerical stability (default: 1e-20)')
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
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--criterion', type=str, default='cwrm', help='Criterion name',
                        choices=['cwrm', 'pcwrm', 'pgcwrm', 'pgcwrm_bcl', 'facwrm', 'cfacwrm', 'cwrm_bcl'])
    parser.add_argument('--norm_strategy', type=str, default='none', help='Normalization strategy for FACWRM or CFACWRM', 
                        choices=['inverse_sqrt', 'inverse', 'balanced', 'effective_numbers', 'log_balanced', 'none'])

    # Dynamic weighting for MOO losses
    parser.add_argument('--use_dynamic_weighting', default=False, action='store_true', help='Enable dynamic weighting')
    # EWC parameters
    parser.add_argument('--use_ewc', default=True, action='store_true', help='Enable Elastic Weight Consolidation')
    parser.add_argument('--ewc_lambda', type=float, default=0.001, help='EWC regularization strength (default: 0.001)')
    parser.add_argument('--ewc_fisher_samples', type=int, default=1000, help='Number of samples for Fisher Information estimation (default: 1000)')
    # BCL parameters
    parser.add_argument('--bcl_beta', type=float, default=0.8, help='BCL beta parameter (default: 0.8)')
    parser.add_argument('--bcl_temp', type=float, default=0.8, help='BCL temperature parameter (default: 0.8)')
    parser.add_argument('--bcl_in_moo', default=False, action='store_true', help='Add BCL to MOO losses')
    args = parser.parse_args()

    main(args)