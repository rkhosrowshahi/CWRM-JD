"""

"""

import argparse
from datetime import datetime
import os
import random
import time
import gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
import logging
from torch.utils.data import DataLoader
from torchjd.autojac import backward, jac_to_grad
from torchjd.aggregation import UPGrad, PCGrad, Mean, AlignedMTL, NashMTL, IMTLG, MGDA, CAGrad, DualProj
from sklearn.metrics import f1_score
from src.objectives.js import JSDivergenceLoss
from src.clustering import GradCluster
from src.objectives.bcl import BalSCL
from src.dataset.dataloader import get_dataset
from src.jd import NUPGrad, PNUPGrad, OSNMFPGA, SVDPGA
from src.cwrm import ClassWiseRiskMinimizationLoss, EmpiricalRiskMinimizationLoss
from src.facwrm import FrequencyNormalizedCWRM, ConsistentFrequencyNormalizedCWRM, compute_class_frequencies_from_dataset
from src.utils.utils import *
from src.utils.sampler import get_sampler
from src.weightening import *


def train_epoch(model, train_loader, criterion, bcl_criterion, js_criterion, optimizer, aggregator, sampler,
                     class_clustering, weight_scheduler, epoch, num_classes, class_counts, device, args):
    """Train for one epoch using Class Clustering."""
    model.train()
    
    # running_group_losses = []
    running_total_loss = AverageMeter("CE_Loss", ":.4e")
    running_accuracy = AverageMeter("Acc@1", ":6.2f")
    running_f1 = AverageMeter("F1", ":6.2f")
    running_bcl_loss = AverageMeter("BCL_Loss", ":.4e")
    running_js_loss = AverageMeter("JS_Loss", ":.4e")

    num_batches = len(train_loader)
    bcl_loss = None # initialize with a large value
    js_loss = None # initialize with a large value
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        batch_size = targets.size(0)
        present_classes = torch.unique(targets)
        # Forward pass
        optimizer.zero_grad()
        features = None
        if isinstance(inputs, list):
            inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
            inputs, targets = inputs.to(device), targets.to(device)
            
            features, feat_mlp, logits, centers = model(inputs)
            # centers = centers[:num_classes]
            centers = centers[:num_classes]
            _, f2, f3 = torch.split(feat_mlp, [batch_size, batch_size, batch_size], dim=0)
            feat_mlp = torch.cat([f2.unsqueeze(1), f3.unsqueeze(1)], dim=1)
            logits, _, __ = torch.split(logits, [batch_size, batch_size, batch_size], dim=0)
            features, _, __ = torch.split(features, [batch_size, batch_size, batch_size], dim=0)
            
            bcl_loss = bcl_criterion(centers, feat_mlp, targets, num_classes)
            js_loss = js_criterion(inputs, logits, targets, batch_size)
            
        else:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs, return_logits=True)
                
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        total_loss = ce_loss.mean()

        class_losses = torch.zeros(num_classes, device=device)
        for c in range(num_classes):
            mask = (targets == c)
            if mask.any():
                class_losses[c] = ce_loss[mask].mean()

        # get dynamic class weights
        class_weights = torch.ones(num_classes, device=device)       
        if weight_scheduler is not None:
            if hasattr(weight_scheduler, 'get_weights_based_on_epoch'):
                class_weights = weight_scheduler.get_weights_based_on_epoch(epoch)
            elif hasattr(weight_scheduler, 'get_weights_based_on_loss'):
                class_weights = weight_scheduler.get_weights_based_on_loss(class_losses)  # shape [C]

        # Compute cluster losses
        group_losses = []
        for cluster_idx, cluster in enumerate(class_clustering.class_clusters):
            if len(cluster) == 0:
                continue
            # Find which classes in this cluster are present in the batch
            cluster_tensor = torch.tensor(cluster)
            present_in_cluster = torch.isin(cluster_tensor, present_classes)
            # print(f"cluster {cluster_idx}, cluster: {cluster}, present in cluster: {present_in_cluster}")
            
            if present_in_cluster.any():
                present_cluster_classes = cluster_tensor[present_in_cluster]
                # Compute loss for this cluster
                # group_losses_list = torch.zeros(len(present_cluster_classes), device=device)
                group_losses_list = []
                for index, class_id in enumerate(present_cluster_classes):
                    class_mask = targets == class_id
                    if class_mask.any():
                        # class_loss = F.cross_entropy(class_logits, class_targets)
                        class_loss = class_losses[class_id]
                        group_losses_list.append(class_loss * class_weights[class_id])
                
                # print(f"group losses list: {group_losses_list}")
                group_loss = torch.stack(group_losses_list).mean()
                group_losses.append(group_loss)
        
        group_losses = torch.stack(group_losses)
        # Combine losses for multi-objective optimization
        if len(group_losses) > 0 and aggregator is not None:
            losses = group_losses
            
            # if args.bcl_in_moo and bcl_loss is not None:
            #     bcl_loss_weighted = bcl_loss * 1.0
            #     losses = torch.cat([losses, bcl_loss_weighted.unsqueeze(0)], dim=0)
            #     if args.use_js and args.js_in_moo and js_loss is not None:
            #         js_loss_weighted = js_loss * 1.0
            #         losses = torch.cat([losses, js_loss_weighted.unsqueeze(0)], dim=0)
            #     backward(losses)
            #     jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
            # else:
            combined_loss = torch.tensor(0.0, device=device)
            if bcl_loss is not None:
                combined_loss += bcl_loss * args.bcl_lambda

            if args.use_js and js_loss is not None:
                combined_loss += js_loss * args.js_lambda

            if combined_loss > 0.0:
                combined_grads = torch.autograd.grad(combined_loss, model.parameters(), 
                                                       create_graph=True, retain_graph=True)
                if args.bcl_in_moo:
                    losses = torch.cat([losses, bcl_loss.unsqueeze(0)], dim=0)
                backward(losses)
                jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
                for param, combined_g in zip(model.parameters(), combined_grads):
                    if combined_g is not None and param.grad is not None:
                        param.grad += combined_g
                    elif combined_g is not None and param.grad is None:
                        param.grad = combined_g
            else:
                if args.bcl_in_moo:
                    losses = torch.cat([losses, bcl_loss.unsqueeze(0)], dim=0)
                if args.use_js and args.js_in_moo:
                    losses = torch.cat([losses, js_loss.unsqueeze(0)], dim=0)
                backward(losses)
                jac_to_grad((p for p in model.parameters() if hasattr(p, 'jac')), aggregator)
        else:
            # Fallback to standard backward pass if no aggregator is used meaning CE method
            total_loss.backward()
        
        optimizer.step()
        
        # Logging
        running_total_loss.update(total_loss.item(), targets.size(0))
        
        running_accuracy.update(accuracy(logits, targets, topk=(1,))[0].item(), targets.size(0))
        current_f1 = f1_score(targets.cpu().numpy(), logits.max(1)[1].cpu().numpy(), average='weighted') * 100.0
        running_f1.update(current_f1, targets.size(0))
        running_bcl_loss.update(bcl_loss.item(), targets.size(0))
        if js_loss is not None:
            running_js_loss.update(js_loss.item(), targets.size(0))
        
        # Log every few batches
        if batch_idx % (num_batches // 10) == 0:
            curr_loss = running_total_loss.avg
            curr_acc = running_accuracy.avg
            curr_f1 = running_f1.avg
            curr_bcl_loss = running_bcl_loss.avg
            curr_js_loss = running_js_loss.avg
            # Get cluster info
            cluster_info = class_clustering.get_cluster_info()

            counter = Counter(targets.tolist())
            class_counts = [counter.get(i, 0) for i in range(num_classes)]
            
            print(f'Epoch: {epoch}, Batch: {batch_idx}, '
                  f'Acc: {curr_acc:.2f}%, F1: {curr_f1:.2f}%, '
                  f'CE Loss: {curr_loss:.4f}, '
                  f'BCL: {curr_bcl_loss:.4f}, '
                  f'JS: {curr_js_loss:.4f}, '
                  f'Group losses: {group_losses.detach().cpu()}, '
                  f'Class counts: {class_counts}')
            
            # Log to wandb
            global_step = (epoch - 1) * num_batches + batch_idx
            log_dict = {
                'Train/batch_total_loss': curr_loss,
                'Train/batch_accuracy': curr_acc,
                'Train/batch_f1': curr_f1,
                'Train/num_clusters': cluster_info["num_clusters"],
                'Train/bcl_loss': curr_bcl_loss,
                'Train/js_loss': curr_js_loss,
                'Global step': global_step
            }

            # Log class weights
            for i, weight in enumerate(class_weights):
                log_dict[f'Train_Class/class_weight_{i}'] = weight.item()

            # Log class losses
            for i, loss in enumerate(class_losses):
                log_dict[f'Train_Class/class_loss_{i}'] = loss.item()
            
            # Log cluster losses if available
            if group_losses.numel() > 0:
                for i, loss in enumerate(group_losses):
                    log_dict[f'Train_Clusters/cluster_{i}_loss'] = loss.item()
            
            wandb.log(log_dict)
    
    return {
        'total_loss': running_total_loss.avg,
        'total_accuracy': running_accuracy.avg,
        'f1': running_f1.avg,
        'bcl_loss': running_bcl_loss.avg,
        'js_loss': running_js_loss.avg
    }


def main(args):
    if args.seed is not None:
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
    
    # Log initial memory usage
    # log_memory_usage(logger, "Initial")
    
    # Load dataset
    logger.info(f'Loading {args.dataset.upper()} dataset...')
    train_dataset, train_dataset_noaug, test_dataset, num_classes, class_names, input_size = get_dataset(
        dataset_name=args.dataset, 
        data_dir=args.data_dir, 
        imbalance_factor=args.imb_factor,
        autoaug=args.autoaug,
        cutout=args.cutout,
        arch=args.arch
    )
    
    if args.sampler == 'none' or args.sampler is None:
        sampler = None
    else:
        if args.sampler == 'pw':
            sampler = get_sampler(args.sampler)(train_dataset, beta0=1, beta1=0, total_epochs=args.epochs, anneal_epochs=150)
        elif args.sampler == 'ms':
            sampler_milestones = list(map(int, args.sampler_milestones.split(',')))
            sampler = get_sampler(args.sampler)(train_dataset, total_epochs=args.epochs, milestones=sampler_milestones)
        else:
            sampler = get_sampler(args.sampler)(train_dataset)
    
    train_loader = DataLoader(train_dataset, 
                        sampler=sampler, 
                        batch_size=args.batch_size, 
                        shuffle=sampler is None, 
                        num_workers=args.num_workers, 
                        pin_memory=True, 
                        drop_last=False)
    train_loader_noaug = DataLoader(train_dataset_noaug, 
                        sampler=None, 
                        batch_size=args.batch_size, 
                        shuffle=True, 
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
    model = create_model(args.arch, num_classes, input_size).to(device)
    
    logger.info(f'Class Clustering initialized with {args.cluster_k} number of clusters')

    ce_criterion = nn.CrossEntropyLoss(reduction='none')
    bcl_criterion = BalSCL(cls_num_list=class_counts, temperature=args.bcl_temp)
    js_criterion = JSDivergenceLoss(old_model=None, num_classes=num_classes, temperature=args.js_temp)
        
    # Setup optimizer and scheduler
    optimizer = get_optimizer(optimizer_type=args.optimizer, model=model, lr=args.lr, 
                             momentum=args.momentum, weight_decay=args.wd)
    
    lr_milestones = list(map(int, args.milestones.split(',')))
    scheduler = get_scheduler(scheduler_type=args.scheduler, optimizer=optimizer, 
                             milestones=lr_milestones, epochs=int(args.epochs))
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

    # Setup evaluation criterion for test set - use same as training for consistency
    eval_criterion = nn.CrossEntropyLoss()
    
    # Setup aggregator for multi-objective optimization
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
        elif args.agg == 'nupgrad':
            aggregator = NUPGrad()
        elif args.agg == 'svd_pga':
            aggregator = SVDPGA()
        elif args.agg == 'osnmf_pga':
            aggregator = OSNMFPGA()
        elif args.agg == 'pnupgrad':
            aggregator = PNUPGrad(prob=0.5)
        elif args.agg == 'imtlg':
            aggregator = IMTLG()
        elif args.agg == 'mgda':
            aggregator = MGDA()
        elif args.agg == 'cagrad':
            aggregator = CAGrad(c=0.5)
        elif args.agg == 'dualproj':
            aggregator = DualProj()
        else:
            raise ValueError(f'Unsupported aggregator: {args.agg}')
    
    print(f'Using aggregator: {args.agg}', aggregator)

    # Initialize Class Clustering
    print(f'Using cluster classes: {args.cluster_classes}')
    if args.cluster_classes:
        class_clustering = GradCluster(
            num_classes=num_classes,
            k=args.cluster_k,
            device=device
        )
        class_clustering.cluster_classes(num_classes, model, train_loader_noaug, optimizer)
    else:
        class_clustering = GradCluster(
            num_classes=num_classes,
            k=num_classes,
            device=device
        )
        args.cluster_k = num_classes

    clustering_info = class_clustering.get_cluster_info()
    print(f"Clusters: {clustering_info['class_clusters']}")
    print(f"Cluster sizes: {clustering_info['cluster_sizes']}")
    print(f"Cluster number: {clustering_info['num_clusters']}")
    
    # Setup wandb
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_kwargs = {
        "project": f"mo-ltl-with-class-clustering-{args.dataset}-{args.imb_factor}-{args.arch}",
        "name": f"{args.agg}-{timestamp}",
        "config": {
            "timestamp": timestamp,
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
            "bcl_in_moo": args.bcl_in_moo,
            "bcl_temp": str(args.bcl_temp),
            "bcl_lambda": str(args.bcl_lambda),
            "use_js": args.use_js,
            "js_in_moo": args.js_in_moo,
            "js_temp": str(args.js_temp),
            "js_lambda": str(args.js_lambda),
            # Class Clustering specific parameters
            "cluster_k": args.cluster_k,
        },
        "tags": ["GradCluster"] + [tag for tag in [args.dataset, args.arch, args.agg, args.sampler] if tag is not None]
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
    wandb_run_id = wandb.run.id
    
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f'Loading checkpoint {args.resume}')
            checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            
            if not args.wandb_run_id and 'wandb_run_id' in checkpoint:
                stored_run_id = checkpoint['wandb_run_id']
                logger.info(f'Found stored WandB run ID in checkpoint: {stored_run_id}')
                logger.info('To resume the WandB run, restart with: --wandb_run_id {}'.format(stored_run_id))
            
            logger.info(f'Resumed from epoch {start_epoch}')
        else:
            logger.error(f'No checkpoint found at {args.resume}')
    
    # Training loop
    logger.info('Starting Class Clustering training...')
    start_time = time.time()

    steps_per_epoch = len(train_loader)
    total_steps = 200 * steps_per_epoch

    # class_freq: torch.Tensor of counts (e.g., training set histogram)
    weight_scheduler = None
    if args.weight_scheduler == 'afpw':
        weight_scheduler = AFPW(class_counts=class_counts, total_steps=total_steps, device=device)
    elif args.weight_scheduler == 'acw':
        w0 = torch.tensor([1.0 if c in [0,1,2] else 
                    0.6 if c in [3,4,5,6] else 
                    0.15 for c in range(num_classes)], device=device)
        w1 = torch.ones(num_classes, device=device)
        t0 = 90
        tau = 20
        weight_scheduler = ACW(w0, w1, t0=t0, tau=tau, device=device)
    elif args.weight_scheduler == 'log':
        weight_scheduler = LogClassWeights(class_counts=class_counts, device=device)
    elif args.weight_scheduler == 'inverse':
        weight_scheduler = InverseClassWeights(class_counts=class_counts, device=device)
    elif args.weight_scheduler == 'aifw':
        weight_scheduler = AnnealedInverseFrequencyWeights(class_counts=class_counts, total_epochs=args.epochs, anneal_epochs=150)
    else:
        weight_scheduler = None
    
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f'\nEpoch {epoch}/{args.epochs}')
        logger.info(f'Learning rate: {scheduler.get_last_lr()[0]:.6f}')
        
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
            if sampler.state != 'head' and sampler.state != 'cont':
                js_criterion.set_old_model(model, sampler.prev_classes)

        if (hasattr(sampler, 'milestones') and (epoch) in sampler.milestones):
            if args.cluster_classes:
                class_clustering.cluster_classes(num_classes, model, train_loader_noaug, optimizer)
            class_clustering_info = class_clustering.get_cluster_info()
            print(f"Clusters: {class_clustering_info['class_clusters']}")
            print(f"Cluster sizes: {class_clustering_info['cluster_sizes']}")
            print(f"Cluster number: {class_clustering_info['num_clusters']}")

        if epoch == lr_milestones[0]:
            args.use_js = False

        # bcl_criterion.cls_num_list = sampler.active_classes
        
        # Train
        results = train_epoch(model, train_loader, criterion, bcl_criterion, js_criterion, 
                            optimizer, aggregator, sampler, class_clustering, weight_scheduler,
                            epoch, num_classes, class_counts, device, args)

        train_total_loss = results['total_loss']
        train_acc = results['total_accuracy']
        train_f1 = results['f1']
        bcl_loss = results['bcl_loss']
        js_loss = results['js_loss']
        class_clustering_info = class_clustering.get_cluster_info()
        
        # Evaluate
        eval_results = evaluate(
            model, test_loader, eval_criterion, device, num_classes, 
            many_classes, medium_classes, few_classes
        )
        test_class_losses = eval_results['class_losses']
        test_total_loss = eval_results['total_loss']
        test_acc = eval_results['total_accuracy']
        many_acc = eval_results['many_accuracy']
        medium_acc = eval_results['medium_accuracy']
        few_acc = eval_results['few_accuracy']
        test_balanced_acc = eval_results['balanced_accuracy']
        test_f1 = eval_results['f1']
        test_class_accuracies = eval_results['class_accuracies']
        
        # Log results
        logger.info(f'Train Loss: {train_total_loss:.4f}, Train Acc: {train_acc:.2f}%, Train F1: {train_f1:.2f}%, BCL Loss: {bcl_loss:.4f}')
        logger.info(f'Test Loss: {test_total_loss:.4f}, Test Acc: {test_acc:.2f}%, Test Balanced Acc: {test_balanced_acc:.2f}%, Test F1: {test_f1:.2f}%')
        logger.info(f'Clusters number: {class_clustering_info["num_clusters"]}, Sizes: {class_clustering_info["cluster_sizes"]}')
        logger.info(f'Clusters: {class_clustering_info["class_clusters"]}')
        
        # Log group-wise accuracies if available
        if many_acc is not None and medium_acc is not None and few_acc is not None:
            logger.info(f'Group Accuracies - Many (>100): {many_acc:.2f}%, Medium (20-100): {medium_acc:.2f}%, Few (<20): {few_acc:.2f}%')
        
        # Calculate hypervolume metrics
        if epoch % 20 == 0 or epoch == 1:
            test_loss_hypervolume = calculate_loss_hypervolume(test_class_losses)
            test_accuracy_hypervolume = calculate_accuracy_hypervolume(test_class_accuracies)
        
        # Wandb logging
        log_dict = {
            'Epoch': epoch,
            'Train/total_loss': train_total_loss,
            'Train/accuracy': train_acc,
            'Train/bcl_loss': bcl_loss,
            'Train/js_loss': js_loss,
            'Test/total_loss': test_total_loss,
            'Test/class_avg_losses': test_class_losses.mean().item(),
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
        
        # Log per-class test losses and accuracies
        for i, l in enumerate(test_class_losses):
            log_dict[f'Test_Class/class_loss_{i}'] = l
        for i, acc in enumerate(test_class_accuracies):
            log_dict[f'Test_Class/class_accuracy_{i}'] = acc
        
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
                                f'META_{args.arch}_{args.dataset}_{args.agg}_seed{args.seed}_last_checkpoint.pth'))
        
        # Save best checkpoint
        if is_best:
            torch.save(checkpoint, 
                       os.path.join(args.save_dir, 
                                    f'META_{args.arch}_{args.dataset}_{args.agg}_seed{args.seed}_best_checkpoint.pth'))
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

    # Log final cluster information
    class_clustering_info = class_clustering.get_cluster_info()
    logger.info(f'Final clusters number: {class_clustering_info["num_clusters"]} clusters')
    logger.info(f'Final clusters: {class_clustering_info["class_clusters"]}')
    logger.info(f'Final cluster sizes: {class_clustering_info["cluster_sizes"]}')
    
    final_log = {
        'Epoch': epoch,
        'Final/test_accuracy': best_acc,
        'Final/test_balanced_accuracy': test_balanced_acc,
        'Final/test_f1': test_f1,
        'Final/test_many_accuracy': many_acc,
        'Final/test_medium_accuracy': medium_acc,
        'Final/test_few_accuracy': few_acc,
        'Final/test_loss': test_total_loss,
        'Final/test_class_avg_losses': np.mean(test_class_losses),
        'Final/train_accuracy': train_acc,
        'Final/train_loss': train_total_loss,
        'Final/train_js_loss': js_loss,
        'Final/test_loss_hypervolume': test_loss_hypervolume,
        'Final/test_accuracy_hypervolume': test_accuracy_hypervolume,
        'Final/num_clusters': class_clustering_info["num_clusters"],
    }

    # Log final cluster sizes
    for i, size in enumerate(class_clustering_info["cluster_sizes"]):
        final_log[f'Final_Clusters/cluster_{i}_size'] = size

    wandb.log(final_log)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Class Clustering: Multi-Objective Training with Adaptive Gradient-Based Grouping')
    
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
                        choices=['none', 'ib', 'cb', 'en', 'cben', 'logcb', 'pw', 'ms'],
                        help='Data sampling strategy (none=random, ib=inverse, cb=class balanced, etc.)')

    parser.add_argument('--sampler_milestones', type=str, default='50,100',
                        help='Milestones for sampler')
    
    # ===== Model Architecture =====
    parser.add_argument('--arch', type=str, default='resnet18',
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
    parser.add_argument('--agg', type=str, default='pcgrad',
                        choices=['none', 'mean', 'upgrad', 'pcgrad', 'pcgrad_robust', 'amtl', 'amtl_robust', 
                                'amtl_adaptive', 'nashmtl', 'imtlg', 'mgda', 'cagrad', 'dualproj', 'nupgrad', 'pnupgrad', 'svd_pga', 'osnmf_pga'],
                        help='Multi-objective gradient aggregation method')
    
    # ===== Class Clustering Parameters =====

    parser.add_argument('--cluster_classes', default=False, action='store_true',
                        help='Whether to cluster classes')

    parser.add_argument('--cluster_k', type=int, default=4,
                        help='Initial number of clusters')
    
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
    
    # ===== Training Configuration =====
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    
    parser.add_argument('--epochs', type=int, default=200,
                        help='Total number of training epochs')
    
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers')
    
    # ===== Checkpointing & Resuming =====
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save model checkpoints')
    
    parser.add_argument('--resume', type=str, default='',
                        help='Path to checkpoint file to resume training from')
    
    parser.add_argument('--wandb_run_id', type=str, default='',
                        help='WandB run ID to resume logging (optional)')
    
    # ===== Reproducibility =====
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')

    # ===== BCL =====
    parser.add_argument('--bcl_temp', type=float, default=0.1,
                        help='BCL temperature')
    parser.add_argument('--bcl_in_moo', default=False, action='store_true',
                        help='Whether to use BCL in MOO or add to gradient aggregation')
    parser.add_argument('--bcl_lambda', type=float, default=0.5,
                        help='BCL lambda')


    # ===== Janson-Shannon Divergence =====
    parser.add_argument('--use_js', default=False, action='store_true',
                        help='Whether to use JS loss')
    parser.add_argument('--js_in_moo', default=False, action='store_true',
                        help='Whether to use JS in MOO or add to gradient aggregation')
    parser.add_argument('--js_temp', type=float, default=1.0,
                        help='JS temperature')
    parser.add_argument('--js_lambda', type=float, default=0.1,
                        help='JS lambda')

    # ===== Weight Scheduler =====
    parser.add_argument('--weight_scheduler', type=str, default=None,
                        choices=['afpw', 'acw', 'log', 'inverse', 'aifw'],
                        help='Weight scheduler')
    
    args = parser.parse_args()

    print(args)

    main(args)
