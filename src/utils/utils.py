import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau, SequentialLR
import torchvision
from collections import Counter
from sklearn.metrics import f1_score
from .scheduler import WarmupMultiStepLR, WarmupCosineAnnealingLR
from ..models.resnet import BCLModel, resnet20, resnet32, resnet56



def get_scheduler(scheduler_type: str, optimizer: torch.optim.Optimizer, milestones: list, epochs: int):
    """
    Create learning rate scheduler based on type.
    
    Args:
        scheduler_type: Type of scheduler ('cosine', 'multistep', etc.)
        optimizer: PyTorch optimizer
        milestones: List of milestone epochs for MultiStepLR
        epochs: Total number of training epochs
        
    Returns:
        Configured learning rate scheduler
    """
    if scheduler_type == 'cosine':
        T_max = int(epochs * 0.8)
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                     T_max=T_max, 
                                                     eta_min=optimizer.param_groups[0]['lr'] * 1e-2)
    elif scheduler_type == 'cosine_warmrestarts':
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, 
                                                              T_0=int(epochs * 0.25), 
                                                              T_mult=1,
                                                              eta_min=optimizer.param_groups[0]['lr'] * 1e-2)
    elif scheduler_type == 'warmup10_cosine':
        T_max = int(epochs * 0.8)
        return WarmupCosineAnnealingLR(optimizer, 
                                       T_max=T_max, 
                                       eta_min=optimizer.param_groups[0]['lr'] * 1e-2,
                                       warmup_epochs=10,
                                       warmup_factor=1.0/3,
                                       warmup_method="linear")
    elif scheduler_type == 'warmup20_cosine':
        T_max = int(epochs * 0.8)
        return WarmupCosineAnnealingLR(optimizer, 
                                       T_max=T_max, 
                                       eta_min=optimizer.param_groups[0]['lr'] * 1e-2,
                                       warmup_epochs=20,
                                       warmup_factor=1.0/3,
                                       warmup_method="linear")
    elif scheduler_type == 'multistep':
        return optim.lr_scheduler.MultiStepLR(optimizer, 
                                              milestones=milestones, 
                                              gamma=0.01)
    elif scheduler_type == 'warmup_multistep':
        return WarmupMultiStepLR(optimizer, 
                                 milestones=milestones, 
                                 gamma=0.1, 
                                 warmup_epochs=5)
    elif scheduler_type == 'warmup_poly': # Polynomial decay
        # Phase 1: Linear Warm-up
        warmup_epochs = 5
        warmup_scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: (epoch + 1) / warmup_epochs
        )
        
        T_max = int(epochs * 0.8)
        # Phase 2: Polynomial decay
        decay_scheduler = optim.lr_scheduler.PolynomialLR(
            optimizer,
            total_iters=T_max * 2,
            power=5
        )

        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_epochs]
        )
    elif scheduler_type == 'warmup_ier': # Inverse Exponential Ramp
        # Phase 1: Linear Warm-up
        warmup_epochs = 5
        warmup_scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: (epoch + 1) / warmup_epochs
        )
        
        T_max = int(epochs * 0.8)
        def reverse_exp_decay(x, T_max):
            return 1 - 10 ** (-4 * (1 - x / T_max))
        # Phase 2: Polynomial decay
        decay_scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: reverse_exp_decay(epoch, T_max)
        )

        return SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_epochs]
        )
    elif scheduler_type == 'none':
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
    else:
        raise ValueError(f'Unsupported scheduler: {scheduler_type}, only none, cosine, cosine_warmrestarts, warmup10_cosine, warmup20_cosine, multistep, warmup_multistep are supported')
    

def get_optimizer(optimizer_type: str, model: nn.Module, lr: float, momentum: float, weight_decay: float):
    """
    Create optimizer based on type.
    
    Args:
        optimizer_type: Type of optimizer ('sgd', 'adam', etc.)
        model: PyTorch model
        lr: Learning rate
        momentum: Momentum factor for SGD
        weight_decay: Weight decay factor
        
    Returns:
        Configured optimizer
    """
    if optimizer_type == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif optimizer_type == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    elif optimizer_type == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_type}')
    return optimizer

def create_model(type: str, num_classes: int, input_size: int, pretrained: bool):
    """
    Create ResNet model for classification.
    
    Args:
        type: Model architecture type ('resnet18', 'resnet50', etc.)
        num_classes: Number of output classes
        input_size: Input image size (32 for CIFAR, 224 for ImageNet)
        pretrained: Whether to use pretrained weights
        
    Returns:
        Configured PyTorch model
    """
    init_weights = None
    # Initialize model with appropriate weights
    if type == 'resnet18':
        model = torchvision.models.resnet18(weights=init_weights)
    elif type == 'resnet20':
        model = resnet20(weights=init_weights)
        model.fc = nn.Linear(64, num_classes)
    elif type == 'resnet32':
        model = resnet32(weights=init_weights)
        model.fc = nn.Linear(64, num_classes)
    elif type == 'resnet32_bcl':
        feat_dim = int(np.power(2, np.ceil(np.log2(num_classes))))
        print(f"Adaptive Feature dimension: {feat_dim} in ResNet32 BCL")
        model = BCLModel(name='resnet32', num_classes=num_classes, head='mlp', use_norm=True, feat_dim=feat_dim)
    elif type == 'resnet32_bcl_128':
        feat_dim = 128
        model = BCLModel(name='resnet32', num_classes=num_classes, head='mlp', use_norm=True, feat_dim=feat_dim)
    elif type == 'resnet34':
        model = torchvision.models.resnet34(weights=init_weights)
    elif type == 'resnet50':
        model = torchvision.models.resnet50(weights=init_weights)
    elif type == 'resnet56':
        model = resnet56(weights=init_weights)
        model.fc = nn.Linear(64, num_classes)
    elif type == 'resnet101':
        model = torchvision.models.resnet101(weights=init_weights)
    elif type == 'resnet152':
        model = torchvision.models.resnet152(weights=init_weights)
    elif type == 'resnext50_32x4d':
        model = torchvision.models.resnext50_32x4d(weights=init_weights)
    elif type == 'resnext101_32x8d':
        model = torchvision.models.resnext101_32x8d(weights=init_weights)
    elif type == 'resnext101_64x4d':
        model = torchvision.models.resnext101_64x4d(weights=init_weights)
    else:
        raise ValueError(f'Unsupported model: {type}, only resnet18, resnet34, resnet50, resnet101, resnet152, resnext50_32x4d, resnext101_32x4d, resnext152_32x4d are supported')
    
    if input_size == 32:
        # Modify first conv layer for CIFAR (32x32) instead of ImageNet (224x224)
        # ResNet32 is already optimized for CIFAR, so no modification needed
        if type in ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x4d', 'resnext101_64x4d']:
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()  # Remove maxpool for CIFAR
             # Modify final layer for number of classes
            model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f'Unsupported input size: {input_size}, only 32 or 224 are supported')
    
    return model

from pymoo.indicators.hv import Hypervolume


def calculate_loss_hypervolume(losses_array, ref_point_scale=1.1):
    """
    Calculate hypervolume metric for multi-objective losses.
    
    Args:
        losses_array: numpy array of shape (n_objectives,) containing per-class losses
        ref_point_scale: factor to scale the reference point above max losses
        
    Returns:
        hypervolume value as float, or None if pymoo is not available
    """
    try:
        # Convert to numpy array if it's a torch tensor
        if torch.is_tensor(losses_array):
            losses_array = losses_array.detach().cpu().numpy()
        
        # Ensure it's a numpy array
        losses_array = np.array(losses_array, dtype=np.float64)
        
        # Handle empty or invalid arrays
        if losses_array.size == 0:
            print("Warning: Empty losses array provided to hypervolume calculation")
            return None
        
        # Handle NaN or infinite values
        if not np.isfinite(losses_array).all():
            print("Warning: Non-finite values in losses array")
            return None
        
        # Reshape to (1, n_objectives) for pymoo - it expects a 2D array
        if losses_array.ndim == 1:
            losses_array = losses_array.reshape(1, -1)
        
        # Need at least 2 objectives for meaningful hypervolume calculation
        if losses_array.shape[1] < 2:
            print("Warning: Need at least 2 objectives for hypervolume calculation")
            return None
        
        # Create reference point - should be worse than any observed loss
        # For minimization, reference point should be higher than max losses
        ref_point = np.max(losses_array) * ref_point_scale
        ref_point_array = np.full((losses_array.shape[1],), ref_point, dtype=np.float64)
        
        # Calculate hypervolume using pymoo
        indicator = Hypervolume(ref_point=ref_point_array)
        hv = indicator(losses_array)
        
        # Return the hypervolume value (should be a scalar)
        return hv
            
    except Exception as e:
        print(f"Warning: Failed to compute hypervolume: {e}")
        return None
    
def calculate_accuracy_hypervolume(accuracies, ref_point=1.1):
    """
    Calculate hypervolume metric for multi-objective accuracies.
    
    Args:
        accuracies: numpy array of shape (n_objectives,) containing per-class accuracies
        ref_point: reference point for the hypervolume calculation

    Returns:
        hypervolume value as float, or None if pymoo is not available
    """
    try:
        # Convert to numpy array if it's a torch tensor
        if torch.is_tensor(accuracies):
            accuracies = accuracies.detach().cpu().numpy()
        
        # Ensure it's a numpy array
        accuracies = np.array(accuracies, dtype=np.float64)
        
        # Handle empty or invalid arrays
        if accuracies.size == 0:
            print("Warning: Empty accuracies array provided to hypervolume calculation")
            return None
        
        # Handle NaN or infinite values
        if not np.isfinite(accuracies).all():
            print("Warning: Non-finite values in accuracies array")
            return None
        
        # Reshape to (1, n_objectives) for pymoo - it expects a 2D array
        if accuracies.ndim == 1:
            accuracies = accuracies.reshape(1, -1)
        
        # Need at least 2 objectives for meaningful hypervolume calculation
        if accuracies.shape[1] < 2:
            print("Warning: Need at least 2 objectives for hypervolume calculation")
            return None
        
        # Convert accuracies to errors for minimization
        errors = 1 - accuracies
        
        # Create reference point array with correct dimensions
        # Use the number of columns (n_objectives), not rows
        ref_point_array = np.full((accuracies.shape[1],), ref_point, dtype=np.float64)
        
        indicator = Hypervolume(ref_point=ref_point_array)
        hv = indicator(errors)

        return hv
    
    except Exception as e:
        print(f"Warning: Failed to compute hypervolume: {e}")
        return None
        

def get_class_sample_counts(dataset, num_classes):
    """
    Get the number of samples per class in the dataset.
    
    Args:
        dataset: PyTorch dataset
        num_classes: Total number of classes
        
    Returns:
        List of sample counts per class
    """
    # For long-tail datasets, try to get the stored samples_per_class
    if hasattr(dataset, '_create_imbalanced_indices'):
        # This is a long-tail dataset, we need to count actual samples
        class_counts = [0] * num_classes
        if hasattr(dataset, 'indices'):
            # Count classes from the selected indices
            for idx in dataset.indices:
                _, label = dataset.base_dataset[idx]
                class_counts[label] += 1
        else:
            # Fallback: iterate through the dataset
            for _, label in dataset:
                class_counts[label] += 1
        return class_counts
    else:
        # For regular datasets
        if hasattr(dataset, 'targets'):
            targets = dataset.targets
        elif hasattr(dataset, 'labels'):
            targets = dataset.labels
        else:
            # Fallback: iterate through dataset
            targets = []
            for _, label in dataset:
                targets.append(label)
        
        # Count occurrences of each class
        counter = Counter(targets)
        class_counts = [counter.get(i, 0) for i in range(num_classes)]
        return class_counts

def categorize_classes_by_sample_count(class_counts):
    """
    Categorize classes into Many (>100), Medium (20-100), Few (<20) based on sample counts.
    
    Args:
        class_counts: List of sample counts per class
        
    Returns:
        Tuple of (many_classes, medium_classes, few_classes) lists containing class indices
    """
    many_classes = []
    medium_classes = []
    few_classes = []
    
    for class_id, count in enumerate(class_counts):
        if count > 100:
            many_classes.append(class_id)
        elif count >= 20:
            medium_classes.append(class_id)
        else:
            few_classes.append(class_id)
    
    return many_classes, medium_classes, few_classes


def log_epoch_results(logger, epoch, train_class_losses, train_total_loss, train_acc, train_per_class_accuracies,
                     test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc, 
                     test_balanced_acc, test_f1, test_per_class_accuracies, scheduler, aggregator=None):
    """
    Log epoch results to console logger.
    
    Args:
        logger: Logger instance
        epoch: Current epoch number
        train_class_losses: List of per-class training losses
        train_total_loss: Total training loss
        train_acc: Training accuracy
        train_per_class_accuracies: List of per-class training accuracies
        test_class_losses: List of per-class test losses
        test_total_loss: Total test loss
        test_acc: Test accuracy
        many_acc: Many-shot accuracy
        medium_acc: Medium-shot accuracy
        few_acc: Few-shot accuracy
        test_balanced_acc: Test balanced accuracy
        test_f1: Test F1 score
        test_per_class_accuracies: List of per-class test accuracies
        scheduler: Learning rate scheduler
        aggregator: Optional aggregator for failure rate logging
    """
    # Log basic results
    logger.info(f'Train Loss: {float(train_total_loss):.4f}, Train Acc: {float(train_acc):.2f}%')
    logger.info(f'Test Loss: {float(test_total_loss):.4f}, Test Acc: {float(test_acc):.2f}%, Test Balanced Acc: {float(test_balanced_acc):.2f}%, Test F1: {float(test_f1):.2f}%')
    
    # Log group-wise accuracies if available
    if many_acc is not None and medium_acc is not None and few_acc is not None:
        logger.info(f'Group Accuracies - Many (>100): {float(many_acc):.2f}%, Medium (20-100): {float(medium_acc):.2f}%, Few (<20): {float(few_acc):.2f}%')
    
    # Log aggregator performance metrics
    if aggregator is not None and hasattr(aggregator, 'get_failure_rate'):
        failure_rate = aggregator.get_failure_rate()
        logger.info(f'Aggregator failure rate this epoch: {float(failure_rate):.4f}')


def create_wandb_log_dict(epoch, train_class_losses, train_total_loss, train_acc, train_per_class_accuracies,
                         test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc,
                         test_balanced_acc, test_f1, test_per_class_accuracies, scheduler, 
                         test_loss_hypervolume=None, test_accuracy_hypervolume=None, aggregator=None):
    """
    Create wandb logging dictionary for epoch results.
    
    Args:
        epoch: Current epoch number
        train_class_losses: List of per-class training losses
        train_total_loss: Total training loss
        train_acc: Training accuracy
        train_per_class_accuracies: List of per-class training accuracies
        test_class_losses: List of per-class test losses
        test_total_loss: Total test loss
        test_acc: Test accuracy
        many_acc: Many-shot accuracy
        medium_acc: Medium-shot accuracy
        few_acc: Few-shot accuracy
        test_balanced_acc: Test balanced accuracy
        test_f1: Test F1 score
        test_per_class_accuracies: List of per-class test accuracies
        scheduler: Learning rate scheduler
        test_loss_hypervolume: Optional test loss hypervolume
        test_accuracy_hypervolume: Optional test accuracy hypervolume
        aggregator: Optional aggregator for failure rate logging
        
    Returns:
        Dictionary for wandb logging
    """
    # Convert tensors to numpy arrays for proper numpy operations
    train_class_losses_np = train_class_losses.cpu().numpy() if hasattr(train_class_losses, 'cpu') else np.array(train_class_losses)
    test_class_losses_np = test_class_losses.cpu().numpy() if hasattr(test_class_losses, 'cpu') else np.array(test_class_losses)
    
    log_dict = {
        'Epoch': epoch,
        'Train/total_loss': float(train_total_loss),
        'Train/class_avg_losses': float(np.mean(train_class_losses_np)),
        'Train/accuracy': float(train_acc),
        'Test/total_loss': float(test_total_loss),
        'Test/class_avg_losses': float(np.mean(test_class_losses_np)),
        'Test/accuracy': float(test_acc),
        'Test/many_accuracy': float(many_acc) if many_acc is not None else None,
        'Test/medium_accuracy': float(medium_acc) if medium_acc is not None else None,
        'Test/few_accuracy': float(few_acc) if few_acc is not None else None,
        'Test/balanced_accuracy': float(test_balanced_acc),
        'Test/f1': float(test_f1),
        'lr': float(scheduler.get_last_lr()[0]),
    }
    
    # Add hypervolume metrics if available
    if test_loss_hypervolume is not None:
        log_dict['Test/loss_hypervolume'] = test_loss_hypervolume
    if test_accuracy_hypervolume is not None:
        log_dict['Test/accuracy_hypervolume'] = test_accuracy_hypervolume
    
    # Log per-class losses and accuracies
    for i, l in enumerate(train_class_losses_np):
        log_dict[f'Train_Class/class_loss_{i}'] = float(l)
    for i, l in enumerate(test_class_losses_np):
        log_dict[f'Test_Class/class_loss_{i}'] = float(l)
    
    # Log per-class accuracies
    for i, acc in enumerate(train_per_class_accuracies):
        log_dict[f'Train_Class/class_accuracy_{i}'] = float(acc) if not np.isnan(acc) else 0.0
    for i, acc in enumerate(test_per_class_accuracies):
        log_dict[f'Test_Class/class_accuracy_{i}'] = float(acc) if not np.isnan(acc) else 0.0
    
    # Log aggregator performance metrics
    if aggregator is not None and hasattr(aggregator, 'get_failure_rate'):
        failure_rate = aggregator.get_failure_rate()
        log_dict['Train/epoch_aggregator_failure_rate'] = float(failure_rate)
    
    return log_dict


def create_final_wandb_log_dict(epoch, train_class_losses, train_total_loss, train_acc, train_per_class_accuracies,
                               test_class_losses, test_total_loss, test_acc, many_acc, medium_acc, few_acc,
                               test_balanced_acc, test_f1, test_per_class_accuracies, 
                               test_loss_hypervolume=None, test_accuracy_hypervolume=None):
    """
    Create final wandb logging dictionary for training completion.
    
    Args:
        epoch: Final epoch number
        train_class_losses: List of per-class training losses
        train_total_loss: Total training loss
        train_acc: Training accuracy
        train_per_class_accuracies: List of per-class training accuracies
        test_class_losses: List of per-class test losses
        test_total_loss: Total test loss
        test_acc: Test accuracy
        many_acc: Many-shot accuracy
        medium_acc: Medium-shot accuracy
        few_acc: Few-shot accuracy
        test_balanced_acc: Test balanced accuracy
        test_f1: Test F1 score
        test_per_class_accuracies: List of per-class test accuracies
        test_loss_hypervolume: Optional test loss hypervolume
        test_accuracy_hypervolume: Optional test accuracy hypervolume
        
    Returns:
        Dictionary for final wandb logging
    """
    # Convert tensors to numpy arrays for proper numpy operations
    test_class_losses_np = test_class_losses.cpu().numpy() if hasattr(test_class_losses, 'cpu') else np.array(test_class_losses)
    
    final_log = {
        'Epoch': epoch,
        'Final/test_accuracy': float(test_acc),
        'Final/test_balanced_accuracy': float(test_balanced_acc),
        'Final/test_f1': float(test_f1),
        'Final/test_many_accuracy': float(many_acc) if many_acc is not None else None,
        'Final/test_medium_accuracy': float(medium_acc) if medium_acc is not None else None,
        'Final/test_few_accuracy': float(few_acc) if few_acc is not None else None,
        'Final/test_loss': float(test_total_loss),
        'Final/test_class_avg_losses': float(np.mean(test_class_losses_np)),
        'Final/train_accuracy': float(train_acc),
        'Final/train_loss': float(train_total_loss),
        'Final/train_class_avg_losses': float(np.mean(train_class_losses.cpu().numpy() if hasattr(train_class_losses, 'cpu') else np.array(train_class_losses))),
        'Final/many_accuracy': float(many_acc) if many_acc is not None else None,
        'Final/medium_accuracy': float(medium_acc) if medium_acc is not None else None,
        'Final/few_accuracy': float(few_acc) if few_acc is not None else None,
    }
    
    # Add hypervolume metrics if available
    if test_loss_hypervolume is not None:
        final_log['Final/test_loss_hypervolume'] = test_loss_hypervolume
    if test_accuracy_hypervolume is not None:
        final_log['Final/test_accuracy_hypervolume'] = test_accuracy_hypervolume
    
    # Log per-class losses and accuracies
    for i, l in enumerate(test_class_losses_np):
        final_log[f'Final_Class/test_loss_{i}'] = float(l)
        
    # Log per-class accuracies
    for i, acc in enumerate(test_per_class_accuracies):
        final_log[f'Final_Class/test_accuracy_{i}'] = float(acc) if not np.isnan(acc) else 0.0
    
    return final_log


def log_training_completion(logger, total_time, best_acc):
    """
    Log training completion summary.
    
    Args:
        logger: Logger instance
        total_time: Total training time in seconds
        best_acc: Best test accuracy achieved
    """
    logger.info(f'\nTraining completed in {float(total_time)/3600:.2f} hours')
    logger.info(f'Best test accuracy: {float(best_acc):.2f}%')


def log_batch_results(epoch, batch_idx, total_loss, correct, targets, predicted, class_losses, 
                     num_batches, aggregator=None, log_interval=None):
    """
    Log batch results to console and create wandb log dictionary.
    
    Args:
        epoch: Current epoch number
        batch_idx: Current batch index
        total_loss: Total loss for the batch
        correct: Number of correct predictions
        targets: Target labels
        predicted: Predicted labels
        class_losses: Per-class losses
        num_batches: Total number of batches in epoch
        aggregator: Optional aggregator for failure rate logging
        log_interval: Logging interval (if None, calculates automatically)
        
    Returns:
        Tuple of (should_log, log_dict) where should_log is bool and log_dict is dict for wandb
    """
    # Calculate log interval if not provided
    if log_interval is None:
        log_interval = max(num_batches // 10, 1)
    
    should_log = batch_idx % log_interval == 0
    
    if not should_log:
        return False, {}
    
    current_loss = float(total_loss.item())
    current_acc = float(100.0 * correct / targets.size(0))
    
    # Calculate F1 score
    predicted_cpu = predicted.cpu().numpy()
    targets_cpu = targets.cpu().numpy()
    current_f1 = float(f1_score(targets_cpu, predicted_cpu, average='weighted') * 100.0)
    
    # Print to console
    print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {current_loss:.4f}, Acc: {current_acc:.2f}%, F1: {current_f1:.2f}%')
    
    # Create wandb log dictionary
    global_step = (epoch - 1) * num_batches + batch_idx
    log_dict = {
        'Train/batch_total_loss': current_loss,
        'Train/batch_class_avg_losses': float(class_losses.mean().item()),
        'Train/batch_accuracy': current_acc,
        'Train/batch_f1': current_f1,
        'global_step': global_step
    }
    
    # Add individual losses
    for i, loss in enumerate(class_losses):
        log_dict[f'Train_Class/batch_loss_{i}'] = float(loss.item())
    
    # Log aggregator statistics if using robust aggregators
    if aggregator is not None and hasattr(aggregator, 'get_failure_rate'):
        log_dict['Train/aggregator_failure_rate'] = float(aggregator.get_failure_rate())
    
    return True, log_dict


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred)).contiguous()

        res = []
        for k in topk:
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res