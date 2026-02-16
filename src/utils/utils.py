import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau, SequentialLR
import torchvision
from collections import Counter
from .scheduler import WarmupMultiStepLR, WarmupCosineAnnealingLR
from ..models.resnet import BCLModel, resnet20, resnet32, resnet56



def get_scheduler(scheduler_type: str, optimizer: torch.optim.Optimizer, milestones: list, epochs: int, lr_gamma: float = None):
    """
    Create learning rate scheduler based on type.
    
    Args:
        scheduler_type: Type of scheduler ('cosine', 'multistep', etc.)
        optimizer: PyTorch optimizer
        milestones: List of milestone epochs for MultiStepLR
        epochs: Total number of training epochs
        lr_gamma: Gamma for multistep/warmup_multistep (optional override)
        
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
        gamma = lr_gamma if lr_gamma is not None else 0.01
        return optim.lr_scheduler.MultiStepLR(optimizer, 
                                              milestones=milestones, 
                                              gamma=gamma)
    elif scheduler_type == 'warmup_multistep':
        gamma = lr_gamma if lr_gamma is not None else 0.1
        return WarmupMultiStepLR(optimizer, 
                                 milestones=milestones, 
                                 gamma=gamma, 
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

def create_model(type: str, num_classes: int, input_size: int, pretrained: bool = False):
    """
    Create ResNet model for classification.
    
    Args:
        type: Model architecture type ('resnet18', 'resnet50', etc.)
        num_classes: Number of output classes
        input_size: Input image size (32 for CIFAR, 224 for ImageNet)
        
    Returns:
        Configured PyTorch model
    """
    init_weights = None
    if pretrained:
        init_weights = "DEFAULT"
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
        model = BCLModel(name='resnet32', num_classes=num_classes, head='mlp', use_norm=True)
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
        print(f'accuracies in hv: {accuracies}')
        if accuracies.max() > 1.0:
            accuracies = accuracies / 100.0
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


def evaluate(model, test_loader, criterion, device, num_classes, many_classes=None, medium_classes=None, few_classes=None, active_classes=None):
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
            logits = model(inputs, return_logits=True)

            losses = criterion(logits, targets)
            
            test_total_loss.update(losses.mean().item(), batch_size)
            # test_class_losses += losses

            for c in range(num_classes):
                mask = (targets == c)
                if mask.any():
                    test_class_losses[c] += torch.functional.F.cross_entropy(logits[mask], targets[mask])
            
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

    acc1 = top1.avg.item()
    test_total_loss = test_total_loss.avg
    test_class_losses = test_class_losses.cpu().numpy()
    
    return {
        'class_losses': test_class_losses, 'total_loss': test_total_loss, 'total_accuracy': acc1, 
        'many_accuracy': many_acc, 'medium_accuracy': medium_acc, 'few_accuracy': few_acc, 
        'balanced_accuracy': balanced_top1, 'f1': f1, 'class_accuracies': cls_acc
    }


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