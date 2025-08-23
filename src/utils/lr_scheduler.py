import torch
import math
from bisect import bisect_right

class WarmupMultiStepLR(torch.optim.lr_scheduler._LRScheduler):
    def __init__(
        self,
        optimizer,
        milestones,
        gamma=0.1,
        warmup_factor=1.0 / 3,
        warmup_epochs=5,
        warmup_method="linear",
        last_epoch=-1,
    ):
        if not list(milestones) == sorted(milestones):
            raise ValueError(
                "Milestones should be a list of" " increasing integers. Got {}",
                milestones,
            )

        if warmup_method not in ("constant", "linear"):
            raise ValueError(
                "Only 'constant' or 'linear' warmup_method accepted"
                "got {}".format(warmup_method)
            )
        self.milestones = milestones
        self.gamma = gamma
        self.warmup_factor = warmup_factor
        self.warmup_epochs = warmup_epochs
        self.warmup_method = warmup_method
        super(WarmupMultiStepLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        warmup_factor = 1
        # Adjust for 1-indexed epochs: self.last_epoch starts at -1, so self.last_epoch + 1 gives current epoch
        current_epoch = self.last_epoch + 1

        print(f'current_epoch: {current_epoch}')
        
        if current_epoch <= self.warmup_epochs:
            if self.warmup_method == "constant":
                warmup_factor = self.warmup_factor
            elif self.warmup_method == "linear":
                alpha = float(current_epoch) / self.warmup_epochs
                warmup_factor = self.warmup_factor * (1 - alpha) + alpha
        
        # Use current_epoch for milestone comparison to match 1-indexed epoch numbers
        return [
            base_lr
            * warmup_factor
            * self.gamma ** bisect_right(self.milestones, current_epoch)
            for base_lr in self.base_lrs
        ]


class WarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    """
    Cosine annealing learning rate scheduler with linear warmup.
    
    Args:
        optimizer: Wrapped optimizer.
        T_max: Maximum number of iterations (total epochs).
        eta_min: Minimum learning rate. Default: 0.
        warmup_epochs: Number of warmup epochs. Default: 5.
        warmup_factor: The warmup factor at the beginning. Default: 1.0/3.
        warmup_method: Warmup method ('constant' or 'linear'). Default: 'linear'.
        last_epoch: The index of last epoch. Default: -1.
    """
    
    def __init__(
        self,
        optimizer,
        T_max,
        eta_min=0,
        warmup_epochs=5,
        warmup_factor=1.0 / 3,
        warmup_method="linear",
        last_epoch=-1,
    ):
        if warmup_method not in ("constant", "linear"):
            raise ValueError(
                "Only 'constant' or 'linear' warmup_method accepted"
                "got {}".format(warmup_method)
            )
        
        self.T_max = T_max
        self.eta_min = eta_min
        self.warmup_epochs = warmup_epochs
        self.warmup_factor = warmup_factor
        self.warmup_method = warmup_method
        super(WarmupCosineAnnealingLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        current_epoch = self.last_epoch + 1
        
        if current_epoch <= self.warmup_epochs:
            # Warmup phase
            if self.warmup_method == "constant":
                warmup_factor = self.warmup_factor
            elif self.warmup_method == "linear":
                alpha = float(current_epoch) / self.warmup_epochs
                warmup_factor = self.warmup_factor * (1 - alpha) + alpha
            
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            # Cosine annealing phase
            cosine_epoch = current_epoch - self.warmup_epochs
            cosine_T_max = self.T_max - self.warmup_epochs
            
            return [
                self.eta_min + (base_lr - self.eta_min) * 
                (1 + math.cos(math.pi * cosine_epoch / cosine_T_max)) / 2
                for base_lr in self.base_lrs
            ]