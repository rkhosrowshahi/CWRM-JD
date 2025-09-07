import math
import numpy as np
import torch
import torch.nn.functional as F

class AFPW:
    """
    Annealed Frequency-Progress Weighting
    """
    def __init__(self, class_counts, total_steps,
                 beta_start=+1.0, beta_end=-1.0,
                 kappa=20.0, tau=0.5,
                 ema_alpha=0.1, eps=1e-4, device="cuda"):
        """
        Args:
            class_counts: List of shape [C], number of samples per class
            total_steps: total number of training steps (epochs * steps_per_epoch)
            beta_start, beta_end: annealing range for frequency exponent
            kappa, tau: sigmoid params for progress damping
            ema_alpha: EMA smoothing for per-class loss tracking
            eps: numerical stability
        """
        self.class_counts = torch.tensor(class_counts, device=device)
        self.total_steps = total_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.kappa = kappa
        self.tau = tau
        self.ema_alpha = ema_alpha
        self.eps = eps

        self.C = len(class_counts)
        self.device = device
        self.step = 0

        # Running per-class loss estimates
        self.running_loss = torch.zeros(self.C, device=device)
        self.initial_loss = None  # filled after warmup

    def update_losses(self, per_class_loss):
        """
        Update EMA of per-class losses
        Args:
            per_class_loss: torch.Tensor [C], average loss for each class in batch
                            (zero for classes not present)
        """
        if self.initial_loss is None:
            # bootstrap initial loss estimate during warmup
            self.initial_loss = per_class_loss.clone().detach()

        self.running_loss = (
            (1 - self.ema_alpha) * self.running_loss
            + self.ema_alpha * per_class_loss.detach()
        )

    def get_weights(self):
        """
        Compute AFPW weights for each class
        Returns:
            weights: torch.Tensor [C], normalized to sum=1
        """
        t = self.step / max(1, self.total_steps - 1)
        beta = self.beta_start + (self.beta_end - self.beta_start) * t

        # frequency-based base
        a_c = self.class_counts ** beta

        # progress damping
        L0 = self.initial_loss + self.eps
        Lt = self.running_loss + self.eps
        P_c = (L0 - Lt) / L0  # in [0,1] if loss decreased

        d_c = torch.sigmoid(self.kappa * (P_c - self.tau))
        base = a_c * (1.0 - d_c)

        # optional scaling by current loss magnitude
        scaled = base * torch.clamp(Lt, min=self.eps)

        weights = scaled / (scaled.sum() + self.eps)
        return weights

    def get_weights_based_on_loss(self, per_class_loss):
        """
        Call every iteration to update state and get weights
        """
        self.update_losses(per_class_loss)
        w = self.get_weights()
        self.step += 1
        return w


class ACW:
    """
    Annealed Class Weights
    Per-class annealed weights with sigmoid schedule.
    - Start with w0 (initial weights)
    - End with w1 (final weights)
    - Smooth transition around t0 with steepness tau
    """

    def __init__(self, w0, w1, t0=90, tau=20, device="cuda"):
        """
        Args:
            w0 (Tensor): initial per-class weights [C]
            w1 (Tensor): final per-class weights [C]
            t0 (int): midpoint epoch for sigmoid
            tau (float): steepness (larger = smoother)
        """
        assert w0.shape == w1.shape, "w0 and w1 must have same shape"
        self.w0 = w0.to(device)
        self.w1 = w1.to(device)
        self.t0 = t0
        self.tau = tau
        self.device = device

    def _sigmoid(self, t):
        return 1.0 / (1.0 + torch.exp(-(t - self.t0) / self.tau))

    def get_weights_based_on_epoch(self, epoch):
        """
        Compute per-class weights at given epoch.
        Returns:
            Tensor [C] of annealed weights
        """
        s = self._sigmoid(torch.tensor(float(epoch), device=self.device))
        return self.w0 * (1 - s) + self.w1 * s
    


class LogClassWeights:
    """
    Annealed Class Weights
    Per-class annealed weights with sigmoid schedule.
    - Start with w0 (initial weights)
    - End with w1 (final weights)
    - Smooth transition around t0 with steepness tau
    """

    def __init__(self, class_counts, device="cuda"):
        """
        Args:
            class_counts (Tensor): class counts [C]
        """ 
        self.class_counts = class_counts
        self.device = device

    def get_weights_based_on_epoch(self, epoch):
        """
        Compute per-class weights at given epoch.
        Returns:
            Tensor [C] of annealed weights
        """
        log_class_counts = torch.log(self.class_counts + 1)
        weights = log_class_counts / log_class_counts.sum()
        return weights

class InverseClassWeights:
    """
    Annealed Class Weights
    Per-class annealed weights with sigmoid schedule.
    - Start with w0 (initial weights)
    - End with w1 (final weights)
    - Smooth transition around t0 with steepness tau
    """

    def __init__(self, class_counts, device="cuda"):
        """
        Args:
            class_counts (Tensor): class counts [C]
        """
        self.class_counts = class_counts
        self.device = device

    def get_weights_based_on_epoch(self, epoch):
        """
        Compute per-class weights at given epoch.
        Returns:
            Tensor [C] of annealed weights
        """
        weights = 1.0 / self.class_counts
        return weights
        
    
class AnnealedInverseFrequencyWeights(torch.nn.Module):
    """
    Cross-entropy loss with:
    - per-class annealed weighting
    - clipping of near-zero losses
    """
    def __init__(self, class_counts, total_epochs=200, clip_eps=0.02, gamma0=0.0, gamma1=1.0, anneal_epochs=150):
        """
        class_counts: np.array/list of number of samples per class
        total_epochs: total training epochs
        clip_eps: minimum loss per class to avoid dominating aggregator
        gamma0, gamma1: annealing range for inverse-frequency weighting
        anneal_epochs: number of epochs to anneal weights
        """
        super().__init__()
        self.class_counts = np.array(class_counts, dtype=float)
        self.num_classes = len(class_counts)
        self.total_epochs = total_epochs
        self.anneal_epochs = anneal_epochs
        self.gamma0 = gamma0
        self.gamma1 = gamma1
        self.clip_eps = clip_eps
        self.epoch = 0
        
        # Initialize weights
        self.weights = torch.ones(self.num_classes)
        
    def get_weights_based_on_epoch(self, epoch):
        self.epoch = epoch
        t = min(self.epoch, self.anneal_epochs)
        gamma = self.gamma0 + (self.gamma1 - self.gamma0) * t / self.anneal_epochs
        w = 1.0 / (self.class_counts ** gamma)
        w = w / w.mean()  # normalize
        self.weights = torch.tensor(w, dtype=torch.float32)
        return self.weights