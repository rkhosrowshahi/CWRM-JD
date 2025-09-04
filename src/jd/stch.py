"""
Implementation of Smooth Tchebychev (STCH) scalarization for multi-objective optimization.
"""

import torch
from typing import Optional, Union

from torchjd.aggregation._aggregator_bases import Aggregator

class STCH(Aggregator):
    """Smooth Tchebychev (STCH) scalarization aggregator.

    Implementation of STCH from 'Smooth Tchebycheff Scalarization for Multi-Objective 
    Optimization' (ICML 2024). The method uses a warmup phase to estimate the nadir vector
    and then applies smooth Tchebychev scalarization in log space.

    Args:
        mu: Smoothing parameter for the log-sum-exp operation. Default is 0.1.
        warmup_epochs: Number of epochs to run warmup phase. Default is 1.
        eps: Small constant for numerical stability. Default is 1e-20.

    References:
        https://openreview.net/forum?id=m4dO5L6eCp
    """

    def __init__(
        self,
        mu: float = 0.1,
        warmup_epochs: int = 1,
        eps: float = 1e-20,
    ):
        super().__init__()
        self.mu = mu
        self.warmup_epochs = warmup_epochs
        self.eps = eps
        self.init_param()

    def init_param(self):
        """Initialize tracking parameters."""
        self.step = 0
        self.epoch = 0
        self.nadir_vector = None
        self.average_loss = 0.0
        self.average_loss_count = 0

    def _update_epoch(self, new_epoch: Optional[int] = None):
        """Update the current epoch."""
        if new_epoch is not None:
            self.epoch = new_epoch
        
    def _update_average_loss(self, losses: torch.Tensor):
        """Update running average of losses during warmup."""
        self.average_loss += losses.detach()
        self.average_loss_count += 1

    def _compute_nadir_vector(self):
        """Compute nadir vector from accumulated losses."""
        if self.average_loss_count > 0:
            self.nadir_vector = self.average_loss / self.average_loss_count

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch (used to control warmup)."""
        self._update_epoch(epoch)

    def set_losses(self, losses: torch.Tensor) -> None:
        """Set current task losses to be used by the aggregator.

        Accepts tensors shaped (num_tasks,), (num_tasks, 1), (1, num_tasks), or
        (batch_size, num_tasks). In the batched case, the losses are averaged
        across the batch dimension.
        """
        # Ensure floating type
        losses = losses.detach()
        if losses.ndim == 0:
            losses = losses.unsqueeze(0)

        # Normalize shapes to (num_tasks,)
        if losses.ndim == 2:
            # Try to infer which dimension is tasks
            # Prefer averaging across batch dimension if present
            if losses.shape[0] == 1:
                losses = losses.squeeze(0)
            elif losses.shape[1] == 1:
                losses = losses.squeeze(1)
            else:
                # Ambiguous: default to averaging across the first dimension (batch, tasks)
                losses = losses.mean(dim=0)
        elif losses.ndim > 2:
            # Collapse any leading batch-like dims
            losses = losses.reshape(-1, losses.shape[-1]).mean(dim=0)

        self._losses = losses
        self.num_objectives = int(losses.numel())

    def reset_for_new_objectives(self, num_objectives: int) -> None:
        """Reset internal state when the number of objectives changes."""
        print(f"STCH: Resetting for {num_objectives} objectives (was {getattr(self, 'num_objectives', 'unknown')})")
        self.num_objectives = int(num_objectives)
        # Reset nadir vector and warmup state to start fresh
        self.nadir_vector = None
        self.average_loss = 0.0
        self.average_loss_count = 0
        self._losses = None
        # Reset epoch to restart warmup phase for new objectives
        self.epoch = 0
        print(f"STCH: Reset complete, will start warmup phase for {num_objectives} objectives")

    def forward(self, jacobian: torch.Tensor) -> torch.Tensor:
        """
        Aggregate a Jacobian matrix J into a single gradient vector.

        Args:
            jacobian: Tensor of shape (num_tasks, num_params)

        Returns:
            Aggregated gradient of shape (num_params,)
        """
        self.step += 1

        if jacobian.ndim != 2:
            raise ValueError(
                f"STCH expects a 2D Jacobian matrix (num_tasks, num_params), got shape {tuple(jacobian.shape)}"
            )

        if not hasattr(self, "_losses") or self._losses is None:
            raise ValueError("STCH requires losses via set_losses(losses) before calling forward")

        # Ensure losses shape is (num_tasks,)
        losses = self._losses.to(jacobian.dtype).to(jacobian.device)
        if losses.ndim != 1:
            losses = losses.flatten()

        num_tasks = jacobian.shape[0]
        if losses.numel() != num_tasks:
            raise ValueError(
                f"Mismatch between number of tasks in losses ({losses.numel()}) and jacobian rows ({num_tasks})"
            )

        # Warmup: accumulate average loss to estimate nadir
        if self.epoch < self.warmup_epochs:
            self._update_average_loss(losses)
            logits = torch.log(torch.clamp(losses, min=self.eps))
            weights = torch.softmax(logits / self.mu, dim=0)
            return weights @ jacobian

        # Initialize nadir vector once warmup finishes
        if self.epoch == self.warmup_epochs and self.nadir_vector is None:
            self._compute_nadir_vector()
            logits = torch.log(torch.clamp(losses, min=self.eps))
            weights = torch.softmax(logits / self.mu, dim=0)
            return weights @ jacobian

        # Main STCH phase
        if self.nadir_vector is None:
            # This can happen if reset_for_new_objectives was called
            # Fall back to warmup behavior until we can compute a new nadir vector
            self._update_average_loss(losses)
            logits = torch.log(torch.clamp(losses, min=self.eps))
            weights = torch.softmax(logits / self.mu, dim=0)
            return weights @ jacobian
            
        nadir = self.nadir_vector.to(jacobian.dtype).to(jacobian.device)
        # Guard against shape/broadcast issues
        if nadir.ndim != 1:
            nadir = nadir.flatten()
        if nadir.numel() != num_tasks:
            # If objectives changed without reset, fallback to current losses as nadir
            nadir = torch.clamp(losses, min=self.eps)

        log_losses = torch.log(torch.clamp(losses / torch.clamp(nadir, min=self.eps), min=self.eps))
        max_term = torch.max(log_losses).detach()
        reg_losses = log_losses - max_term
        # Softmax-like weighting from smoothed max
        weights = torch.softmax(reg_losses / self.mu, dim=0)
        return weights @ jacobian

    def __repr__(self):
        return f"{self.__class__.__name__}(mu={self.mu}, warmup_epochs={self.warmup_epochs}, eps={self.eps})"

    def __str__(self):
        return f"STCH(mu={self.mu}, warmup_epochs={self.warmup_epochs}, eps={self.eps})"