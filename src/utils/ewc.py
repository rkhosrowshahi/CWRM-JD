"""
Elastic Weight Consolidation (EWC) implementation for preventing catastrophic forgetting.

This module provides utilities for computing Fisher Information Matrix and EWC regularization
to prevent catastrophic forgetting in neural networks during sequential task learning.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, List, Union
import copy


class EWC:
    """
    Elastic Weight Consolidation (EWC) for preventing catastrophic forgetting.
    
    EWC adds a regularization term to the loss function that penalizes changes
    to important parameters from previous tasks, weighted by their Fisher Information.
    
    Args:
        model: The neural network model
        device: Device to run computations on
        fisher_samples: Number of samples to use for Fisher Information estimation
    """
    
    def __init__(self, device: torch.device, fisher_samples: int = 1000):
        self.device = device
        self.fisher_samples = fisher_samples
        
        # Store optimal parameters and Fisher Information for each task
        self.optimal_params: Dict[str, torch.Tensor] = {}
        self.fisher_info: Dict[str, torch.Tensor] = {}
        self.task_count = 0
        
    def compute_fisher_information(self, model, dataloader, criterion, num_samples: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Compute Fisher Information Matrix for current model parameters.
        
        Args:
            dataloader: DataLoader for computing Fisher Information
            criterion: Loss criterion for computing gradients
            num_samples: Number of samples to use (defaults to self.fisher_samples)
            
        Returns:
            Dictionary mapping parameter names to their Fisher Information values
        """
        if num_samples is None:
            num_samples = self.fisher_samples
            
        # Initialize Fisher Information dictionary
        fisher_info = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                fisher_info[name] = torch.zeros_like(param.data)
        
        # Set model to evaluation mode for Fisher computation
        model.eval()
        
        sample_count = 0
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            if isinstance(inputs, list):
                inputs = inputs[0]
                
            if sample_count >= num_samples:
                break
                
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Forward pass
            logits = model(inputs, use_fc=True)
            
            # Compute loss using only cross-entropy criterion
            loss = criterion(logits, targets)
            
            # Compute gradients
            model.zero_grad()
            # grads = torch.autograd.backward(loss, self.model.parameters(), create_graph=True, retain_graph=True)
            loss.backward()
            
            # Accumulate squared gradients (Fisher Information approximation)
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher_info[name] += param.grad.data ** 2
            
            sample_count += inputs.size(0)
        
        # Average over samples
        for name in fisher_info:
            fisher_info[name] /= max(sample_count, 1)
        
        # Set model back to training mode
        model.train()
        
        return fisher_info
    
    def save_task_params(self, model, dataloader, criterion, task_name: Optional[str] = None):
        """
        Save optimal parameters and compute Fisher Information for current task.
        
        Args:
            dataloader: DataLoader for computing Fisher Information
            criterion: Loss criterion
            task_name: Optional name for the task (defaults to task number)
        """
        if task_name is None:
            task_name = f"task_{self.task_count}"
        
        # Save current optimal parameters
        self.optimal_params[task_name] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.optimal_params[task_name][name] = param.data.clone().detach()
        
        # Compute and save Fisher Information
        self.fisher_info[task_name] = self.compute_fisher_information(model, dataloader, criterion)
        
        self.task_count += 1
        print(f"EWC: Saved parameters and Fisher Information for {task_name}")
    
    def compute_ewc_penalty(self, model, lambda_ewc: float = 1.0) -> torch.Tensor:
        """
        Compute EWC regularization penalty.
        
        Args:
            lambda_ewc: Regularization strength
            
        Returns:
            EWC penalty tensor
        """
        penalty = torch.tensor(0.0, device=self.device)
        
        for task_name in self.optimal_params:
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.optimal_params[task_name]:
                    # Compute squared difference from optimal parameters
                    param_diff = param - self.optimal_params[task_name][name]
                    # Weight by Fisher Information
                    fisher_weight = self.fisher_info[task_name][name]
                    penalty += (fisher_weight * param_diff ** 2).sum()
        
        return lambda_ewc * penalty
    
    def get_ewc_gradients(self, model, lambda_ewc: float = 1.0) -> List[torch.Tensor]:
        """
        Compute EWC regularization gradients.
        
        Args:
            lambda_ewc: Regularization strength
            
        Returns:
            List of EWC gradients for each parameter
        """
        ewc_grads = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                ewc_grad = torch.zeros_like(param)
                
                for task_name in self.optimal_params:
                    if name in self.optimal_params[task_name]:
                        # Compute gradient of EWC penalty
                        param_diff = param - self.optimal_params[task_name][name]
                        fisher_weight = self.fisher_info[task_name][name]
                        ewc_grad += 2 * lambda_ewc * fisher_weight * param_diff
                
                ewc_grads.append(ewc_grad)
            else:
                ewc_grads.append(None)
        
        return ewc_grads
    
    def reset(self):
        """Reset EWC state (clear saved parameters and Fisher Information)."""
        self.optimal_params.clear()
        self.fisher_info.clear()
        self.task_count = 0
        print("EWC: Reset all saved parameters and Fisher Information")


class EWCManager:
    """
    Manager class for EWC that handles multiple tasks and provides easy integration
    with training loops.
    """
    
    def __init__(self, device: torch.device, 
                 lambda_ewc: float = 0.001, fisher_samples: int = 1000):
        self.ewc = EWC(device, fisher_samples)
        self.lambda_ewc = lambda_ewc
        self.current_epoch = 0
        
    def update_epoch(self, epoch: int):
        """Update current epoch for EWC management."""
        self.current_epoch = epoch
        
    def save_task(self, model, dataloader, criterion, task_name: Optional[str] = None):
        """Save task parameters if it's time to do so."""
        self.ewc.save_task_params(model, dataloader, criterion, task_name)
            
    def compute_penalty(self, model) -> torch.Tensor:
        """Compute EWC penalty."""
        return self.ewc.compute_ewc_penalty(model, self.lambda_ewc)
        
    def get_gradients(self, model) -> List[torch.Tensor]:
        """Get EWC gradients."""
        return self.ewc.get_ewc_gradients(model, self.lambda_ewc)
        
    def reset(self):
        """Reset EWC manager."""
        self.ewc.reset()
        self.current_epoch = 0
