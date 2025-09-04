import torch
import torch.nn as nn
from typing import Tuple, List, Optional, Union


def class_wise_loss_reduction(sample_losses: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """
    Compute class-wise loss for each class using vectorized operations.
    """
    device = sample_losses.device
    
    # Use vectorized approach for better performance and stability
    # Create one-hot encoding for targets to enable vectorized operations
    targets_one_hot = torch.zeros(sample_losses.size(0), num_classes, device=device)
    targets_one_hot.scatter_(1, targets.unsqueeze(1), 1.0)  # [batch_size, num_classes]
        
    # Expand losses to match targets_one_hot shape
    sample_losses_expanded = sample_losses.unsqueeze(1)  # [batch_size, 1]
        
    # Mask losses by class membership
    class_losses_matrix = targets_one_hot * sample_losses_expanded  # [batch_size, num_classes]
        
    # Count samples per class
    class_counts = targets_one_hot.sum(dim=0)  # [num_classes]
        
    # Sum losses per class
    class_loss_sums = class_losses_matrix.sum(dim=0)  # [num_classes]

    class_loss_means = class_loss_sums / torch.clamp(class_counts, min=1e-8)
        
    class_wise_losses = torch.where(class_counts > 0, class_loss_means, torch.zeros_like(class_loss_means))
    
    # Get indices of classes that are present in this batch
    present_class_indices = torch.nonzero(class_counts > 0, as_tuple=False).flatten().tolist()

    return class_wise_losses, present_class_indices


class BalSCL(nn.Module):
    def __init__(self, cls_num_list=None, temperature=0.1):
        super(BalSCL, self).__init__()
        self.temperature = temperature
        self.cls_num_list = cls_num_list

    def forward(self, centers1, features, targets, ):
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))
        batch_size = features.shape[0]
        targets = targets.contiguous().view(-1, 1)
        targets_centers = torch.arange(len(self.cls_num_list), device=device).view(-1, 1)
        targets = torch.cat([targets.repeat(2, 1), targets_centers], dim=0)
        batch_cls_count = torch.eye(len(self.cls_num_list), device=device)[targets].sum(dim=0).squeeze()#

        mask = torch.eq(targets[:2 * batch_size], targets.T).float().to(device)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * 2).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask
        
        # class-complement
        features = torch.cat(torch.unbind(features, dim=1), dim=0)
        features = torch.cat([features, centers1], dim=0)
        logits = features[:2 * batch_size].mm(features.T)
        logits = torch.div(logits, self.temperature)

        # For numerical stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # class-averaging
        exp_logits = torch.exp(logits) * logits_mask
        per_ins_weight = torch.tensor([batch_cls_count[i] for i in targets], device=device).view(1, -1).expand(
            2 * batch_size, 2 * batch_size + len(self.cls_num_list)) - mask
        exp_logits_sum = exp_logits.div(per_ins_weight).sum(dim=1, keepdim=True)
        
        log_prob = logits - torch.log(exp_logits_sum)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        loss = - mean_log_prob_pos
        loss = loss.view(2, batch_size).mean()
        return loss



class ClassWiseCrossEntropy(nn.Module):
    """
    Multi-objective loss where each objective is the cross-entropy loss for each class.
    Instead of computing a single cross-entropy over all classes, we compute separate
    cross-entropy losses for each class and treat them as multiple objectives.
    
    This is useful for multi-objective optimization where you want to balance
    performance across all classes individually.
    """
    
    def __init__(self, objective: nn.Module, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.objective = objective
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor,
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute per-class cross-entropy losses efficiently using vectorized operations.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            reduction: Override default reduction ('mean', 'sum', or 'none')
            return_present_only: If True, return only losses for classes present in batch (training mode).
                               If False, return losses for all classes with zeros for absent ones (evaluation mode).
            
        Returns:
            If return_present_only=False: Tensor with class-wise losses [num_classes] (full size)
            If return_present_only=True: Tuple of (class_wise_losses[present_classes], present_class_indices) (reduced size)
        """
        batch_loss = self.objective(logits, targets)  # [batch_size]

        batch_size = batch_loss.size(0)
        total_loss = batch_loss.sum() / max(batch_size, 1)  # Avoid division by zero
        
        class_wise_losses, present_class_indices = class_wise_loss_reduction(batch_loss, targets, self.num_classes)
        
        if return_present_only:
            present_class_losses = class_wise_losses[present_class_indices]
            return class_wise_losses, present_class_losses, total_loss, present_class_indices
        
        return class_wise_losses


class ClassWiseCrossEntropyAndBCL(nn.Module):
    """
    Multi-objective loss where each objective is the cross-entropy loss for each class.
    Instead of computing a single cross-entropy over all classes, we compute separate
    cross-entropy losses for each class and treat them as multiple objectives.
    
    This is useful for multi-objective optimization where you want to balance
    performance across all classes individually.
    """
    
    def __init__(self, ce_objective: nn.Module, bcl_objective: nn.Module, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.ce_objective = ce_objective
        self.bcl_objective = bcl_objective
    
    def forward(self, 
                logits: torch.Tensor, 
                centers: torch.Tensor,
                features: torch.Tensor,
                targets: torch.Tensor,
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute per-class cross-entropy losses efficiently using vectorized operations.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            centers: Centers for BCL [num_classes, feat_dim]
            features: Features for BCL [batch_size, feat_dim]
            targets: Ground truth labels [batch_size]
            reduction: Override default reduction ('mean', 'sum', or 'none')
            return_present_only: If True, return only losses for classes present in batch (training mode).
                               If False, return losses for all classes with zeros for absent ones (evaluation mode).
            
        Returns:
            If return_present_only=False: Tensor with class-wise losses [num_classes] (full size)
            If return_present_only=True: Tuple of (class_wise_losses[present_classes], present_class_indices) (reduced size)
        """
        ce_batch_loss = self.ce_objective(logits, targets)  # [batch_size]
        bcl_batch_loss = self.bcl_objective(centers, features, targets)  # [batch_size]

        batch_size = ce_batch_loss.size(0)
        total_loss = ce_batch_loss.sum() / max(batch_size, 1)  # Avoid division by zero
        
        class_wise_losses, present_class_indices = class_wise_loss_reduction(ce_batch_loss, targets, self.num_classes)
        
        if return_present_only:
            losses = class_wise_losses[present_class_indices]
            # Convert scalar BCL loss to 1D tensor for concatenation
            # bcl_loss_tensor = bcl_batch_loss.unsqueeze(0)
            # losses = torch.cat([losses, bcl_loss_tensor], dim=0)

            return class_wise_losses, losses, total_loss, present_class_indices, bcl_batch_loss
        
        return class_wise_losses


class EmpiricalCrossEntropy(nn.Module):
    """
    Standard Empirical Risk Minimization (ERM) loss using cross-entropy.
    Computes cross-entropy loss across all samples with equal weights,
    which is the traditional approach for single-objective optimization.
    
    This is useful as a baseline comparison against multi-objective approaches
    like ClassWiseCrossEntropy. 
    """
    
    def __init__(self, objective: nn.Module, num_classes: int):
        super().__init__()
        self.objective = objective
        self.num_classes = num_classes
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor, 
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute standard cross-entropy loss with equal weights for all samples.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            return_present_only: If True, return only losses for classes present in batch (training mode).
                               If False, return losses for all classes with zeros for absent ones (evaluation mode).
        Returns:
            Scalar loss value (if reduction='mean' or 'sum') or 
            per-sample losses [batch_size] (if reduction='none')
        """
        batch_size = logits.size(0)
        batch_loss = self.objective(logits, targets) # [batch_size]

        total_loss = batch_loss.sum() / max(batch_size, 1)  # Avoid division by zero
        class_wise_losses, present_class_indices = class_wise_loss_reduction(batch_loss, targets, self.num_classes)

        if return_present_only:
            present_class_losses = class_wise_losses[present_class_indices]
            return class_wise_losses, present_class_losses, total_loss, present_class_indices
        else:
            return class_wise_losses


class ProgressiveClassWiseCrossEntropy(nn.Module):
    """
    Progressive Class-Wise Cross Entropy Loss.
    
    This loss function supports the enhanced progressive learning strategy where:
    1. Previously trained classes are consolidated into one loss term L_p (mean of their losses)
    2. New classes in current stage get individual loss terms L_1, ..., L_K
    3. Returns [L_p, L_1, ..., L_K] for multi-objective optimization
    
    The sampler provides the class structure through get_class_structure().
    """
    
    def __init__(self, objective: nn.Module, num_classes: int, use_dynamic_weighting: bool = False, 
                 epsilon: float = 1e-4, w_min: float = 0.1, w_max: float = 0.9):
        super().__init__()
        self.num_classes = num_classes
        self.objective = objective
        self.use_dynamic_weighting = use_dynamic_weighting
        self.epsilon = epsilon
        self.w_min = w_min
        self.w_max = w_max
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor,
                sampler=None,
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute progressive class-wise losses with consolidation.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            sampler: The sampler instance that provides class structure
            return_present_only: If True, return losses only for active objectives
            
        Returns:
            If return_present_only=False: All class losses [num_classes]
            If return_present_only=True: Tuple of (all_class_losses, progressive_losses, total_loss, present_indices)
                where progressive_losses = [L_p, L_1, ..., L_K]
        """
        batch_loss = self.objective(logits, targets)  # [batch_size]
        batch_size = batch_loss.size(0)
        total_loss = batch_loss.sum() / max(batch_size, 1)
        
        # Get class-wise losses for all classes
        class_wise_losses, present_class_indices = class_wise_loss_reduction(batch_loss, targets, self.num_classes)
        
        if not return_present_only:
            return class_wise_losses
        
        # Get class structure from sampler if available
        if sampler is None or not hasattr(sampler, 'get_class_structure'):
            # Fallback: treat all present classes as individual objectives
            present_class_losses = class_wise_losses[present_class_indices]
            return class_wise_losses, present_class_losses, total_loss, present_class_indices
        
        class_structure = sampler.get_class_structure()
        previous_classes = class_structure.get('previous_classes', [])
        current_new_classes = class_structure.get('current_new_classes', [])
        
        # Build progressive losses: [L_p, L_1, ..., L_K]
        progressive_losses = []
        progressive_indices = []
        
        # 1. Consolidated loss for previous classes (L_p)
        if previous_classes:
            # Find which previous classes are present in current batch
            present_previous = [cls for cls in previous_classes if cls in present_class_indices]
            if present_previous:
                # Get losses for present previous classes and compute mean
                previous_losses = []
                for cls in present_previous:
                    if cls < len(class_wise_losses):
                        previous_losses.append(class_wise_losses[cls])
                
                if previous_losses:
                    consolidated_loss = torch.stack(previous_losses).mean()
                    progressive_losses.append(consolidated_loss)
                    progressive_indices.append(-1)  # Special index for consolidated loss
        
        # 2. Individual losses for current new classes (L_1, ..., L_K)
        for cls in current_new_classes:
            if cls in present_class_indices and cls < len(class_wise_losses):
                progressive_losses.append(class_wise_losses[cls])
                progressive_indices.append(cls)
        
        # Convert to tensor
        if progressive_losses:
            progressive_losses_tensor = torch.stack(progressive_losses)
        else:
            # Fallback: use total loss if no progressive structure
            progressive_losses_tensor = total_loss.unsqueeze(0)
            progressive_indices = [-1]
        
        # Apply dynamic loss weighting with Bounded Inverse Scaling if enabled
        if self.use_dynamic_weighting and len(progressive_losses) > 1:
            # Compute inverse weights for each loss
            weights = []
            for loss in progressive_losses:
                weight = 1.0 / (loss.item() + self.epsilon)
                weights.append(weight)
            
            # Normalize weights and apply bounds
            total_weight = sum(weights)
            bounded_weights = []
            for weight in weights:
                normalized_weight = weight / total_weight
                bounded_weight = torch.clamp(torch.tensor(normalized_weight), self.w_min, self.w_max)
                bounded_weights.append(bounded_weight)
            
            # Apply weights to losses
            weighted_losses = []
            for i, loss in enumerate(progressive_losses):
                weighted_loss = loss * bounded_weights[i]
                weighted_losses.append(weighted_loss)
            
            progressive_losses_tensor = torch.stack(weighted_losses)
        
        return class_wise_losses, progressive_losses_tensor, total_loss, progressive_indices


class ProgressiveGroupingClassWiseCrossEntropy(nn.Module):
    """
    Progressive Grouping Class-Wise Cross Entropy Loss (PGCWRM).
    
    This loss function implements the progressive grouping strategy where:
    1. Each addition of new classes becomes a separate group
    2. Each group maintains its own L_p loss term instead of consolidating all previous classes
    3. Groups are optimized separately before being combined
    4. Returns [L_p_1, L_p_2, ..., L_p_N, L_1, ..., L_K] for multi-objective optimization
    
    Example: If we have classes {0,1,2} then add {3,4,5}, we get:
    - L_p_1: loss for group {0,1,2}
    - L_p_2: loss for group {3,4,5} 
    - L_1, L_2, L_3: individual losses for new classes {6,7,8} in next stage
    
    The sampler provides the class structure through get_class_structure().
    """
    
    def __init__(self, objective: nn.Module, num_classes: int, use_dynamic_weighting: bool = False, 
                 epsilon: float = 1e-4, w_min: float = 0.1, w_max: float = 0.9):
        super().__init__()
        self.num_classes = num_classes
        self.objective = objective
        self.use_dynamic_weighting = use_dynamic_weighting
        self.epsilon = epsilon
        self.w_min = w_min
        self.w_max = w_max
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor,
                sampler=None,
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute progressive grouping class-wise losses.
        
        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            sampler: The sampler instance that provides class structure
            return_present_only: If True, return losses only for active objectives
            
        Returns:
            If return_present_only=False: All class losses [num_classes]
            If return_present_only=True: Tuple of (all_class_losses, progressive_group_losses, total_loss, present_indices)
                where progressive_group_losses = [L_p_1, L_p_2, ..., L_p_N, L_1, ..., L_K]
        """
        batch_loss = self.objective(logits, targets)  # [batch_size]
        batch_size = batch_loss.size(0)
        total_loss = batch_loss.sum() / max(batch_size, 1)
        
        # Get class-wise losses for all classes
        class_wise_losses, present_class_indices = class_wise_loss_reduction(batch_loss, targets, self.num_classes)
        
        if not return_present_only:
            return class_wise_losses
        
        # Get class structure from sampler if available
        if sampler is None or not hasattr(sampler, 'get_class_structure'):
            # Fallback: treat all present classes as individual objectives
            present_class_losses = class_wise_losses[present_class_indices]
            return class_wise_losses, present_class_losses, total_loss, present_class_indices
        
        class_structure = sampler.get_class_structure()
        class_groups = class_structure.get('class_groups', [])
        current_new_classes = class_structure.get('current_new_classes', [])
        
        # Build progressive grouping losses: [L_p_1, L_p_2, ..., L_p_N, L_1, ..., L_K]
        progressive_group_losses = []
        progressive_indices = []
        
        # 1. Group losses for each class group (L_p_1, L_p_2, ..., L_p_N)
        for group_idx, group_classes in enumerate(class_groups):
            # Find which classes from this group are present in current batch
            present_group_classes = [cls for cls in group_classes if cls in present_class_indices]
            if present_group_classes:
                # Get losses for present classes in this group and compute mean
                group_losses = []
                for cls in present_group_classes:
                    if cls < len(class_wise_losses):
                        group_losses.append(class_wise_losses[cls])
                
                if group_losses:
                    group_loss = torch.stack(group_losses).mean()
                    progressive_group_losses.append(group_loss)
                    progressive_indices.append(-group_idx - 1)  # Negative indices for group losses
        
        # 2. Individual losses for current new classes (L_1, ..., L_K)
        for cls in current_new_classes:
            if cls in present_class_indices and cls < len(class_wise_losses):
                progressive_group_losses.append(class_wise_losses[cls])
                progressive_indices.append(cls)
        
        # Convert to tensor
        if progressive_group_losses:
            progressive_group_losses_tensor = torch.stack(progressive_group_losses)
        else:
            # Fallback: use total loss if no progressive structure
            progressive_group_losses_tensor = total_loss.unsqueeze(0)
            progressive_indices = [-1]
        
        # Apply dynamic loss weighting with Bounded Inverse Scaling if enabled
        if self.use_dynamic_weighting and len(progressive_group_losses) > 1:
            # Compute inverse weights for each loss
            weights = []
            for loss in progressive_group_losses:
                weight = 1.0 / (loss.item() + self.epsilon)
                weights.append(weight)
            
            # Normalize weights and apply bounds
            total_weight = sum(weights)
            bounded_weights = []
            for weight in weights:
                normalized_weight = weight / total_weight
                bounded_weight = torch.clamp(torch.tensor(normalized_weight), self.w_min, self.w_max)
                bounded_weights.append(bounded_weight)

            print(f'bounded_weights: {bounded_weights}, for progressive grouping losses: {progressive_group_losses}')
            
            # Apply weights to losses
            weighted_losses = []
            for i, loss in enumerate(progressive_group_losses):
                weighted_loss = loss * bounded_weights[i]
                weighted_losses.append(weighted_loss)
            
            progressive_group_losses_tensor = torch.stack(weighted_losses)
            print(f'post-weighted progressive grouping losses: {progressive_group_losses_tensor}')
        
        return (class_wise_losses, progressive_group_losses_tensor, total_loss, progressive_indices)


class ProgressiveGroupingClassWiseCrossEntropyAndBCL(nn.Module):
    """
    Progressive Grouping Class-Wise Cross Entropy Loss with Balanced Contrastive Learning (PGCWRM + BCL).

    This loss function combines the progressive grouping strategy with balanced contrastive learning:
    1. Each addition of new classes becomes a separate group
    2. Each group maintains its own L_p loss term instead of consolidating all previous classes
    3. Groups are optimized separately before being combined
    4. Returns [L_p_1, L_p_2, ..., L_p_N, L_1, ..., L_K] for multi-objective optimization

    The sampler provides the class structure through get_class_structure().
    """

    def __init__(self, ce_objective: nn.Module, bcl_objective: nn.Module, num_classes: int, 
                 use_dynamic_weighting: bool = False, epsilon: float = 1e-4, w_min: float = 0.1, w_max: float = 0.9):
        super().__init__()
        self.num_classes = num_classes
        self.ce_objective = ce_objective
        self.bcl_objective = bcl_objective
        self.use_dynamic_weighting = use_dynamic_weighting
        self.epsilon = epsilon
        self.w_min = w_min
        self.w_max = w_max

    def forward(self,
                logits: torch.Tensor,
                targets: torch.Tensor,
                centers: torch.Tensor,
                features: torch.Tensor,
                targets_bcl: torch.Tensor,
                sampler=None,
                return_present_only: bool = False
                ) -> torch.Tensor:
        """
        Compute progressive grouping class-wise losses with balanced contrastive learning.

        Args:
            logits: Model predictions [batch_size, num_classes]
            targets: Ground truth labels [batch_size]
            centers: Centers for BCL [num_classes, feat_dim]
            features: Features for BCL [batch_size, feat_dim]
            targets: Ground truth labels [batch_size]
            sampler: The sampler instance that provides class structure
            return_present_only: If True, return losses only for active objectives

        Returns:
            If return_present_only=False: All class losses [num_classes]
            If return_present_only=True: Tuple of (all_class_losses, progressive_group_losses, total_loss, present_indices)
                where progressive_group_losses = [L_p_1, L_p_2, ..., L_p_N, L_1, ..., L_K]
        """
        # Compute CE and BCL losses
        ce_batch_loss = self.ce_objective(logits, targets)  # [batch_size]
        bcl_batch_loss = self.bcl_objective(centers, features, targets_bcl)  # scalar

        batch_size = ce_batch_loss.size(0)
        total_loss = ce_batch_loss.sum() / max(batch_size, 1)

        # Get class-wise losses for all classes (based on CE loss)
        class_wise_losses, present_class_indices = class_wise_loss_reduction(ce_batch_loss, targets, self.num_classes)

        if not return_present_only:
            return class_wise_losses

        # Get class structure from sampler if available
        # print(sampler.get_class_structure())
        if sampler is None or not hasattr(sampler, 'get_class_structure'):
            # Fallback: treat all present classes as individual objectives
            present_class_losses = class_wise_losses[present_class_indices]
            # Convert scalar BCL loss to 1D tensor for concatenation
            bcl_loss_tensor = bcl_batch_loss.unsqueeze(0)
            losses = torch.cat([present_class_losses, bcl_loss_tensor], dim=0)
            # Return None for bounded_weights in fallback case
            return class_wise_losses, losses, total_loss, present_class_indices, bcl_batch_loss

        class_structure = sampler.get_class_structure()
        class_groups = class_structure.get('class_groups', [])
        class_individual = class_structure.get('class_individual', [])

        # Build progressive grouping losses: [L_p_1, L_p_2, ..., L_p_N, L_1, ..., L_K]
        progressive_group_losses = []
        progressive_indices = []

        # 1. Group losses for each class group (L_p_1, L_p_2, ..., L_p_N)
        for group_idx, group_classes in enumerate(class_groups):
            # Find which classes from this group are present in current batch
            present_group_classes = [cls for cls in group_classes if cls in present_class_indices]
            if present_group_classes:
                # Get losses for present classes in this group and compute mean
                group_losses = []
                for cls in present_group_classes:
                    if cls < len(class_wise_losses):
                        group_losses.append(class_wise_losses[cls])

                if group_losses:
                    group_loss = torch.stack(group_losses).mean()
                    progressive_group_losses.append(group_loss)
                    progressive_indices.append(-group_idx - 1)  # Negative indices for group losses

        # 2. Individual losses for current new classes (L_1, ..., L_K)
        if len(class_individual) > 0:
            for cls in class_individual:
                if cls in present_class_indices and cls < len(class_wise_losses):
                    progressive_group_losses.append(class_wise_losses[cls])
                    progressive_indices.append(cls)

        # Convert to tensor
        progressive_group_losses_tensor = torch.stack(progressive_group_losses)

        # Apply dynamic loss weighting with Bounded Inverse Scaling if enabled
        if self.use_dynamic_weighting:
            # Compute inverse weights for each loss
            weights = []
            for loss in progressive_group_losses:
                weight = 1.0 / (loss.item() + self.epsilon)
                weights.append(weight)
            
            # Normalize weights and apply bounds
            total_weight = sum(weights)
            bounded_weights = []
            for weight in weights:
                normalized_weight = weight / total_weight
                bounded_weight = torch.clamp(torch.tensor(normalized_weight), self.w_min, self.w_max)
                bounded_weights.append(bounded_weight)

            print(f'bounded_weights: {bounded_weights}, for progressive grouping losses: {progressive_group_losses}')
            
            # Apply weights to losses
            weighted_losses = []
            for i, loss in enumerate(progressive_group_losses):
                weighted_loss = loss * bounded_weights[i]
                weighted_losses.append(weighted_loss)
            
            progressive_group_losses_tensor = torch.stack(weighted_losses)
            print(f'post-weighted progressive grouping losses: {progressive_group_losses_tensor}')

        return (class_wise_losses, progressive_group_losses_tensor, total_loss, progressive_indices, bcl_batch_loss)