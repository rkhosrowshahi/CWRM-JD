"""
MetaGradCluster: Adaptive Gradient-Based Grouping with Fairness Regularization

This script implements the MetaGradCluster algorithm as described in the paper.
The algorithm performs adaptive gradient-based clustering of classes during training
with fairness regularization to balance intra-cluster variance.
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
from torchjd import backward
from torchjd.aggregation import UPGrad, PCGrad, Mean, AlignedMTL, NashMTL, IMTLG, MGDA, CAGrad, DualProj
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.cluster import KMeans
from src.objectives.bcl import BalSCL
from src.dataset.dataloader import get_dataset
from src.jd import NUPGrad, PNUPGrad, RobustAlignedMTL, AdaptiveAlignedMTL, RobustPCGrad
from src.cwrm import ClassWiseRiskMinimizationLoss, EmpiricalRiskMinimizationLoss
from src.facwrm import FrequencyNormalizedCWRM, ConsistentFrequencyNormalizedCWRM, compute_class_frequencies_from_dataset
from src.utils.utils import *
from src.utils.sampler import get_sampler


def cleanup_gpu_memory():
    """Clean up GPU memory after gradient computations."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def log_memory_usage(logger, stage=""):
    """Log current GPU memory usage for debugging."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        logger.debug(f"GPU Memory {stage}: Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")


class MetaGradCluster:
    """
    MetaGradCluster: Adaptive Gradient-Based Grouping with Fairness Regularization
    
    This class implements the algorithm as described in the paper, maintaining
    EMA gradient prototypes for each class and performing adaptive clustering
    with fairness regularization.
    """
    
    def __init__(self, 
                 num_classes: int,
                 alpha: float = 0.9,
                 clustering_interval: int = 10,
                 k: int = 4,
                 tau_split: float = 0.8,
                 tau_merge: float = 0.3,
                 fairness_weight: float = 0.1,
                 min_cluster_size: int = 2,
                 device: str = 'cuda'):
        """
        Initialize MetaGradCluster
        
        Args:
            num_classes: Number of classes in the dataset
            alpha: EMA factor for gradient prototypes
            clustering_interval: How often to perform clustering (in training steps)
            k: Initial number of clusters
            tau_split: Threshold for splitting clusters (high dispersion)
            tau_merge: Threshold for merging clusters (low distance)
            fairness_weight: Weight for fairness regularization term
            min_cluster_size: Minimum allowed cluster size
            device: Device for computations
        """
        self.num_classes = num_classes
        self.alpha = alpha
        self.clustering_interval = clustering_interval
        self.k = k
        self.tau_split = tau_split
        self.tau_merge = tau_merge
        self.fairness_weight = fairness_weight
        self.min_cluster_size = min_cluster_size
        self.device = device
        
        # Initialize class prototypes - will be set when we know feature dimension
        self.prototypes = None
        self.feature_dim = None
        
        # Initialize clusters - start with random assignment
        self.clusters = self._initialize_clusters()
        
        # Training step counter
        self.step_count = 0
        
    def _initialize_clusters(self):
        """Initialize clusters with roughly equal-sized random assignment"""
        clusters = [[] for _ in range(self.k)]
        
        # Randomly assign classes to clusters
        classes = list(range(self.num_classes))
        random.shuffle(classes)
        
        for i, class_id in enumerate(classes):
            cluster_id = i % self.k
            clusters[cluster_id].append(class_id)
            
        return clusters
    
    def _initialize_prototypes(self, feature_dim: int):
        """Initialize gradient prototypes once we know the feature dimension"""
        self.feature_dim = feature_dim
        # Store prototypes on CPU to avoid GPU memory accumulation
        self.prototypes = torch.zeros(self.num_classes, feature_dim, device='cpu')
        
    def update_prototypes(self, features, targets, probabilities):
        """
        Update EMA prototypes for each class present in the batch
        
        Args:
            features: Feature representations h(x) [batch_size, feature_dim]
            targets: Ground truth labels [batch_size]
            probabilities: Class probabilities p_c [batch_size, num_classes]
        """
        # Use no_grad to avoid building computational graph and accumulating gradients
        with torch.no_grad():
            # features, targets, probabilities = self.get_batch_from_model(model, dataloader, device)
            if self.prototypes is None:
                self._initialize_prototypes(features.size(1))
                
            # Move tensors to CPU and detach to prevent GPU memory accumulation
            features_cpu = features.detach().cpu()
            targets_cpu = targets.detach().cpu()
            probabilities_cpu = probabilities.detach().cpu()
            probabilities_cpu = F.normalize(probabilities_cpu, p=2, dim=1)
            
            # Process each class present in the batch
            unique_classes = torch.unique(targets_cpu)
            
            for class_id in unique_classes:
                class_mask = targets_cpu == class_id
                if not class_mask.any():
                    continue
                    
                # Get features and probabilities for this class (already on CPU)
                class_features = features_cpu[class_mask]  # [n_samples, feature_dim]
                class_probs = probabilities_cpu[class_mask, class_id]  # [n_samples]
                
                # Compute batch prototype: (p_c - I{y=c}) * h(x)
                # For the correct class, I{y=c} = 1, so we get (p_c - 1) * h(x)
                prototype_update = (class_probs.unsqueeze(1) - 1.0) * class_features
                
                # Average over samples in this class
                batch_prototype = prototype_update.mean(dim=0)
                
                # Update EMA prototype (all operations on CPU)
                # Use in-place operations to avoid memory allocation
                self.prototypes[class_id].mul_(1 - self.alpha).add_(batch_prototype, alpha=self.alpha)
                
            # Clean up temporary tensors explicitly
            del features_cpu, targets_cpu, probabilities_cpu
            
            # Clear GPU cache to prevent memory accumulation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def update_prototypes_with_model(self, model, dataloader, device):
        """
        Update EMA prototypes for each class present in the batch
        
        Args:
            features: Feature representations h(x) [batch_size, feature_dim]
            targets: Ground truth labels [batch_size]
            probabilities: Class probabilities p_c [batch_size, num_classes]
        """
        # Use no_grad to avoid building computational graph and accumulating gradients
        with torch.no_grad():
            features, targets, probabilities = self.get_batch_from_model(model, dataloader, device)
            if self.prototypes is None:
                self._initialize_prototypes(features.size(1))
                
            # Move tensors to CPU and detach to prevent GPU memory accumulation
            features_cpu = features.detach().cpu()
            targets_cpu = targets.detach().cpu()
            probabilities_cpu = probabilities.detach().cpu()
            probabilities_cpu = F.normalize(probabilities_cpu, p=2, dim=1)
            # Process each class present in the batch
            unique_classes = torch.unique(targets_cpu)
            
            for class_id in unique_classes:
                class_mask = targets_cpu == class_id
                if not class_mask.any():
                    continue
                    
                # Get features and probabilities for this class (already on CPU)
                class_features = features_cpu[class_mask]  # [n_samples, feature_dim]
                class_probs = probabilities_cpu[class_mask, class_id]  # [n_samples]
                
                # Compute batch prototype: (p_c - I{y=c}) * h(x)
                # For the correct class, I{y=c} = 1, so we get (p_c - 1) * h(x)
                prototype_update = (class_probs.unsqueeze(1) - 1.0) * class_features
                
                # Average over samples in this class
                batch_prototype = prototype_update.mean(dim=0)
                
                # Update EMA prototype (all operations on CPU)
                # Use in-place operations to avoid memory allocation
                self.prototypes[class_id].mul_(1 - self.alpha).add_(batch_prototype, alpha=self.alpha)
                
            # Clean up temporary tensors explicitly
            del features_cpu, targets_cpu, probabilities_cpu
            
            # Clear GPU cache to prevent memory accumulation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def get_batch_from_model(self, model, dataloader, device):
        """Get a batch from the dataloader and return features, targets, and probabilities"""
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            features = model.encoder(inputs)
            logits = model(inputs, return_logits=True)
            probabilities = F.softmax(logits, dim=1)
        
            return features, targets, probabilities
    def should_cluster(self):
        """Check if it's time to perform clustering"""
        return self.step_count % self.clustering_interval == 0 and self.step_count > 0
    
    def cluster_classes(self):
        """
        Perform clustering of classes based on gradient prototypes
        with adaptive split/merge operations
        """
        if self.prototypes is None:
            return
            
        # Normalize prototypes to unit vectors (prototypes are already on CPU)
        prototypes_norm = F.normalize(self.prototypes, p=2, dim=1)
        
        # Perform k-means clustering
        prototypes_cpu = prototypes_norm.numpy()  # No need for detach().cpu() since already on CPU
        
        # Handle case where we have fewer classes than desired clusters
        n_clusters = min(self.k, self.num_classes)
        
        if n_clusters <= 1:
            self.clusters = [list(range(self.num_classes))]
            return
            
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(prototypes_cpu)
        
        # Convert to list of clusters
        new_clusters = [[] for _ in range(n_clusters)]
        for class_id, cluster_id in enumerate(cluster_labels):
            new_clusters[cluster_id].append(class_id)
        
        # Remove empty clusters
        new_clusters = [cluster for cluster in new_clusters if len(cluster) > 0]
        
        # Apply split/merge operations
        # self.clusters = self._adaptive_split_merge(new_clusters, prototypes_norm)
        self.clusters = new_clusters
        
        # Update groups to reflect actual number of clusters
        self.k = len(self.clusters)
    
    def _adaptive_split_merge(self, clusters, prototypes_norm):
        """
        Apply adaptive split and merge operations to clusters
        
        Args:
            clusters: Current cluster assignment
            prototypes_norm: Normalized prototypes
            
        Returns:
            Updated clusters after split/merge operations
        """
        updated_clusters = clusters.copy()
        
        # Split operation: check for high dispersion clusters
        clusters_to_split = []
        for i, cluster in enumerate(updated_clusters):
            if len(cluster) <= self.min_cluster_size:
                continue
                
            dispersion = self._compute_cluster_dispersion(cluster, prototypes_norm)
            if dispersion > self.tau_split:
                clusters_to_split.append(i)
        
        # Perform splits (process in reverse order to maintain indices)
        for cluster_idx in reversed(clusters_to_split):
            cluster = updated_clusters[cluster_idx]
            if len(cluster) > self.min_cluster_size:
                sub_clusters = self._split_cluster(cluster, prototypes_norm)
                if len(sub_clusters) > 1:
                    # Replace original cluster with sub-clusters
                    updated_clusters.pop(cluster_idx)
                    updated_clusters.extend(sub_clusters)
        
        # Merge operation: check for close clusters
        if len(updated_clusters) > 1:
            merge_pairs = []
            for i in range(len(updated_clusters)):
                for j in range(i + 1, len(updated_clusters)):
                    distance = self._compute_cluster_distance(
                        updated_clusters[i], updated_clusters[j], prototypes_norm
                    )
                    if distance < self.tau_merge:
                        merge_pairs.append((i, j, distance))
            
            # Sort by distance and merge closest pairs first
            merge_pairs.sort(key=lambda x: x[2])
            
            # Keep track of merged clusters to avoid double merging
            merged = set()
            final_clusters = []
            
            for i, j, _ in merge_pairs:
                if i not in merged and j not in merged:
                    # Merge clusters i and j
                    merged_cluster = updated_clusters[i] + updated_clusters[j]
                    final_clusters.append(merged_cluster)
                    merged.add(i)
                    merged.add(j)
            
            # Add non-merged clusters
            for i, cluster in enumerate(updated_clusters):
                if i not in merged:
                    final_clusters.append(cluster)
            
            updated_clusters = final_clusters
        
        return updated_clusters
    
    def _compute_cluster_dispersion(self, cluster, prototypes_norm):
        """Compute mean pairwise cosine distance within cluster"""
        if len(cluster) <= 1:
            return 0.0
            
        cluster_prototypes = prototypes_norm[cluster]
        
        # Compute pairwise cosine similarities
        similarities = torch.mm(cluster_prototypes, cluster_prototypes.t())
        
        # Convert to distances (1 - similarity)
        distances = 1.0 - similarities
        
        # Get upper triangular part (excluding diagonal)
        upper_triangular = torch.triu(distances, diagonal=1)
        num_pairs = len(cluster) * (len(cluster) - 1) // 2
        
        if num_pairs == 0:
            return 0.0
            
        return upper_triangular.sum().item() / num_pairs
    
    def _compute_cluster_distance(self, cluster1, cluster2, prototypes_norm):
        """Compute distance between two clusters (mean of centroids)"""
        if len(cluster1) == 0 or len(cluster2) == 0:
            return float('inf')
            
        centroid1 = prototypes_norm[cluster1].mean(dim=0)
        centroid2 = prototypes_norm[cluster2].mean(dim=0)
        
        # Cosine distance
        similarity = torch.dot(centroid1, centroid2)
        return 1.0 - similarity.item()
    
    def _split_cluster(self, cluster, prototypes_norm):
        """Split a cluster into two sub-clusters using k-means"""
        if len(cluster) <= self.min_cluster_size:
            return [cluster]
            
        cluster_prototypes = prototypes_norm[cluster].detach().cpu().numpy()
        
        try:
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            sub_labels = kmeans.fit_predict(cluster_prototypes)
            
            sub_cluster1 = [cluster[i] for i in range(len(cluster)) if sub_labels[i] == 0]
            sub_cluster2 = [cluster[i] for i in range(len(cluster)) if sub_labels[i] == 1]
            
            # Ensure both sub-clusters meet minimum size requirement
            if len(sub_cluster1) >= self.min_cluster_size and len(sub_cluster2) >= self.min_cluster_size:
                return [sub_cluster1, sub_cluster2]
            else:
                return [cluster]  # Don't split if sub-clusters are too small
                
        except Exception:
            return [cluster]  # Return original cluster if splitting fails
    
    def compute_cluster_losses_and_fairness(self, model, dataloader, criterion, device):
        """
        Compute meta-losses for each cluster and fairness regularization
        
        Args:
            model: The neural network model
            dataloader: DataLoader for computing losses
            criterion: Loss criterion
            device: Device for computations
            
        Returns:
            cluster_losses: List of losses for each cluster
            fairness_regularizer: Fairness regularization term
        """
        model.eval()
        
        # Track per-class losses
        class_losses = torch.zeros(self.num_classes, device=device)
        class_counts = torch.zeros(self.num_classes, device=device)
        
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(device), targets.to(device)
                
                logits = model(inputs, return_logits=True)
                
                # Compute per-sample losses
                sample_losses = F.cross_entropy(logits, targets, reduction='none')
                
                # Accumulate per-class losses
                for class_id in range(self.num_classes):
                    class_mask = targets == class_id
                    if class_mask.any():
                        class_losses[class_id] += sample_losses[class_mask].sum()
                        class_counts[class_id] += class_mask.sum()
        
        # Average per-class losses
        class_losses = class_losses / (class_counts + 1e-8)
        
        # Compute cluster meta-losses
        cluster_losses = []
        for cluster in self.clusters:
            if len(cluster) > 0:
                cluster_loss = class_losses[cluster].mean()
                cluster_losses.append(cluster_loss)
            else:
                cluster_losses.append(torch.tensor(0.0, device=device))
        
        # Compute fairness regularizer (intra-cluster variance)
        fairness_regularizer = torch.tensor(0.0, device=device)
        for cluster in self.clusters:
            if len(cluster) > 1:
                cluster_class_losses = class_losses[cluster]
                cluster_variance = torch.var(cluster_class_losses)
                fairness_regularizer += cluster_variance
        
        fairness_regularizer *= self.fairness_weight
        
        model.train()
        return cluster_losses, fairness_regularizer
    
    def step(self):
        """Increment step counter"""
        self.step_count += 1
        
    def get_cluster_info(self):
        """Get current cluster information for logging"""
        return {
            'num_clusters': len(self.clusters),
            'cluster_sizes': [len(cluster) for cluster in self.clusters],
            'clusters': self.clusters.copy()
        }


def train_epoch_meta(model, train_loader, criterion, bcl_criterion, optimizer, aggregator, sampler,
                     meta_grad_cluster, epoch, num_classes, class_counts, device, args):
    """Train for one epoch using MetaGradCluster."""
    
    # running_group_losses = []
    running_total_loss = 0.0
    running_fairness_loss = 0.0
    model.train()
    running_accuracy = 0.0
    total_samples = 0
    num_batches = len(train_loader)
    
    # Track per-class correct predictions and totals
    class_correct = torch.zeros(num_classes, device=device)
    class_total = torch.zeros(num_classes, device=device)
    bcl_loss = torch.tensor(-1, device=device)
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        batch_size = targets.size(0)
        
        # Forward pass
        optimizer.zero_grad()
        features = None
        if isinstance(inputs, list):
            inputs = torch.cat([inputs[0], inputs[1], inputs[2]], dim=0)
            inputs, targets = inputs.to(device), targets.to(device)
            
            features, feat_mlp, logits, centers = model(inputs)
            centers = centers[:num_classes]
            _, f2, f3 = torch.split(feat_mlp, [batch_size, batch_size, batch_size], dim=0)
            feat_mlp = torch.cat([f2.unsqueeze(1), f3.unsqueeze(1)], dim=1)
            logits, _, __ = torch.split(logits, [batch_size, batch_size, batch_size], dim=0)
            features, _, __ = torch.split(features, [batch_size, batch_size, batch_size], dim=0)
            
            bcl_loss = bcl_criterion(centers, feat_mlp, targets, num_classes)
            
        else:
            inputs, targets = inputs.to(device), targets.to(device)

        if features is not None:
            probabilities = F.softmax(logits, dim=1)
            meta_grad_cluster.update_prototypes(features, targets, probabilities)

        meta_grad_cluster.step()
        # Perform clustering if needed
        if meta_grad_cluster.should_cluster():
            meta_grad_cluster.cluster_classes()
            
        # Compute cluster losses
        group_losses = []
        present_classes = torch.unique(targets)
        
        for cluster in meta_grad_cluster.clusters:
            if len(cluster) == 0:
                continue
                
            # Find which classes in this cluster are present in the batch
            cluster_tensor = torch.tensor(cluster, device=device)
            present_in_cluster = torch.isin(cluster_tensor, present_classes)
            
            if present_in_cluster.any():
                present_cluster_classes = cluster_tensor[present_in_cluster]
                
                # Compute loss for this cluster
                group_losses_list = []
                for class_id in present_cluster_classes:
                    class_mask = targets == class_id
                    if class_mask.any():
                        class_logits = logits[class_mask]
                        class_targets = targets[class_mask]
                        class_loss = F.cross_entropy(class_logits, class_targets)
                        class_loss *= sampler.per_cls_weights[class_id]
                        # class_loss /= class_counts[class_id]
                        group_losses_list.append(class_loss)
                
                if group_losses_list:
                    group_loss = torch.stack(group_losses_list).mean()
                    group_losses.append(group_loss)
        
        # Compute fairness regularizer
        fairness_regularizer = torch.tensor(0.0, device=device)
        if len(group_losses) > 1:
            # Simple fairness: variance of cluster losses
            group_losses_tensor = torch.stack(group_losses)
            fairness_regularizer = meta_grad_cluster.fairness_weight * torch.var(group_losses_tensor)
        
        # Combine losses for multi-objective optimization
        if group_losses:
            losses = torch.stack(group_losses)
            
            if args.bcl_in_moo and bcl_loss > -1:
                losses = torch.cat([losses, bcl_loss.unsqueeze(0)], dim=0)
                backward(losses, aggregator=aggregator)
            else:
                # Add BCL gradients with fairness regularizer if not in MOO
                if bcl_loss > -1:
                    # Combine BCL loss with fairness regularizer for joint autograd
                    combined_loss = bcl_loss
                    if fairness_regularizer.requires_grad:
                        combined_loss = 0.8 * bcl_loss + fairness_regularizer
                    
                    combined_grads = torch.autograd.grad(combined_loss, model.parameters(), 
                                                       create_graph=True, retain_graph=True)
                                                       
                    # Compute multi-objective gradients
                    backward(losses, aggregator=aggregator)
                    for param, combined_g in zip(model.parameters(), combined_grads):
                        if combined_g is not None and param.grad is not None:
                            param.grad += combined_g
                        elif combined_g is not None and param.grad is None:
                            param.grad = combined_g
                    
                    # Clean up gradient computation memory
                    # del combined_grads
                    # cleanup_gpu_memory()
                elif fairness_regularizer.requires_grad:
                    # If only fairness regularizer, add its gradients directly
                    fairness_grads = torch.autograd.grad(fairness_regularizer, model.parameters(), create_graph=True, 
                                                       retain_graph=True)
                    for param, fair_g in zip(model.parameters(), fairness_grads):
                        if fair_g is not None and param.grad is not None:
                            param.grad += fair_g
                        elif fair_g is not None and param.grad is None:
                            param.grad = fair_g
                    
                    # Clean up gradient computation memory
                    # del fairness_grads
                    # cleanup_gpu_memory()
        else:
            # Fallback to standard training if no clusters have present classes
            total_loss = F.cross_entropy(logits, targets)
            total_loss.backward()
        
        optimizer.step()
        
        # Clean up after optimizer step
        # cleanup_gpu_memory()
        
        # Logging
        if group_losses:
            # running_group_losses.append(group_losses)
            running_total_loss += sum(loss.item() for loss in group_losses) / len(group_losses)
        else:
            running_total_loss += F.cross_entropy(logits, targets).item()
            
        running_fairness_loss += fairness_regularizer.item()
        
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
        
        # Log every few batches
        if batch_idx % (num_batches // 10) == 0:
            current_loss = running_total_loss / (batch_idx + 1)
            current_acc = 100.0 * correct / targets.size(0)
            
            # Calculate F1 score
            predicted_cpu = predicted.cpu().numpy()
            targets_cpu = targets.cpu().numpy()
            current_f1 = f1_score(targets_cpu, predicted_cpu, average='weighted') * 100.0
            
            # Get cluster info
            cluster_info = meta_grad_cluster.get_cluster_info()
            
            print(f'Epoch: {epoch}, Batch: {batch_idx}, '
                  f'Acc: {current_acc:.2f}%, F1: {current_f1:.2f}%, '
                  f'CE Loss: {current_loss:.4f}, '
                  f'BCL: {bcl_loss.item():.4f}, '
                  f'Fairness: {fairness_regularizer.item():.4f}')
            
            # Log to wandb
            global_step = (epoch - 1) * num_batches + batch_idx
            log_dict = {
                'Train/batch_total_loss': current_loss,
                'Train/batch_accuracy': current_acc,
                'Train/batch_f1': current_f1,
                'Train/batch_fairness_loss': fairness_regularizer.item(),
                'Train/num_clusters': cluster_info["num_clusters"],
                'global_step': global_step
            }
            
            # Log cluster sizes
            for i, size in enumerate(cluster_info["cluster_sizes"]):
                log_dict[f'Train_Clusters/cluster_{i}_size'] = size
            
            # Log cluster losses if available
            if group_losses:
                for i, loss in enumerate(group_losses):
                    log_dict[f'Train_Clusters/cluster_{i}_loss'] = loss.item()
            
            wandb.log(log_dict)
    
    # Average losses over epoch
    running_total_loss /= num_batches
    running_fairness_loss /= num_batches
    epoch_accuracy = 100.0 * running_accuracy / total_samples
    
    train_per_class_accuracies = class_correct / class_total
    train_per_class_accuracies = train_per_class_accuracies.cpu().numpy()
    
    return {
        'total_loss': running_total_loss,
        'fairness_loss': running_fairness_loss,
        'total_accuracy': epoch_accuracy,
        'class_accuracies': train_per_class_accuracies,
        'bcl_loss': bcl_loss.item()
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
        sampler = get_sampler(args.sampler)(train_dataset)
    
    train_loader = DataLoader(train_dataset, 
                        sampler=sampler, 
                        batch_size=args.batch_size, 
                        shuffle=sampler is None, 
                        num_workers=args.num_workers, 
                        pin_memory=True, 
                        drop_last=False)
    train_loader_noaug = DataLoader(train_dataset_noaug, 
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

    # Initialize MetaGradCluster
    meta_grad_cluster = MetaGradCluster(
        num_classes=num_classes,
        alpha=args.meta_alpha,
        clustering_interval=args.meta_clustering_interval,
        k=args.meta_k,
        tau_split=args.meta_tau_split,
        tau_merge=args.meta_tau_merge,
        fairness_weight=args.meta_fairness_weight,
        min_cluster_size=args.meta_min_cluster_size,
        device=device
    )
    
    logger.info(f'MetaGradCluster initialized with {args.meta_k} number of clusters')

    ce_criterion = nn.CrossEntropyLoss(reduction='none')
    bcl_criterion = BalSCL(cls_num_list=class_counts, temperature=args.bcl_temp)
        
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

    # Setup evaluation criterion for test set
    eval_criterion = ClassWiseRiskMinimizationLoss(objective=ce_criterion, num_classes=num_classes)
    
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
        elif args.agg == 'pnupgrad':
            aggregator = PNUPGrad(prob=0.5)
        else:
            raise ValueError(f'Unsupported aggregator: {args.agg}')
    
    print(f'Using aggregator: {args.agg}', aggregator)
    
    # Setup wandb
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wandb_kwargs = {
        "project": "mo-ltl-with-metagradcluster",
        "name": f"META_{args.dataset}_{args.arch}_{args.agg}_{timestamp}",
        "config": {
            "timestamp": timestamp,
            "dataset": args.dataset,
            "imbalance_factor": str(args.imb_factor),
            "autoaug": args.autoaug,
            "cutout": args.cutout,
            "sampler": args.sampler,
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
            # MetaGradCluster specific parameters
            "meta_alpha": args.meta_alpha,
            "meta_clustering_interval": args.meta_clustering_interval,
            "meta_k": args.meta_k,
            "meta_tau_split": args.meta_tau_split,
            "meta_tau_merge": args.meta_tau_merge,
            "meta_fairness_weight": args.meta_fairness_weight,
            "meta_min_cluster_size": args.meta_min_cluster_size,
        },
        "tags": ["MetaGradCluster"] + [tag for tag in [args.dataset, args.arch, args.agg, args.sampler] if tag is not None]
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
            
            # Load MetaGradCluster state if available
            if 'meta_grad_cluster_state' in checkpoint:
                meta_state = checkpoint['meta_grad_cluster_state']
                meta_grad_cluster.prototypes = meta_state.get('prototypes')
                meta_grad_cluster.clusters = meta_state.get('clusters', meta_grad_cluster.clusters)
                meta_grad_cluster.step_count = meta_state.get('step_count', 0)
                meta_grad_cluster.k = meta_state.get('k', meta_grad_cluster.k)
            
            if not args.wandb_run_id and 'wandb_run_id' in checkpoint:
                stored_run_id = checkpoint['wandb_run_id']
                logger.info(f'Found stored WandB run ID in checkpoint: {stored_run_id}')
                logger.info('To resume the WandB run, restart with: --wandb_run_id {}'.format(stored_run_id))
            
            logger.info(f'Resumed from epoch {start_epoch}')
        else:
            logger.error(f'No checkpoint found at {args.resume}')
    
    # Training loop
    logger.info('Starting MetaGradCluster training...')
    start_time = time.time()
    
    for epoch in range(start_epoch, args.epochs + 1):
        logger.info(f'\nEpoch {epoch}/{args.epochs}')
        logger.info(f'Learning rate: {scheduler.get_last_lr()[0]:.6f}')
        
        # Train
        results = train_epoch_meta(model, train_loader, criterion, bcl_criterion, 
                                  optimizer, aggregator, sampler, meta_grad_cluster, epoch, 
                                  num_classes, class_counts, device, args)

        train_total_loss = results['total_loss']
        train_fairness_loss = results['fairness_loss']
        train_acc = results['total_accuracy']
        train_per_class_accuracies = results['class_accuracies']
        bcl_loss = results['bcl_loss']
        cluster_info = meta_grad_cluster.get_cluster_info()
        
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
        logger.info(f'Train Loss: {train_total_loss:.4f}, Train Acc: {train_acc:.2f}%, BCL Loss: {bcl_loss:.4f}, Fairness Loss: {train_fairness_loss:.4f}')
        logger.info(f'Test Loss: {test_total_loss:.4f}, Test Acc: {test_acc:.2f}%, Test Balanced Acc: {test_balanced_acc:.2f}%, Test F1: {test_f1:.2f}%')
        logger.info(f'Clusters number: {cluster_info["num_clusters"]}, Sizes: {cluster_info["cluster_sizes"]}')
        logger.info(f'Clusters: {cluster_info["clusters"]}')
        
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
            'Train/fairness_loss': train_fairness_loss,
            'Train/accuracy': train_acc,
            'Train/bcl_loss': bcl_loss,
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
            'MetaGrad/num_clusters': cluster_info["num_clusters"],
            'lr': scheduler.get_last_lr()[0],
        }
        
        # Log cluster information
        for i, size in enumerate(cluster_info["cluster_sizes"]):
            log_dict[f'MetaGrad_Clusters/cluster_{i}_size'] = size
        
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
        
        # Prepare MetaGradCluster state for checkpointing
        meta_grad_cluster_state = {
            'prototypes': meta_grad_cluster.prototypes,
            'clusters': meta_grad_cluster.clusters,
            'step_count': meta_grad_cluster.step_count,
            'K': meta_grad_cluster.k,
        }
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'wandb_run_id': wandb_run_id,
            'meta_grad_cluster_state': meta_grad_cluster_state,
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

        # meta_grad_cluster.update_prototypes(model, train_loader_noaug, device)
        # meta_grad_cluster.step()
        # # Perform clustering if needed
        # if meta_grad_cluster.should_cluster():
        #     meta_grad_cluster.cluster_classes()
        # logger.info(f'Clusters: {meta_grad_cluster.get_cluster_info()["clusters"]}')
    
    # Training finished
    total_time = time.time() - start_time
    logger.info(f'\nTraining completed in {total_time/3600:.2f} hours')
    logger.info(f'Best test accuracy: {best_acc:.2f}%')

    # Log final cluster information
    final_cluster_info = meta_grad_cluster.get_cluster_info()
    logger.info(f'Final clusters number: {final_cluster_info["num_clusters"]} clusters')
    logger.info(f'Final clusters: {final_cluster_info["clusters"]}')
    logger.info(f'Final cluster sizes: {final_cluster_info["cluster_sizes"]}')
    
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
        'Final/train_fairness_loss': train_fairness_loss,
        'Final/test_loss_hypervolume': test_loss_hypervolume,
        'Final/test_accuracy_hypervolume': test_accuracy_hypervolume,
        'Final/num_clusters': final_cluster_info["num_clusters"],
    }

    # Log final cluster sizes
    for i, size in enumerate(final_cluster_info["cluster_sizes"]):
        final_log[f'Final_Clusters/cluster_{i}_size'] = size

    wandb.log(final_log)
    wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MetaGradCluster: Multi-Objective Training with Adaptive Gradient-Based Grouping')
    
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
                        choices=['none', 'ib', 'cb', 'en', 'cben', 'logcb'],
                        help='Data sampling strategy (none=random, ib=inverse, cb=class balanced, etc.)')
    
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
                                'amtl_adaptive', 'nashmtl', 'imtlg', 'mgda', 'cagrad', 'dualproj', 'nupgrad', 'pnupgrad'],
                        help='Multi-objective gradient aggregation method')
    
    # ===== MetaGradCluster Parameters =====
    parser.add_argument('--meta_alpha', type=float, default=0.9,
                        help='EMA factor for gradient prototypes')
    
    parser.add_argument('--meta_clustering_interval', type=int, default=2,
                        help='Clustering interval in training steps')
    
    parser.add_argument('--meta_k', type=int, default=4,
                        help='Initial number of clusters')
    
    parser.add_argument('--meta_tau_split', type=float, default=0.8,
                        help='Threshold for splitting clusters (high dispersion)')
    
    parser.add_argument('--meta_tau_merge', type=float, default=0.3,
                        help='Threshold for merging clusters (low distance)')
    
    parser.add_argument('--meta_fairness_weight', type=float, default=0.1,
                        help='Weight for fairness regularization term')
    
    parser.add_argument('--meta_min_cluster_size', type=int, default=2,
                        help='Minimum allowed cluster size')
    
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
    
    args = parser.parse_args()

    print(args)

    main(args)
