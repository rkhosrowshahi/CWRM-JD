import torch
import time
import copy
from sklearn.cluster import SpectralClustering
import torch.nn.functional as F


class GradCluster:
    def __init__(self, num_classes, k, device):
        self.num_classes = num_classes
        self.k = k
        self.device = device
        # Initialize clusters with one class per cluster
        self.cluster_sizes = [1 for i in range(num_classes)]
        self.class_clusters = [[i] for i in range(num_classes)]

    def cluster_classes(self, n_classes, model, dataloader, optimizer):
        """
        Cluster a specific set of classes using gradient similarity.
        
        Args:
            n_classes: Number of classes to cluster
            model: Model to use for clustering
            dataloader: DataLoader to use for clustering
            optimizer: Optimizer to use for clustering
        Returns:
            List of groups, where each group is a list of class indices
        """
        """
        Compute class groups based on gradient similarity.
        
        This method implements the gradient similarity computation and clustering
        as described in the user's example.
        """
        n_groups = self.k
        if n_groups > n_classes:
            n_groups = n_classes
            groups = [[i] for i in range(n_groups)]
            return groups
        
        print(f"\n=== Computing Gradient Similarity Groups ===")
        
        model.eval()
        
        # Initialize gradient storage
        all_labels_grads_dict = {i: [0, 0] for i in range(n_classes)} # [gradient, count]
        for data in dataloader:
                inputs, targets = data
                
                if isinstance(inputs, list):
                    cls_inputs = inputs[0]
                else:
                    cls_inputs = inputs
                
                cls_inputs, targets = cls_inputs.cuda(), targets.cuda()
                
                # Get model outputs
                logits = model(cls_inputs, return_logits=True)
                
                # Get classified data by label
                param_dict = {'outputs': logits, 'targets': targets, 'n_classes': n_classes}
                label_lib, label_dict, label_count, outputs_classified_by_label, targets_classified_by_label = self._get_classified_data(param_dict)
                
                # Compute loss for each class
                loss_list = []
                for i, output_each_class in enumerate(outputs_classified_by_label):
                    temp_loss = F.cross_entropy(outputs_classified_by_label[i], targets_classified_by_label[i])
                    loss_i = temp_loss * label_count[label_lib[i]]
                    loss_list.append(loss_i)
                
                # Compute gradients for each class
                for i, label in enumerate(label_lib):
                    if label not in all_labels_grads_dict:
                        break
                    optimizer.zero_grad()
                    loss_i = loss_list[i]
                    loss_i.backward(retain_graph=True)
                    
                    # Extract gradients (excluding classifier layers)
                    count = 0
                    for name, parms in model.named_parameters():
                        name_list = name.split('.')
                        # Skip classifier layers
                        if 'fc' in name_list or 'head' in name_list or 'head_center' in name_list:
                            continue
                        
                        if parms.grad is None:
                            continue
                            
                        parms_deepcopy = copy.deepcopy(parms.grad).cpu()
                        reshaped_tensor = parms_deepcopy.reshape(-1)
                        
                        if count == 0:
                            reshaped_vector_of_model = reshaped_tensor
                        else:
                            reshaped_vector_of_model = torch.cat((reshaped_vector_of_model, reshaped_tensor), 0)
                        count = count + 1
                    
                    # Accumulate gradients
                    all_labels_grads_dict[label][0] += reshaped_vector_of_model
                    all_labels_grads_dict[label][1] += label_count[label]
        
        # Compute average gradients
        all_labels_avg_grads_dict = {i: 0 for i in range(n_classes)}
        all_label_grads_list = []
        
        for i in range(n_classes):
            if all_labels_grads_dict[i][1] > 0:  # Check if we have samples for this class
                all_labels_avg_grads_dict[i] = all_labels_grads_dict[i][0] / all_labels_grads_dict[i][1]
                all_label_grads_list.append(all_labels_avg_grads_dict[i].unsqueeze(0))
            else:
                # Handle classes with no samples
                print(f"Warning: No samples found for class {i}")
                all_label_grads_list.append(torch.zeros(1, 1000))  # Dummy gradient
        
        all_label_grads_matrix = torch.cat(all_label_grads_list, dim=0)
        
        # Compute similarity matrix
        sim_cal_start_time = time.time()
        A = torch.mm(all_label_grads_matrix, all_label_grads_matrix.T)
        a_norm = torch.norm(all_label_grads_matrix, dim=1, keepdim=True)
        B = torch.mm(a_norm, a_norm.T)
        affinity_matrix = torch.div(A, B)
        affinity_matrix = affinity_matrix.numpy()
        
        # Normalize affinity matrix to [0, 1] range
        affinity_matrix = (affinity_matrix + 1) / 2
        
        print(f"  Computed similarity matrix shape: {affinity_matrix.shape}")
        print(f"  Similarity matrix range: [{affinity_matrix.min():.4f}, {affinity_matrix.max():.4f}]")
        
        # Perform spectral clustering
        spectral_clustering = SpectralClustering(
                n_clusters=n_groups, 
                affinity='precomputed',
                assign_labels='cluster_qr',
                random_state=42
            )
        partition_results = spectral_clustering.fit_predict(affinity_matrix)

        print(f"Affinity matrix: {spectral_clustering.affinity_matrix_}")
        
        # Organize classes into groups
        new_groups = [[] for _ in range(n_groups)]
        for idx, group_idx in enumerate(partition_results):
            new_groups[group_idx].append(idx)
        
        self.class_clusters = new_groups
        self.cluster_sizes = [len(cluster) for cluster in new_groups]
        
        return new_groups
    
    def _get_classified_data(self, param_dict):
        """Helper function to classify data by labels"""
        outputs = param_dict['outputs']
        targets = param_dict['targets']
        n_classes = param_dict['n_classes']
        # Get unique labels in this batch
        unique_labels = torch.unique(targets)
        unique_labels = unique_labels[unique_labels < n_classes]
        label_lib = unique_labels.cpu().numpy().tolist()
        
        # Create label dictionary
        label_dict = {label: i for i, label in enumerate(label_lib)}
        
        # Count samples per label
        label_count = {}
        outputs_classified_by_label = []
        targets_classified_by_label = []
        
        for label in label_lib:
            mask = targets == label
            label_count[label] = mask.sum().item()
            outputs_classified_by_label.append(outputs[mask])
            targets_classified_by_label.append(targets[mask])
        
        return label_lib, label_dict, label_count, outputs_classified_by_label, targets_classified_by_label


    def get_cluster_info(self):
        return {
            "num_clusters": self.k,
            "cluster_sizes": self.cluster_sizes,
            "class_clusters": self.class_clusters,
        }
        

class MetaCluster:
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