import numpy as np
import random
import copy
import time

import torch
from sklearn.cluster import SpectralClustering

class BalancedDatasetSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, dataset, indices=None, num_samples=None):
                
        # if indices is not provided, 
        # all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) \
            if indices is None else indices
            
        # if num_samples is not provided, 
        # draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) \
            if num_samples is None else num_samples
            
        # distribution of classes in the dataset 
        label_to_count = [0] * len(np.unique(dataset.targets))
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            label_to_count[label] += 1
        
        per_cls_weights = 1 / np.array(label_to_count)

        # weight for each sample
        weights = [per_cls_weights[self._get_label(dataset, idx)]
                   for idx in self.indices]
        
        self.per_cls_weights = per_cls_weights
        self.weights = torch.DoubleTensor(weights)
        
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
                
    def __iter__(self):
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True).tolist())

    def __len__(self):
        return self.num_samples

class EffectNumSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, dataset, indices=None, num_samples=None):
                
        # if indices is not provided, 
        # all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) \
            if indices is None else indices
            
        # if num_samples is not provided, 
        # draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) \
            if num_samples is None else num_samples
            
        # distribution of classes in the dataset 
        label_to_count = [0] * len(np.unique(dataset.targets))
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            label_to_count[label] += 1

        beta = 0.9999
        effective_num = 1.0 - np.power(beta, label_to_count)
        per_cls_weights = (1.0 - beta) / np.array(effective_num)

        # weight for each sample
        weights = [per_cls_weights[self._get_label(dataset, idx)]
                   for idx in self.indices]
        print(f'Weights: {weights}')
        
        self.per_cls_weights = per_cls_weights
        self.weights = torch.DoubleTensor(weights)

    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
                
    def __iter__(self):
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True).tolist())

    def __len__(self):
        return self.num_samples
    
class CBEffectNumSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, dataset, indices=None, num_samples=None):
                
        # if indices is not provided, 
        # all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) \
            if indices is None else indices
            
        # if num_samples is not provided, 
        # draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) \
            if num_samples is None else num_samples
            
        # distribution of classes in the dataset 
        label_to_count = [0] * len(np.unique(dataset.targets))
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            label_to_count[label] += 1
       
        beta_a = 0.9999
        beta_b = 1e-5     
        delta = np.log(np.array(label_to_count).astype(np.float32))
        delta = delta.max()-delta
        delta = (delta - delta.min())/(delta.max() - delta.min())   
        beta = beta_a + beta_b*delta
        
        effective_num = 1.0 - np.power(beta, label_to_count)
        per_cls_weights = (1.0 - beta) / np.array(effective_num)#这个就是文章里的ρ

        # weight for each sample
        weights = [per_cls_weights[self._get_label(dataset, idx)]
                   for idx in self.indices]
        print(f'beta: {beta}')
        print(f'delta: {delta}')
        print(f'effective_num: {effective_num}')
        print(f'label_to_count: {label_to_count}')
        print(f'per_cls_weights: {per_cls_weights}')
        print(f'sum of per_cls_weights: {sum(per_cls_weights)}')
        
        self.per_cls_weights = per_cls_weights
        self.weights = torch.DoubleTensor(weights)
        
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
                
    def __iter__(self):
        return iter(torch.multinomial(self.weights, self.num_samples, replacement=True).tolist())

    def __len__(self):
        return self.num_samples 
    

class CBConditionalSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, dataset, indices=None, num_samples=None):
        self.beta_max = 0.9999
        self.beta_min = 1e-5
                
        # if indices is not provided, 
        # all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) \
            if indices is None else indices
            
        # if num_samples is not provided, 
        # draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) \
            if num_samples is None else num_samples
            
        # distribution of classes in the dataset 
        self.unique_classes, class_indices = np.unique(dataset.targets, return_inverse=True)
        self.unique_classes = self.unique_classes.astype(int).tolist()
        self.class_sizes = np.bincount(class_indices)
        self.class_log_sizes = np.log(self.class_sizes + 1)
       
        max_count = self.class_sizes.max()
        min_count = self.class_sizes.min()
        imbalance_ratio = max_count / min_count
        
        # Use a sigmoid-like function to map imbalance ratio to beta
        # High imbalance ratio -> lower beta (stronger balancing)
        # Low imbalance ratio -> higher beta (weaker balancing)
        log_ratio = np.log(imbalance_ratio + 1e-10)  # Avoid log(0)
        normalized_ratio = 1 / (1 + np.exp(-log_ratio))  # Sigmoid-like scaling
        beta = self.beta_max - (self.beta_max - self.beta_min) * normalized_ratio
        # Compute inverse frequencies and apply logarithmic scaling
        inverse_freq = 1.0 / self.class_sizes
        per_cls_weights = np.log1p(inverse_freq / inverse_freq.min() * beta)
        
        # Weights per sample: assign per-class weight to each sample based on its class
        weights = per_cls_weights[class_indices]

        print(f'class sizes: {self.class_sizes}')
        print(f'class log sizes: {self.class_log_sizes}')
        print(f'per-class weights: {per_cls_weights}')
        print(f'sum of per-class weights: {sum(per_cls_weights)}')
        
        self.per_cls_weights = per_cls_weights
        self.weights = torch.FloatTensor(weights)
        self.replacement = True
        
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
                
    def __iter__(self):
        # Use multinomial to sample indices based on weights
        sampled_indices = torch.multinomial(
            self.weights, 
            self.num_samples, 
            self.replacement
        ).tolist()
        return iter(sampled_indices)

    def __len__(self):
        return self.num_samples

class RandomCycleIter:

    def __init__ (self, data, test_mode=False):
        self.data_list = list(data)
        self.length = len(self.data_list)
        self.i = self.length - 1
        self.test_mode = test_mode
        
    def __iter__ (self):
        return self
    
    def __next__ (self):
        self.i += 1
        
        if self.i == self.length:
            self.i = 0
            if not self.test_mode:
                random.shuffle(self.data_list)
            
        return self.data_list[self.i]
    
def class_aware_sample_generator(cls_iter, data_iter_list, n, num_samples_cls=1):

    i = 0
    j = 0
    while i < n:
        
#         yield next(data_iter_list[next(cls_iter)])
        
        if j >= num_samples_cls:
            j = 0
    
        if j == 0:
            temp_tuple = next(zip(*[data_iter_list[next(cls_iter)]]*num_samples_cls))
            yield temp_tuple[j]
        else:
            yield temp_tuple[j]
        
        i += 1
        j += 1

class ClassAwareSampler(torch.utils.data.sampler.Sampler):
    def __init__(self, data_source, num_samples_cls=4,):
        # pdb.set_trace()
        num_classes = len(np.unique(data_source.targets))
        self.class_iter = RandomCycleIter(range(num_classes))
        cls_data_list = [list() for _ in range(num_classes)]
        for i, label in enumerate(data_source.targets):
            cls_data_list[label].append(i)
        self.data_iter_list = [RandomCycleIter(x) for x in cls_data_list]
        self.num_samples = max([len(x) for x in cls_data_list]) * len(cls_data_list)
        self.num_samples_cls = num_samples_cls
        
    def __iter__ (self):
        return class_aware_sample_generator(self.class_iter, self.data_iter_list,
                                            self.num_samples, self.num_samples_cls)
    
    def __len__ (self):
        return self.num_samples

class ProgressiveClassSampler(torch.utils.data.sampler.Sampler):
    """
    A sampler that progressively introduces classes during training:
    - Epochs 0-99: Use classes [0, M/3]
    - Epochs 100-199: Use classes [0, 2M/3] 
    - Epochs 200+: Use all classes [0, M]
    
    Args:
        reverse (bool): If True, start with last classes instead of first classes.
                       This reverses the progressive order from tail to head classes.
    """
    def __init__(self, dataset, indices=None, num_samples=None, current_epoch=0, milestones=[50, 100], reverse=False):
        # if indices is not provided, all elements in the dataset will be considered
        self.indices = list(range(len(dataset))) if indices is None else indices
        
        # if num_samples is not provided, draw `len(indices)` samples in each iteration
        self.num_samples = len(self.indices) if num_samples is None else num_samples
        
        # Get all unique classes and sort them
        all_classes_sorted = sorted(np.unique(dataset.targets).astype(int).tolist())
        
        # Apply reverse ordering if requested
        self.reverse = reverse
        if reverse:
            self.all_classes = list(reversed(all_classes_sorted))
            print(f"Progressive sampler using reverse order: {self.all_classes[:5]}... (showing first 5)")
        else:
            self.all_classes = all_classes_sorted
        
        self.total_classes = len(self.all_classes)
        self.dataset = dataset
        self.current_epoch = current_epoch
        self.milestones = milestones
        # Build class to indices mapping
        self.class_to_indices = {}
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(idx)

        self.beta = 1.0
        self.beta_max = 0.9999
        self.beta_min = 1e-5
        
        # Count samples per class
        self.class_counts = {}
        for class_idx in self.all_classes:
            self.class_counts[class_idx] = len(self.class_to_indices.get(class_idx, []))

        # # Use np.linspace to partition the number of classes into 2 thresholds (3 segments)
        # self.class_thresholds = [int(x) for x in np.linspace(0, self.total_classes-1, 3)[1:]]
        # # Use exponential spacing for class thresholds
        # # For 3 stages, thresholds at exp(linspace(0, log(N), 3)), rounded and clipped
        # exp_thresholds = np.exp(np.linspace(0, np.log(self.total_classes), 3))[1:]
        # self.class_thresholds = [int(np.clip(np.round(x), 1, self.total_classes)) for x in exp_thresholds]
        self.class_thresholds = [self.total_classes // 3, (2 * self.total_classes // 3)] # 3 stage partition (few, medium, many) between 0 and total_classes with equal intervals and not adaptive based on class counts
        print(f'Sampler class partition stages: {self.class_thresholds}')

        self._update_weights()
    
    def set_epoch(self, epoch):
        """Update the current epoch and recalculate weights"""
        self.current_epoch = epoch
        self._update_weights()

    def _get_active_classes(self):
        """Determine which classes should be active based on current epoch"""
        # Use binary search approach with precomputed phase indices
        phase_idx = sum(self.current_epoch >= milestone for milestone in self.milestones)
        
        if phase_idx >= len(self.class_thresholds):
            # Phase 3: Use all classes
            return self.all_classes
        
        # Phase 1 or 2: Use subset of classes
        num_active = max(1, self.class_thresholds[phase_idx])
        return self.all_classes[:num_active]
    
    def _update_weights(self):
        """Update sampling weights based on active classes"""
        active_classes = self._get_active_classes()
        
        print(f"Epoch {self.current_epoch}: Using classes {active_classes[0]} to {active_classes[-1]} "
              f"({len(active_classes)}/{self.total_classes} classes)")
        
        # Calculate weights only for active classes
        active_class_counts = []
        self.active_indices = []
        
        for class_idx in active_classes:
            if class_idx in self.class_to_indices:
                class_indices = self.class_to_indices[class_idx]
                self.active_indices.extend(class_indices)
                active_class_counts.append(len(class_indices))
        
        # Calculate log weights for active classes
        active_class_counts = np.array(active_class_counts)

        per_cls_weights = 1.0 / active_class_counts
        per_cls_weights = per_cls_weights / per_cls_weights.sum() * len(active_classes)
        print(f'per_cls_weights with inverse frequency: {per_cls_weights}')
        
        max_count = active_class_counts.max()
        min_count = active_class_counts.min()
        imbalance_ratio = max_count / min_count
        
        # Use a sigmoid-like function to map imbalance ratio to beta
        # High imbalance ratio -> lower beta (stronger balancing)
        # Low imbalance ratio -> higher beta (weaker balancing)
        log_ratio = np.log(imbalance_ratio + 1e-10)  # Avoid log(0)
        normalized_ratio = 1 / (1 + np.exp(-log_ratio))  # Sigmoid-like scaling
        beta = self.beta_max - (self.beta_max - self.beta_min) * normalized_ratio
        # Compute inverse frequencies and apply logarithmic scaling
        inverse_freq = 1.0 / active_class_counts
        per_cls_weights = np.log1p(inverse_freq / inverse_freq.min() * beta)
        # per_cls_weights = inverse_freq / inverse_freq.sum() * len(active_classes)
        
        # Create mapping from class index to weight
        class_weight_map = {}
        for i, class_idx in enumerate(active_classes):
            class_weight_map[class_idx] = per_cls_weights[i]
        
        # Assign weights to samples
        weights = []
        sample_indices = []
        
        for idx in self.active_indices:
            label = self._get_label(self.dataset, idx)
            weights.append(class_weight_map[label])
            sample_indices.append(idx)
        
        self.sample_indices = sample_indices
        self.weights = torch.DoubleTensor(weights)
        
        print(f"Active classes: {active_classes}")
        print(f"Class counts: {[self.class_counts[c] for c in active_classes]}")
        print(f"Per-class weights: {per_cls_weights}")
        print(f"Total active samples: {len(self.active_indices)}")
    
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
    
    def __iter__(self):
        # Sample from active indices with replacement
        num_samples_to_draw = min(self.num_samples, len(self.sample_indices))
        sampled_positions = torch.multinomial(
            self.weights, 
            num_samples_to_draw, 
            replacement=True
        ).tolist()
        
        # Map positions back to actual dataset indices
        sampled_indices = [self.sample_indices[pos] for pos in sampled_positions]
        return iter(sampled_indices)
    
    def __len__(self):
        return min(self.num_samples, len(self.active_indices))


class AdaptiveProgressiveClassSampler(torch.utils.data.sampler.Sampler):
    """
    Adaptive Progressive Class Sampler that intelligently adjusts progression based on:
    1. Class sizes - allocate more epochs for smaller (harder) classes
    2. Epoch budget - distribute classes optimally across available training time
    3. Difficulty estimation - spend more time on tail classes
    
    Algorithm:
    - Analyze class distribution and categorize into groups (head, medium, tail)
    - Allocate epoch budget proportionally to class group sizes
    - Dynamically determine milestones and classes per stage
    - Automatically adjust based on remaining classes and epochs
    
    Args:
        reverse (bool): If True, start with tail classes instead of head classes.
                       This reverses the progressive order from tail to head classes.
    """
    
    def __init__(self, dataset, indices=None, num_samples=None, current_epoch=0,
                 total_epochs=200, n_k=3, n_g=2,
                 initial_classes=None, reverse=False):
        """
        Args:
            dataset: Training dataset
            indices: Dataset indices to consider
            num_samples: Number of samples per epoch
            current_epoch: Current epoch number
            total_epochs: Total training epochs available
            min_epochs_per_stage: Minimum epochs to spend on each stage
            max_classes_per_stage: Maximum classes to add per stage
            initial_classes: Number of head classes to start with (auto if None)
            reverse: If True, start with tail classes instead of head classes
        """
        # Basic setup
        self.indices = list(range(len(dataset))) if indices is None else indices
        self.num_samples = len(self.indices) if num_samples is None else num_samples
        self.dataset = dataset
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs
        self.n_k = n_k
        self.n_g = n_g

        
        # Get all unique classes and sort by frequency
        unique_classes = np.unique(dataset.targets).astype(int).tolist()
        class_counts = {}
        for cls in unique_classes:
            class_counts[cls] = int(np.sum(np.array(dataset.targets) == cls))
        
        # Sort classes by sample count (descending) - head classes first
        all_classes_by_freq = sorted(unique_classes, key=lambda x: class_counts[x], reverse=True)
        
        # Apply reverse ordering if requested
        self.reverse = reverse
        if reverse:
            self.all_classes = list(reversed(all_classes_by_freq))
            print(f"Adaptive progressive sampler using reverse order (tail to head): {self.all_classes[:5]}... (showing first 5)")
        else:
            self.all_classes = all_classes_by_freq
            print(f"Adaptive progressive sampler using normal order (head to tail): {self.all_classes[:5]}... (showing first 5)")
        
        self.total_classes = len(self.all_classes)
        self.class_counts = class_counts
        print(f"Class counts: {[class_counts[c] for c in self.all_classes]}")
        
        # Categorize classes by frequency groups
        self._categorize_classes_by_frequency()
        
        # Auto-determine initial classes if not specified
        if initial_classes is None:
            self.initial_classes = max(1, min(self.n_k, len(self.head_classes)))
        else:
            self.initial_classes = initial_classes
        
        # Generate adaptive progression plan
        self._generate_adaptive_plan()
        
        # Build class to indices mapping
        self.class_to_indices = {}
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(idx)
        
        # Sampling parameters
        self.beta_max = 0.9999
        self.beta_min = 1e-5
        
        # Initialize progression tracking
        self.previous_classes = []
        self.current_new_classes = []
        
        self._update_class_progression()
        self._update_weights()
    
    def set_epoch(self, epoch):
        """Update the current epoch and recalculate weights"""
        self.current_epoch = epoch
        self._update_weights()

    def _get_active_classes(self):
        """Determine which classes should be active based on current epoch"""
        # Use binary search approach with precomputed phase indices
        phase_idx = sum(self.current_epoch >= milestone for milestone in self.n_k)
        
        if phase_idx >= len(self.n_k):
            # Phase 3: Use all classes
            return self.all_classes
        
        # Phase 1 or 2: Use subset of classes
        num_active = max(1, self.n_k)
        return self.all_classes[:num_active]
    
    def _update_weights(self):
        """Update sampling weights based on active classes"""
        active_classes = self._get_active_classes()
        
        print(f"Epoch {self.current_epoch}: Using classes {active_classes[0]} to {active_classes[-1]} "
              f"({len(active_classes)}/{self.total_classes} classes)")
        
        # Calculate weights only for active classes
        active_class_counts = []
        self.active_indices = []
        
        for class_idx in active_classes:
            if class_idx in self.class_to_indices:
                class_indices = self.class_to_indices[class_idx]
                self.active_indices.extend(class_indices)
                active_class_counts.append(len(class_indices))
        
        # Calculate log weights for active classes
        active_class_counts = np.array(active_class_counts)

        max_count = active_class_counts.max()
        min_count = active_class_counts.min()
        imbalance_ratio = max_count / min_count
        
        # Use a sigmoid-like function to map imbalance ratio to beta
        # High imbalance ratio -> lower beta (stronger balancing)
        # Low imbalance ratio -> higher beta (weaker balancing)
        log_ratio = np.log(imbalance_ratio + 1e-10)  # Avoid log(0)
        normalized_ratio = 1 / (1 + np.exp(-log_ratio))  # Sigmoid-like scaling
        beta = self.beta_max - (self.beta_max - self.beta_min) * normalized_ratio
        # Compute inverse frequencies and apply logarithmic scaling
        inverse_freq = 1.0 / active_class_counts
        per_cls_weights = np.log1p(inverse_freq / inverse_freq.min() * beta)
        # Create mapping from class index to weight
        class_weight_map = {}
        for i, class_idx in enumerate(active_classes):
            class_weight_map[class_idx] = per_cls_weights[i]

        
        # Assign weights to samples
        weights = []
        sample_indices = []
        
        for idx in self.active_indices:
            label = self._get_label(self.dataset, idx)
            weights.append(class_weight_map[label])
            sample_indices.append(idx)
        
        self.sample_indices = sample_indices
        self.weights = torch.DoubleTensor(weights)
        
        print(f"Active classes: {active_classes}")
        print(f"Class counts: {[self.class_counts[c] for c in active_classes]}")
        print(f"Per-class weights: {per_cls_weights}")
        print(f"Total active samples: {len(self.active_indices)}")
    
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
    
    def __iter__(self):
        # Sample from active indices with replacement
        num_samples_to_draw = min(self.num_samples, len(self.sample_indices))
        sampled_positions = torch.multinomial(
            self.weights, 
            num_samples_to_draw, 
            replacement=True
        ).tolist()
        
        # Map positions back to actual dataset indices
        sampled_indices = [self.sample_indices[pos] for pos in sampled_positions]
        return iter(sampled_indices)
    
    def __len__(self):
        return min(self.num_samples, len(self.active_indices))


class AdaptiveProgressiveGroupingClassSampler(torch.utils.data.sampler.Sampler):
    """
    Adaptive Progressive Grouping Class Sampler (adagprogressive).
    
    This sampler implements the progressive grouping strategy where:
    1. Each addition of new classes becomes a separate group
    2. Each group maintains its own identity instead of being consolidated
    3. Groups are tracked separately for the PGCWRM criterion
    4. Provides class_groups structure: [{0,1,2}, {3,4,5}, {6,7,8}, ...]
    
    Key differences from AdaptiveProgressiveClassSampler:
    - Maintains separate groups instead of consolidating previous classes
    - Each stage creates a new group
    - get_class_structure() returns class_groups instead of previous_classes
    
    Args:
        reverse (bool): If True, start with tail classes instead of head classes.
                       This reverses the progressive order from tail to head classes.
    """
    
    def __init__(self, dataset, indices=None, num_samples=None, current_epoch=0,
                 total_epochs=200, n_k=3, n_g=2,
                 initial_classes=None, reverse=False):
        """
        Args:
            dataset: Training dataset
            indices: Dataset indices to consider
            num_samples: Number of samples per epoch
            current_epoch: Current epoch number
            total_epochs: Total training epochs available
            min_epochs_per_stage: Minimum epochs to spend on each stage
            max_classes_per_stage: Maximum classes to add per stage
            initial_classes: Number of head classes to start with (auto if None)
            reverse: If True, start with tail classes instead of head classes
        """
        # Basic setup
        self.indices = list(range(len(dataset))) if indices is None else indices
        self.num_samples = len(self.indices) if num_samples is None else num_samples
        self.dataset = dataset
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs
        self.n_k = n_k
        self.n_g = n_g

        
        # Get all unique classes and sort by frequency
        unique_classes = np.unique(dataset.targets).astype(int).tolist()
        class_counts = {}
        for cls in unique_classes:
            class_counts[cls] = int(np.sum(np.array(dataset.targets) == cls))
        
        # Sort classes by sample count (descending) - head classes first
        all_classes_by_freq = sorted(unique_classes, key=lambda x: class_counts[x], reverse=True)
        
        # Apply reverse ordering if requested
        self.reverse = reverse
        if reverse:
            self.all_classes = list(reversed(all_classes_by_freq))
            print(f"Adaptive progressive grouping sampler using reverse order (tail to head): {self.all_classes[:5]}... (showing first 5)")
        else:
            self.all_classes = all_classes_by_freq
            print(f"Adaptive progressive grouping sampler using normal order (head to tail): {self.all_classes[:5]}... (showing first 5)")
        self.total_classes = len(self.all_classes)
        self.class_counts = class_counts
        
        print(f"Classes sorted by frequency: {self.all_classes}")
        print(f"Class counts: {[class_counts[c] for c in self.all_classes]}")
        
        # Categorize classes by frequency groups
        self._categorize_classes_by_frequency()
        
        # Auto-determine initial classes if not specified
        if initial_classes is None:
            self.initial_classes = max(1, min(self.n_k, len(self.head_classes)))
        else:
            self.initial_classes = initial_classes
        
        # Generate adaptive progression plan
        self._generate_adaptive_plan()
        
        # Create milestones list from adaptive stages for compatibility with STCH
        self.milestones = [stage['start_epoch'] for stage in self.adaptive_stages if stage['start_epoch'] > 0]
        print(f"AdaptiveProgressiveGrouping milestones: {self.milestones}")
        
        # Build class to indices mapping
        self.class_to_indices = {}
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(idx)
        
        # Sampling parameters
        self.beta_max = 0.9999
        self.beta_min = 1e-5
        
        # Initialize progression tracking for grouping strategy
        self.class_groups = []  # List of groups: [{0,1,2}, {3,4,5}, ...]
        self.current_new_classes = []
        
        self._update_class_progression()
        self._update_weights()
    
    def _categorize_classes_by_frequency(self):
        """Categorize classes into head, medium, tail based on dataset pattern analysis"""
        counts = [self.class_counts[cls] for cls in self.all_classes]
        counts_array = np.array(counts)
        
        # Calculate cumulative counts (classes are already sorted by frequency in descending order)
        cumulative_counts = np.cumsum(counts_array)
        total_samples = cumulative_counts[-1]
        
        # Detect natural breakpoints in the cumulative distribution
        head_threshold, medium_threshold = self._detect_natural_breakpoints(cumulative_counts)
        
        self.head_classes = []
        self.medium_classes = []
        self.tail_classes = []
        
        for i, cls in enumerate(self.all_classes):
            cumulative_count = cumulative_counts[i]
            if cumulative_count <= head_threshold:
                self.head_classes.append(cls)
            elif cumulative_count <= medium_threshold:
                self.medium_classes.append(cls)
            else:
                self.tail_classes.append(cls)
        
        print(f"Class categorization based on dataset pattern analysis:")
        print(f"  Total samples: {int(total_samples)}")
        print(f"  Head threshold: {int(head_threshold)}")
        print(f"  Medium threshold: {int(medium_threshold)}")
        print(f"  Cumulative counts: {[int(x) for x in cumulative_counts.tolist()]}")
        print(f"  Head classes ({len(self.head_classes)}): {self.head_classes}")
        print(f"  Medium classes ({len(self.medium_classes)}): {self.medium_classes}")
        print(f"  Tail classes ({len(self.tail_classes)}): {self.tail_classes}")
        print(f"  Head samples: {sum(self.class_counts[cls] for cls in self.head_classes)}")
        print(f"  Medium samples: {sum(self.class_counts[cls] for cls in self.medium_classes)}")
        print(f"  Tail samples: {sum(self.class_counts[cls] for cls in self.tail_classes)}")
        print(f"  Head cumulative counts: {[int(cumulative_counts[i]) for i in range(len(self.head_classes))]}")
        print(f"  Medium cumulative counts: {[int(cumulative_counts[i]) for i in range(len(self.head_classes), len(self.head_classes) + len(self.medium_classes))]}")
        print(f"  Tail cumulative counts: {[int(cumulative_counts[i]) for i in range(len(self.head_classes) + len(self.medium_classes), len(cumulative_counts))]}")
    
    def _detect_natural_breakpoints(self, cumulative_counts):
        """Detect natural breakpoints in cumulative distribution using gradient analysis"""
        # Calculate first and second derivatives to find inflection points
        first_derivative = np.gradient(cumulative_counts)
        second_derivative = np.gradient(first_derivative)
        
        # Normalize to make the analysis scale-invariant
        normalized_cumulative = cumulative_counts / cumulative_counts[-1]
        
        # Find points where the growth rate changes significantly
        # Look for regions where the curve transitions from steep to gradual growth
        
        # Method 1: Use the "elbow" method - find points of maximum curvature
        # Calculate curvature at each point
        curvature = np.abs(second_derivative) / (1 + first_derivative**2)**1.5
        
        # Method 2: Analyze growth rate changes
        # Find where growth rate drops significantly
        growth_rates = np.diff(cumulative_counts)
        growth_rate_changes = np.diff(growth_rates)
        
        # Method 3: Long-tail distribution analysis
        # For long-tail distributions, focus on major structural transitions
        total_classes = len(cumulative_counts)
        
        # Extract individual class counts for analysis
        class_counts_array = np.array([cumulative_counts[i] - (cumulative_counts[i-1] if i > 0 else 0) 
                                     for i in range(len(cumulative_counts))])
        
        # Find the two most significant transitions in the distribution
        head_class_idx, medium_class_idx = self._find_longtail_transitions(class_counts_array, total_classes)
        
        # Refine breakpoints by looking for local minima in growth rate around candidates
        # This ensures we break at natural gaps rather than arbitrary positions
        
        def find_local_minimum_around(center_idx, window=3):
            """Find local minimum in growth rate around center_idx"""
            start = max(1, center_idx - window)
            end = min(len(growth_rates) - 1, center_idx + window)
            local_rates = growth_rates[start:end]
            if len(local_rates) == 0:
                return center_idx
            local_min_idx = np.argmin(local_rates)
            return start + local_min_idx
        
        # Refine head breakpoint
        refined_head_idx = find_local_minimum_around(head_class_idx)
        head_threshold = cumulative_counts[refined_head_idx]
        
        # Refine medium breakpoint  
        refined_medium_idx = find_local_minimum_around(medium_class_idx)
        medium_threshold = cumulative_counts[refined_medium_idx]
        
        print(f"  Breakpoint analysis:")
        print(f"    Total classes: {total_classes}")
        print(f"    Selected head breakpoint: class {head_class_idx}")
        print(f"    Selected medium breakpoint: class {medium_class_idx}")
        print(f"    Refined head breakpoint: class {refined_head_idx} (cumulative: {head_threshold})")
        print(f"    Refined medium breakpoint: class {refined_medium_idx} (cumulative: {medium_threshold})")
        
        return head_threshold, medium_threshold
    
    def _find_longtail_transitions(self, class_counts, total_classes):
        """Find transitions to create balanced sample partitions using cumulative sum analysis"""
        
        # Key insight: Instead of equal class counts, we want equal SAMPLE counts
        # This ensures balanced training across head, medium, and tail groups
        
        # Calculate cumulative sample counts
        cumulative_samples = np.cumsum(class_counts)
        total_samples = cumulative_samples[-1]
        
        # Target: divide samples into roughly equal thirds
        target_head = total_samples // 3
        target_medium = 2 * total_samples // 3
        
        # Find closest matches
        head_idx = np.argmin(np.abs(cumulative_samples - target_head))
        medium_idx = np.argmin(np.abs(cumulative_samples - target_medium))
        
        # Ensure proper ordering
        if head_idx >= medium_idx:
            # Adjust to ensure head < medium
            head_idx = max(0, medium_idx - 1)
        
        return head_idx, medium_idx
    
    def _generate_adaptive_plan(self):
        """Generate adaptive progression plan based on class group sizes and epoch budget"""
        print(f"\n=== Generating Adaptive Progression Plan ===")
        print(f"Total epochs: {self.total_epochs}")
        print(f"Total classes: {self.total_classes}")
        
        # Allocate epochs proportionally to class group sizes
        total_classes = len(self.head_classes) + len(self.medium_classes) + len(self.tail_classes)
        
        remaining_epochs = self.total_epochs - 10  # Reserve 10 epochs for final training
        
        # Distribute epochs proportionally by group size
        head_epochs = max(self.min_epochs_per_stage, 
                         int(remaining_epochs * len(self.head_classes) / total_classes))
        medium_epochs = max(self.min_epochs_per_stage,
                           int(remaining_epochs * len(self.medium_classes) / total_classes))
        tail_epochs = max(self.min_epochs_per_stage,
                         int(remaining_epochs * len(self.tail_classes) / total_classes))
        
        print(f"Epoch allocation:")
        print(f"  Head classes: {head_epochs} epochs")
        print(f"  Medium classes: {medium_epochs} epochs")
        print(f"  Tail classes: {tail_epochs} epochs")
        
        # Generate stages to use all available epochs efficiently
        self.adaptive_stages = []
        current_epoch = 0
        
        # Calculate total epochs that should be used for progressive training
        total_progressive_epochs = head_epochs + medium_epochs + tail_epochs
        
        # Create stages for all classes
        remaining_classes = self.all_classes[:]
        epochs_used = 0
        
        while remaining_classes:
            # Determine classes for this stage
            classes_this_stage = min(len(remaining_classes), self.max_classes_per_stage)
            stage_classes = remaining_classes[:classes_this_stage]
            remaining_classes = remaining_classes[classes_this_stage:]
            
            # Calculate epochs for this stage based on class groups
            epochs_for_stage = self.min_epochs_per_stage
            
            # Assign epochs based on the class group that dominates this stage
            head_count = sum(1 for cls in stage_classes if cls in self.head_classes)
            medium_count = sum(1 for cls in stage_classes if cls in self.medium_classes)
            tail_count = sum(1 for cls in stage_classes if cls in self.tail_classes)
            
            if tail_count > 0:
                # Has tail classes - allocate proportional tail epochs
                epochs_for_stage = max(self.min_epochs_per_stage, 
                                     int(tail_epochs * tail_count / len(self.tail_classes)))
            elif medium_count > 0:
                # Has medium classes - allocate proportional medium epochs
                epochs_for_stage = max(self.min_epochs_per_stage,
                                     int(medium_epochs * medium_count / len(self.medium_classes)))
            else:
                # Only head classes - allocate proportional head epochs
                epochs_for_stage = max(self.min_epochs_per_stage,
                                     int(head_epochs * head_count / len(self.head_classes)))
            
            # Ensure we don't exceed total budget
            remaining_epochs = self.total_epochs - current_epoch
            epochs_for_stage = min(epochs_for_stage, remaining_epochs)
            
            # Ensure minimum epochs for the stage
            epochs_for_stage = max(epochs_for_stage, self.min_epochs_per_stage)
            
            # If this would exceed our budget, adjust to fit
            if current_epoch + epochs_for_stage > self.total_epochs:
                epochs_for_stage = self.total_epochs - current_epoch
                if epochs_for_stage <= 0:
                    # No more epochs left, but we still have classes
                    # This shouldn't happen with proper planning, but handle gracefully
                    break
            
            stage_type = 'initial' if current_epoch == 0 else 'progressive'
            
            self.adaptive_stages.append({
                'start_epoch': current_epoch,
                'end_epoch': current_epoch + epochs_for_stage,
                'classes': stage_classes,
                'stage_type': stage_type
            })
            
            current_epoch += epochs_for_stage
            epochs_used += epochs_for_stage
        
        # Add a final grouping stage only if we have remaining epochs
        # and all classes have been progressively introduced
        final_epochs = self.total_epochs - current_epoch
        if final_epochs > 0 and not remaining_classes and len(self.adaptive_stages) > 0:
            # Instead of consolidating all classes, maintain the group structure
            # This stage will use all the groups formed during progressive training
            self.adaptive_stages.append({
                'start_epoch': current_epoch,
                'end_epoch': self.total_epochs,
                'classes': [],  # Empty list means use all existing groups
                'stage_type': 'grouping'  # Changed from 'consolidation' to 'grouping'
            })
        
        print(f"\nGenerated {len(self.adaptive_stages)} stages:")
        for i, stage in enumerate(self.adaptive_stages):
            if stage['stage_type'] == 'grouping':
                print(f"  Stage {i}: Epochs {stage['start_epoch']}-{stage['end_epoch']} "
                      f"({stage['stage_type']}) - Maintains all groups separately")
            else:
                print(f"  Stage {i}: Epochs {stage['start_epoch']}-{stage['end_epoch']} "
                      f"({stage['stage_type']}) - Classes {stage['classes']}")
    
    def _get_current_stage(self):
        """Get current stage based on epoch"""
        for i, stage in enumerate(self.adaptive_stages):
            if stage['start_epoch'] <= self.current_epoch < stage['end_epoch']:
                return i, stage
        # If we're past all stages, return the last one
        return len(self.adaptive_stages) - 1, self.adaptive_stages[-1]
    
    def _update_class_progression(self):
        """Determine which classes are in which groups based on current epoch"""
        stage_idx, current_stage = self._get_current_stage()
        
        # Build class groups: each stage becomes a separate group
        self.class_groups = []
        for i in range(stage_idx):
            self.class_groups.append(self.adaptive_stages[i]['classes'])
        
        # Handle the final grouping stage differently
        if current_stage['stage_type'] == 'grouping':
            # In the final grouping stage, we don't add new classes
            # Instead, we maintain all the groups formed during progressive training
            self.current_new_classes = []
            print(f"Epoch {self.current_epoch}, Stage {stage_idx} ({current_stage['stage_type']}):")
            print(f"  Class groups: {self.class_groups}")
            print(f"  New classes (individual): {self.current_new_classes}")
            print(f"  Note: Final stage maintains all {len(self.class_groups)} groups separately")
        else:
            # Regular progressive stage: current stage classes are the new ones
            self.current_new_classes = current_stage['classes']
            print(f"Epoch {self.current_epoch}, Stage {stage_idx} ({current_stage['stage_type']}):")
            print(f"  Class groups: {self.class_groups}")
            print(f"  New classes (individual): {self.current_new_classes}")
        
        # Store for criterion access
        self.active_classes = []
        for group in self.class_groups:
            self.active_classes.extend(group)
        self.active_classes.extend(self.current_new_classes)
    
    def get_class_structure(self):
        """Return current class structure for the PGCWRM criterion"""
        return {
            'class_groups': self.class_groups,
            'current_new_classes': self.current_new_classes,
            'active_classes': self.active_classes
        }
    
    def _update_weights(self):
        """Update sampling weights based on active classes"""
        if not self.active_classes:
            return
        
        print(f"Active classes: {self.active_classes} ({len(self.active_classes)}/{self.total_classes})")
        
        # Calculate weights for active classes with adaptive balancing
        active_class_counts = []
        valid_active_classes = []  # Only classes that actually have indices
        self.active_indices = []
        
        for class_idx in self.active_classes:
            if class_idx in self.class_to_indices:
                class_indices = self.class_to_indices[class_idx]
                self.active_indices.extend(class_indices)
                active_class_counts.append(len(class_indices))
                valid_active_classes.append(class_idx)
        
        if not active_class_counts:
            return
        
        active_class_counts = np.array(active_class_counts)
        
        max_count = active_class_counts.max()
        min_count = active_class_counts.min()
        imbalance_ratio = max_count / min_count
        
        # Use a sigmoid-like function to map imbalance ratio to beta
        # High imbalance ratio -> lower beta (stronger balancing)
        # Low imbalance ratio -> higher beta (weaker balancing)
        log_ratio = np.log(imbalance_ratio + 1e-10)  # Avoid log(0)
        normalized_ratio = 1 / (1 + np.exp(-log_ratio))  # Sigmoid-like scaling
        beta = self.beta_max - (self.beta_max - self.beta_min) * normalized_ratio
        # Compute inverse frequencies and apply logarithmic scaling
        inverse_freq = 1.0 / active_class_counts
        per_cls_weights = np.log1p(inverse_freq / inverse_freq.min() * beta)
        
        # Create mapping from class index to weight
        class_weight_map = {}
        for i, class_idx in enumerate(valid_active_classes):
            class_weight_map[class_idx] = per_cls_weights[i]
        
        # Assign weights to samples
        weights = []
        sample_indices = []
        
        for idx in self.active_indices:
            label = self._get_label(self.dataset, idx)
            weights.append(class_weight_map[label])
            sample_indices.append(idx)
        
        self.sample_indices = sample_indices
        self.weights = torch.DoubleTensor(weights)
        
        print(f"Class counts: {[self.class_counts[c] for c in self.active_classes]}")
        print(f"Per-class weights: {per_cls_weights}")
        print(f"Total active samples: {len(self.active_indices)}")
    
    def set_epoch(self, epoch):
        """Update the current epoch and recalculate class progression and weights"""
        self.current_epoch = epoch
        self._update_class_progression()
        self._update_weights()
    
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
    
    def __iter__(self):
        if not hasattr(self, 'sample_indices') or not self.sample_indices:
            return iter([])
        
        # Sample from active indices with replacement
        num_samples_to_draw = min(self.num_samples, len(self.sample_indices))
        sampled_positions = torch.multinomial(
            self.weights, 
            num_samples_to_draw, 
            replacement=True
        ).tolist()
        
        # Map positions back to actual dataset indices
        sampled_indices = [self.sample_indices[pos] for pos in sampled_positions]
        return iter(sampled_indices)
    
    def __len__(self):
        if not hasattr(self, 'active_indices'):
            return 0
        return min(self.num_samples, len(self.active_indices))


class AdaptiveProgressiveSimilarityGroupingClassSampler(torch.utils.data.sampler.Sampler):
    """
    Adaptive Progressive Similarity Grouping Class Sampler.
    
    This sampler implements gradient similarity-based class grouping where:
    1. Classes are grouped based on gradient similarity rather than frequency
    2. Gradient similarity is computed using cosine similarity of class-specific gradients
    3. Spectral clustering is used to form optimal class groups
    4. Progressive training maintains separate groups for better learning
    
    Key advantages over frequency-based grouping:
    - Reduces gradient conflicts between dissimilar classes
    - Prevents catastrophic forgetting by grouping similar classes
    - Optimizes learning efficiency through gradient alignment
    
    Args:
        reverse (bool): If True, start with tail classes instead of head classes.
                       This reverses the progressive order from tail to head classes.
    """
    
    def __init__(self, dataset, indices=None, num_samples=None, current_epoch=0,
                 total_epochs=200, n_k=2, n_g=2, reverse=False):
        """
        Args:
            dataset: Training dataset
            indices: Dataset indices to consider
            num_samples: Number of samples per epoch
            current_epoch: Current epoch number
            total_epochs: Total training epochs available
            n_k: Minimum epochs to spend on each stage
            n_g: Maximum classes to add per stage
            initial_classes: Number of head classes to start with (auto if None)
            reverse: If True, start with tail classes instead of head classes
            n_g: Number of groups for spectral clustering (auto if None)
            gradient_computation_epochs: Number of epochs to compute gradients for similarity
            model: Model for gradient computation (required for similarity computation)
            criterion: Loss criterion for gradient computation
            optimizer: Optimizer for gradient computation
            dataloader: Data loader for gradient computation
        """
        # Basic setup
        self.indices = list(range(len(dataset))) if indices is None else indices
        self.num_samples = len(self.indices) if num_samples is None else num_samples
        self.dataset = dataset
        self.current_epoch = current_epoch
        self.total_epochs = total_epochs
        self.n_k = n_k
        self.n_g = n_g
        # Get all unique classes
        unique_classes = np.unique(dataset.targets).astype(int).tolist()
        class_counts = {}
        for cls in unique_classes:
            class_counts[cls] = int(np.sum(np.array(dataset.targets) == cls))
        
        self.all_classes = unique_classes
        self.total_classes = len(self.all_classes)
        self.class_counts = class_counts
        
        print(f"AdaptiveProgressiveSimilarityGroupingClassSampler initialized:")
        print(f"  Total classes: {self.total_classes}")
        print(f"  Class counts: {[class_counts[c] for c in self.all_classes]}")
        
        # Apply reverse ordering if requested
        self.reverse = reverse
        if reverse:
            self.all_classes = list(reversed(self.all_classes))
            print(f"  Using reverse order (tail to head): {self.all_classes[:5]}... (showing first 5)")
        else:
            print(f"  Using normal order (head to tail): {self.all_classes[:5]}... (showing first 5)")
        
        # Build class to indices mapping
        self.class_to_indices = {}
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(idx)
        
        # Sampling parameters
        self.beta_max = 0.9999
        self.beta_min = 1e-5
        
        # Initialize progression tracking for grouping strategy
        self.class_groups = []  # List of groups: [{0,1,2}, {3,4,5}, ...]
        self.current_new_classes = []
        self.previous_classes = []
        self.similarity_groups = None  # Will be computed when needed
        
        # self.step = total_epochs // ((self.total_classes // self.n_g))
        # print(f"  Step: {self.step}")
        # self.milestones = np.linspace(1, total_epochs-60, (self.total_classes // self.n_k) + 1, dtype=int)
        # exp_space = np.geomspace(1, np.exp(1), (self.total_classes // self.n_k) + 1) - 1
        # exp_space /= exp_space[-1]
        # exp_space = exp_space[::-1]
        # miles = 1 + exp_space * (total_epochs-60)
        # self.milestones = np.round(miles).astype(int)
        # self.milestones = [1, 2, 5, 6, 7, 8]
        self.milestones = [1, 50, 90, 120, 150]
        print(f"  Progression milestones: {self.milestones}")
        
        self.active_classes = self.all_classes[:self.n_k]
        self._update_weights()
        

    def cluster_classes(self, n_classes, n_groups, model=None, optimizer=None, criterion=None, dataloader=None):
        """
        Cluster a specific set of classes using gradient similarity.
        
        Args:
            n_classes: Number of classes to cluster
            n_groups: Number of groups to cluster
            
        Returns:
            List of groups, where each group is a list of class indices
        """
        """
        Compute class groups based on gradient similarity.
        
        This method implements the gradient similarity computation and clustering
        as described in the user's example.
        """
        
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
                logits = model(cls_inputs, use_fc=True)
                
                # Get classified data by label
                param_dict = {'outputs': logits, 'targets': targets, 'n_classes': n_classes}
                label_lib, label_dict, label_count, outputs_classified_by_label, targets_classified_by_label = self._get_classified_data(param_dict)
                
                # Compute loss for each class
                loss_list = []
                for i, output_each_class in enumerate(outputs_classified_by_label):
                    temp_loss = criterion(outputs_classified_by_label[i], targets_classified_by_label[i])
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
        try:
            spectral_clustering = SpectralClustering(
                n_clusters=n_groups, 
                affinity='precomputed',
                assign_labels='cluster_qr',
                random_state=42
            )
            partition_results = spectral_clustering.fit_predict(affinity_matrix)
        except Exception as e:
            print(f"Warning: Spectral clustering failed ({e}). Using fallback grouping.")
            return self._fallback_frequency_grouping()
        
        # Organize classes into groups
        new_groups = [[] for _ in range(n_groups)]
        for idx, group_idx in enumerate(partition_results):
            new_groups[group_idx].append(idx)
        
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
    

    def _update_class_progression(self, current_epoch, model=None, optimizer=None, criterion=None, dataloader=None):
        """Determine which classes are in which groups based on current epoch"""
        print(f"  Current epoch: {current_epoch}")
        current_stage = 'skip'
        for i in range(len(self.milestones)):
            if current_epoch == self.milestones[i]:
                if current_epoch == 1:
                    current_stage = 'initial'
                # elif current_epoch == self.milestones[-1]:
                #     current_stage = 'consolidation'
                elif current_epoch == self.milestones[i]:
                    current_stage = 'progressive'
                break
        print(f"  Current stage: {current_stage}")
        if current_stage == 'initial':
            # Initial stage: each class is a separate group
            self.class_groups = []
            self.current_new_classes = self.all_classes[:self.n_k]
            
            print(f"  Initial stage: {self.n_k} classes as separate groups")
            print(f"  New classes (individual): {self.current_new_classes}")
            
        elif current_stage == 'progressive':
            # Progressive stage: add new classes and potentially cluster previous ones
            active_classes_size = len(self.active_classes)
            new_classes = self.all_classes[active_classes_size:active_classes_size + self.n_k]
            previous_classes = self.all_classes[:active_classes_size]
            
            if len(previous_classes) > 0:
                # Need to cluster previous classes
                print(f"  Clustering {len(previous_classes)} previous classes into {self.n_g} groups")
                
                # Compute similarity groups for previous classes
                # n_classes_to_cluster = len(previous_classes)
                n_classes_to_cluster = len(previous_classes)
                self.class_groups = self.cluster_classes(n_classes=n_classes_to_cluster, n_groups=self.n_g, model=model, optimizer=optimizer, criterion=criterion, dataloader=dataloader)

            self.class_groups.append(new_classes)
            
            # New classes are always separate
            # self.current_new_classes = new_classes
            self.current_new_classes = []
            self.previous_classes = previous_classes + new_classes

            self.active_classes = []
            for group in self.class_groups:
                self.active_classes.extend(group)
            self.active_classes.extend(self.current_new_classes)
            
            print(f"  Grouping classes {self.previous_classes} grouped into: {self.class_groups}")
            print(f"  New classes (individual): {self.current_new_classes}")
            
        # elif current_stage == 'consolidation':
        #     # Final stage: cluster all classes
        #     print(f"  Final consolidation: clustering all {len(self.all_classes)} classes into {self.n_g + self.n_k} groups")
            
        #     self.class_groups = self.cluster_classes(n_classes=self.total_classes, n_groups=self.n_g + self.n_k, model=model, optimizer=optimizer, criterion=criterion, dataloader=dataloader)
        #     self.current_new_classes = []
        #     self.previous_classes = self.all_classes

        #     self.active_classes = []
        #     for group in self.class_groups:
        #         self.active_classes.extend(group)
        #     self.active_classes.extend(self.current_new_classes)
            
        #     print(f"  All classes {self.all_classes} grouped into: {self.class_groups}")
        
        else:
            pass
        
        print(f"  Total active classes: {self.active_classes}")
        print(f"  Total groups: {self.n_g}")
        print(f"  Previous classes: {self.previous_classes}")
        print(f"  Previous classes Groups: {self.class_groups}")
        print(f"  Individual new classes: {len(self.current_new_classes)}")
    
    def get_class_structure(self):
        """Return current class structure for the PGCWRM criterion"""
        return {
            'class_groups': self.class_groups,
            'class_individual': self.current_new_classes,
            'active_classes': self.active_classes
        }
    
    def _update_weights(self):
        """Update sampling weights based on active classes"""
        if not self.active_classes:
            return
        
        print(f"Active classes: {self.active_classes} ({len(self.active_classes)}/{self.total_classes})")
        
        # Calculate weights for active classes with adaptive balancing
        active_class_counts = []
        valid_active_classes = []  # Only classes that actually have indices
        self.active_indices = []
        
        for class_idx in self.active_classes:
            if class_idx in self.class_to_indices:
                class_indices = self.class_to_indices[class_idx]
                self.active_indices.extend(class_indices)
                active_class_counts.append(len(class_indices))
                valid_active_classes.append(class_idx)
        
        if not active_class_counts:
            return
        
        active_class_counts = np.array(active_class_counts)
        
        max_count = active_class_counts.max()
        min_count = active_class_counts.min()
        imbalance_ratio = max_count / min_count
        
        # Use a sigmoid-like function to map imbalance ratio to beta
        # High imbalance ratio -> lower beta (stronger balancing)
        # Low imbalance ratio -> higher beta (weaker balancing)
        log_ratio = np.log(imbalance_ratio + 1e-10)  # Avoid log(0)
        normalized_ratio = 1 / (1 + np.exp(-log_ratio))  # Sigmoid-like scaling
        beta = self.beta_max - (self.beta_max - self.beta_min) * normalized_ratio
        # Compute inverse frequencies and apply logarithmic scaling
        inverse_freq = 1.0 / active_class_counts
        per_cls_weights = np.log1p(inverse_freq / inverse_freq.min() * beta)
        
        # Create mapping from class index to weight
        class_weight_map = {}
        for i, class_idx in enumerate(valid_active_classes):
            class_weight_map[class_idx] = per_cls_weights[i]
        
        # Assign weights to samples
        weights = []
        sample_indices = []
        
        for idx in self.active_indices:
            label = self._get_label(self.dataset, idx)
            weights.append(class_weight_map[label])
            sample_indices.append(idx)
        
        self.sample_indices = sample_indices
        self.weights = torch.DoubleTensor(weights)
        
        print(f"Class counts: {[self.class_counts[c] for c in self.active_classes]}")
        print(f"Per-class weights: {per_cls_weights}")
        print(f"Total active samples: {len(self.active_indices)}")
    
    def update(self, epoch, model=None, optimizer=None, criterion=None, dataloader=None):
        """Update the current epoch and recalculate class progression and weights"""
        self.current_epoch = epoch
        self._update_class_progression(current_epoch=epoch, model=model, optimizer=optimizer, criterion=criterion, dataloader=dataloader)
        self._update_weights()
    
    def _get_label(self, dataset, idx):
        return dataset.targets[idx]
    
    def __iter__(self):
        if not hasattr(self, 'sample_indices') or not self.sample_indices:
            return iter([])
        
        # Sample from active indices with replacement
        num_samples_to_draw = min(self.num_samples, len(self.sample_indices))
        sampled_positions = torch.multinomial(
            self.weights, 
            num_samples_to_draw, 
            replacement=True
        ).tolist()
        
        # Map positions back to actual dataset indices
        sampled_indices = [self.sample_indices[pos] for pos in sampled_positions]
        return iter(sampled_indices)
    
    def __len__(self):
        if not hasattr(self, 'active_indices'):
            return 0
        return min(self.num_samples, len(self.active_indices))


def get_sampler(sampler_name):
    if sampler_name == 'ib':
        return ClassAwareSampler
    elif sampler_name == 'cb':
        return BalancedDatasetSampler
    elif sampler_name == 'en':
        return EffectNumSampler
    elif sampler_name == 'cben':
        return CBEffectNumSampler
    elif sampler_name == 'cbc':
        return CBConditionalSampler
    elif sampler_name == 'prog':
        return ProgressiveClassSampler
    elif sampler_name == 'adaprog':
        return AdaptiveProgressiveClassSampler
    elif sampler_name == 'adaproggrouping':
        return AdaptiveProgressiveGroupingClassSampler
    elif sampler_name == 'adaprogsimgrouping':
        return AdaptiveProgressiveSimilarityGroupingClassSampler
    else:
        raise ValueError(f'Unsupported sampler: {sampler_name}')