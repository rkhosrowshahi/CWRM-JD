import numpy as np
import random

import torch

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
        self.class_sizes = np.bincount(class_indices)
        self.class_log_sizes = np.log(self.class_sizes + 1)
        per_cls_weights = 1.0 / self.class_log_sizes
        print(f'per-class weights: {per_cls_weights}')
        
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

# class ProgressiveClassSampler(torch.utils.data.sampler.Sampler):
#     """
#     A sampler that progressively introduces classes during training:
#     - Epochs 0-99: Use classes [0, M/3]
#     - Epochs 100-199: Use classes [0, 2M/3] 
#     - Epochs 200+: Use all classes [0, M]
#     """
#     def __init__(self, dataset, indices=None, num_samples=None, current_epoch=0, milestones=[50, 100]):
#         # if indices is not provided, all elements in the dataset will be considered
#         self.indices = list(range(len(dataset))) if indices is None else indices
        
#         # if num_samples is not provided, draw `len(indices)` samples in each iteration
#         self.num_samples = len(self.indices) if num_samples is None else num_samples
        
#         # Get all unique classes and sort them
#         self.all_classes = sorted(np.unique(dataset.targets).astype(int))
#         self.total_classes = len(self.all_classes)
#         self.dataset = dataset
#         self.current_epoch = current_epoch
#         self.milestones = milestones
#         # Build class to indices mapping
#         self.class_to_indices = {}
#         for idx in self.indices:
#             label = self._get_label(dataset, idx)
#             if label not in self.class_to_indices:
#                 self.class_to_indices[label] = []
#             self.class_to_indices[label].append(idx)

#         self.beta = 1.0
#         self.beta_max = 0.9999
#         self.beta_min = 1e-5
        
#         # Count samples per class
#         self.class_counts = {}
#         for class_idx in self.all_classes:
#             self.class_counts[class_idx] = len(self.class_to_indices.get(class_idx, []))

#         # # Use np.linspace to partition the number of classes into 2 thresholds (3 segments)
#         # self.class_thresholds = [int(x) for x in np.linspace(0, self.total_classes-1, 3)[1:]]
#         # # Use exponential spacing for class thresholds
#         # # For 3 stages, thresholds at exp(linspace(0, log(N), 3)), rounded and clipped
#         # exp_thresholds = np.exp(np.linspace(0, np.log(self.total_classes), 3))[1:]
#         # self.class_thresholds = [int(np.clip(np.round(x), 1, self.total_classes)) for x in exp_thresholds]
#         self.class_thresholds = [self.total_classes // 3, (2 * self.total_classes // 3)] # 3 stage partition (few, medium, many) between 0 and total_classes with equal intervals and not adaptive based on class counts
#         print(f'Sampler class partition stages: {self.class_thresholds}')

#         self._update_weights()
    
#     def set_epoch(self, epoch):
#         """Update the current epoch and recalculate weights"""
#         self.current_epoch = epoch
#         self._update_weights()

#     def _get_active_classes(self):
#         """Determine which classes should be active based on current epoch"""
#         # Use binary search approach with precomputed phase indices
#         phase_idx = sum(self.current_epoch >= milestone for milestone in self.milestones)
        
#         if phase_idx >= len(self.class_thresholds):
#             # Phase 3: Use all classes
#             return self.all_classes
        
#         # Phase 1 or 2: Use subset of classes
#         num_active = max(1, self.class_thresholds[phase_idx])
#         return self.all_classes[:num_active]
    
#     def _update_weights(self):
#         """Update sampling weights based on active classes"""
#         active_classes = self._get_active_classes()
        
#         print(f"Epoch {self.current_epoch}: Using classes {active_classes[0]} to {active_classes[-1]} "
#               f"({len(active_classes)}/{self.total_classes} classes)")
        
#         # Calculate weights only for active classes
#         active_class_counts = []
#         self.active_indices = []
        
#         for class_idx in active_classes:
#             if class_idx in self.class_to_indices:
#                 class_indices = self.class_to_indices[class_idx]
#                 self.active_indices.extend(class_indices)
#                 active_class_counts.append(len(class_indices))
        
#         # Calculate log weights for active classes
#         active_class_counts = np.array(active_class_counts)

#         per_cls_weights = 1.0 / active_class_counts
#         per_cls_weights = per_cls_weights / per_cls_weights.sum() * len(active_classes)
#         print(f'per_cls_weights with inverse frequency: {per_cls_weights}')
        
#         max_count = active_class_counts.max()
#         min_count = active_class_counts.min()
#         imbalance_ratio = max_count / min_count
        
#         # Use a sigmoid-like function to map imbalance ratio to beta
#         # High imbalance ratio -> lower beta (stronger balancing)
#         # Low imbalance ratio -> higher beta (weaker balancing)
#         log_ratio = np.log(imbalance_ratio + 1e-10)  # Avoid log(0)
#         normalized_ratio = 1 / (1 + np.exp(-log_ratio))  # Sigmoid-like scaling
#         beta = self.beta_max - (self.beta_max - self.beta_min) * normalized_ratio
#         # Compute inverse frequencies and apply logarithmic scaling
#         inverse_freq = 1.0 / active_class_counts
#         per_cls_weights = np.log1p(inverse_freq / inverse_freq.min() * beta)
#         # per_cls_weights = inverse_freq / inverse_freq.sum() * len(active_classes)
        
#         # Create mapping from class index to weight
#         class_weight_map = {}
#         for i, class_idx in enumerate(active_classes):
#             class_weight_map[class_idx] = per_cls_weights[i]
        
#         # Assign weights to samples
#         weights = []
#         sample_indices = []
        
#         for idx in self.active_indices:
#             label = self._get_label(self.dataset, idx)
#             weights.append(class_weight_map[label])
#             sample_indices.append(idx)
        
#         self.sample_indices = sample_indices
#         self.weights = torch.DoubleTensor(weights)
        
#         print(f"Active classes: {active_classes}")
#         print(f"Class counts: {[self.class_counts[c] for c in active_classes]}")
#         print(f"Per-class weights: {per_cls_weights}")
#         print(f"Total active samples: {len(self.active_indices)}")
    
#     def _get_label(self, dataset, idx):
#         return dataset.targets[idx]
    
#     def __iter__(self):
#         # Sample from active indices with replacement
#         num_samples_to_draw = min(self.num_samples, len(self.sample_indices))
#         sampled_positions = torch.multinomial(
#             self.weights, 
#             num_samples_to_draw, 
#             replacement=True
#         ).tolist()
        
#         # Map positions back to actual dataset indices
#         sampled_indices = [self.sample_indices[pos] for pos in sampled_positions]
#         return iter(sampled_indices)
    
#     def __len__(self):
#         return min(self.num_samples, len(self.active_indices))
    

class ProgressiveWeightedSampler(torch.utils.data.sampler.Sampler):
    """
    Weighted sampler that anneals from head-dominant to uniform over epochs.
    """
    def __init__(self, dataset, beta0=1.0, beta1=0.0, total_epochs=200, anneal_epochs=None):
        """
        dataset: dataset object
        beta0: initial exponent (head-dominant)
        beta1: final exponent (uniform sampling)
        total_epochs: total training epochs
        anneal_epochs: number of epochs over which to anneal beta
        """
        self.dataset = dataset
        self.labels = self.dataset.targets
        self.n_samples = len(self.labels)
        self.classes, self.class_counts = np.unique(self.labels, return_counts=True)
        self.num_classes = len(self.classes)
        self.beta0 = beta0
        self.beta1 = beta1
        self.total_epochs = total_epochs
        self.anneal_epochs = anneal_epochs or (total_epochs // (3/2))
        self.epoch = 0
        
        # Map label to index
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        
        # Precompute mask for each class
        self.class_masks = [np.where(self.labels == c)[0] for c in self.classes]
        
    def set_epoch(self, epoch):
        """Set the current epoch to update sampling probabilities."""
        self.epoch = epoch
        t = min(self.epoch, self.anneal_epochs)
        self.beta = self.beta0 + (self.beta1 - self.beta0) * t / self.anneal_epochs
        
        # Compute sampling probability per class
        class_probs = self.class_counts.astype(float) ** self.beta
        class_probs /= class_probs.sum()
        self.sample_probs = np.zeros(self.n_samples, dtype=np.float32)
        for i, c_mask in enumerate(self.class_masks):
            self.sample_probs[c_mask] = class_probs[i] / len(c_mask)
        
    def __iter__(self):
        indices = np.random.choice(
            self.n_samples, size=self.n_samples, replace=True, p=self.sample_probs
        )
        return iter(indices)
    
    def __len__(self):
        return self.n_samples


# class MilestoneSampler(torch.utils.data.sampler.Sampler):
#     """
#     PyTorch sampler with automatic head/medium/tail splitting and three milestones.
#     """
#     def __init__(self, dataset, total_epochs, milestones=[50, 150], 
#                  quantiles=(0.4, 0.7), replace=True):
#         """
#         dataset: dataset object
#         total_epochs: total training epochs
#         milestones: epoch to add classes
#         quantiles: fraction split for head/medium/tail (default: bottom 33%, middle 33%, top 33%)
#         replace: sample with replacement
#         """
#         self.labels = torch.tensor(dataset.targets)
#         self.n_samples = len(self.labels)
#         self.total_epochs = total_epochs
#         self.milestones = milestones
#         self.replace = replace
#         self.epoch = 0

#         print(f'MilestoneSampler milestones: {self.milestones}')

#         # Compute class frequencies
#         self.classes, self.counts = torch.unique(self.labels, return_counts=True)
#         print(f'classes: {self.classes}, counts: {self.counts}')
#         # Determine head/medium/tail based on quantiles
#         q_low, q_high = torch.quantile(self.counts.float(), torch.tensor(quantiles))
#         self.head_classes = self.classes[self.counts > q_high]
#         self.tail_classes = self.classes[self.counts <= q_low]
#         self.medium_classes = self.classes[
#             (self.counts > q_low) & (self.counts <= q_high)
#         ]
#         print(f'head_classes: {self.head_classes}, medium_classes: {self.medium_classes}, tail_classes: {self.tail_classes}')

#         # Precompute masks
#         self.head_mask = torch.isin(self.labels, self.head_classes)
#         self.medium_mask = torch.isin(self.labels, self.medium_classes)
#         self.tail_mask = torch.isin(self.labels, self.tail_classes)

#         # Start with head only
#         self.active_indices = self.head_mask.nonzero(as_tuple=False).squeeze()
#         self.probs = torch.ones(len(self.active_indices)) / len(self.active_indices)

#         self.active_classes = self.head_classes

#     def set_epoch(self, epoch):
#         self.epoch = epoch
#         # Determine which classes are active based on milestones
#         if self.epoch < self.milestones[0]:
#             self.active_classes = self.head_classes
#             active_mask = self.head_mask
#         elif self.epoch < self.milestones[1]:
#             self.active_classes = torch.cat([self.head_classes, self.medium_classes])
#             active_mask = self.head_mask | self.medium_mask
#         else:
#             self.active_classes = torch.cat([self.head_classes, self.medium_classes, self.tail_classes])
#             active_mask = self.head_mask | self.medium_mask | self.tail_mask

#         self.active_indices = active_mask.nonzero(as_tuple=False).squeeze()
#         self.probs = torch.ones(len(self.active_indices), dtype=torch.float32)
#         self.probs /= self.probs.sum()

#     def __iter__(self):
#         idx = torch.multinomial(self.probs, num_samples=len(self.active_indices),
#                                 replacement=self.replace)
#         return iter(self.active_indices[idx].tolist())

#     def __len__(self):
#         return len(self.active_indices)



class MilestoneSampler(torch.utils.data.sampler.Sampler):
    """
    PyTorch sampler with automatic head/medium/tail splitting and three milestones.
    """
    def __init__(self, dataset, total_epochs, milestones=[50, 100], 
                 quantiles=(0.4, 0.7), replace=True):
        """
        dataset: dataset object
        total_epochs: total training epochs
        milestones: epoch to add classes
        quantiles: fraction split for head/medium/tail (default: bottom 33%, middle 33%, top 33%)
        replace: sample with replacement
        """
        self.labels = torch.tensor(dataset.targets)
        self.n_samples = len(self.labels)
        self.num_classes = len(np.unique(self.labels))
        self.total_epochs = total_epochs
        self.milestones = milestones
        self.replace = replace
        self.epoch = 0

        print(f'MilestoneSampler milestones: {self.milestones}')

        # Compute class frequencies
        self.classes, self.counts = torch.unique(self.labels, return_counts=True)
        print(f'classes: {self.classes}, counts: {self.counts}')
        # Determine head/medium/tail based on quantiles
        q_low, q_high = torch.quantile(self.counts.float(), torch.tensor(quantiles))
        self.head_classes = self.classes[self.counts > q_high]
        self.tail_classes = self.classes[self.counts <= q_low]
        self.medium_classes = self.classes[
            (self.counts > q_low) & (self.counts <= q_high)
        ]
        print(f'head_classes: {self.head_classes}, medium_classes: {self.medium_classes}, tail_classes: {self.tail_classes}')

        # Precompute masks
        self.head_mask = torch.isin(self.labels, self.head_classes)
        self.medium_mask = torch.isin(self.labels, self.medium_classes)
        self.tail_mask = torch.isin(self.labels, self.tail_classes)

        # Start with head only
        self.active_mask = self.head_mask
        self.active_indices = self.active_mask.nonzero(as_tuple=False).squeeze()
        self.active_classes = self.head_classes
        self.state = 'head'

        self.beta_a = 0.9999
        self.beta_b = 1e-5

        # initialize with uniform weights
        # self.per_cls_weights = torch.ones(self.num_classes)[self.active_classes]
        # self.probs = self.per_cls_weights / self.per_cls_weights.sum()

        self.compute_weights = self.compute_weights_by_cben
        self.active_indices = self.active_mask.nonzero(as_tuple=False).squeeze()

        self.per_cls_weights = self.compute_weights(self.active_classes) # mask on active classes
        self.probs = self.per_cls_weights / self.per_cls_weights.sum()

        self.prev_classes = None

        # w = self.compute_weights_by_cben(np.arange(self.num_classes))
        # p = w / w.sum()
        # print(f'compute weights by cben: \n {w}, \n {p}')

        # w = self.compute_weights_by_inverse(np.arange(self.num_classes))
        # p = w / w.sum()
        # print(f'compute weights by inverse: \n {w}, \n {p}')

        # w = self.compute_weights_by_log_inverse(np.arange(self.num_classes))
        # p = w / w.sum()
        # print(f'compute weights by log inverse: \n {w}, \n {p}')

    # CIFAR10-LT-100: probs = tensor([0.0051, 0.0077, 0.0121, 0.0195, 0.0319, 0.0524, 0.0868, 0.1443, 0.2410, 0.3994])
    def compute_weights_by_cben(self, active_classes): 
        active_counts = self.counts[active_classes]
        delta = torch.log(active_counts.float())
        delta = delta.max()-delta
        delta = (delta - delta.min())/(delta.max() - delta.min())   
        beta = self.beta_a + self.beta_b*delta
                
        effective_num = 1.0 - torch.pow(beta, active_counts)
        per_cls_weights = (1.0 - beta) / effective_num # for balanced sampling with effective number of samples
        return per_cls_weights

    # CIFAR10-LT-100: probs = tensor([0.0208, 0.0312, 0.0448, 0.0617, 0.0814, 0.1033, 0.1267, 0.1513, 0.1767, 0.2021])
    def compute_weights_by_inverse(self, active_classes):
        beta = 0.5
        active_counts = self.counts[active_classes]
        inverse_freq = 1.0 / active_counts.float()
        per_cls_weights = torch.log1p(inverse_freq / inverse_freq.min() * beta)
        return per_cls_weights

    # CIFAR10-LT-100: probs = tensor([0.0687, 0.0731, 0.0781, 0.0838, 0.0904, 0.0982, 0.1074, 0.1185, 0.1324, 0.1495])
    def compute_weights_by_log_inverse(self, active_classes): # 
        beta = 0.5
        active_counts = self.counts[active_classes]
        log_freq = torch.log(active_counts.float())
        per_cls_weights = 1 / log_freq
        return per_cls_weights

    def set_epoch(self, epoch):
        self.epoch = epoch
        # Determine which classes are active based on milestones
        # if self.epoch < self.milestones[0]:
        #     self.active_classes = self.head_classes
        #     self.state = 'head'
        #     active_mask = self.head_mask
        if self.epoch == self.milestones[0]:
            self.prev_classes = self.active_classes.clone()
            self.active_classes = torch.cat([self.head_classes, self.medium_classes])
            self.state = 'medium'
            active_mask = self.head_mask | self.medium_mask
        elif self.epoch == self.milestones[1]:
            self.prev_classes = self.active_classes.clone()
            self.active_classes = torch.cat([self.head_classes, self.medium_classes, self.tail_classes])
            self.state = 'tail'
            active_mask = self.head_mask | self.medium_mask | self.tail_mask
        else:
            self.state = 'cont'
            # self.active_classes = self.active_classes
            # active_mask = self.active_mask

        if self.state != 'cont':
            self.active_mask = active_mask
            self.active_indices = active_mask.nonzero(as_tuple=False).squeeze()

            self.per_cls_weights = self.compute_weights(self.active_classes) # mask on active classes
            self.probs = self.per_cls_weights / self.per_cls_weights.sum()
            
        print(f'Sampling state: {self.state}')
        print(f'Active classes: {self.active_classes}')
        print(f'Per class probabilities: {self.probs}')


    def __iter__(self):
        weights = []
        for idx in self.active_indices:
            label = self.labels[idx]
            weights.append(self.probs[label])
        weights = torch.DoubleTensor(weights)
        num_samples_to_draw = min(self.n_samples, len(self.active_indices))
        sampled_positions = torch.multinomial(weights, num_samples=num_samples_to_draw,
                                replacement=self.replace).tolist()
        # Map positions back to actual dataset indices
        sampled_indices = [self.active_indices[pos] for pos in sampled_positions]
        return iter(sampled_indices)
        

    def __len__(self):
        return len(self.active_indices)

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
    elif sampler_name == 'pw': # progressive weighted sampler
        return ProgressiveWeightedSampler
    elif sampler_name == 'ms': # milestone sampler
        return MilestoneSampler
    else:
        return None