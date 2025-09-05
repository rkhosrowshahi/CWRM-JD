import numpy as np
import torch
from sklearn.cluster import SpectralClustering
import copy

class ProgressiveClassAddition:
    def __init__(self, dataset: torch.utils.data.Dataset, num_classes: int, milestones: str = None, n_groups: int = 4, n_k: int = 3):
        self.dataset = dataset
        self.num_classes = num_classes
        if milestones is None:
            milestones = [50, 100, 150]
            n_k = num_classes // 3
        else:
            milestones = [int(x) for x in milestones.split(',')]
        self.milestones = milestones
        self.current_epoch = 1
        self.current_dataset = []
        
        # if num_samples is not provided, draw `len(indices)` samples in each iteration
        self.num_samples = len(dataset)
        # Get all indices
        self.indices = np.arange(len(dataset))
        # Get all unique classes and sort them
        self.all_classes = np.unique(dataset.targets).astype(int).tolist()
        self.total_classes = len(self.all_classes)
        # Build class to indices mapping
        self.class_to_indices = {}
        for idx in self.indices:
            label = self._get_label(dataset, idx)
            if label not in self.class_to_indices:
                self.class_to_indices[label] = []
            self.class_to_indices[label].append(idx)

        # self.n_groups = (self.total_classes // len(self.milestones)) + 1
        self.n_groups = n_groups # number of expected groups as number of objectives
        self.n_k = n_k # number of classes to be added in each interval
        # self.current_classes = self.all_classes[:self.n_k]
        # Get indices for current classes
        # current_indices = []
        # for class_label in self.current_classes:
        #     if class_label in self.class_to_indices:
        #         current_indices.extend(self.class_to_indices[class_label])
        # self.current_indices = current_indices
        # # Create a subset dataset using torch.utils.data.Subset
        # self.current_dataset = torch.utils.data.Subset(self.dataset, self.current_indices)
        self.current_classes = []
        self.current_groups = []
        self._add_class_to_dataset(index=0)
        self.should_update = False


    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def get_dataset(self, epoch):
        self.current_epoch = epoch
        if self.current_epoch in self.milestones:
            self._add_class_to_dataset(index=self.milestones.index(self.current_epoch) + 1)
            self.should_update = True
        return self.current_dataset

    def _get_label(self, dataset, idx):
        """Get label for a given index from the dataset."""
        if hasattr(dataset, 'targets'):
            return dataset.targets[idx]
        elif hasattr(dataset, 'labels'):
            return dataset.labels[idx]
        else:
            # Fallback: get the label by indexing the dataset
            _, label = dataset[idx]
            return label

    def _add_class_to_dataset(self, index):
        """Add more classes to the current dataset."""
        # Add more groups of classes
        begin_index = index * self.n_k
        end_index = (index + 1) * self.n_k
        end_index = min(end_index, self.total_classes)
        new_class_indices = self.all_classes[begin_index:end_index]
        self.current_classes.extend(new_class_indices)        
        # Update current indices and dataset
        current_indices = []
        for class_label in self.current_classes:
            if class_label in self.class_to_indices:
                current_indices.extend(self.class_to_indices[class_label])
        self.current_indices = current_indices
        self.current_dataset = torch.utils.data.Subset(self.dataset, self.current_indices)
        
        print(f"Epoch {self.current_epoch}: Added classes, now using {len(self.current_classes)} classes out of {self.total_classes}")

    def _cluster_class_to_groups(self, model=None, optimizer=None, criterion=None, dataloader=None):
        """
        Cluster a specific set of classes using gradient similarity.
        
        Args:
            n_classes: Number of classes to cluster
            n_groups: Number of groups to cluster
            model: Model to use for gradient similarity
            optimizer: Optimizer to use for gradient similarity
            criterion: Criterion to use for gradient similarity
            dataloader: Dataloader to use for gradient similarity
        Returns:
            List of groups, where each group is a list of class indices
        """
        
        
        print(f"\n=== Computing Gradient Similarity Groups ===")
        
        model.eval()
        
        # Initialize gradient storage
        n_classes = len(self.current_classes)
        n_groups = self.n_groups
        if n_groups > n_classes:
            n_groups = n_classes
            groups = [[i] for i in range(n_groups)]
            self.current_groups = groups
            return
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
        
        # Organize classes into groups
        groups = [[] for _ in range(n_groups)]
        for idx, group_idx in enumerate(partition_results):
            groups[group_idx].append(idx)
        
        self.current_groups = groups
    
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


