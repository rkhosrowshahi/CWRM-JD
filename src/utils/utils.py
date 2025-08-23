from collections import Counter
import os
import torch
import torch.nn as nn
import torch.optim as optim 
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
import numpy as np
from .autoaug import CIFAR10Policy, Cutout
from .lr_scheduler import WarmupMultiStepLR, WarmupCosineAnnealingLR
from ..models.resnet import resnet20, resnet32, resnet56


class BaseSnakeDataset(Dataset):
    """Base class for snake species classification datasets."""
    
    def __init__(self, data_dir: str, train: bool = True, transform=None):
        """
        Initialize the Snake Dataset.
        
        Args:
            data_dir: Directory containing the dataset
            train: Whether to load training or test split
            transform: Optional transform to be applied on a sample
        """
        self.data_dir = data_dir
        self.train = train
        self.transform = transform
        
        # Load the dataset - implemented by subclasses
        self.df, self.class_names, self.num_classes = self._load_data()
        
        # Split into train and test
        self._create_split()
    
    def _load_data(self):
        """Load and process the dataset. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _load_data method")
    
    def _load_local_data(self):
        """Load and process snake dataset from local directory structure."""
        try:
            # Check if dataset directory exists
            if not os.path.exists(self.data_dir):
                raise FileNotFoundError(f"Dataset directory not found: {self.data_dir}")
            
            # Check for train and test directories
            train_dir = os.path.join(self.data_dir, 'train')
            test_dir = os.path.join(self.data_dir, 'test')
            
            if not os.path.exists(train_dir) or not os.path.exists(test_dir):
                raise FileNotFoundError(f"Train or test directories not found in {self.data_dir}")
            
            # Collect all images and their labels from directory structure
            all_images = []
            class_names = []
            
            # Process both train and test directories to get all classes
            for split_dir in [train_dir, test_dir]:
                if os.path.exists(split_dir):
                    for class_dir in os.listdir(split_dir):
                        class_path = os.path.join(split_dir, class_dir)
                        if os.path.isdir(class_path):
                            if class_dir not in class_names:
                                class_names.append(class_dir)
                            
                            # Get all images in this class directory
                            for img_file in os.listdir(class_path):
                                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                    img_path = os.path.join(class_path, img_file)
                                    split_type = os.path.basename(split_dir)  # 'train' or 'test'
                                    all_images.append({
                                        'image_path': img_path,
                                        'class_name': class_dir,
                                        'split': split_type,
                                        'filename': img_file
                                    })
            
            # Sort class names for consistency
            class_names = sorted(class_names)
            num_classes = len(class_names)
            
            # Create label mapping
            class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
            
            # Create DataFrame from collected images
            df = pd.DataFrame(all_images)
            df['label'] = df['class_name'].map(class_to_idx)
            
            return df, class_names, num_classes
            
        except Exception as e:
            print(f"Error loading snake dataset: {e}")
            raise
    
    def _create_split(self):
        """Use the existing train/test split from the dataset."""
        if len(self.df) == 0:
            raise ValueError("No valid samples found in the dataset")
        
        # Use the existing train/test split from the dataset directory structure
        if self.train:
            self.data = self.df[self.df['split'] == 'train'].reset_index(drop=True)
        else:
            self.data = self.df[self.df['split'] == 'test'].reset_index(drop=True)
        
        print(f"{'Train' if self.train else 'Test'} split has {len(self.data)} samples")
        
        # Show class distribution
        if len(self.data) > 0:
            class_counts = self.data['class_name'].value_counts()
            print(f"Classes in {'train' if self.train else 'test'} split: {len(class_counts)}")
            if len(class_counts) <= 10:
                print(f"Class distribution: {dict(class_counts)}")
            else:
                print(f"Top 5 classes: {dict(class_counts.head())}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # Get image path and label
        image_path = self.data.iloc[idx]['image_path']
        label = self.data.iloc[idx]['label']
        
        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color=(0, 0, 0))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


class BaseLongTailDataset(Dataset):
    """Base class for creating long-tailed versions of standard datasets."""
    
    def __init__(self, base_dataset, imbalance_factor=10, num_classes=None):
        """
        Create a long-tailed version of the base dataset.
        
        Args:
            base_dataset: The original balanced dataset
            imbalance_factor: Factor controlling the imbalance (higher = more imbalanced)
            num_classes: Number of classes in the dataset
        """
        self.base_dataset = base_dataset
        self.imbalance_factor = imbalance_factor
        
        # Get all targets from the base dataset
        if hasattr(base_dataset, 'targets'):
            targets = np.array(base_dataset.targets)
        elif hasattr(base_dataset, 'labels'):
            targets = np.array(base_dataset.labels)
        else:
            # Fallback: iterate through dataset to get targets
            targets = []
            for _, target in base_dataset:
                targets.append(target)
            targets = np.array(targets)
        
        if num_classes is None:
            num_classes = len(np.unique(targets))
        
        self.num_classes = num_classes
        self.class_names = getattr(base_dataset, 'class_names', [f'class_{i}' for i in range(num_classes)])
        
        # Create long-tailed indices
        self.indices = self._create_imbalanced_indices(targets, num_classes, imbalance_factor)

        self.targets = targets[self.indices]
        
    def _create_imbalanced_indices(self, targets, num_classes, imbalance_factor):
        """
        Create indices for long-tailed distribution using exponential decay.
        
        Formula: N_j = N_max * (imbalance_factor)^(-j/(C-1))
        where j is the class index and C is the total number of classes.
        """
        # Group indices by class
        class_indices = {i: [] for i in range(num_classes)}
        for idx, target in enumerate(targets):
            class_indices[target].append(idx)
        
        # Calculate number of samples per class using exponential decay
        selected_indices = []
        samples_per_class = []
        
        for class_id in range(num_classes):
            available_samples = len(class_indices[class_id])
            
            # Calculate target number of samples for this class
            if num_classes == 1:
                ratio = 1.0
            else:
                ratio = (imbalance_factor) ** (-class_id / (num_classes - 1))
            
            # Find the maximum number of samples in any class
            max_samples = max(len(indices) for indices in class_indices.values())
            target_samples = int(max_samples * ratio)
            
            # Take minimum of target and available samples
            num_samples = min(target_samples, available_samples)
            samples_per_class.append(num_samples)
            
            # Randomly select samples from this class
            if num_samples > 0:
                selected_class_indices = np.random.choice(
                    class_indices[class_id], 
                    size=num_samples, 
                    replace=False
                )
                selected_indices.extend(selected_class_indices)
        
        print(f"Long-tailed dataset created with imbalance factor {imbalance_factor}")
        print(f"Samples per class: {samples_per_class}")
        print(f"Total samples: {len(selected_indices)} (original: {len(targets)})")
        
        return selected_indices
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        original_idx = self.indices[idx]
        return self.base_dataset[original_idx]


class CIFAR10LTDataset(BaseLongTailDataset):
    """CIFAR-10 Long-Tail dataset with configurable imbalance."""
    
    def __init__(self, root='./data', train=True, transform=None, imbalance_factor=10):
        """
        Initialize CIFAR-10-LT dataset.
        
        Args:
            root: Root directory for dataset
            train: Whether to use training or test set
            transform: Optional transform to be applied
            imbalance_factor: Factor controlling class imbalance (higher = more imbalanced)
        """
        # Load the original CIFAR-10 dataset
        base_dataset = torchvision.datasets.CIFAR10(
            root=root, train=train, download=True, transform=transform
        )
        
        # Store class names
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                           'dog', 'frog', 'horse', 'ship', 'truck']
        
        super().__init__(base_dataset, imbalance_factor, num_classes=10)


class CIFAR100LTDataset(BaseLongTailDataset):
    """CIFAR-100 Long-Tail dataset with configurable imbalance."""
    
    def __init__(self, root='./data', train=True, transform=None, imbalance_factor=10):
        """
        Initialize CIFAR-100-LT dataset.
        
        Args:
            root: Root directory for dataset
            train: Whether to use training or test set
            transform: Optional transform to be applied
            imbalance_factor: Factor controlling class imbalance (higher = more imbalanced)
        """
        # Load the original CIFAR-100 dataset
        base_dataset = torchvision.datasets.CIFAR100(
            root=root, train=train, download=True, transform=transform
        )
        
        # Store class names (CIFAR-100 doesn't have readable class names by default)
        self.class_names = [f'class_{i}' for i in range(100)]
        
        super().__init__(base_dataset, imbalance_factor, num_classes=100)


class Snake135Dataset(BaseSnakeDataset):
    """Custom dataset for snake species classification using Kaggle dataset."""
    
    def __init__(self, data_dir: str = './data', train: bool = True, transform=None):
        """
        Initialize the Snake135 Dataset.
        
        Args:
            data_dir: Directory to store the dataset
            train: Whether to load training or test split
            transform: Optional transform to be applied on a sample
        """
        super().__init__(data_dir, train, transform)
    
    def _load_data(self):
        """Load the dataset from Kaggle."""
        return self._load_kaggle_data()
    
    def _load_kaggle_data(self):
        """Load and process the snake dataset from Kaggle."""
        try:
            # Create data directory in project folder
            dataset_path = os.path.join(self.data_dir, 'snake')
            os.makedirs(dataset_path, exist_ok=True)
            
            # Download the dataset using kagglehub to project directory
            print("Downloading snake dataset from Kaggle...")
            # First download to cache, then copy to project directory
            cache_dataset_path = kagglehub.dataset_download("goelyash/165-different-snakes-species")
            print(f"Dataset downloaded to cache: {cache_dataset_path}")
            
            # Copy dataset to project directory if not already there
            import shutil
            if not os.path.exists(os.path.join(dataset_path, 'train')):
                print(f"Copying dataset to project directory: {dataset_path}")
                if os.path.exists(dataset_path):
                    shutil.rmtree(dataset_path)
                shutil.copytree(cache_dataset_path, dataset_path)
                print("Dataset copied successfully!")

            # This dataset has train and test directories with images organized by class
            # Let's scan the directories directly instead of using CSV
            train_dir = os.path.join(dataset_path, 'train')
            test_dir = os.path.join(dataset_path, 'test')
            
            if not os.path.exists(train_dir) or not os.path.exists(test_dir):
                raise FileNotFoundError(f"Train or test directories not found in {dataset_path}")
            
            # Collect all images and their labels from directory structure
            all_images = []
            class_names = []
            
            # Process both train and test directories to get all classes
            for split_dir in [train_dir, test_dir]:
                if os.path.exists(split_dir):
                    for class_dir in os.listdir(split_dir):
                        class_path = os.path.join(split_dir, class_dir)
                        if os.path.isdir(class_path):
                            if class_dir not in class_names:
                                class_names.append(class_dir)
                            
                            # Get all images in this class directory
                            for img_file in os.listdir(class_path):
                                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                    img_path = os.path.join(class_path, img_file)
                                    split_type = os.path.basename(split_dir)  # 'train' or 'test'
                                    all_images.append({
                                        'image_path': img_path,
                                        'class_name': class_dir,
                                        'split': split_type,
                                        'filename': img_file
                                    })
            
            # Sort class names for consistency
            class_names = sorted(class_names)
            num_classes = len(class_names)
            
            # Create label mapping
            class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
            
            # Create DataFrame from collected images
            df = pd.DataFrame(all_images)
            df['label'] = df['class_name'].map(class_to_idx)
            
            print(f"Found {num_classes} snake species")
            print(f"Total images: {len(df)}")
            print(f"Sample classes: {class_names[:10] if len(class_names) > 10 else class_names}")
            
            return df, class_names, num_classes
            
        except Exception as e:
            print(f"Error loading snake dataset: {e}")
            raise


class Snake12Dataset(BaseSnakeDataset):
    """Custom dataset for 12-class snake species classification using iNaturalist snake dataset."""
    
    def __init__(self, data_dir: str = './data', train: bool = True, transform=None):
        """
        Initialize the Snake12 Dataset.
        
        Args:
            data_dir: Directory containing the dataset (default: './data')
            train: Whether to load training or test split
            transform: Optional transform to be applied on a sample
        """
        super().__init__(data_dir, train, transform)
    
    def _load_data(self):
        """Load the dataset from local directory."""
        return self._load_local_data()
    
    def _load_local_data(self):
        """Load and process the snake dataset from local directory."""
        dataset_path = os.path.join(self.data_dir, 'snake12')
        
        try:
            # Check if dataset directory exists
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")
            
            # Check for train and test directories
            train_dir = os.path.join(dataset_path, 'train')
            test_dir = os.path.join(dataset_path, 'test')
            
            if not os.path.exists(train_dir) or not os.path.exists(test_dir):
                raise FileNotFoundError(f"Train or test directories not found in {dataset_path}")
            
            # Collect all images and their labels from directory structure
            all_images = []
            class_names = []
            
            # Process both train and test directories to get all classes
            for split_dir in [train_dir, test_dir]:
                if os.path.exists(split_dir):
                    for class_dir in os.listdir(split_dir):
                        class_path = os.path.join(split_dir, class_dir)
                        if os.path.isdir(class_path):
                            if class_dir not in class_names:
                                class_names.append(class_dir)
                            
                            # Get all images in this class directory
                            for img_file in os.listdir(class_path):
                                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                                    img_path = os.path.join(class_path, img_file)
                                    split_type = os.path.basename(split_dir)  # 'train' or 'test'
                                    all_images.append({
                                        'image_path': img_path,
                                        'class_name': class_dir,
                                        'split': split_type,
                                        'filename': img_file
                                    })
            
            # Sort class names for consistency
            class_names = sorted(class_names)
            num_classes = len(class_names)
            
            # Create label mapping
            class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
            
            # Create DataFrame from collected images
            df = pd.DataFrame(all_images)
            df['label'] = df['class_name'].map(class_to_idx)
            
            print(f"Found {num_classes} snake species in iNaturalist dataset")
            print(f"Total images: {len(df)}")
            print(f"Classes: {class_names}")
            
            return df, class_names, num_classes
            
        except Exception as e:
            print(f"Error loading snake-12 dataset: {e}")
            raise


def get_dataset(dataset_name: str, data_dir: str = './data', imbalance_factor: int = 50, autoaug: bool = False, cutout: bool = False):
    """Load CIFAR-10, CIFAR-100, CIFAR-10-LT, CIFAR-100-LT, or Snake dataset with appropriate transforms.
    
    Args:
        dataset_name: Name of the dataset ('cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt', 'snake', 'snake12')
        data_dir: Directory to store/load the dataset
        imbalance_factor: For long-tailed datasets, factor controlling class imbalance (higher = more imbalanced)
    """
    
    if dataset_name.lower() == 'cifar10':
        # CIFAR-10 normalization values
        # Mean and std calculated from CIFAR-10 training set
        cifar10_mean = (0.4914, 0.4822, 0.4465)
        cifar10_std = (0.2023, 0.1994, 0.2010)
        input_size = 32
        
        transform_train = transforms.Compose([
            transforms.RandomCrop(input_size, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
        ])
        
        train_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        num_classes = 10
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
    elif dataset_name.lower() == 'cifar10-lt':
        # CIFAR-10-LT (Long-Tail) normalization values (same as CIFAR-10)
        cifar10_mean = (0.4914, 0.4822, 0.4465)
        cifar10_std = (0.2023, 0.1994, 0.2010)
        input_size = 32

        transform_list = [
            transforms.RandomCrop(input_size, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        if autoaug:
            transform_list.append(CIFAR10Policy())
        transform_list.append(transforms.ToTensor())
        if cutout:
            transform_list.append(Cutout(n_holes=1, length=16))
        transform_list.append(transforms.Normalize(cifar10_mean, cifar10_std))

        transform_train = transforms.Compose(transform_list)
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
        ])
        
        # Create long-tailed CIFAR-10 datasets
        # Train set: long-tailed, Test set: original balanced
        train_dataset = CIFAR10LTDataset(
            root=data_dir, train=True, transform=transform_train, imbalance_factor=imbalance_factor
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        num_classes = 10
        class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck']
    elif dataset_name.lower() == 'cifar100':
        # CIFAR-100 normalization values
        # Mean and std calculated from CIFAR-100 training set
        cifar100_mean = (0.5071, 0.4867, 0.4408)
        cifar100_std = (0.2675, 0.2565, 0.2761)
        input_size = 32
        
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(cifar100_mean, cifar100_std),
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar100_mean, cifar100_std),
        ])

        # Create datasets using torchvision
        train_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=True, download=True, transform=transform_train
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        # Get the number of classes and class names from the dataset
        num_classes = 100
        class_names = [f'class_{i}' for i in range(100)]  # CIFAR-100 has 100 classes
        
    elif dataset_name.lower() == 'cifar100-lt':
        # CIFAR-100-LT (Long-Tail) normalization values (same as CIFAR-100)
        cifar100_mean = (0.5071, 0.4867, 0.4408)
        cifar100_std = (0.2675, 0.2565, 0.2761)
        input_size = 32
        
        transform_list = [
            transforms.RandomCrop(input_size, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        if autoaug:
            transform_list.append(CIFAR10Policy())
        transform_list.append(transforms.ToTensor())
        if cutout:
            transform_list.append(Cutout(n_holes=1, length=16))
        transform_list.append(transforms.Normalize(cifar100_mean, cifar100_std))
        transform_train = transforms.Compose(transform_list)
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar100_mean, cifar100_std),
        ])

        # Create long-tailed CIFAR-100 datasets
        # Train set: long-tailed, Test set: original balanced
        train_dataset = CIFAR100LTDataset(
            root=data_dir, train=True, transform=transform_train, imbalance_factor=imbalance_factor
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        # Get the number of classes and class names from the dataset
        num_classes = 100
        class_names = [f'class_{i}' for i in range(100)]  # CIFAR-100 has 100 classes
        
    elif dataset_name.lower() == 'snake':
        # Snake dataset normalization values
        input_size = 224
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)
        snake_mean = (0.4718, 0.4429, 0.3738)
        snake_std = (0.2519, 0.2388, 0.2393)

        transform_train = transforms.Compose([
            transforms.Resize((256, 256)),  # Resize larger, then crop
            transforms.RandomResizedCrop(input_size),  # Mimics ImageNet augmentation
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(snake_mean, snake_std),
        ])

        transform_test = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(input_size),  # Standard for ImageNet
            transforms.ToTensor(),
            transforms.Normalize(snake_mean, snake_std),
        ])
        
        # Create datasets using our custom Snake135Dataset class
        print("Loading snake dataset...")
        train_dataset = Snake135Dataset(
            data_dir=data_dir, 
            train=True, 
            transform=transform_train,
        )
        test_dataset = Snake135Dataset(
            data_dir=data_dir, 
            train=False, 
            transform=transform_test,
        )
        # Get the number of classes and class names from the dataset
        num_classes = train_dataset.num_classes
        class_names = train_dataset.class_names
        
    elif dataset_name.lower() == 'snake12':
        # Snake-12 dataset normalization values (using similar to original snake dataset)
        input_size = 224
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)
        # Use ImageNet normalization for better transfer learning
        snake_mean = imagenet_mean
        snake_std = imagenet_std

        transform_train = transforms.Compose([
            transforms.Resize((256, 256)),  # Resize larger, then crop
            transforms.RandomResizedCrop(input_size),  # Mimics ImageNet augmentation
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(snake_mean, snake_std),
        ])

        transform_test = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(input_size),  # Standard for ImageNet
            transforms.ToTensor(),
            transforms.Normalize(snake_mean, snake_std),
        ])
        
        # Create datasets using our custom Snake12Dataset class
        print("Loading snake12 dataset...")
        train_dataset = Snake12Dataset(
            data_dir=data_dir, 
            train=True, 
            transform=transform_train,
        )
        test_dataset = Snake12Dataset(
            data_dir=data_dir, 
            train=False, 
            transform=transform_test,
        )
        # Get the number of classes and class names from the dataset
        num_classes = train_dataset.num_classes
        class_names = train_dataset.class_names
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose 'cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt', 'snake', or 'snake12'")
    
    return train_dataset, test_dataset, num_classes, class_names, input_size

def check_class_distribution(targets: torch.Tensor, num_classes: int) -> bool:
    """Check if the class distribution is balanced."""
    for i in range(num_classes):
        if torch.sum(targets == i) == 0:
            return False
    return True

def get_scheduler(scheduler_type: str, optimizer: torch.optim.Optimizer, milestones: list, epochs: int):
    if scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                     T_max=int(epochs), 
                                                     eta_min=optimizer.param_groups[0]['lr'] * 1e-2)
    elif scheduler_type == 'cosine_warmrestarts':
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, 
                                                              T_0=int(epochs * 0.25), 
                                                              T_mult=1,
                                                              eta_min=optimizer.param_groups[0]['lr'] * 1e-2)
    elif scheduler_type == 'warmup10_cosine':
        return WarmupCosineAnnealingLR(optimizer, 
                                       T_max=int(epochs), 
                                       eta_min=optimizer.param_groups[0]['lr'] * 1e-2,
                                       warmup_epochs=10,
                                       warmup_factor=1.0/3,
                                       warmup_method="linear")
    elif scheduler_type == 'warmup20_cosine':
        return WarmupCosineAnnealingLR(optimizer, 
                                       T_max=int(epochs), 
                                       eta_min=optimizer.param_groups[0]['lr'] * 1e-2,
                                       warmup_epochs=20,
                                       warmup_factor=1.0/3,
                                       warmup_method="linear")
    elif scheduler_type == 'multistep':
        return optim.lr_scheduler.MultiStepLR(optimizer, 
                                              milestones=milestones, 
                                              gamma=0.1)
    elif scheduler_type == 'warmup_multistep':
        return WarmupMultiStepLR(optimizer, 
                                 milestones=milestones, 
                                 gamma=0.1, 
                                 warmup_epochs=5)
    elif scheduler_type == 'none':
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)
    else:
        raise ValueError(f'Unsupported scheduler: {scheduler_type}, only none, cosine, cosine_warmrestarts, warmup10_cosine, warmup20_cosine, multistep, warmup_multistep are supported')
    

def get_optimizer(optimizer_type: str, model: nn.Module, lr: float, momentum: float, weight_decay: float):
    if optimizer_type == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    elif optimizer_type == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay)
    elif optimizer_type == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_type}')
    return optimizer

def create_model(type: str, num_classes: int, input_size: int, pretrained: bool):
    """Create ResNet-18 model for CIFAR classification."""
    init_weights = "DEFAULT" if pretrained else None
    print(f"Initializing {type} model with weights: {init_weights}")
    if type == 'resnet18':
        model = torchvision.models.resnet18(weights=init_weights)
        # model = torchvision.models.resnet18()
    elif type == 'resnet20':
        model = resnet20(weights=init_weights)
    elif type == 'resnet32':
        model = resnet32(weights=init_weights)
    elif type == 'resnet34':
        model = torchvision.models.resnet34(weights=init_weights)
    elif type == 'resnet50':
        model = torchvision.models.resnet50(weights=init_weights)
    elif type == 'resnet56':
        model = resnet56(weights=init_weights)
    elif type == 'resnet101':
        model = torchvision.models.resnet101(weights=init_weights)
    elif type == 'resnet152':
        model = torchvision.models.resnet152(weights=init_weights)
    elif type == 'resnext50_32x4d':
        model = torchvision.models.resnext50_32x4d(weights=init_weights)
    elif type == 'resnext101_32x8d':
        model = torchvision.models.resnext101_32x8d(weights=init_weights)
    elif type == 'resnext101_64x4d':
        model = torchvision.models.resnext101_64x4d(weights=init_weights)
    else:
        raise ValueError(f'Unsupported model: {type}, only resnet18, resnet34, resnet50, resnet101, resnet152, resnext50_32x4d, resnext101_32x4d, resnext152_32x4d are supported')
    
    if input_size == 32:
        # Modify first conv layer for CIFAR (32x32) instead of ImageNet (224x224)
        # ResNet32 is already optimized for CIFAR, so no modification needed
        if type in ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x4d', 'resnext101_64x4d']:
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()  # Remove maxpool for CIFAR
    elif input_size == 224:
        # Keep original configuration for larger images (like 224x224 for snake dataset)
        # The model already has the correct configuration for ImageNet-sized inputs
        pass
    else:
        raise ValueError(f'Unsupported input size: {input_size}, only 32 or 224 are supported')
    
    # Modify final layer for number of classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    return model

from pymoo.indicators.hv import Hypervolume


def calculate_loss_hypervolume(losses_array, ref_point_scale=1.1):
    """
    Calculate hypervolume metric for multi-objective losses.
    
    Args:
        losses_array: numpy array of shape (n_objectives,) containing per-class losses
        ref_point_scale: factor to scale the reference point above max losses
        
    Returns:
        hypervolume value as float, or None if pymoo is not available
    """
    try:
        # Convert to numpy array if it's a torch tensor
        if torch.is_tensor(losses_array):
            losses_array = losses_array.detach().cpu().numpy()
        
        # Ensure it's a numpy array
        losses_array = np.array(losses_array, dtype=np.float64)
        
        # Handle empty or invalid arrays
        if losses_array.size == 0:
            print("Warning: Empty losses array provided to hypervolume calculation")
            return None
        
        # Handle NaN or infinite values
        if not np.isfinite(losses_array).all():
            print("Warning: Non-finite values in losses array")
            return None
        
        # Reshape to (1, n_objectives) for pymoo - it expects a 2D array
        if losses_array.ndim == 1:
            losses_array = losses_array.reshape(1, -1)
        
        # Need at least 2 objectives for meaningful hypervolume calculation
        if losses_array.shape[1] < 2:
            print("Warning: Need at least 2 objectives for hypervolume calculation")
            return None
        
        # Create reference point - should be worse than any observed loss
        # For minimization, reference point should be higher than max losses
        ref_point = np.max(losses_array) * ref_point_scale
        ref_point_array = np.full((losses_array.shape[1],), ref_point, dtype=np.float64)
        
        # Calculate hypervolume using pymoo
        indicator = Hypervolume(ref_point=ref_point_array)
        hv = indicator(losses_array)
        
        # Return the hypervolume value (should be a scalar)
        return hv
            
    except Exception as e:
        print(f"Warning: Failed to compute hypervolume: {e}")
        return None
    
def calculate_accuracy_hypervolume(accuracies, ref_point=1.1):
    """
    Calculate hypervolume metric for multi-objective accuracies.
    
    Args:
        accuracies: numpy array of shape (n_objectives,) containing per-class accuracies
        ref_point: reference point for the hypervolume calculation

    Returns:
        hypervolume value as float, or None if pymoo is not available
    """
    try:
        # Convert to numpy array if it's a torch tensor
        if torch.is_tensor(accuracies):
            accuracies = accuracies.detach().cpu().numpy()
        
        # Ensure it's a numpy array
        accuracies = np.array(accuracies, dtype=np.float64)
        
        # Handle empty or invalid arrays
        if accuracies.size == 0:
            print("Warning: Empty accuracies array provided to hypervolume calculation")
            return None
        
        # Handle NaN or infinite values
        if not np.isfinite(accuracies).all():
            print("Warning: Non-finite values in accuracies array")
            return None
        
        # Reshape to (1, n_objectives) for pymoo - it expects a 2D array
        if accuracies.ndim == 1:
            accuracies = accuracies.reshape(1, -1)
        
        # Need at least 2 objectives for meaningful hypervolume calculation
        if accuracies.shape[1] < 2:
            print("Warning: Need at least 2 objectives for hypervolume calculation")
            return None
        
        # Convert accuracies to errors for minimization
        errors = 1 - accuracies
        
        # Create reference point array with correct dimensions
        # Use the number of columns (n_objectives), not rows
        ref_point_array = np.full((accuracies.shape[1],), ref_point, dtype=np.float64)
        
        indicator = Hypervolume(ref_point=ref_point_array)
        hv = indicator(errors)

        return hv
    
    except Exception as e:
        print(f"Warning: Failed to compute hypervolume: {e}")
        return None
        

def get_class_sample_counts(dataset, num_classes):
    """Get the number of samples per class in the dataset."""
    # For long-tail datasets, try to get the stored samples_per_class
    if hasattr(dataset, '_create_imbalanced_indices'):
        # This is a long-tail dataset, we need to count actual samples
        class_counts = [0] * num_classes
        if hasattr(dataset, 'indices'):
            # Count classes from the selected indices
            for idx in dataset.indices:
                _, label = dataset.base_dataset[idx]
                class_counts[label] += 1
        else:
            # Fallback: iterate through the dataset
            for _, label in dataset:
                class_counts[label] += 1
        return class_counts
    else:
        # For regular datasets
        if hasattr(dataset, 'targets'):
            targets = dataset.targets
        elif hasattr(dataset, 'labels'):
            targets = dataset.labels
        else:
            # Fallback: iterate through dataset
            targets = []
            for _, label in dataset:
                targets.append(label)
        
        # Count occurrences of each class
        counter = Counter(targets)
        class_counts = [counter.get(i, 0) for i in range(num_classes)]
        return class_counts

def categorize_classes_by_sample_count(class_counts):
    """Categorize classes into Many (>100), Medium (20-100), Few (<20) based on sample counts."""
    many_classes = []
    medium_classes = []
    few_classes = []
    
    for class_id, count in enumerate(class_counts):
        if count > 100:
            many_classes.append(class_id)
        elif count >= 20:
            medium_classes.append(class_id)
        else:
            few_classes.append(class_id)
    
    return many_classes, medium_classes, few_classes