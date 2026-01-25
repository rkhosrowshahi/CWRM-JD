import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
from .autoaug import CIFAR10Policy, Cutout
from .imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100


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
            # Import kagglehub only when needed
            import kagglehub
            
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

# Dataset
class LT_Dataset(Dataset):

    def __init__(self, root, txt, dataset, transform=None):
        self.img_path = []
        self.labels = []
        self.transform = transform

        with open(txt) as f:
            for line in f:
                self.img_path.append(os.path.join(root, line.split()[0]))
                self.labels.append(int(line.split()[1]))

        # save the class frequency
        if 'train' in txt:
            if not os.path.exists('cls_freq'):
                os.makedirs('cls_freq')
            freq_path = os.path.join('cls_freq', dataset + '.json')
            self.img_num_per_cls = [0 for _ in range(max(self.labels)+1)]
            for cls in self.labels:
                self.img_num_per_cls[cls] += 1
            with open(freq_path, 'w') as fd:
                json.dump(self.img_num_per_cls, fd)
        
        self.num_classes = self.labels.max() + 1
        self.class_names = [f'class_{i}' for i in range(self.num_classes)]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        path = self.img_path[index]
        label = self.labels[index]

        with open(path, 'rb') as f:
            sample = Image.open(f).convert('RGB')

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, label

# Image statistics
RGB_statistics = {
    'iNaturalist18': {
        'mean': [0.466, 0.471, 0.380],
        'std': [0.195, 0.194, 0.192]
    },
    'default': {
        'mean': [0.485, 0.456, 0.406],
        'std':[0.229, 0.224, 0.225]
    }
}

def get_data_transform(split, rgb_mean, rbg_std, key='default'):
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ]) if key == 'iNaturalist18' else transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(rgb_mean, rbg_std)
        ])
    }
    return data_transforms[split]

def check_class_distribution(targets: torch.Tensor, num_classes: int) -> bool:
    """Check if the class distribution is balanced."""
    for i in range(num_classes):
        if torch.sum(targets == i) == 0:
            return False
    return True

def get_dataset(dataset_name: str, data_dir: str = './data', imbalance_factor: int = 50, autoaug: bool = False, cutout: bool = False, arch: str = 'resnet32'):
    """Load CIFAR-10, CIFAR-100, CIFAR-10-LT, CIFAR-100-LT, or Snake dataset with appropriate transforms.
    
    Args:
        dataset_name: Name of the dataset ('cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt', 'snake', 'snake12')
        data_dir: Directory to store/load the dataset
        imbalance_factor: For long-tailed datasets, factor controlling class imbalance (higher = more imbalanced)
    """
    train_dataset_noaug = None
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

        basic_transform_list = [
            transforms.RandomCrop(input_size, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        transform_list = basic_transform_list.copy()
        if autoaug:
            transform_list.append(CIFAR10Policy())
        transform_list.append(transforms.ToTensor())
        basic_transform_list.append(transforms.ToTensor())
        if cutout:
            transform_list.append(Cutout(n_holes=1, length=16))
        transform_list.append(transforms.Normalize(cifar10_mean, cifar10_std))
        basic_transform_list.append(transforms.Normalize(cifar10_mean, cifar10_std))

        transform_train = []
        if 'bcl' in arch:
            augmentation_sim_cifar = [
                transforms.RandomResizedCrop(size=32, scale=(0.2, 1.)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                # transforms.RandomApply([moco.loader.GaussianBlur([.1, 2.])], p=0.5),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ]
            transform_train = [transforms.Compose(transform_list), transforms.Compose(augmentation_sim_cifar)]
        else:
            transform_train = transforms.Compose(transform_list)
        
        basic_transform_train = transforms.Compose(basic_transform_list)
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar10_mean, cifar10_std),
        ])
        
        # Create long-tailed CIFAR-10 datasets
        # Train set: long-tailed, Test set: original balanced
        train_dataset = IMBALANCECIFAR10(
            root=data_dir, train=True, download=True, transform=transform_train, imb_type='exp', imb_factor=1/imbalance_factor
        )
        if train_dataset_noaug is None:
            train_dataset_noaug = IMBALANCECIFAR10(
            root=data_dir, train=True, download=True, transform=basic_transform_train, imb_type='exp', imb_factor=1/imbalance_factor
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
        cifar100_mean = ((0.4914, 0.4822, 0.4465))
        cifar100_std = (0.2023, 0.1994, 0.2010)
        input_size = 32
        
        basic_transform_list = [
            transforms.RandomCrop(input_size, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        transform_list = basic_transform_list.copy()
        if autoaug:
            transform_list.append(CIFAR10Policy())
        transform_list.append(transforms.ToTensor())
        basic_transform_list.append(transforms.ToTensor())
        if cutout:
            transform_list.append(Cutout(n_holes=1, length=16))
        transform_list.append(transforms.Normalize(cifar100_mean, cifar100_std))
        basic_transform_list.append(transforms.Normalize(cifar100_mean, cifar100_std))
        transform_train = []
        if 'bcl' in arch:
            augmentation_sim_cifar = [
                transforms.RandomResizedCrop(size=32, scale=(0.2, 1.)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([
                    transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
                ], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                # transforms.RandomApply([moco.loader.GaussianBlur([.1, 2.])], p=0.5),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ]
            transform_train = [transforms.Compose(transform_list), transforms.Compose(augmentation_sim_cifar)]
        else:
            transform_train = transforms.Compose(transform_list)
            
        basic_transform_train = transforms.Compose(basic_transform_list)
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cifar100_mean, cifar100_std),
        ])

        # Create long-tailed CIFAR-100 datasets
        # Train set: long-tailed, Test set: original balanced
        train_dataset = IMBALANCECIFAR100(
            root=data_dir, train=True, download=True, transform=transform_train, imb_type='exp', imb_factor=1/imbalance_factor
        ) # Legacy IMBALANCECIFAR100
        test_dataset = torchvision.datasets.CIFAR100(
            root=data_dir, train=False, download=True, transform=transform_test
        )
        if train_dataset_noaug is None:
            train_dataset_noaug = IMBALANCECIFAR100(
            root=data_dir, train=True, download=True, transform=basic_transform_train, imb_type='exp', imb_factor=1/imbalance_factor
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

    elif dataset_name.lower() == 'inat-lt':
        dname = 'iNaturalist18'
        # iNaturalist dataset normalization values
        input_size = 224
        rgb_mean = RGB_statistics[dname]['mean']
        rgb_std = RGB_statistics[dname]['std']

        transform_train = get_data_transform('train', rgb_mean, rgb_std, key=dname)
        transform_test = get_data_transform('test', rgb_mean, rgb_std, key=dname)

        train_dataset = LT_Dataset(
            root=data_dir, txt=os.path.join(data_dir, dname, f'{dname}_train.txt'), dataset=dname, transform=transform_train
        )
        test_dataset = LT_Dataset(
            root=data_dir, txt=os.path.join(data_dir, dname, f'{dname}_val.txt'), dataset=dname, transform=transform_test
        )
        num_classes = train_dataset.num_classes
        class_names = train_dataset.class_names

    elif dataset_name.lower() == 'places-lt':
        dname = 'Places_LT'
        key = "default"
        # iNaturalist dataset normalization values
        input_size = 224
        rgb_mean = RGB_statistics[key]['mean']
        rgb_std = RGB_statistics[key]['std']

        transform_train = get_data_transform('train', rgb_mean, rgb_std, key=key)
        transform_test = get_data_transform('test', rgb_mean, rgb_std, key=key)

        train_dataset = LT_Dataset(
            root=data_dir, txt=os.path.join(data_dir, dname, f'{dname}_train.txt'), dataset=dname, transform=transform_train
        )
        test_dataset = LT_Dataset(
            root=data_dir, txt=os.path.join(data_dir, dname, f'{dname}_val.txt'), dataset=dname, transform=transform_test
        )
        num_classes = train_dataset.num_classes
        class_names = train_dataset.class_names

    elif dataset_name.lower() == 'imagenet-lt':
        dname = 'ImageNet_LT'
        key = "default"
        # iNaturalist dataset normalization values
        input_size = 224
        rgb_mean = RGB_statistics[key]['mean']
        rgb_std = RGB_statistics[key]['std']

        transform_train = get_data_transform('train', rgb_mean, rgb_std, key=key)
        transform_test = get_data_transform('test', rgb_mean, rgb_std, key=key)

        train_dataset = LT_Dataset(
            root=data_dir, txt=os.path.join(data_dir, dname, f'{dname}_train.txt'), dataset=dname, transform=transform_train
        )
        test_dataset = LT_Dataset(
            root=data_dir, txt=os.path.join(data_dir, dname, f'{dname}_val.txt'), dataset=dname, transform=transform_test
        )
        num_classes = train_dataset.num_classes
        class_names = train_dataset.class_names
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose 'cifar10', 'cifar100', 'cifar10-lt', 'cifar100-lt', 'snake', 'snake12', 'inat-lt', or 'places-lt'")
    
    return train_dataset, train_dataset_noaug, test_dataset, num_classes, class_names, input_size