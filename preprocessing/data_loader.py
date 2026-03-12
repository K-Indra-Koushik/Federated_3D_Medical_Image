"""
Data preprocessing utilities for 3D medical images
Supports NIfTI format (.nii, .nii.gz) and synthetic data generation
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False
    print("Warning: nibabel not installed. Using synthetic data only.")


def normalize_volume(volume):
    """
    Normalize 3D volume to [0, 1] range
    
    Args:
        volume: numpy array of shape (D, H, W)
        
    Returns:
        Normalized volume
    """
    volume = volume.astype(np.float32)
    
    # Handle zero volume
    if np.max(volume) - np.min(volume) == 0:
        return volume
    
    # Min-max normalization
    volume = (volume - np.min(volume)) / (np.max(volume) - np.min(volume))
    return volume


def resize_volume(volume, target_shape=(64, 64, 64)):
    """
    Resize 3D volume to target shape using trilinear interpolation
    
    Args:
        volume: numpy array of shape (D, H, W)
        target_shape: target dimensions (D, H, W)
        
    Returns:
        Resized volume
    """
    from scipy.ndimage import zoom
    
    current_shape = volume.shape
    zoom_factors = [t / c for t, c in zip(target_shape, current_shape)]
    
    resized_volume = zoom(volume, zoom_factors, order=1)  # Trilinear
    return resized_volume


def load_nifti_volume(file_path, target_shape=(64, 64, 64)):
    """
    Load and preprocess a NIfTI medical image
    
    Args:
        file_path: Path to .nii or .nii.gz file
        target_shape: Target dimensions for resizing
        
    Returns:
        Preprocessed volume as numpy array
    """
    if not NIBABEL_AVAILABLE:
        raise ImportError("nibabel is required to load NIfTI files")
    
    # Load NIfTI file
    nii_img = nib.load(file_path)
    volume = nii_img.get_fdata()
    
    # Normalize
    volume = normalize_volume(volume)
    
    # Resize
    volume = resize_volume(volume, target_shape)
    
    return volume


def generate_synthetic_brain_volume(shape=(64, 64, 64)):
    """
    Generate synthetic 3D brain-like volume for testing
    Creates realistic-looking medical image with structures
    
    Args:
        shape: Volume dimensions
        
    Returns:
        Synthetic volume as numpy array
    """
    from scipy.ndimage import gaussian_filter
    
    # Create base structure
    volume = np.zeros(shape, dtype=np.float32)
    
    # Add spherical structures (simulating brain regions)
    center = np.array(shape) // 2
    
    # Create multiple spherical regions with different intensities
    for _ in range(5):
        # Random center near the middle
        offset = np.random.randint(-15, 15, size=3)
        center_point = center + offset
        radius = np.random.randint(8, 20)
        intensity = np.random.uniform(0.3, 1.0)
        
        # Create sphere
        z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
        distance = np.sqrt(
            (z - center_point[0])**2 + 
            (y - center_point[1])**2 + 
            (x - center_point[2])**2
        )
        volume[distance <= radius] = intensity
    
    # Add some noise
    noise = np.random.normal(0, 0.05, shape)
    volume = volume + noise
    
    # Smooth to make it look more realistic
    volume = gaussian_filter(volume, sigma=1.5)
    
    # Normalize
    volume = normalize_volume(volume)
    
    return volume


class MedicalImageDataset(Dataset):
    """
    Dataset for 3D medical images
    Supports both real NIfTI files and synthetic data
    """
    def __init__(self, data_dir=None, num_synthetic=100, target_shape=(64, 64, 64), transform=None):
        """
        Args:
            data_dir: Directory containing .nii or .nii.gz files (optional)
            num_synthetic: Number of synthetic volumes to generate if data_dir is None
            target_shape: Target volume dimensions
            transform: Optional transform to apply
        """
        self.data_dir = data_dir
        self.target_shape = target_shape
        self.transform = transform
        self.volumes = []
        
        if data_dir and os.path.exists(data_dir):
            # Load real data
            print(f"Loading real data from {data_dir}...")
            self._load_real_data()
        
        # If no real data or additional synthetic data needed
        if len(self.volumes) == 0:
            print(f"Generating {num_synthetic} synthetic volumes...")
            self._generate_synthetic_data(num_synthetic)
        
        print(f"Dataset initialized with {len(self.volumes)} volumes")
    
    def _load_real_data(self):
        """Load real NIfTI files from directory"""
        if not NIBABEL_AVAILABLE:
            print("Warning: nibabel not available, skipping real data")
            return
        
        data_path = Path(self.data_dir)
        nifti_files = list(data_path.glob("*.nii")) + list(data_path.glob("*.nii.gz"))
        
        for file_path in nifti_files:
            try:
                volume = load_nifti_volume(str(file_path), self.target_shape)
                self.volumes.append(volume)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
    
    def _generate_synthetic_data(self, num_volumes):
        """Generate synthetic brain-like volumes"""
        for _ in range(num_volumes):
            volume = generate_synthetic_brain_volume(self.target_shape)
            self.volumes.append(volume)
    
    def __len__(self):
        return len(self.volumes)
    
    def __getitem__(self, idx):
        volume = self.volumes[idx]
        
        # Add channel dimension: (D, H, W) -> (1, D, H, W)
        volume = np.expand_dims(volume, axis=0)
        
        # Convert to tensor
        volume = torch.from_numpy(volume).float()
        
        if self.transform:
            volume = self.transform(volume)
        
        return volume


def create_federated_dataloaders(num_clients=5, samples_per_client=20, 
                                target_shape=(64, 64, 64), batch_size=2, 
                                data_dir=None):
    """
    Create data loaders for federated learning simulation
    Each client gets a separate dataset partition
    
    Args:
        num_clients: Number of federated clients
        samples_per_client: Number of samples per client
        target_shape: Volume dimensions
        batch_size: Batch size for training
        data_dir: Optional directory with real data
        
    Returns:
        List of DataLoader objects, one per client
    """
    dataloaders = []
    
    print(f"\nCreating federated datasets for {num_clients} clients...")
    print(f"Each client gets {samples_per_client} samples")
    
    for client_id in range(num_clients):
        # Create separate dataset for each client
        dataset = MedicalImageDataset(
            data_dir=data_dir,
            num_synthetic=samples_per_client,
            target_shape=target_shape
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 for Windows compatibility
        )
        
        dataloaders.append(dataloader)
        print(f"  Client {client_id + 1}: {len(dataset)} samples")
    
    print(f"\n✓ Created {len(dataloaders)} federated dataloaders")
    return dataloaders


if __name__ == "__main__":
    print("Testing data preprocessing...")
    
    # Test synthetic data generation
    volume = generate_synthetic_brain_volume(shape=(64, 64, 64))
    print(f"Synthetic volume shape: {volume.shape}")
    print(f"Value range: [{volume.min():.3f}, {volume.max():.3f}]")
    
    # Test dataset
    dataset = MedicalImageDataset(num_synthetic=10, target_shape=(64, 64, 64))
    print(f"Dataset size: {len(dataset)}")
    
    sample = dataset[0]
    print(f"Sample shape: {sample.shape}")
    
    # Test federated dataloaders
    dataloaders = create_federated_dataloaders(
        num_clients=3,
        samples_per_client=5,
        batch_size=2
    )
    
    print(f"\nNumber of dataloaders: {len(dataloaders)}")
    
    for i, dataloader in enumerate(dataloaders):
        print(f"Client {i+1} dataloader: {len(dataloader)} batches")
    
    print("\n✓ Preprocessing test successful!")
