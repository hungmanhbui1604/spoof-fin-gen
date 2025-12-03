import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from typing import List, Tuple, Optional
import random

class FingerprintDataset(Dataset):
    """
    Dataset class for loading fingerprint images for CycleGAN training.
    Supports the dataset structure described in README.md with Live and Spoof categories.
    """

    def __init__(self, image_dir: str, transform):
        """
        Args:
            image_dir: Directory containing images for this domain
            transform: Transform to be applied to images
        """
        self.image_dir = image_dir
        self.transform = transform

        self.image_paths = self._collect_image_paths()

    def _collect_image_paths(self) -> List[str]:
        """Collect all image paths from the specified directory."""
        image_paths = []

        # Check if directory exists
        if not os.path.exists(self.image_dir):
            print(f"Warning: Directory does not exist: {self.image_dir}")
            return image_paths

        # Collect all image files in this directory and subdirectories
        for root, _, files in os.walk(self.image_dir):
            for file in files:
                if file.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(root, file))

        return sorted(image_paths)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Load and return an image at the given index."""
        img_path = self.image_paths[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')  # Convert to RGB

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image


def create_data_loaders(domain1_path: str, domain2_path: str,
                       batch_size: int = 1, transform=None,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """
    Create data loaders for CycleGAN training using two domain paths.

    Args:
        domain1_path: Path to images for domain 1
        domain2_path: Path to images for domain 2
        batch_size: Batch size for data loaders
        transform: Transform to be applied to images
        num_workers: Number of worker processes for data loading

    Returns:
        Tuple of (domain1_dataloader, domain2_dataloader)
    """

    # Create datasets for the two domains
    domain1_dataset = FingerprintDataset(
        image_dir=domain1_path,
        transform=transform
    )

    domain2_dataset = FingerprintDataset(
        image_dir=domain2_path,
        transform=transform
    )

    print(f"Domain 1 ({domain1_path}): {len(domain1_dataset)} images")
    print(f"Domain 2 ({domain2_path}): {len(domain2_dataset)} images")

    # Use pin_memory only when CUDA is available
    use_pin_memory = torch.cuda.is_available()

    # Create data loaders
    domain1_loader = DataLoader(
        domain1_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=use_pin_memory
    )

    domain2_loader = DataLoader(
        domain2_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=use_pin_memory
    )

    return domain1_loader, domain2_loader

if __name__ == "__main__":
    import torchvision.transforms as transforms
    from transform import create_fingerprint_transform

    # Test the data loader
    print("Creating data loaders...")

    # Create transform for testing
    transform = create_fingerprint_transform(
        image_size=(256, 256),
        resize_size=286,
        normalize_range=(-1.0, 1.0)
    )

    # Define domain paths
    domain1_path = "./data/foreground_2015/CrossMatch/Train/Spoof/Body Double"
    domain2_path = "/home/hung/projects/spoof-fin-gen/data/foreground_2015/CrossMatch/Train/Spoof/Ecoflex"

    # Create data loaders
    domain1_loader, domain2_loader = create_data_loaders(
        domain1_path=domain1_path,
        domain2_path=domain2_path,
        batch_size=2,
        transform=transform,
        num_workers=4
    )

    print(f"Domain 1 loader: {len(domain1_loader)} batches")
    print(f"Domain 2 loader: {len(domain2_loader)} batches")

    # Test loading a batch
    for i, (batch1, batch2) in enumerate(zip(domain1_loader, domain2_loader)):
        print(f"Batch {i}: Domain 1 shape={batch1.shape}, Domain 2 shape={batch2.shape}")
        print(f"Batch {i}: Domain 1 range=[{batch1.min().item():.3f}, {batch1.max().item():.3f}]")
        print(f"Batch {i}: Domain 2 range=[{batch2.min().item():.3f}, {batch2.max().item():.3f}]")
        if i >= 2:  # Only show first few batches
            break

    print("Data loader test completed successfully!")