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


def create_data_loaders(domainA_path: str, domainB_path: str,
                       batch_size: int = 1, transform=None,
                       num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    Create data loaders for CycleGAN training using two domain paths.

    Args:
        domainA_path: Path to images for domain A
        domainB_path: Path to images for domain B
        batch_size: Batch size for data loaders
        transform: Transform to be applied to images
        num_workers: Number of worker processes for data loading

    Returns:
        Tuple of (domainA_dataloader, domainB_dataloader)
    """

    # Create datasets for the two domains
    domainA_dataset = FingerprintDataset(
        image_dir=domainA_path,
        transform=transform
    )

    domainB_dataset = FingerprintDataset(
        image_dir=domainB_path,
        transform=transform
    )

    print(f"Domain A: {len(domainA_dataset)} images")
    print(f"Domain B: {len(domainB_dataset)} images")

    # Use pin_memory only when CUDA is available
    use_pin_memory = torch.cuda.is_available()

    # Create data loaders
    domainA_loader = DataLoader(
        domainA_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=use_pin_memory
    )

    domainB_loader = DataLoader(
        domainB_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=use_pin_memory
    )

    return domainA_loader, domainB_loader