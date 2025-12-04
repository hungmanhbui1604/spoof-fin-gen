import torchvision.transforms as transforms

def create_transform(image_size=256, alpha=1.2):
    """
    Create transform pipeline for fingerprint images for CycleGAN training.

    Pipeline:
    1. Resize to image_size * alpha
    2. Random crop to image_size
    3. Random horizontal flip
    4. Normalize to [-1, 1]

    Args:
        image_size (int): Target image size for random crop (default: 256)
        alpha (float): Multiplier for initial resize (default: 1.2, which gives 286 for 256 image)
    """
    resize_size = int(image_size * alpha)

    return transforms.Compose([
        transforms.Resize(resize_size),  # Resize to image_size * alpha
        transforms.RandomCrop(image_size),  # Random crop to image_size
        transforms.RandomHorizontalFlip(),  # Random horizontal flip
        transforms.ToTensor(),  # Convert to tensor [0, 1]
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
    ])