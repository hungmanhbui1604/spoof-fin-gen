import torchvision.transforms as transforms

def create_transform():
    """
    Create transform pipeline for fingerprint images for CycleGAN training.

    Pipeline:
    1. Resize to 286x286
    2. Random crop to 256x256
    3. Random horizontal flip
    4. Normalize to [-1, 1]
    """
    return transforms.Compose([
        transforms.Resize(286),  # Resize to 286x286
        transforms.RandomCrop(256),  # Random crop to 256x256
        transforms.RandomHorizontalFlip(),  # Random horizontal flip
        transforms.ToTensor(),  # Convert to tensor [0, 1]
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize to [-1, 1]
    ])

# Example usage
if __name__ == "__main__":
    from PIL import Image
    import numpy as np

    # Test the transform
    print("Testing create_transform...")

    # Create transform
    transform = create_transform()
    print(f"Transform pipeline: {transform}")

    # Create a dummy image for testing
    dummy_image = Image.new('RGB', (300, 400), (128, 128, 128))
    print(f"Original image size: {dummy_image.size}")

    # Apply transform
    transformed = transform(dummy_image)
    print(f"Transformed tensor shape: {transformed.shape}")
    print(f"Tensor range: [{transformed.min().item():.3f}, {transformed.max().item():.3f}]")

    print("Transform test completed successfully!")