import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """Residual block for CycleGAN generator."""

    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()

        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=0),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=0),
            nn.InstanceNorm2d(in_channels)
        )

    def forward(self, x):
        return x + self.block(x)

class Generator(nn.Module):
    """
    Generator network for CycleGAN.
    Architecture based on the original CycleGAN paper.
    """

    def __init__(self, input_channels=3, output_channels=3, ngf=64, n_residual_blocks=9):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            output_channels: Number of output channels (3 for RGB)
            ngf: Number of generator filters in first conv layer
            n_residual_blocks: Number of residual blocks
        """
        super(Generator, self).__init__()

        # Initial convolution block
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, ngf, kernel_size=7, stride=1, padding=0),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(inplace=True)
        ]

        # Downsampling
        in_channels = ngf
        out_channels = ngf * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ]
            in_channels = out_channels
            out_channels *= 2

        # Residual blocks
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_channels)]

        # Upsampling
        out_channels = in_channels // 2
        for _ in range(2):
            model += [
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
                nn.InstanceNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ]
            in_channels = out_channels
            out_channels //= 2

        # Output layer
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh()
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    """
    PatchGAN discriminator for CycleGAN.
    This discriminator classifies 70×70 overlapping patches are real or fake.
    """

    def __init__(self, input_channels=3, ndf=64, n_layers=3):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            ndf: Number of discriminator filters in first conv layer
            n_layers: Number of convolutional layers
        """
        super(Discriminator, self).__init__()

        sequence = [
            nn.Conv2d(input_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        in_channels = ndf
        for i in range(1, n_layers):
            out_channels = ndf * (2 ** i)
            sequence += [
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True)
            ]
            in_channels = out_channels

        # Final layer
        sequence += [
            nn.Conv2d(in_channels, 1, kernel_size=4, stride=1, padding=1)
        ]

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        return self.model(x)

class CycleGAN(nn.Module):
    """
    Complete CycleGAN model containing generators and discriminators.
    """

    def __init__(self, input_channels=3, output_channels=3, ngf=64, ndf=64,
                 n_residual_blocks=9, device='cuda'):
        """
        Args:
            input_channels: Number of input channels (3 for RGB)
            output_channels: Number of output channels (3 for RGB)
            ngf: Number of generator filters
            ndf: Number of discriminator filters
            n_residual_blocks: Number of residual blocks in generators
            device: Device to run the model on
        """
        super(CycleGAN, self).__init__()

        self.device = device

        # Generators: G_AB (Domain A -> Domain B), G_BA (Domain B -> Domain A)
        self.G_AB = Generator(input_channels, output_channels, ngf, n_residual_blocks).to(device)
        self.G_BA = Generator(input_channels, output_channels, ngf, n_residual_blocks).to(device)

        # Discriminators: D_A (Domain A), D_B (Domain B)
        self.D_A = Discriminator(input_channels, ndf).to(device)
        self.D_B = Discriminator(input_channels, ndf).to(device)

        # Initialize weights
        self.apply(self._weights_init)

    def _weights_init(self, m):
        """Initialize weights for conv and batchnorm layers."""
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            torch.nn.init.normal_(m.weight, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            torch.nn.init.normal_(m.weight, 1.0, 0.02)
            torch.nn.init.zeros_(m.bias)

    def forward(self, real_A, real_B):
        """
        Forward pass through the CycleGAN model.

        Args:
            real_A: Real images from domain A
            real_B: Real images from domain B

        Returns:
            Dictionary containing all generated images and discriminator outputs
        """
        # Generate fake images
        fake_B = self.G_AB(real_A)  # Domain A -> Domain B
        fake_A = self.G_BA(real_B)  # Domain B -> Domain A

        # Cycle consistency
        rec_A = self.G_BA(fake_B)   # Domain A -> Domain B -> Domain A
        rec_B = self.G_AB(fake_A)   # Domain B -> Domain A -> Domain B

        # Identity mapping
        id_A = self.G_BA(real_A)    # Domain A -> Domain A
        id_B = self.G_AB(real_B)    # Domain B -> Domain B

        # Discriminator outputs
        D_A_real = self.D_A(real_A)
        D_A_fake = self.D_A(fake_A.detach())
        D_B_real = self.D_B(real_B)
        D_B_fake = self.D_B(fake_B.detach())

        return {
            'fake_A': fake_A,
            'fake_B': fake_B,
            'rec_A': rec_A,
            'rec_B': rec_B,
            'id_A': id_A,
            'id_B': id_B,
            'D_A_real': D_A_real,
            'D_A_fake': D_A_fake,
            'D_B_real': D_B_real,
            'D_B_fake': D_B_fake
        }

    def get_generators(self):
        """Return the generator networks."""
        return self.G_AB, self.G_BA

    def get_discriminators(self):
        """Return the discriminator networks."""
        return self.D_A, self.D_B

    def save_model(self, path):
        """Save the model."""
        torch.save({
            'G_AB_state_dict': self.G_AB.state_dict(),
            'G_BA_state_dict': self.G_BA.state_dict(),
            'D_A_state_dict': self.D_A.state_dict(),
            'D_B_state_dict': self.D_B.state_dict()
        }, path)

    def load_model(self, path):
        """Load the model."""
        checkpoint = torch.load(path, map_location=self.device)
        self.G_AB.load_state_dict(checkpoint['G_AB_state_dict'])
        self.G_BA.load_state_dict(checkpoint['G_BA_state_dict'])
        self.D_A.load_state_dict(checkpoint['D_A_state_dict'])
        self.D_B.load_state_dict(checkpoint['D_B_state_dict'])

def test_model():
    """Test the model with dummy input."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing model on device: {device}")

    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print(f"GPU memory cleared. Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Use smaller batch size but keep 256x256 input size
    batch_size = 1  # Reduce from 2 to 1
    image_size = 256  # Keep 256x256 as requested

    input_size = (batch_size, 3, image_size, image_size)

    # Create model with smaller parameters for testing
    model = CycleGAN(
        input_channels=3,
        output_channels=3,
        ngf=32,  # Reduce from 64 to 32
        ndf=32,  # Reduce from 64 to 32
        n_residual_blocks=3,  # Reduce from 9 to 3
        device=device
    )

    print(f"Model created with batch_size={batch_size}, image_size={image_size}")

    # Check memory usage
    if torch.cuda.is_available():
        print(f"GPU memory after model creation: {torch.cuda.memory_allocated() / 1e6:.1f} MB")

    # Create dummy input
    real_A = torch.randn(input_size).to(device)
    real_B = torch.randn(input_size).to(device)

    print(f"Input shapes: real_A={real_A.shape}, real_B={real_B.shape}")

    # Test forward pass
    try:
        with torch.no_grad():  # Don't track gradients for testing
            outputs = model(real_A, real_B)

        print("Model test results:")
        for key, value in outputs.items():
            print(f"  {key}: {value.shape}")

        print("Model test completed successfully!")

    except torch.cuda.OutOfMemoryError as e:
        print(f"CUDA out of memory: {e}")
        print("Solutions:")
        print("1. Reduce batch_size (current: 1)")
        print("2. Reduce image_size (current: 128)")
        print("3. Reduce ngf/ndf (current: 32)")
        print("4. Reduce n_residual_blocks (current: 3)")
        print("5. Use CPU instead of GPU")

    except Exception as e:
        print(f"Other error: {e}")
        import traceback
        traceback.print_exc()

    # Memory cleanup
    del model, real_A, real_B, outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    test_model()