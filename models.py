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
                 n_residual_blocks=9):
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

        # Generators: G_AB (Domain A -> Domain B), G_BA (Domain B -> Domain A)
        self.G_AB = Generator(input_channels, output_channels, ngf, n_residual_blocks)
        self.G_BA = Generator(input_channels, output_channels, ngf, n_residual_blocks)

        # Discriminators: D_A (Domain A), D_B (Domain B)
        self.D_A = Discriminator(input_channels, ndf)
        self.D_B = Discriminator(input_channels, ndf)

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