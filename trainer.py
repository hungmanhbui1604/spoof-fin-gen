import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import argparse
import time
import datetime
import random

from models import CycleGAN


class ReplayBuffer:
    """Buffer to store previously generated images for discriminator training."""

    def __init__(self, max_size=50):
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, data):
        to_return = []
        for element in data.data:
            element = torch.unsqueeze(element, 0)
            if len(self.data) < self.max_size:
                self.data.append(element)
                to_return.append(element)
            else:
                if random.uniform(0, 1) > 0.5:
                    i = random.randint(0, self.max_size - 1)
                    to_return.append(self.data[i].clone())
                    self.data[i] = element
                else:
                    to_return.append(element)
        return torch.cat(to_return)


class LambdaLR:
    """Learning rate scheduler that linearly decays learning rate."""

    def __init__(self, n_epochs, offset, decay_start_epoch):
        self.n_epochs = n_epochs
        self.offset = offset
        self.decay_start_epoch = decay_start_epoch

    def step(self, epoch):
        return 1.0 - max(0, epoch + self.offset - self.decay_start_epoch) / (self.n_epochs - self.decay_start_epoch)


class Trainer:
    """
    Trainer class that handles all aspects of CycleGAN training.
    Encapsulates model initialization, training loop, optimization, and checkpointing.
    """

    def __init__(self, config):
        """
        Initialize the trainer with training configuration.

        Args:
            config: Configuration dictionary containing all training parameters
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Set random seed for reproducibility
        self._set_random_seed()

        # Initialize model components
        self._initialize_model()

        # Initialize loss functions
        self._initialize_losses()

        # Initialize optimizers
        self._initialize_optimizers()

        # Initialize learning rate schedulers
        self._initialize_schedulers()

        # Initialize replay buffers
        self._initialize_buffers()

        # Create output directories
        self._create_directories()

        # Training statistics
        self.prev_time = time.time()
        self.start_epoch = self.config.epoch

    def _set_random_seed(self):
        """Set random seed for reproducibility."""
        torch.manual_seed(self.config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.config.seed)
        random.seed(self.config.seed)

    def _initialize_model(self):
        """Initialize the CycleGAN model."""
        print(f"Using device: {self.device}")

        self.model = CycleGAN(
            input_channels=self.config.input_channels,
            output_channels=self.config.output_channels,
            ngf=self.config.ngf,
            ndf=self.config.ndf,
            n_residual_blocks=self.config.n_residual_blocks
        ).to(self.device)

        # Get individual models from the CycleGAN instance
        self.G_AB = self.model.G_AB  # Domain A -> Domain B
        self.G_BA = self.model.G_BA  # Domain B -> Domain A
        self.D_A = self.model.D_A    # Discriminator for domain A
        self.D_B = self.model.D_B    # Discriminator for domain B

  
    def _initialize_losses(self):
        """Initialize loss functions."""
        self.criterion_GAN = nn.MSELoss().to(self.device)
        self.criterion_cycle = nn.L1Loss().to(self.device)
        self.criterion_identity = nn.L1Loss().to(self.device)

    def _initialize_optimizers(self):
        """Initialize optimizers for generators and discriminators."""
        self.configimizer_G = optim.Adam(
            list(self.G_AB.parameters()) + list(self.G_BA.parameters()),
            lr=self.config.lr,
            betas=(self.config.b1, self.config.b2)
        )
        self.configimizer_D_A = optim.Adam(self.D_A.parameters(), lr=self.config.lr, betas=(self.config.b1, self.config.b2))
        self.configimizer_D_B = optim.Adam(self.D_B.parameters(), lr=self.config.lr, betas=(self.config.b1, self.config.b2))

    def _initialize_schedulers(self):
        """Initialize learning rate schedulers."""
        self.lr_scheduler_G = torch.optim.lr_scheduler.LambdaLR(
            self.configimizer_G,
            lr_lambda=LambdaLR(self.config.n_epochs, self.config.epoch, self.config.decay_epoch).step
        )
        self.lr_scheduler_D_A = torch.optim.lr_scheduler.LambdaLR(
            self.configimizer_D_A,
            lr_lambda=LambdaLR(self.config.n_epochs, self.config.epoch, self.config.decay_epoch).step
        )
        self.lr_scheduler_D_B = torch.optim.lr_scheduler.LambdaLR(
            self.configimizer_D_B,
            lr_lambda=LambdaLR(self.config.n_epochs, self.config.epoch, self.config.decay_epoch).step
        )

    def _initialize_buffers(self):
        """Initialize replay buffers for discriminator training."""
        buffer_size = self.config.buffer_size
        self.fake_A_buffer = ReplayBuffer(max_size=buffer_size)
        self.fake_B_buffer = ReplayBuffer(max_size=buffer_size)

    def _create_directories(self):
        """Create output directories if they don't exist."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.sample_dir, exist_ok=True)

    def train_generators(self, real_A, real_B):
        """
        Train the generators for one iteration.

        Args:
            real_A: Real images from domain A
            real_B: Real images from domain B

        Returns:
            Dictionary containing all generator losses
        """
        # Set models to train mode
        self.G_AB.train()
        self.G_BA.train()

        # Clear gradients
        self.configimizer_G.zero_grad()

        # Identity loss
        loss_id_A = self.criterion_identity(self.G_BA(real_A), real_A)
        loss_id_B = self.criterion_identity(self.G_AB(real_B), real_B)
        loss_identity = (loss_id_A + loss_id_B) / 2.0

        # GAN loss
        fake_B = self.G_AB(real_A)
        loss_GAN_AB = self.criterion_GAN(self.D_B(fake_B), torch.ones_like(self.D_B(fake_B)))

        fake_A = self.G_BA(real_B)
        loss_GAN_BA = self.criterion_GAN(self.D_A(fake_A), torch.ones_like(self.D_A(fake_A)))

        loss_GAN = (loss_GAN_AB + loss_GAN_BA) / 2.0

        # Cycle consistency loss
        rec_A = self.G_BA(fake_B)
        loss_cycle_A = self.criterion_cycle(rec_A, real_A)

        rec_B = self.G_AB(fake_A)
        loss_cycle_B = self.criterion_cycle(rec_B, real_B)

        loss_cycle = (loss_cycle_A + loss_cycle_B) / 2.0

        # Total generator loss
        loss_G = loss_GAN + self.config.lambda_cyc * loss_cycle + self.config.lambda_id * loss_identity

        # Backward pass and optimization
        loss_G.backward()
        self.configimizer_G.step()

        return {
            'loss_G': loss_G.item(),
            'loss_GAN': loss_GAN.item(),
            'loss_cycle': loss_cycle.item(),
            'loss_identity': loss_identity.item(),
            'fake_A': fake_A,
            'fake_B': fake_B,
            'rec_A': rec_A,
            'rec_B': rec_B
        }

    def train_discriminators(self, real_A, real_B, fake_A, fake_B):
        """
        Train the discriminators for one iteration.

        Args:
            real_A: Real images from domain A
            real_B: Real images from domain B
            fake_A: Fake images generated for domain A
            fake_B: Fake images generated for domain B

        Returns:
            Dictionary containing all discriminator losses
        """
        # Train Discriminator A
        self.D_A.train()
        self.configimizer_D_A.zero_grad()

        # Real loss
        loss_D_A_real = self.criterion_GAN(self.D_A(real_A), torch.ones_like(self.D_A(real_A)))

        # Fake loss with replay buffer
        fake_A_ = self.fake_A_buffer.push_and_pop(fake_A)
        loss_D_A_fake = self.criterion_GAN(self.D_A(fake_A_.detach()), torch.zeros_like(self.D_A(fake_A_)))

        loss_D_A = (loss_D_A_real + loss_D_A_fake) / 2.0
        loss_D_A.backward()
        self.configimizer_D_A.step()

        # Train Discriminator B
        self.D_B.train()
        self.configimizer_D_B.zero_grad()

        # Real loss
        loss_D_B_real = self.criterion_GAN(self.D_B(real_B), torch.ones_like(self.D_B(real_B)))

        # Fake loss with replay buffer
        fake_B_ = self.fake_B_buffer.push_and_pop(fake_B)
        loss_D_B_fake = self.criterion_GAN(self.D_B(fake_B_.detach()), torch.zeros_like(self.D_B(fake_B_)))

        loss_D_B = (loss_D_B_real + loss_D_B_fake) / 2.0
        loss_D_B.backward()
        self.configimizer_D_B.step()

        loss_D = (loss_D_A + loss_D_B) / 2.0

        return {
            'loss_D': loss_D.item(),
            'loss_D_A': loss_D_A.item(),
            'loss_D_B': loss_D_B.item()
        }

    def update_learning_rates(self):
        """Update learning rates for all optimizers."""
        self.lr_scheduler_G.step()
        self.lr_scheduler_D_A.step()
        self.lr_scheduler_D_B.step()

    def print_training_stats(self, epoch, epoch_gen_losses, epoch_disc_losses, epoch_time):
        """Print epoch training statistics."""
        # Calculate average losses
        avg_gen_total = sum(epoch_gen_losses['total']) / len(epoch_gen_losses['total'])
        avg_gen_gan = sum(epoch_gen_losses['gan']) / len(epoch_gen_losses['gan'])
        avg_gen_cycle = sum(epoch_gen_losses['cycle']) / len(epoch_gen_losses['cycle'])
        avg_gen_identity = sum(epoch_gen_losses['identity']) / len(epoch_gen_losses['identity'])
        avg_disc_loss = sum(epoch_disc_losses) / len(epoch_disc_losses)

        print(f"\n[Epoch {epoch+1}/{self.config.n_epochs}] completed in {epoch_time}")
        print(f"Average Generator Loss: {avg_gen_total:.4f}")
        print(f"  - GAN Loss: {avg_gen_gan:.4f}")
        print(f"  - Cycle Loss: {avg_gen_cycle:.4f}")
        print(f"  - Identity Loss: {avg_gen_identity:.4f}")
        print(f"Average Discriminator Loss: {avg_disc_loss:.4f}")

    def save_sample_images(self, real_A, real_B, fake_A, fake_B, rec_A, rec_B, epoch=None):
        """Save a grid of generated images."""
        import torchvision.utils as vutils

        # Denormalize all images at once
        denorm = lambda x: (x + 1) / 2.0

        # Create comparison grid: [real_A, fake_B, rec_A, real_B, fake_A, rec_B]
        comparison = torch.cat([
            denorm(real_A), denorm(fake_B), denorm(rec_A),
            denorm(real_B), denorm(fake_A), denorm(rec_B)
        ], dim=3)

        # Determine filename
        filename = f'epoch_{epoch+1}.png' if epoch is not None else 'sample.png'

        # Save image
        vutils.save_image(
            comparison,
            os.path.join(self.config.sample_dir, filename),
            nrow=1,
            normalize=False
        )

    def save_checkpoint(self, epoch):
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'G_AB': self.G_AB.state_dict(),
            'G_BA': self.G_BA.state_dict(),
            'D_A': self.D_A.state_dict(),
            'D_B': self.D_B.state_dict(),
            'optimizer_G': self.configimizer_G.state_dict(),
            'optimizer_D_A': self.configimizer_D_A.state_dict(),
            'optimizer_D_B': self.configimizer_D_B.state_dict()
        }, os.path.join(self.config.checkpoint_dir, f'checkpoint_{epoch+1}.pth'))
        print(f"Saved checkpoint at epoch {epoch+1}")

    def save_final_model(self):
        """Save final trained model."""
        final_model_path = os.path.join(self.config.checkpoint_dir, 'final_model.pth')
        torch.save({
            'G_AB': self.G_AB.state_dict(),
            'G_BA': self.G_BA.state_dict(),
            'D_A': self.D_A.state_dict(),
            'D_B': self.D_B.state_dict(),
            'training_config': {
                'ngf': self.config.ngf,
                'ndf': self.config.ndf,
                'n_residual_blocks': self.config.n_residual_blocks,
                'input_channels': self.config.input_channels,
                'output_channels': self.config.output_channels
            }
        }, final_model_path)
        print(f"Saved final model to {final_model_path}")

    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.G_AB.load_state_dict(checkpoint['G_AB'])
        self.G_BA.load_state_dict(checkpoint['G_BA'])
        self.D_A.load_state_dict(checkpoint['D_A'])
        self.D_B.load_state_dict(checkpoint['D_B'])

        self.configimizer_G.load_state_dict(checkpoint['optimizer_G'])
        self.configimizer_D_A.load_state_dict(checkpoint['optimizer_D_A'])
        self.configimizer_D_B.load_state_dict(checkpoint['optimizer_D_B'])

        self.start_epoch = checkpoint['epoch']
        print(f"Loaded checkpoint from epoch {start_epoch}")

    def train(self, domainA_loader, domainB_loader):
        """
        Main training loop.

        Args:
            train_dataloader_A: DataLoader for domain A images
            train_dataloader_B: DataLoader for domain B images
        """
        from itertools import cycle

        print("Starting training...")

        use_non_blocking = torch.cuda.is_available()

        for epoch in range(self.start_epoch, self.config.n_epochs):
            epoch_start_time = time.time()

            # Track epoch losses
            epoch_gen_losses = {'total': [], 'gan': [], 'cycle': [], 'identity': []}
            epoch_disc_losses = []

            for i, (real_A, real_B) in enumerate(zip(domainA_loader, cycle(domainB_loader))):
                # Move data to device
                real_A = real_A.to(self.device, non_blocking=use_non_blocking)
                real_B = real_B.to(self.device, non_blocking=use_non_blocking)

                # Train generators
                gen_losses = self.train_generators(real_A, real_B)

                # Train discriminators
                disc_losses = self.train_discriminators(
                    real_A, real_B,
                    gen_losses['fake_A'], gen_losses['fake_B']
                )

                # Track losses for epoch statistics
                epoch_gen_losses['total'].append(gen_losses['loss_G'])
                epoch_gen_losses['gan'].append(gen_losses['loss_GAN'])
                epoch_gen_losses['cycle'].append(gen_losses['loss_cycle'])
                epoch_gen_losses['identity'].append(gen_losses['loss_identity'])
                epoch_disc_losses.append(disc_losses['loss_D'])

                # Keep track of last batch data for sample images
                if i == len(domainA_loader) - 1:  # Last batch of the epoch
                    self.last_batch_data = {
                        'real_A': real_A,
                        'real_B': real_B,
                        'fake_A': gen_losses['fake_A'],
                        'fake_B': gen_losses['fake_B'],
                        'rec_A': gen_losses['rec_A'],
                        'rec_B': gen_losses['rec_B']
                    }

            # Calculate epoch time
            epoch_time = datetime.timedelta(seconds=time.time() - epoch_start_time)

            # Print epoch training statistics
            self.print_training_stats(epoch, epoch_gen_losses, epoch_disc_losses, epoch_time)

            # Update learning rates
            self.update_learning_rates()

            # Save model checkpoints and sample images
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_checkpoint(epoch)

                # Save sample images along with checkpoint
                if hasattr(self, 'last_batch_data'):
                    self.save_sample_images(
                        self.last_batch_data['real_A'],
                        self.last_batch_data['real_B'],
                        self.last_batch_data['fake_A'],
                        self.last_batch_data['fake_B'],
                        self.last_batch_data['rec_A'],
                        self.last_batch_data['rec_B'],
                        epoch=epoch
                    )

        # Save final model after training completes
        self.save_final_model()
        print("Training completed!")