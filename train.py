#!/usr/bin/env python3
import argparse
import os
import yaml
import torch

from data_loaders import create_data_loaders
from transform import create_transform
from trainer import Trainer


class Config:
    """Configuration class to provide attribute access to config dict."""
    def __init__(self, config_dict):
        for k, v in config_dict.items():
            setattr(self, k, v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml', help='Path to config file')
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config_dict = yaml.safe_load(f)

    config = Config(config_dict)

    # Setup
    transform = create_transform(config.image_size, config.alpha)
    domainA_loader, domainB_loader = create_data_loaders(
        config.domainA_path, config.domainB_path,
        config.batch_size, transform, config.num_workers
    )

    # Train
    trainer = Trainer(config)
    if config.load_path:
        trainer.load_checkpoint(config.load_path)

    trainer.train(domainA_loader, domainB_loader)

if __name__ == '__main__':
    main()