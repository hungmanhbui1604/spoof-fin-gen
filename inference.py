import os, argparse, torch
from torch.utils.data import DataLoader
from torchvision import transforms
from models import Generator
from data_loaders import FingerprintDataset


def load_gen(path, key, device):
    model = torch.load(path, map_location=device)
    config = model['training_config']
    gen = Generator(
        input_channels=config['input_channels'],
        output_channels=config['output_channels'],
        ngf=config['ngf'],
        n_residual_blocks=config['n_residual_blocks']
    ).to(device)
    gen.load_state_dict(model[key])
    gen.eval()
    return gen


def translate(gen, input_dir, output_dir, device, batch_size):
    os.makedirs(output_dir, exist_ok=True)

    if device == torch.device('cuda'):
        use_cuda = True
    else:
        use_cuda = False

    # Create transform for inference (no random operations)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # Create dataset and dataloader
    dataset = FingerprintDataset(input_dir, transform)
    if len(dataset) == 0:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(dataset)} images in {input_dir}")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=use_cuda)

    denorm = transforms.Normalize((-1, -1, -1), (2, 2, 2))

    with torch.no_grad():
        for i, batch_imgs in enumerate(dataloader):
            batch_imgs = batch_imgs.to(device, non_blocking=use_cuda)
            gen_imgs = gen(batch_imgs)

            for j, gen_img in enumerate(gen_imgs):
                # Get original image path
                img_path = dataset.image_paths[i * batch_size + j]
                # Create output path
                rel_path = os.path.relpath(img_path, input_dir)
                out_path = os.path.join(output_dir, rel_path)
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                out_path = os.path.splitext(out_path)[0] + '.png'
                transforms.ToPILImage()(denorm(gen_img.cpu())).save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--domainA_path', required=True)
    parser.add_argument('--domainB_path', required=True)
    parser.add_argument('--outputA_path', required=True)
    parser.add_argument('--outputB_path', required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading generators from {args.model_path}")
    gen_AB = load_gen(args.model_path, 'G_AB', device)
    gen_BA = load_gen(args.model_path, 'G_BA', device)

    print("Translating A->B")
    translate(gen_AB, args.domainA_path, args.outputA_path, device, args.batch_size)

    print("Translating B->A")
    translate(gen_BA, args.domainB_path, args.outputB_path, device, args.batch_size)

    print("Done!")


if __name__ == '__main__':
    main()