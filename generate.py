"""
Generate cartoon faces from a trained CVAE checkpoint.

Usage examples:

  # Generate with specific attributes (all 18 values):
  python generate.py --checkpoint checkpoints/cvae_epoch_099.pt \
      --attrs 1 0 1 2 0 6 2 5 7 50 1 8 6 11 2 1 2 0

  # Generate from random attributes sampled from the training set:
  python generate.py --checkpoint checkpoints/cvae_epoch_099.pt --random

  # Generate multiple diverse samples per condition:
  python generate.py --checkpoint checkpoints/cvae_epoch_099.pt --random \
      --num-samples 8 --num-conditions 4
"""

import argparse
import csv
import os
import random

import torch
from torchvision.utils import save_image

from train_cvae import CVAE


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    num_categories = ckpt["num_categories"]
    model_args = ckpt["args"]

    model = CVAE(
        num_categories_per_attr=num_categories,
        latent_dim=model_args["latent_dim"],
        cond_dim=model_args["cond_dim"],
        embed_dim=model_args["embed_dim"],
    ).to(device)

    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, num_categories


def main():
    parser = argparse.ArgumentParser(description="Generate cartoon faces with CVAE")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--output", default="generated.png")
    parser.add_argument("--attrs", type=int, nargs=18, default=None,
                        help="18 attribute values for conditional generation")
    parser.add_argument("--random", action="store_true",
                        help="Sample random conditions from the dataset CSV")
    parser.add_argument("--data-csv",
                        default="data/cartoonset100k/cartoon_faces_data.csv")
    parser.add_argument("--num-samples", type=int, default=8,
                        help="Number of diverse samples per condition")
    parser.add_argument("--num-conditions", type=int, default=4,
                        help="Number of different conditions (with --random)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, num_categories = load_model(args.checkpoint, device)

    if args.attrs is not None:
        attrs = torch.tensor([args.attrs], dtype=torch.long, device=device)
        images = model.generate(attrs, num_samples=args.num_samples)
        save_image(images, args.output, nrow=args.num_samples, padding=2)
        print(f"Saved {args.num_samples} samples to {args.output}")

    elif args.random:
        all_attrs = []
        with open(args.data_csv) as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                all_attrs.append([int(v) for v in row[1:]])

        indices = random.sample(range(len(all_attrs)), args.num_conditions)
        all_images = []
        for idx in indices:
            attrs = torch.tensor([all_attrs[idx]], dtype=torch.long, device=device)
            samples = model.generate(attrs, num_samples=args.num_samples)
            all_images.append(samples)

        all_images = torch.cat(all_images, dim=0)
        save_image(all_images, args.output, nrow=args.num_samples, padding=2)
        print(f"Saved {args.num_conditions}x{args.num_samples} samples to {args.output}")

    else:
        parser.error("Provide --attrs or --random")


if __name__ == "__main__":
    main()
