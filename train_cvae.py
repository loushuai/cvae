"""
Conditional Variational Autoencoder (CVAE) for cartoon face generation.

Based on: "Learning Structured Output Representation using Deep Conditional
Generative Models" (Sohn et al., NeurIPS 2015).

Given 18 categorical face attributes as conditions, the model learns to
generate cartoon face images. At inference time, provide desired attributes
to sample new faces.

Architecture (following the paper's notation):
  - Prior network:       p_θ(z | x)        — maps conditions x to latent prior
  - Recognition network: q_φ(z | x, y)     — encodes conditions x + image y to posterior
  - Generation network:  p_θ(y | x, z)     — decodes conditions x + latent z to image y

Training objective (Eq. 5 in the paper):
  L_CVAE = -KL(q(z|x,y) || p(z|x)) + E_q[log p(y|x,z)]

We also support the hybrid objective (Eq. 9) that combines CVAE and GSNN losses.
"""

import argparse
import csv
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm
from PIL import Image


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CartoonFaceDataset(Dataset):
    """Loads cartoon face images with their 18 categorical attributes."""

    def __init__(self, csv_path, image_root, transform=None):
        self.image_root = Path(image_root)
        self.transform = transform

        self.names = []
        self.attributes = []
        self.num_categories = []  # max category index + 1 per attribute

        with open(csv_path) as f:
            reader = csv.reader(f)
            self.attr_names = next(reader)[1:]  # skip 'name' column
            for row in reader:
                self.names.append(row[0])
                self.attributes.append([int(v) for v in row[1:]])

        self.attributes_tensor = torch.tensor(self.attributes, dtype=torch.long)

        for i in range(18):
            col = self.attributes_tensor[:, i]
            self.num_categories.append(int(col.max().item()) + 1)

        # Build image path lookup: scan all subdirectories once
        self._path_index = {}
        subdirs = sorted(d for d in self.image_root.iterdir() if d.is_dir())
        for d in tqdm(subdirs, desc="Indexing images", leave=False):
            for f in d.iterdir():
                if f.suffix == ".png":
                    self._path_index[f.stem] = str(f)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = self._path_index[name]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        attrs = self.attributes_tensor[idx]
        return img, attrs


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------

class ConditionEncoder(nn.Module):
    """Encodes 18 categorical attributes into a dense condition vector.

    Each attribute is embedded, then all embeddings are concatenated and
    projected through a small MLP.
    """

    def __init__(self, num_categories_per_attr, embed_dim=8, cond_dim=256):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(n, embed_dim) for n in num_categories_per_attr
        ])
        total_embed = embed_dim * len(num_categories_per_attr)
        self.mlp = nn.Sequential(
            nn.Linear(total_embed, cond_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, attrs):
        """attrs: (B, 18) long tensor"""
        parts = [self.embeddings[i](attrs[:, i]) for i in range(attrs.size(1))]
        x = torch.cat(parts, dim=1)
        return self.mlp(x)


class ImageEncoder(nn.Module):
    """CNN encoder that maps an image to a flat feature vector."""

    def __init__(self, img_channels=3, feature_dim=512):
        super().__init__()
        # Input: (B, 3, 128, 128) -> output: (B, feature_dim)
        self.conv = nn.Sequential(
            # 128 -> 64
            nn.Conv2d(img_channels, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 64 -> 32
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 32 -> 16
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 16 -> 8
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            # 8 -> 4
            nn.Conv2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(512 * 4 * 4, feature_dim)

    def forward(self, x):
        h = self.conv(x)
        return self.fc(h.view(h.size(0), -1))


class ImageDecoder(nn.Module):
    """Transposed-CNN decoder that maps a vector to an image."""

    def __init__(self, input_dim, img_channels=3):
        super().__init__()
        self.fc = nn.Linear(input_dim, 512 * 4 * 4)
        self.deconv = nn.Sequential(
            # 4 -> 8
            nn.ConvTranspose2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            # 8 -> 16
            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 16 -> 32
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 32 -> 64
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 64 -> 128
            nn.ConvTranspose2d(64, img_channels, 4, 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.fc(x)
        h = h.view(h.size(0), 512, 4, 4)
        return self.deconv(h)


# ---------------------------------------------------------------------------
# CVAE Model
# ---------------------------------------------------------------------------

class CVAE(nn.Module):
    """Conditional Variational Autoencoder for cartoon face generation.

    Networks:
      Prior network       p(z|x):    condition -> (mu_p, logvar_p)
      Recognition network q(z|x,y):  condition + image -> (mu_q, logvar_q)
      Generation network  p(y|x,z):  condition + z -> image
    """

    def __init__(self, num_categories_per_attr, latent_dim=128,
                 cond_dim=256, img_feature_dim=512, embed_dim=8):
        super().__init__()
        self.latent_dim = latent_dim

        self.cond_encoder = ConditionEncoder(
            num_categories_per_attr, embed_dim=embed_dim, cond_dim=cond_dim
        )

        # Prior network: p(z | x) — only sees condition x
        self.prior_mu = nn.Linear(cond_dim, latent_dim)
        self.prior_logvar = nn.Linear(cond_dim, latent_dim)

        # Recognition network: q(z | x, y) — sees condition x AND image y
        self.image_encoder = ImageEncoder(img_channels=3, feature_dim=img_feature_dim)
        self.recog_fc = nn.Sequential(
            nn.Linear(cond_dim + img_feature_dim, 512),
            nn.ReLU(inplace=True),
        )
        self.recog_mu = nn.Linear(512, latent_dim)
        self.recog_logvar = nn.Linear(512, latent_dim)

        # Generation network: p(y | x, z) — decodes from condition x + latent z
        self.decoder = ImageDecoder(
            input_dim=cond_dim + latent_dim, img_channels=3
        )

    def encode_condition(self, attrs):
        return self.cond_encoder(attrs)

    def prior(self, cond):
        """Prior p(z|x)."""
        logvar = self.prior_logvar(cond)
        logvar = logvar.clamp(min=-4.0)
        return self.prior_mu(cond), logvar

    def recognition(self, cond, images):
        """Recognition (posterior) q(z|x,y)."""
        img_feat = self.image_encoder(images)
        h = self.recog_fc(torch.cat([cond, img_feat], dim=1))
        return self.recog_mu(h), self.recog_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, cond, z):
        """Generation p(y|x,z)."""
        return self.decoder(torch.cat([cond, z], dim=1))

    def forward(self, images, attrs):
        """Forward pass: returns reconstructed images and distribution params."""
        cond = self.encode_condition(attrs)

        # Recognition
        q_mu, q_logvar = self.recognition(cond, images)
        z_q = self.reparameterize(q_mu, q_logvar)

        # Prior
        p_mu, p_logvar = self.prior(cond)

        # GSNN path: sample from prior
        z_p = self.reparameterize(p_mu, p_logvar)

        # Decode from both paths
        recon_q = self.decode(cond, z_q)  # CVAE reconstruction
        recon_p = self.decode(cond, z_p)  # GSNN reconstruction

        return recon_q, recon_p, q_mu, q_logvar, p_mu, p_logvar

    @torch.no_grad()
    def generate(self, attrs, num_samples=1, temperature=1.0):
        """Generate images from conditions by sampling z ~ p(z|x).

        Args:
            temperature: Directly scales the noise added to the prior mean,
                         bypassing the learned std so it works even when the
                         prior variance has collapsed.
        """
        self.eval()
        cond = self.encode_condition(attrs)
        if num_samples > 1:
            cond = cond.repeat(num_samples, 1)
        mu, _ = self.prior(cond)
        eps = torch.randn_like(mu)
        z = mu + temperature * eps
        return self.decode(cond, z)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def kl_divergence(q_mu, q_logvar, p_mu, p_logvar, free_bits=0.25):
    """KL(q || p) for two diagonal Gaussians with free-bits minimum.

    free_bits: minimum nats per latent dimension. Prevents the model from
    zeroing out the KL, which would cause the decoder to ignore z entirely
    (posterior/prior collapse).
    """
    kl = 0.5 * (
        p_logvar - q_logvar - 1
        + (q_logvar.exp() + (q_mu - p_mu).pow(2)) / p_logvar.exp()
    )
    # Free bits: per-dimension floor so each z dimension carries some info
    kl = kl.clamp(min=free_bits)
    return kl.sum(dim=1).mean()


def reconstruction_loss(recon, target):
    """Per-pixel MSE loss (equivalent to Gaussian likelihood with fixed variance)."""
    return F.mse_loss(recon, target, reduction="mean")


def cvae_loss(recon_q, recon_p, images, q_mu, q_logvar, p_mu, p_logvar,
              alpha=0.5, kl_weight=1.0, free_bits=0.25):
    """Hybrid objective: α * L_CVAE + (1-α) * L_GSNN (Eq. 9 in the paper).

    α=1.0 → pure CVAE, α=0.0 → pure GSNN.
    """
    kl = kl_divergence(q_mu, q_logvar, p_mu, p_logvar, free_bits=free_bits)
    recon_cvae = reconstruction_loss(recon_q, images)
    recon_gsnn = reconstruction_loss(recon_p, images)

    loss_cvae = kl_weight * kl + recon_cvae
    loss_gsnn = recon_gsnn
    loss = alpha * loss_cvae + (1 - alpha) * loss_gsnn

    return loss, {
        "loss": loss.item(),
        "kl": kl.item(),
        "recon_cvae": recon_cvae.item(),
        "recon_gsnn": recon_gsnn.item(),
    }


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def save_samples(model, dataset, device, epoch, output_dir, num_images=16):
    """Generate and save sample images."""
    model.eval()
    indices = random.sample(range(len(dataset)), num_images)
    imgs = []
    attrs_list = []
    for idx in indices:
        img, attrs = dataset[idx]
        imgs.append(img)
        attrs_list.append(attrs)

    real_imgs = torch.stack(imgs).to(device)
    attrs_batch = torch.stack(attrs_list).to(device)

    generated = model.generate(attrs_batch)

    # Top row: real, bottom row: generated
    comparison = torch.cat([real_imgs, generated], dim=0)
    nrow = num_images
    save_image(
        comparison,
        os.path.join(output_dir, f"samples_epoch_{epoch:03d}.png"),
        nrow=nrow, padding=2,
    )
    model.train()


def save_random_generations(model, dataset, device, epoch, output_dir,
                            num_per_condition=4, num_conditions=4):
    """For a few conditions, generate multiple samples to show diversity."""
    model.eval()
    indices = random.sample(range(len(dataset)), num_conditions)
    all_images = []

    for idx in indices:
        _, attrs = dataset[idx]
        attrs_batch = attrs.unsqueeze(0).to(device)
        samples = model.generate(attrs_batch, num_samples=num_per_condition)
        all_images.append(samples)

    all_images = torch.cat(all_images, dim=0)
    save_image(
        all_images,
        os.path.join(output_dir, f"diversity_epoch_{epoch:03d}.png"),
        nrow=num_per_condition, padding=2,
    )
    model.train()


# ---------------------------------------------------------------------------
# KL annealing schedule
# ---------------------------------------------------------------------------

def kl_annealing_weight(epoch, warmup_epochs=10):
    """Linear warmup of KL weight to avoid posterior collapse."""
    if epoch >= warmup_epochs:
        return 1.0
    return epoch / warmup_epochs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train CVAE on CartoonSet100k")
    parser.add_argument("--data-csv",
                        default="data/cartoonset100k/cartoon_faces_data.csv")
    parser.add_argument("--image-root",
                        default="data/cartoonset100k/cartoonset100k")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--checkpoint-dir", default="checkpoints")

    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--cond-dim", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=8)

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Hybrid weight: 1.0=pure CVAE, 0.0=pure GSNN")
    parser.add_argument("--kl-warmup", type=int, default=10,
                        help="Epochs for linear KL annealing")
    parser.add_argument("--free-bits", type=float, default=0.25,
                        help="Minimum nats per latent dim (prevents prior collapse)")

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Data ---
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ])

    dataset = CartoonFaceDataset(args.data_csv, args.image_root, transform)
    print(f"Dataset size: {len(dataset)}")
    print(f"Attributes: {dataset.attr_names}")
    print(f"Categories per attribute: {dataset.num_categories}")

    train_size = int(0.95 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # --- Model ---
    model = CVAE(
        num_categories_per_attr=dataset.num_categories,
        latent_dim=args.latent_dim,
        cond_dim=args.cond_dim,
        embed_dim=args.embed_dim,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    # --- Training loop ---
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_metrics = {"loss": 0, "kl": 0, "recon_cvae": 0, "recon_gsnn": 0}
        num_batches = 0
        t0 = time.time()

        kl_w = kl_annealing_weight(epoch, args.kl_warmup)

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:3d}/{args.epochs} [train]",
            leave=False,
            dynamic_ncols=True,
        )
        for images, attrs in pbar:
            images = images.to(device)
            attrs = attrs.to(device)

            recon_q, recon_p, q_mu, q_logvar, p_mu, p_logvar = model(images, attrs)
            loss, metrics = cvae_loss(
                recon_q, recon_p, images,
                q_mu, q_logvar, p_mu, p_logvar,
                alpha=args.alpha, kl_weight=kl_w,
                free_bits=args.free_bits,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k in epoch_metrics:
                epoch_metrics[k] += metrics[k]
            num_batches += 1

            pbar.set_postfix(
                loss=f"{metrics['loss']:.4f}",
                kl=f"{metrics['kl']:.4f}",
                rc=f"{metrics['recon_cvae']:.4f}",
            )

        scheduler.step()

        for k in epoch_metrics:
            epoch_metrics[k] /= num_batches

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"loss={epoch_metrics['loss']:.4f} "
            f"kl={epoch_metrics['kl']:.4f} "
            f"recon_cvae={epoch_metrics['recon_cvae']:.4f} "
            f"recon_gsnn={epoch_metrics['recon_gsnn']:.4f} | "
            f"kl_w={kl_w:.3f} lr={scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.1f}s"
        )

        # --- Validation ---
        model.eval()
        val_metrics = {"loss": 0, "kl": 0, "recon_cvae": 0, "recon_gsnn": 0}
        val_batches = 0
        with torch.no_grad():
            val_pbar = tqdm(
                val_loader,
                desc=f"Epoch {epoch:3d}/{args.epochs} [val]  ",
                leave=False,
                dynamic_ncols=True,
            )
            for images, attrs in val_pbar:
                images = images.to(device)
                attrs = attrs.to(device)
                recon_q, recon_p, q_mu, q_logvar, p_mu, p_logvar = model(images, attrs)
                _, metrics = cvae_loss(
                    recon_q, recon_p, images,
                    q_mu, q_logvar, p_mu, p_logvar,
                    alpha=args.alpha, kl_weight=kl_w,
                    free_bits=args.free_bits,
                )
                for k in val_metrics:
                    val_metrics[k] += metrics[k]
                val_batches += 1

        for k in val_metrics:
            val_metrics[k] /= max(val_batches, 1)

        print(
            f"  Val   | "
            f"loss={val_metrics['loss']:.4f} "
            f"kl={val_metrics['kl']:.4f} "
            f"recon_cvae={val_metrics['recon_cvae']:.4f} "
            f"recon_gsnn={val_metrics['recon_gsnn']:.4f}"
        )

        # --- Save samples ---
        if (epoch + 1) % args.sample_every == 0:
            save_samples(model, dataset, device, epoch, args.output_dir)
            save_random_generations(model, dataset, device, epoch, args.output_dir)

        # --- Save checkpoint ---
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            ckpt_path = os.path.join(
                args.checkpoint_dir, f"cvae_epoch_{epoch:03d}.pt"
            )
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "args": vars(args),
                "num_categories": dataset.num_categories,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    print("Training complete.")


if __name__ == "__main__":
    main()
