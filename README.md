# CVAE: Conditional Variational Autoencoder for Cartoon Face Generation

A PyTorch implementation of [Learning Structured Output Representation using Deep Conditional Generative Models](https://papers.nips.cc/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html) (Sohn et al., NeurIPS 2015) applied to conditional generation of cartoon faces from categorical facial attributes.

## Overview

This project trains a Conditional VAE to generate 128×128 cartoon face images conditioned on 18 categorical attributes (eye shape, hair style, face color, glasses, etc.) using the [CartoonSet-100k](https://google.github.io/cartoonset/) dataset.

The model learns a structured latent space where:
- The **prior network** p(z|x) encodes attribute-conditioned priors
- The **recognition network** q(z|x,y) encodes the posterior given both attributes and images
- The **generation network** p(y|x,z) decodes images from attributes and latent codes

Training uses a hybrid objective combining CVAE and Gaussian Stochastic Neural Network (GSNN) losses with KL annealing and free bits to prevent posterior collapse.

## Project Structure

```
cvae/
├── train_cvae.py               # Model architecture and training loop
├── generate.py                 # CLI generation from trained checkpoints
├── interactive_generate.ipynb  # Jupyter notebook with dropdown UI for generation
├── requirements.txt            # Python dependencies
├── cvae.pdf                    # Original paper
├── data/
│   └── cartoonset100k/
│       ├── cartoon_faces_data.csv   # 100k rows: filename + 18 attributes
│       └── cartoonset100k/          # Image files in subdirectories (0-9)
├── checkpoints/                # Saved model checkpoints (~252 MB each)
└── outputs/                    # Training sample visualizations
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.15+
- Pillow 9.0+
- matplotlib 3.5+ (for notebook visualization)
- ipywidgets 8.0+ (for interactive notebook)

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

The project uses [CartoonSet-100k](https://google.github.io/cartoonset/) with a CSV file mapping image filenames to 18 facial attributes:

| # | Attribute | Categories |
|---|-----------|------------|
| 0 | eye_angle | 3 (Small, Medium, Large) |
| 1 | eye_lashes | 2 (No, Yes) |
| 2 | eye_lid | 2 (No, Yes) |
| 3 | chin_length | 3 (Short, Medium, Long) |
| 4 | eyebrow_weight | 2 (Thin, Thick) |
| 5 | eyebrow_shape | 14 styles |
| 6 | eyebrow_thickness | 4 (Thinnest → Thickest) |
| 7 | face_shape | 7 shapes |
| 8 | facial_hair | 15 (None + 14 styles) |
| 9 | hair | 111 (Bald + 110 styles) |
| 10 | eye_color | 5 (Brown, Blue, Green, Gray, Black) |
| 11 | face_color | 11 tones |
| 12 | hair_color | 10 (Black, Brown, Blonde, Red, Gray, White, Blue, Green, Pink, Purple) |
| 13 | glasses | 12 (None + 11 styles) |
| 14 | glasses_color | 7 colors |
| 15 | eye_slant | 3 (Down, Neutral, Up) |
| 16 | eyebrow_width | 3 (Narrow, Medium, Wide) |
| 17 | eye_eyebrow_distance | 3 (Close, Medium, Far) |

## Training

```bash
python train_cvae.py \
    --data-csv data/cartoonset100k/cartoon_faces_data.csv \
    --image-root data/cartoonset100k/cartoonset100k \
    --output-dir outputs \
    --checkpoint-dir checkpoints \
    --epochs 100 \
    --batch-size 64 \
    --latent-dim 128 \
    --alpha 0.5
```

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--latent-dim` | 128 | Latent space dimensionality |
| `--cond-dim` | 256 | Condition encoding dimension |
| `--embed-dim` | 8 | Per-attribute embedding dimension |
| `--alpha` | 0.5 | Hybrid weight: 1.0 = pure CVAE, 0.0 = pure GSNN |
| `--kl-warmup` | 10 | KL annealing warmup epochs |
| `--free-bits` | 0.25 | Minimum nats per latent dimension (prevents prior collapse) |
| `--lr` | 1e-4 | Learning rate (Adam with cosine annealing) |
| `--batch-size` | 64 | Training batch size |
| `--img-size` | 128 | Image resolution |
| `--save-every` | 5 | Save model checkpoint every N epochs |
| `--sample-every` | 1 | Save sample images every N epochs |
| `--resume` | — | Path to checkpoint for resuming training |

Training saves:
- Model checkpoints to `checkpoints/`
- Reconstruction comparisons (`samples_epoch_*.png`) and diversity samples (`diversity_epoch_*.png`) to `outputs/`

## Generation

### Command Line

Generate cartoon faces from a trained checkpoint:

```bash
# Generate with specific attributes (all 18 values)
python generate.py --checkpoint checkpoints/cvae_epoch_049.pt \
    --attrs 1 0 1 2 0 6 2 5 7 50 1 8 6 11 2 1 2 0

# Generate multiple samples from random attribute combinations
python generate.py --checkpoint checkpoints/cvae_epoch_049.pt \
    --random --num-samples 8 --num-conditions 4

# Specify output path
python generate.py --checkpoint checkpoints/cvae_epoch_049.pt \
    --random --output my_faces.png
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | *(required)* | Path to `.pt` checkpoint file |
| `--attrs` | — | 18 integer attribute values for conditional generation |
| `--random` | — | Sample random conditions from the dataset CSV |
| `--num-samples` | 8 | Number of diverse samples per condition |
| `--num-conditions` | 4 | Number of different conditions (with `--random`) |
| `--output` | `generated.png` | Output image path |
| `--data-csv` | `data/cartoonset100k/cartoon_faces_data.csv` | CSV for random sampling |

### Interactive Notebook

For an interactive GUI with dropdown menus for each attribute:

```bash
jupyter notebook interactive_generate.ipynb
```

The notebook provides:
- Dropdown selectors for all 18 facial attributes with human-readable labels
- Adjustable number of samples (1–16)
- Temperature slider (0.1–10.0) to control generation diversity
- Real-time image generation on button click

## Architecture

```
Input: 18 categorical attributes (integers)
         │
    ConditionEncoder
    (18 embeddings × 8-dim → concat → MLP → 256-dim)
         │
    ┌────┴────────────────┐
    │                     │
Prior Network         Recognition Network
  p(z|x)               q(z|x,y)
  256 → μ_p, σ_p       256 + ImageEncoder(y) → μ_q, σ_q
    │                     │
    └─────────┬───────────┘
              │ reparameterization: z = μ + σ·ε
              z (128-dim)
              │
         ImageDecoder
         (256 + 128 → FC → 5× ConvTranspose2d → 128×128 RGB)
              │
        Generated Image
```

**ImageEncoder**: 5 convolutional blocks (3→64→128→256→512→512) with batch normalization, reducing spatial dimensions from 128×128 to 4×4, followed by a fully connected layer to 512 dimensions.

**ImageDecoder**: Mirrors the encoder with transposed convolutions (512→512→256→128→64→3), upsampling from 4×4 to 128×128 with a sigmoid output.

### Training Objective

The hybrid loss (Eq. 9 in the paper) combines CVAE and GSNN paths:

```
L = α · L_CVAE + (1 − α) · L_GSNN

L_CVAE = KL(q(z|x,y) ‖ p(z|x)) + MSE(y, ŷ_q)    # z sampled from posterior
L_GSNN = MSE(y, ŷ_p)                                # z sampled from prior
```

With α = 0.5 (default), gradient clipping (max norm 5.0), and cosine annealing learning rate schedule.

## References

- K. Sohn, H. Lee, X. Yan. "Learning Structured Output Representation using Deep Conditional Generative Models." NeurIPS 2015.
- CartoonSet dataset: https://google.github.io/cartoonset/
