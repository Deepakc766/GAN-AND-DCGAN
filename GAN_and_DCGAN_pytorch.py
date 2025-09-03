# """
# GAN and DCGAN - Full implementation (single-file)
# Author: ChatGPT (for Deepak)

# Features:
# - PyTorch implementation of a simple MLP GAN and a DCGAN (convolutional) generator/discriminator
# - Supports MNIST and CIFAR10/64 datasets via torchvision
# - Training loop with logging, image sampling, checkpoint saving
# - Command-line flags to pick model, dataset, hyperparameters

# How to use (example):
#     pip install torch torchvision matplotlib tqdm
#     python GAN_and_DCGAN_pytorch.py --model dcgan --dataset cifar10 --epochs 50 --batch-size 128 --nz 100

# Outputs:
# - samples/ : generated image grids every "save_every" epochs
# - checkpoints/ : saved model checkpoints

# Notes:
# - Designed to be readable and easy to experiment with.
# - Default device is CUDA if available.

# """

# import os
# import argparse
# from math import sqrt
# from tqdm import tqdm
# import numpy as np
# from pathlib import Path

# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# import torchvision
# from torchvision import transforms
# from torchvision.utils import make_grid, save_image

# # ---------------------- Utilities ----------------------

# def weights_init_normal(m):
#     classname = m.__class__.__name__
#     if classname.find('Conv') != -1:
#         nn.init.normal_(m.weight.data, 0.0, 0.02)
#     elif classname.find('BatchNorm') != -1:
#         nn.init.normal_(m.weight.data, 1.0, 0.02)
#         nn.init.constant_(m.bias.data, 0)
#     elif classname.find('Linear') != -1:
#         nn.init.normal_(m.weight.data, 0.0, 0.02)
#         if m.bias is not None:
#             nn.init.constant_(m.bias.data, 0)


# def sample_noise(batch_size, nz, device):
#     return torch.randn(batch_size, nz, device=device)


# # ---------------------- Models ----------------------
# # Simple MLP GAN (for MNIST-like 28x28 grayscale)
# class MLPGenerator(nn.Module):
#     def __init__(self, nz=100, ngf=128, nc=1, img_size=28):
#         super().__init__()
#         self.img_size = img_size
#         self.nc = nc
#         self.main = nn.Sequential(
#             nn.Linear(nz, ngf),
#             nn.BatchNorm1d(ngf),
#             nn.ReLU(True),

#             nn.Linear(ngf, ngf*2),
#             nn.BatchNorm1d(ngf*2),
#             nn.ReLU(True),

#             nn.Linear(ngf*2, ngf*4),
#             nn.BatchNorm1d(ngf*4),
#             nn.ReLU(True),

#             nn.Linear(ngf*4, nc * img_size * img_size),
#             nn.Tanh()
#         )

#     def forward(self, z):
#         out = self.main(z)
#         out = out.view(z.size(0), self.nc, self.img_size, self.img_size)
#         return out


# class MLPDiscriminator(nn.Module):
#     def __init__(self, ndf=128, nc=1, img_size=28):
#         super().__init__()
#         self.img_size = img_size
#         self.nc = nc
#         self.main = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(nc * img_size * img_size, ndf*4),
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Linear(ndf*4, ndf*2),
#             nn.LeakyReLU(0.2, inplace=True),

#             nn.Linear(ndf*2, 1),
#             nn.Sigmoid()
#         )

#     def forward(self, img):
#         return self.main(img).view(-1, 1).squeeze(1)


# # DCGAN models (for 32x32 or 64x64 images)
# class DCGANGenerator(nn.Module):
#     def __init__(self, nz=100, ngf=64, nc=3, img_size=32):
#         super().__init__()
#         self.nz = nz
#         # architecture depends on img_size
#         assert img_size in (32, 64), 'DCGAN generator supports 32 or 64'
#         if img_size == 32:
#             # input Z -> (ngf*8) x 4 x 4
#             self.main = nn.Sequential(
#                 nn.ConvTranspose2d(nz, ngf*8, 4, 1, 0, bias=False),
#                 nn.BatchNorm2d(ngf*8),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ngf*4),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ngf*2),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ngf),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf, nc, 3, 1, 1, bias=False),
#                 nn.Tanh()
#             )
#         else:  # 64
#             self.main = nn.Sequential(
#                 nn.ConvTranspose2d(nz, ngf*8, 4, 1, 0, bias=False),
#                 nn.BatchNorm2d(ngf*8),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ngf*4),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ngf*2),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ngf),
#                 nn.ReLU(True),

#                 nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
#                 nn.Tanh()
#             )

#     def forward(self, z):
#         # z: (batch, nz) or (batch, nz, 1, 1)
#         if z.dim() == 2:
#             z = z.view(z.size(0), z.size(1), 1, 1)
#         return self.main(z)


# class DCGANDiscriminator(nn.Module):
#     def __init__(self, ndf=64, nc=3, img_size=32):
#         super().__init__()
#         assert img_size in (32, 64), 'DCGAN discriminator supports 32 or 64'
#         if img_size == 32:
#             self.main = nn.Sequential(
#                 nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ndf*2),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ndf*4),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ndf*8),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf*8, 1, 4, 1, 0, bias=False),
#                 nn.Sigmoid()
#             )
#         else:  # 64
#             self.main = nn.Sequential(
#                 nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ndf*2),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ndf*4),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False),
#                 nn.BatchNorm2d(ndf*8),
#                 nn.LeakyReLU(0.2, inplace=True),

#                 nn.Conv2d(ndf*8, 1, 4, 1, 0, bias=False),
#                 nn.Sigmoid()
#             )

#     def forward(self, img):
#         out = self.main(img)
#         return out.view(-1, 1).squeeze(1)


# # ---------------------- Dataset loader ----------------------
# def get_dataloader(dataset_name, batch_size, img_size, root='./data'):
#     if dataset_name.lower() == 'mnist':
#         nc = 1
#         transform = transforms.Compose([
#             transforms.Resize(img_size),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5,), (0.5,))
#         ])
#         ds = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=transform)
#         loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
#         return loader, nc

#     elif dataset_name.lower() == 'cifar10':
#         nc = 3
#         transform = transforms.Compose([
#             transforms.Resize(img_size),
#             transforms.CenterCrop(img_size),
#             transforms.ToTensor(),
#             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
#         ])
#         ds = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
#         loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
#         return loader, nc

#     else:
#         raise ValueError('Unsupported dataset: ' + dataset_name)


# # ---------------------- Training ----------------------

# def train(args):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print('Device:', device)

#     # dataset
#     dataloader, nc = get_dataloader(args.dataset, args.batch_size, args.img_size)

#     # Create models
#     if args.model == 'mlp':
#         G = MLPGenerator(nz=args.nz, ngf=args.ngf, nc=nc, img_size=args.img_size).to(device)
#         D = MLPDiscriminator(ndf=args.ndf, nc=nc, img_size=args.img_size).to(device)
#     elif args.model == 'dcgan':
#         G = DCGANGenerator(nz=args.nz, ngf=args.ngf, nc=nc, img_size=args.img_size).to(device)
#         D = DCGANDiscriminator(ndf=args.ndf, nc=nc, img_size=args.img_size).to(device)
#     else:
#         raise ValueError('Unknown model: ' + args.model)

#     G.apply(weights_init_normal)
#     D.apply(weights_init_normal)

#     criterion = nn.BCELoss()
#     optimizerD = optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
#     optimizerG = optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

#     fixed_noise = sample_noise(64, args.nz, device)

#     sample_dir = Path('samples')
#     ckpt_dir = Path('checkpoints')
#     sample_dir.mkdir(parents=True, exist_ok=True)
#     ckpt_dir.mkdir(parents=True, exist_ok=True)

#     real_label = 1.
#     fake_label = 0.

#     print('Starting training...')
#     for epoch in range(1, args.epochs + 1):
#         epoch_d_loss = 0.0
#         epoch_g_loss = 0.0
#         pbar = tqdm(enumerate(dataloader), total=len(dataloader))
#         for i, (imgs, _) in pbar:
#             batch_size = imgs.size(0)
#             imgs = imgs.to(device)

#             # ---------------------
#             #  Train Discriminator
#             # ---------------------
#             D.zero_grad()
#             label = torch.full((batch_size,), real_label, device=device)
#             output_real = D(imgs)
#             lossD_real = criterion(output_real, label)
#             lossD_real.backward()

#             noise = sample_noise(batch_size, args.nz, device)
#             fake = G(noise)
#             label.fill_(fake_label)
#             output_fake = D(fake.detach())
#             lossD_fake = criterion(output_fake, label)
#             lossD_fake.backward()

#             lossD = lossD_real + lossD_fake
#             optimizerD.step()

#             # -----------------
#             #  Train Generator
#             # -----------------
#             G.zero_grad()
#             label.fill_(real_label)  # generator wants discriminator to believe generated are real
#             output_fake_for_G = D(fake)
#             lossG = criterion(output_fake_for_G, label)
#             lossG.backward()
#             optimizerG.step()

#             epoch_d_loss += lossD.item()
#             epoch_g_loss += lossG.item()

#             if (i + 1) % args.print_every == 0:
#                 pbar.set_description(f"E{epoch}/{args.epochs} | D_loss: {lossD.item():.4f} | G_loss: {lossG.item():.4f}")

#         # Logging average losses
#         avg_d = epoch_d_loss / len(dataloader)
#         avg_g = epoch_g_loss / len(dataloader)
#         print(f"Epoch {epoch} complete. Avg D loss: {avg_d:.4f}, Avg G loss: {avg_g:.4f}")

#         # Save samples
#         if epoch % args.save_every == 0 or epoch == 1:
#             with torch.no_grad():
#                 fixed = G(fixed_noise)
#                 # Denormalize from [-1,1] to [0,1]
#                 img_grid = make_grid(fixed, nrow=8, normalize=True, scale_each=True)
#                 save_image(img_grid, sample_dir / f"epoch_{epoch:04d}.png")

#         # Save checkpoints
#         if epoch % args.ckpt_every == 0 or epoch == args.epochs:
#             torch.save({'G_state': G.state_dict(), 'D_state': D.state_dict(), 'args': vars(args)}, ckpt_dir / f"gan_epoch_{epoch:04d}.pt")

#     print('Training finished.')


# # ---------------------- CLI ----------------------

# def parse_args():
#     p = argparse.ArgumentParser(description='Train GAN or DCGAN (PyTorch)')
#     p.add_argument('--model', choices=['mlp', 'dcgan'], default='dcgan', help='Which model to train')
#     p.add_argument('--dataset', choices=['mnist', 'cifar10'], default='cifar10')
#     p.add_argument('--img-size', type=int, default=32, help='Image size (32 or 64 for dcgan)')
#     p.add_argument('--epochs', type=int, default=25)
#     p.add_argument('--batch-size', type=int, default=128)
#     p.add_argument('--lr', type=float, default=2e-4)
#     p.add_argument('--beta1', type=float, default=0.5)
#     p.add_argument('--nz', type=int, default=100, help='Latent vector size')
#     p.add_argument('--ngf', type=int, default=64, help='Generator feature multiplier')
#     p.add_argument('--ndf', type=int, default=64, help='Discriminator feature multiplier')
#     p.add_argument('--save-every', type=int, default=1, help='Save sample images every N epochs')
#     p.add_argument('--ckpt-every', type=int, default=5, help='Save checkpoints every N epochs')
#     p.add_argument('--print-every', type=int, default=100, help='Print progress every N batches')
#     return p.parse_args()


# if __name__ == '__main__':
#     args = parse_args()
#     # simple argument checks
#     if args.model == 'dcgan' and args.img_size not in (32, 64):
#         raise SystemExit('For dcgan choose --img-size 32 or 64')
#     if args.model == 'mlp' and args.img_size != 28 and args.dataset == 'mnist':
#         print('Warning: MLP configured for 28x28 images (MNIST).')

#     train(args)








"""
Bayesian GAN/DCGAN with SGLD & SGHMC (PyTorch, single-file)
Author: ChatGPT (for Deepak)

What you get:
- MLP GAN and DCGAN architectures
- Bayesian training via SGLD (Stochastic Gradient Langevin Dynamics) and SGHMC (Stochastic Gradient Hamiltonian Monte Carlo)
- Gaussian weight prior via L2 (weight_decay) + injected noise consistent with Langevin dynamics
- Burn-in + thinning; posterior weight snapshotting for ensembles/uncertainty
- Image sampling, checkpointing, and simple posterior predictive sampling

Quickstart:
    pip install torch torchvision tqdm matplotlib

    # Standard (non-Bayesian) DCGAN on CIFAR-10
    python Bayesian_GAN_and_DCGAN_SGLD_SGHMC.py --model dcgan --dataset cifar10 --epochs 25

    # Bayesian DCGAN with SGLD
    python Bayesian_GAN_and_DCGAN_SGLD_SGHMC.py --model dcgan --dataset cifar10 \
        --bayes sgld --sgld-noise-scale 1.0 --burnin-epochs 5 --thin 500 --epochs 25

    # Bayesian MLP GAN with SGLD on MNIST
    python Bayesian_GAN_and_DCGAN_SGLD_SGHMC.py --model mlp --dataset mnist \
        --bayes sgld --epochs 25 --img-size 28

Notes:
- SGLD update: \theta <- \theta - lr * (dL/d\theta + lambda*\theta) + sqrt(2 * lr * T) * N(0, I)
  Here T is set via --sgld-noise-scale (default 1.0). weight_decay controls Gaussian prior precision.
- SGHMC provided as a basic variant with friction; for robustness start with SGLD.
- After burn-in, the script saves weight snapshots every --thin steps for posterior ensembles.
"""

import os
import argparse
from pathlib import Path
from math import sqrt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

# ---------------------- Utilities ----------------------

def weights_init_normal(m):
    classname = m.__class__.__name__
    if hasattr(m, 'weight') and m.weight is not None:
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0)
        elif classname.find('Linear') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0)


def sample_noise(batch_size, nz, device):
    return torch.randn(batch_size, nz, device=device)


# ---------------------- Models ----------------------
class MLPGenerator(nn.Module):
    def __init__(self, nz=100, ngf=128, nc=1, img_size=28):
        super().__init__()
        self.img_size = img_size
        self.nc = nc
        self.main = nn.Sequential(
            nn.Linear(nz, ngf), nn.BatchNorm1d(ngf), nn.ReLU(True),
            nn.Linear(ngf, ngf*2), nn.BatchNorm1d(ngf*2), nn.ReLU(True),
            nn.Linear(ngf*2, ngf*4), nn.BatchNorm1d(ngf*4), nn.ReLU(True),
            nn.Linear(ngf*4, nc * img_size * img_size), nn.Tanh()
        )
    def forward(self, z):
        out = self.main(z)
        return out.view(z.size(0), self.nc, self.img_size, self.img_size)


class MLPDiscriminator(nn.Module):
    def __init__(self, ndf=128, nc=1, img_size=28):
        super().__init__()
        self.main = nn.Sequential(
            nn.Flatten(),
            nn.Linear(nc*img_size*img_size, ndf*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(ndf*4, ndf*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(ndf*2, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.main(x).view(-1)


class DCGANGenerator(nn.Module):
    def __init__(self, nz=100, ngf=64, nc=3, img_size=32):
        super().__init__()
        assert img_size in (32, 64)
        if img_size == 32:
            self.main = nn.Sequential(
                nn.ConvTranspose2d(nz, ngf*8, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf*8), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf*4), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf*2), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True),
                nn.ConvTranspose2d(ngf, nc, 3, 1, 1, bias=False), nn.Tanh()
            )
        else:
            self.main = nn.Sequential(
                nn.ConvTranspose2d(nz, ngf*8, 4, 1, 0, bias=False), nn.BatchNorm2d(ngf*8), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf*4), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf*2), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False), nn.BatchNorm2d(ngf), nn.ReLU(True),
                nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False), nn.Tanh()
            )
    def forward(self, z):
        if z.dim() == 2:
            z = z.view(z.size(0), z.size(1), 1, 1)
        return self.main(z)


class DCGANDiscriminator(nn.Module):
    def __init__(self, ndf=64, nc=3, img_size=32):
        super().__init__()
        assert img_size in (32, 64)
        self.main = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf*8), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*8, 1, 4, 1, 0, bias=False), nn.Sigmoid()
        )
    def forward(self, x):
        return self.main(x).view(-1)


# ---------------------- Datasets ----------------------

def get_dataloader(dataset, batch_size, img_size, root='./data'):
    if dataset == 'mnist':
        nc = 1
        transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        ds = torchvision.datasets.MNIST(root, train=True, download=True, transform=transform)
    elif dataset == 'cifar10':
        nc = 3
        transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        ds = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=transform)
    else:
        raise ValueError('dataset must be mnist or cifar10')
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True), nc


# ---------------------- Bayesian Optimizers ----------------------
class SGLD(optim.Optimizer):
    """Stochastic Gradient Langevin Dynamics.
    Adds Gaussian noise proportional to sqrt(2 * lr * T).
    weight_decay acts as Gaussian prior precision (L2).
    """
    def __init__(self, params, lr=2e-4, weight_decay=0.0, noise_scale=1.0):
        defaults = dict(lr=lr, weight_decay=weight_decay, noise_scale=noise_scale)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            wd = group['weight_decay']
            ns = group['noise_scale']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if wd != 0:
                    grad = grad.add(p, alpha=wd)
                noise = torch.randn_like(p) * ( (2.0 * lr * ns) ** 0.5 )
                p.add_(grad, alpha=-lr)
                p.add_(noise)


class SGHMC(optim.Optimizer):
    """Minimal SGHMC with friction and injected noise.
    v <- (1 - alpha)*v - lr*grad + sqrt(2*alpha*lr*T)*N(0,I)
    theta <- theta + v
    """
    def __init__(self, params, lr=2e-4, weight_decay=0.0, noise_scale=1.0, momentum_decay=0.05):
        defaults = dict(lr=lr, weight_decay=weight_decay, noise_scale=noise_scale, momentum_decay=momentum_decay)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group['params']:
                self.state[p]['v'] = torch.zeros_like(p)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group['lr']
            wd = group['weight_decay']
            ns = group['noise_scale']
            alpha = group['momentum_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                v = self.state[p]['v']
                grad = p.grad
                if wd != 0:
                    grad = grad.add(p, alpha=wd)
                noise = torch.randn_like(p) * ( (2.0 * alpha * lr * ns) ** 0.5 )
                v.mul_(1 - alpha).add_(grad, alpha=-lr).add_(noise)
                p.add_(v)


# ---------------------- Training helpers ----------------------

def make_models(args, nc, device):
    if args.model == 'mlp':
        G = MLPGenerator(args.nz, args.ngf, nc, args.img_size).to(device)
        D = MLPDiscriminator(args.ndf, nc, args.img_size).to(device)
    else:
        G = DCGANGenerator(args.nz, args.ngf, nc, args.img_size).to(device)
        D = DCGANDiscriminator(args.ndf, nc, args.img_size).to(device)
    G.apply(weights_init_normal)
    D.apply(weights_init_normal)
    return G, D


def make_optimizers(G, D, args):
    if args.bayes == 'sgld':
        optG = SGLD(G.parameters(), lr=args.lr_g, weight_decay=args.weight_decay_g, noise_scale=args.sgld_noise_scale)
        optD = SGLD(D.parameters(), lr=args.lr_d, weight_decay=args.weight_decay_d, noise_scale=args.sgld_noise_scale)
    elif args.bayes == 'sghmc':
        optG = SGHMC(G.parameters(), lr=args.lr_g, weight_decay=args.weight_decay_g, noise_scale=args.sgld_noise_scale, momentum_decay=args.sghmc_alpha)
        optD = SGHMC(D.parameters(), lr=args.lr_d, weight_decay=args.weight_decay_d, noise_scale=args.sgld_noise_scale, momentum_decay=args.sghmc_alpha)
    else:
        optG = optim.Adam(G.parameters(), lr=args.lr_g, betas=(args.beta1, 0.999), weight_decay=args.weight_decay_g)
        optD = optim.Adam(D.parameters(), lr=args.lr_d, betas=(args.beta1, 0.999), weight_decay=args.weight_decay_d)
    return optG, optD


def save_samples(G, fixed_noise, epoch, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        imgs = G(fixed_noise).detach()
        grid = make_grid(imgs, nrow=8, normalize=True, scale_each=True)
        save_image(grid, outdir / f"epoch_{epoch:04d}.png")


def save_checkpoint(G, D, args, epoch, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    torch.save({'G': G.state_dict(), 'D': D.state_dict(), 'args': vars(args), 'epoch': epoch}, outdir / f"ckpt_{epoch:04d}.pt")


# ---------------------- Main train loop ----------------------

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataloader, nc = get_dataloader(args.dataset, args.batch_size, args.img_size)
    G, D = make_models(args, nc, device)
    optG, optD = make_optimizers(G, D, args)
    criterion = nn.BCELoss()

    real_label = 1.0
    fake_label = 0.0
    fixed_noise = sample_noise(64, args.nz, device)

    # Posterior snapshot bookkeeping
    snapshots_dir = Path('snapshots')
    samples_dir = Path('samples_bayes' if args.bayes != 'none' else 'samples')
    ckpt_dir = Path('checkpoints_bayes' if args.bayes != 'none' else 'checkpoints')
    snapshots_dir.mkdir(exist_ok=True)

    global_step = 0

    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for imgs, _ in pbar:
            imgs = imgs.to(device)
            bsz = imgs.size(0)

            # ==== Train D ====
            D.zero_grad(set_to_none=True)
            # real
            labels = torch.full((bsz,), real_label, dtype=torch.float, device=device)
            out_real = D(imgs)
            loss_real = criterion(out_real, labels)
            loss_real.backward()
            # fake
            z = sample_noise(bsz, args.nz, device)
            fake = G(z).detach()
            labels.fill_(fake_label)
            out_fake = D(fake)
            loss_fake = criterion(out_fake, labels)
            loss_fake.backward()
            lossD = loss_real + loss_fake
            optD.step()

            # ==== Train G ====
            G.zero_grad(set_to_none=True)
            z = sample_noise(bsz, args.nz, device)
            fake = G(z)
            labels.fill_(real_label)
            out = D(fake)
            lossG = criterion(out, labels)
            lossG.backward()
            optG.step()

            global_step += 1

            # Langevin/SGHMC snapshots after burn-in and at thinning interval
            if args.bayes != 'none' and epoch > args.burnin_epochs and (global_step % args.thin == 0):
                # save generator weight sample as a posterior draw
                snap_path = snapshots_dir / f"G_step{global_step}.pt"
                torch.save(G.state_dict(), snap_path)

        # per-epoch logging and saving
        save_samples(G, fixed_noise, epoch, samples_dir)
        if (epoch % args.ckpt_every == 0) or (epoch == args.epochs):
            save_checkpoint(G, D, args, epoch, ckpt_dir)

    print('Training complete.')

    # Optional: posterior predictive ensemble sampling
    if args.pp_ensemble > 0 and args.bayes != 'none':
        ensemble_dir = Path('ensemble_samples')
        ensemble_dir.mkdir(exist_ok=True)
        snaps = sorted(snapshots_dir.glob('G_step*.pt'))[-args.pp_ensemble:]
        if len(snaps) == 0:
            print('No snapshots captured; increase training time or lower --thin.')
        else:
            with torch.no_grad():
                z = sample_noise(64, args.nz, device)
                for i, sp in enumerate(snaps, 1):
                    G.load_state_dict(torch.load(sp, map_location=device))
                    imgs = G(z)
                    grid = make_grid(imgs, nrow=8, normalize=True, scale_each=True)
                    save_image(grid, ensemble_dir / f"pp_sample_{i:02d}.png")
            print(f"Saved {len(snaps)} posterior predictive grids to {ensemble_dir}/")


# ---------------------- CLI ----------------------

def parse_args():
    ap = argparse.ArgumentParser(description='Bayesian GAN/DCGAN with SGLD/SGHMC (PyTorch)')
    ap.add_argument('--model', choices=['mlp', 'dcgan'], default='dcgan')
    ap.add_argument('--dataset', choices=['mnist', 'cifar10'], default='cifar10')
    ap.add_argument('--img-size', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--nz', type=int, default=100)
    ap.add_argument('--ngf', type=int, default=64)
    ap.add_argument('--ndf', type=int, default=64)

    # Bayes controls
    ap.add_argument('--bayes', choices=['none', 'sgld', 'sghmc'], default='sgld')
    ap.add_argument('--weight-decay-g', type=float, default=1e-4)
    ap.add_argument('--weight-decay-d', type=float, default=1e-4)
    ap.add_argument('--sgld-noise-scale', type=float, default=1.0, help='Temperature T for noise magnitude')
    ap.add_argument('--sghmc-alpha', type=float, default=0.05, help='Momentum decay for SGHMC')
    ap.add_argument('--burnin-epochs', type=int, default=3)
    ap.add_argument('--thin', type=int, default=500, help='Steps between posterior snapshots')
    ap.add_argument('--pp-ensemble', type=int, default=4, help='# of posterior samples to render at end')

    # LRs
    ap.add_argument('--lr-g', type=float, default=2e-4)
    ap.add_argument('--lr-d', type=float, default=2e-4)
    ap.add_argument('--beta1', type=float, default=0.5)

    # housekeeping
    ap.add_argument('--ckpt-every', type=int, default=5)
    return ap.parse_args()


if __name__ == '__main__':
    args = parse_args()
    # sanity checks
    if args.model == 'dcgan' and args.img_size not in (32, 64):
        raise SystemExit('DCGAN expects --img-size 32 or 64')
    if args.model == 'mlp' and args.dataset == 'mnist' and args.img_size != 28:
        print('[Note] MLP set for MNIST 28x28; consider --img-size 28')

    train(args)


