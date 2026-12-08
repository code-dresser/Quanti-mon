from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.nn.utils.parametrizations import spectral_norm
class RGBSpriteDataset(Dataset):
    """Loads (N, 32, 32, 3) float32 RGB sprites in [0, 1] with mild white-padded 1px shift."""

    def __init__(self, npy_path: str | Path, augment: bool = False) -> None:
        arr = np.load(npy_path).astype(np.float32)
        if arr.ndim != 4 or arr.shape[1:] != (32, 32, 3):
            raise ValueError(f"Expected (N, 32, 32, 3) array, got {arr.shape}")
        self.data = arr
        self.augment = augment

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.data[idx].copy()

        if self.augment and np.random.rand() < 0.5:
            dy = np.random.randint(-1, 2)
            dx = np.random.randint(-1, 2)
            if dy != 0 or dx != 0:
                shifted = np.ones_like(img)  # White background padding
                src_y = slice(max(0, -dy), 32 - max(0, dy))
                dst_y = slice(max(0, dy), 32 - max(0, -dy))
                src_x = slice(max(0, -dx), 32 - max(0, dx))
                dst_x = slice(max(0, dx), 32 - max(0, -dx))
                shifted[dst_y, dst_x] = img[src_y, src_x]
                img = shifted

        # HWC -> CHW
        return torch.from_numpy(img.transpose(2, 0, 1))
    
    
class ResBlock(nn.Module):
    '''Residual block with GroupNorm and SiLU activation.'''
    def __init__(self,channels:int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, channels),
        )
        
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))
    
class ConvVAE32(nn.Module):
    """32x32 RGB Convolutional VAE with a compact 24D (8 qubits x 3 Pauli bases x/y/z) latent space for Latent QGAN."""

    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),      # -> (32, 16, 16)
            nn.SiLU(inplace=True),
            ResBlock(32),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),     # -> (64, 8, 8)
            nn.SiLU(inplace=True),
            ResBlock(64),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),    # -> (128, 4, 4)
            nn.SiLU(inplace=True),
            ResBlock(128),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(128 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(128 * 4 * 4, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 128 * 4 * 4)
        
        self.decoder = nn.Sequential(
            ResBlock(128),
            nn.Upsample(scale_factor=2, mode="nearest"),               # -> (128, 8, 8)
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(64),
            nn.Upsample(scale_factor=2, mode="nearest"),               # -> (64, 16, 16)
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(32),
            nn.Upsample(scale_factor=2, mode="nearest"),               # -> (32, 32, 32)
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            ResBlock(32),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, 128, 4, 4)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
    
    
class PatchDiscriminator32(nn.Module):
    """Spectral-normed PatchGAN discriminator that rewards crisp pixel-art outlines."""
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)),   # (32, 16, 16)
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)),  # (64, 8, 8)
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)), # (128, 4, 4)
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)),  # (1, 4, 4) patch map
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)