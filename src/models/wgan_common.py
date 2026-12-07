from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

class SpriteDataset(Dataset):
    """Loads (N, 16, 16) float32 sprites in [0, 1] with flip + 1px shift augmentation."""

    def __init__(self, path: Path, augment: bool = True, hflip: bool = False):
        arr = np.load(path).astype(np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (16, 16):
            raise ValueError(f"Expected (N, 16, 16) array, got {arr.shape}")
        self.data = arr
        self.augment = augment
        self.hflip = hflip

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = self.data[idx].copy()  # (16, 16)
    
        if self.augment:
            
            if np.random.rand() < 0.5 and self.hflip:
                img = np.fliplr(img).copy()  # horizontal flip
                
            #Zero padded +/-1px shift so silhouette remains never wrap across borders
            dy = np.random.randint(-1, 2)
            dx = np.random.randint(-1, 2)
            if dy != 0 or dx != 0:
                shifted = np.zeros_like(img)
                src_y = slice(max(0, -dy), 16 - max(0, dy))
                dst_y = slice(max(0, dy), 16 - max(0, -dy))
                src_x = slice(max(0, -dx), 16 - max(0, dx))
                dst_x = slice(max(0, dx), 16 - max(0, -dx))
                shifted[dst_y, dst_x] = img[src_y, src_x]
                img = shifted
                
        return torch.from_numpy(img).unsqueeze(0)  # (1, 16, 16)


class Critic16(nn.Module):
    """Shared WGAN-GP Critic used by both the classical baseline and the Patch-QGAN."""
    
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1), # -> (32, 8, 8)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # -> (64, 4, 4)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # -> (128, 2, 2)
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # (N,)
    
    
class ClassicalGenerator16(nn.Module):
    """Compact classical baseline generator: z in [0, 1]^7 -> (1, 16, 16) in [0, 1]."""
    
    def __init__(self, z_dim: int = 7):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * 4 * 4 ),
            nn.BatchNorm1d(128 * 4 * 4),
            nn.ReLU(inplace=True)
        )
        
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # -> (64, 8, 8)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # -> (32, 16, 16)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            #Final 3x3 conv removes transposed-convolution checkerboard artifacts
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1), # -> (1, 16, 16)
            nn.Sigmoid()
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z)  # (N, 128*4*4)
        h = h.view(-1, 128, 4, 4)  # (N, 128, 4, 4)
        return self.conv(h)  # (N, 1, 16, 16)
    
    
def sample_latent(batch_size: int, z_dim: int = 7, device: str | torch.device = "cpu") -> torch.Tensor:
    """Uniform latent vector in [0, 1]^z_dim (directly reusable as quantum rotation angles)."""
    return torch.rand(batch_size, z_dim, device=device)
    
def compute_gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, 1, 1, device=real.device)
    interpolates = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolates)

    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interpolates,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads = grads.reshape(batch_size, -1)
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
