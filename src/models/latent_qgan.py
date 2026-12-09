import json
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class QuantumLatentGenerator(nn.Module):
    """
    8-qubit hardware-efficient Latent QGAN generator (160 trainable params).
    Reads out 24 observables: <Z_q> (8) + <Z_q Z_{q+1}> (8) + <X_q> (8).
    On real IBM hardware, all 24 values require only 2 measurement bases (Z and X).
    """

    def __init__(self, n_qubits: int = 8, n_layers: int = 6) -> None:
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.reupload_layer = n_layers // 2

        # (n_layers + 1) x n_qubits x 2 = 112 quantum gate angles
        self.weights = nn.Parameter(torch.empty(n_layers + 1, n_qubits, 2).uniform_(-0.5, 0.5))
        # Per-axis diagonal scale & shift (48 params, zero cross-feature mixing)
        self.scale = nn.Parameter(torch.full((3 * n_qubits,), 1.8))
        self.bias = nn.Parameter(torch.zeros(3 * n_qubits))

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def _circuit(u: torch.Tensor, weights: torch.Tensor):
            for q in range(n_qubits):
                qml.RY(u[:, q], wires=q)

            for layer in range(n_layers):
                if layer == self.reupload_layer:
                    for q in range(n_qubits):
                        qml.RY(u[:, q], wires=q)

                for q in range(n_qubits):
                    qml.RY(weights[layer, q, 0], wires=q)
                    qml.RZ(weights[layer, q, 1], wires=q)

                # Alternating nearest-neighbor CZ brickwall (zero SWAPs on IBM Heron)
                start = layer % 2
                for q in range(start, n_qubits - 1, 2):
                    qml.CZ(wires=[q, q + 1])

            for q in range(n_qubits):
                qml.RY(weights[n_layers, q, 0], wires=q)
                qml.RZ(weights[n_layers, q, 1], wires=q)

            obs = (
                [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]
                + [qml.expval(qml.PauliZ(q) @ qml.PauliZ((q + 1) % n_qubits)) for q in range(n_qubits)]
                + [qml.expval(qml.PauliX(q)) for q in range(n_qubits)]
            )
            return obs

        self._circuit = _circuit

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim == 1:
            u = u.unsqueeze(0)
        expvals = self._circuit(u, self.weights)
        out = torch.stack(expvals, dim=-1).float()
        return out * self.scale + self.bias

    def export_weights(
        self,
        out_path: str | Path,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        eval_seeds_u: torch.Tensor,
    ) -> None:
        """Export pure JSON weights + shared noise seeds for standalone IBM QPU inference."""
        payload = {
            "observable_set": "Z_ZZ_X",
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "reupload_layer": self.reupload_layer,
            "weights": self.weights.detach().cpu().tolist(),
            "scale": self.scale.detach().cpu().tolist(),
            "bias": self.bias.detach().cpu().tolist(),
            "latent_mean": latent_mean.detach().cpu().tolist(),
            "latent_std": latent_std.detach().cpu().tolist(),
            "eval_seeds_u": eval_seeds_u.detach().cpu().tolist(),
        }
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ClassicalLatentGenerator(nn.Module):
    """Parameter-matched classical baseline: 8 -> 4 -> 24 (156 params vs. 160 quantum)."""

    def __init__(self, noise_dim: int = 8, latent_dim: int = 24, hidden: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u / np.pi)


class UnconstrainedClassicalGenerator(nn.Module):
    """High-capacity classical reference MLP (~6.3k params) for honest upper-bound benchmarking."""

    def __init__(self, noise_dim: int = 8, latent_dim: int = 24, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u / np.pi)


class LatentCritic(nn.Module):
    """WGAN-GP Critic operating directly in the 24D standardized VAE latent space."""

    def __init__(self, latent_dim: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


def sample_quantum_noise(batch_size: int, n_qubits: int = 8, device: torch.device | str = "cpu") -> torch.Tensor:
    """Uniform angles in [-pi, pi]^n_qubits."""
    return (torch.rand(batch_size, n_qubits, device=device) * 2.0 - 1.0) * np.pi


def latent_gradient_penalty(critic: nn.Module, real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    bs = real.size(0)
    alpha = torch.rand(bs, 1, device=real.device)
    interp = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    scores = critic(interp)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interp,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()


@torch.no_grad()
def compute_rbf_mmd(real: torch.Tensor, fake: torch.Tensor, sigmas: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)) -> float:
    """Multi-scale RBF Maximum Mean Discrepancy in 24D latent space (lower = closer to real manifold)."""
    xx = torch.cdist(real, real, p=2).pow(2)
    yy = torch.cdist(fake, fake, p=2).pow(2)
    xy = torch.cdist(real, fake, p=2).pow(2)

    mmd = 0.0
    for s in sigmas:
        gamma = 1.0 / (2.0 * s * s)
        k_xx = torch.exp(-gamma * xx).mean()
        k_yy = torch.exp(-gamma * yy).mean()
        k_xy = torch.exp(-gamma * xy).mean()
        mmd += (k_xx + k_yy - 2.0 * k_xy).item()
    return mmd / len(sigmas)