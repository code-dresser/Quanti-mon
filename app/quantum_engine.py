import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
import torch

from app.config import ROOT, VAE_CKPT_PATH, WEIGHTS_PATH

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.goldilocks import GoldilocksSelection, GoldilocksSelector
from src.models.conv_VAE_color import ConvVAE32
from src.models.latent_qgan import QuantumLatentGenerator
from src.postprocess.pixel_crisp import crisp_pixel_art


class QuantumEngine:
    """Loads the frozen 8-qubit generator, 32x32 Conv-VAE, and Goldilocks anti-blob selector."""

    def __init__(
        self,
        weights_path: Path = WEIGHTS_PATH,
        vae_ckpt_path: Path = VAE_CKPT_PATH,
    ) -> None:
        torch.set_num_threads(min(2, os.cpu_count() or 1))
        self._lock = threading.Lock()

        q_payload = json.loads(weights_path.read_text(encoding="utf-8"))
        self.q_gen = QuantumLatentGenerator(
            n_qubits=int(q_payload["n_qubits"]),
            n_layers=int(q_payload["n_layers"]),
        )
        with torch.no_grad():
            self.q_gen.weights.copy_(torch.tensor(q_payload["weights"], dtype=torch.float32))
            self.q_gen.scale.copy_(torch.tensor(q_payload["scale"], dtype=torch.float32))
            self.q_gen.bias.copy_(torch.tensor(q_payload["bias"], dtype=torch.float32))
        self.q_gen.eval()

        vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=True)
        self.vae = ConvVAE32(latent_dim=int(vae_ckpt["latent_dim"]))
        self.vae.load_state_dict(vae_ckpt["model_state"])
        self.vae.eval()

        self.latent_mean = torch.tensor(q_payload["latent_mean"], dtype=torch.float32)
        self.latent_std = torch.tensor(q_payload["latent_std"], dtype=torch.float32)
        real_z_std = (vae_ckpt["latents_mu"].float() - self.latent_mean) / self.latent_std
        self.selector = GoldilocksSelector(real_z_std)

    def sample(
        self,
        seed_text: str,
        pool_size: int = 32,
        angle_scale: float = 0.88,
    ) -> tuple[GoldilocksSelection, np.ndarray, np.ndarray]:
        """Run the 8-qubit circuit + Conv-VAE + 16c deterministic shader."""
        with self._lock:
            pick, raw_arr = self.selector.generate_personal(
                self.q_gen,
                self.vae,
                self.latent_mean,
                self.latent_std,
                seed_input=seed_text,
                pool_size=pool_size,
                angle_scale=angle_scale,
            )
        crisp_arr = crisp_pixel_art(raw_arr, n_colors=16)
        return pick, raw_arr, crisp_arr
