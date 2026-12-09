import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conv_VAE_color import ConvVAE32
from src.models.latent_qgan import QuantumLatentGenerator
from src.postprocess.pixel_crisp import crisp_pixel_art

# Spotlight indices from the 5x5 fixed_u grid 
SPOTLIGHT_IDS = [1, 6, 11, 13, 15, 22]

PRESETS = {
    "10c (Old GBA)": dict(bg_thresh=0.15, wisp_thresh=0.15, n_colors=10, sat_boost=1.30, contrast=1.15, outline=True, outline_darkness=0.30),
    "16c + Wisp": dict(bg_thresh=0.14, wisp_thresh=0.07, wisp_chroma=0.06, n_colors=16, sat_boost=1.32, contrast=1.15, outline=True, outline_darkness=0.28),
    "24c + Wisp": dict(bg_thresh=0.14, wisp_thresh=0.07, wisp_chroma=0.06, n_colors=24, sat_boost=1.32, contrast=1.15, outline=True, outline_darkness=0.28),
}


@torch.no_grad()
def main() -> None:
    vae_ckpt = torch.load("checkpoints/conv_vae_gan_32.pt", map_location="cpu", weights_only=True)
    q_ckpt = torch.load("checkpoints/latent_qgan_v2.pt", map_location="cpu", weights_only=True)

    vae = ConvVAE32(latent_dim=int(vae_ckpt["latent_dim"]))
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.eval()

    q_gen = QuantumLatentGenerator(n_qubits=8, n_layers=int(q_ckpt["n_layers"]))
    q_gen.load_state_dict(q_ckpt["quantum_state"])
    q_gen.eval()

    fixed_u = q_ckpt["fixed_u"]
    latent_mean = q_ckpt["latent_mean"]
    latent_std = q_ckpt["latent_std"]

    z_raw = q_gen(fixed_u) * latent_std + latent_mean
    raw_imgs = vae.decode(z_raw).permute(0, 2, 3, 1).numpy()  # (25, 32, 32, 3)

    out_dir = Path("data/outputs/postprocess")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preset shootout on 6 spotlight creatures
    n_cols = 1 + len(PRESETS)
    fig, axes = plt.subplots(len(SPOTLIGHT_IDS), n_cols, figsize=(n_cols * 2.1, len(SPOTLIGHT_IDS) * 1.9), dpi=150)
    col_titles = ["Raw 8q VAE"] + list(PRESETS.keys())
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=9, fontweight="bold")

    for r, idx in enumerate(SPOTLIGHT_IDS):
        raw = raw_imgs[idx]
        axes[r, 0].imshow(raw, interpolation="nearest")
        axes[r, 0].set_ylabel(f"#{idx:02d}", fontsize=9, rotation=0, labelpad=16)
        for c, kwargs in enumerate(PRESETS.values(), start=1):
            axes[r, c].imshow(crisp_pixel_art(raw, **kwargs), interpolation="nearest")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Deterministic Pixel-Art Shader — Preset Comparison", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "preset_shootout.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Full 5x5 grid 
    gba_kwargs = PRESETS["16c + Wisp"]
    fig, axes = plt.subplots(5, 5, figsize=(6.5, 6.5), dpi=150)
    for ax, raw in zip(axes.flat, raw_imgs):
        ax.imshow(crisp_pixel_art(raw, **gba_kwargs), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Quantum 8q Z+ZZ+X — Classic GBA Pixel Shader", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "quantum_8q_crisp_grid.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved shader comparisons to {out_dir}/")


if __name__ == "__main__":
    main()