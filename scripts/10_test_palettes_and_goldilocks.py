import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.goldilocks import GoldilocksSelector
from src.models.conv_VAE_color import ConvVAE32
from src.models.latent_qgan import QuantumLatentGenerator
from src.postprocess.pixel_crisp import crisp_pixel_art


@torch.no_grad()
def decode_batch(
    vae: ConvVAE32, z_std: torch.Tensor, latent_mean: torch.Tensor, latent_std: torch.Tensor
) -> np.ndarray:
    z_raw = z_std * latent_std + latent_mean
    return vae.decode(z_raw).permute(0, 2, 3, 1).cpu().numpy()


def main() -> None:
    out_dir = Path("data/outputs/goldilocks")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen VAE-GAN + trained 8-qubit Z+ZZ+X generator
    vae_ckpt = torch.load("checkpoints/conv_vae_gan_32.pt", map_location="cpu", weights_only=True)
    q_ckpt = torch.load("checkpoints/latent_qgan_v2.pt", map_location="cpu", weights_only=True)

    vae = ConvVAE32(latent_dim=int(vae_ckpt["latent_dim"]))
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.eval()

    q_gen = QuantumLatentGenerator(n_qubits=8, n_layers=int(q_ckpt["n_layers"]))
    q_gen.load_state_dict(q_ckpt["quantum_state"])
    q_gen.eval()

    latent_mean = q_ckpt["latent_mean"]
    latent_std = q_ckpt["latent_std"]
    real_z_std = (vae_ckpt["latents_mu"].float() - latent_mean) / latent_std

    # 2. Calibrate Goldilocks selector against the real 1,825-sprite latent cloud
    selector = GoldilocksSelector(real_z_std)
    print(
        f"Real manifold calibration -> median d1: {selector.real_d1_median:.2f}, "
        f"median d5: {selector.real_d5_median:.2f}, novelty floor: {selector.novelty_floor:.2f}"
    )

    # 3. Goldilocks Top-25 Roster (slot #00 = favorite #06, slots #01..#24 = best 24/256)
    rng = torch.Generator().manual_seed(2026)
    pool_u = (torch.rand(256, 8, generator=rng) * 2.0 - 1.0) * (np.pi * 0.88)
    with torch.no_grad():
        pool_z = q_gen(pool_u)

    sel_24 = selector.select_top_k(pool_u, pool_z, k=24)

    fav_u = q_ckpt["fixed_u"][6:7]
    with torch.no_grad():
        fav_z = q_gen(fav_u)
    fav_d1, fav_d5, _ = selector.score_candidates(fav_z)

    top25_u = torch.cat([fav_u, sel_24.u], dim=0)
    top25_z = torch.cat([fav_z, sel_24.z_std], dim=0)
    top25_d1 = np.concatenate([fav_d1, sel_24.d1])
    top25_d5 = np.concatenate([fav_d5, sel_24.d5])
    top25_raw = decode_batch(vae, top25_z, latent_mean, latent_std)

    print(
        f"Goldilocks Top-25 stats -> d1 (novelty): {top25_d1.mean():.2f} "
        f"[min {top25_d1.min():.2f}], d5 (cleanliness): {top25_d5.mean():.2f}"
    )

    fig, axes = plt.subplots(5, 5, figsize=(6.8, 6.8), dpi=150)
    for i, (ax, raw) in enumerate(zip(axes.flat, top25_raw)):
        ax.imshow(crisp_pixel_art(raw, n_colors=16), interpolation="nearest")
        ax.set_title(f"#{i:02d} d5:{top25_d5[i]:.1f}", fontsize=7, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Goldilocks Top-25 Roster (Default 16c K-Means Shader)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "goldilocks_top25_16c.png", bbox_inches="tight")
    plt.close(fig)

    # 4. On-Demand Personal Quanti-mon Test (1 clean winner out of 24 draws per name)
    demo_names = ["Player1", "Cyber", "Luna", "Quanti", "Ash", "Nova"]
    fig, axes = plt.subplots(2, len(demo_names), figsize=(len(demo_names) * 1.9, 4.2), dpi=150)
    axes[0, 0].set_ylabel("Raw 8q VAE", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("16c Crisp", fontsize=9, fontweight="bold")

    print("\nOn-demand personal Quanti-mon test (1-of-24 Goldilocks draw per name):")
    for c, name in enumerate(demo_names):
        pick = selector.generate_personal(q_gen, seed_input=name, pool_size=24, angle_scale=0.88)
        raw = decode_batch(vae, pick.z_std, latent_mean, latent_std)[0]
        print(f"  '{name:8s}' -> d1 (novelty)={pick.d1[0]:.2f}, d5 (cleanliness)={pick.d5[0]:.2f}")

        axes[0, c].imshow(raw, interpolation="nearest")
        axes[0, c].set_title(f"{name}\nd1:{pick.d1[0]:.1f} | d5:{pick.d5[0]:.1f}", fontsize=8, pad=4)
        axes[1, c].imshow(crisp_pixel_art(raw, n_colors=16), interpolation="nearest")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("On-Demand 'Personal Quanti-mon' (Goldilocks 1-of-24 per Name)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "personal_on_demand.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Export QPU-ready JSON with the curated Top-25 Goldilocks seeds (slot #00 = favorite #06)
    q_gen.export_weights(
        "assets/trained_weights/latent_qgan_8q_qpu_ready.json",
        latent_mean,
        latent_std,
        eval_seeds_u=top25_u,
    )
    print("\nExported QPU-ready weights + Goldilocks Top-25 seeds -> assets/trained_weights/latent_qgan_8q_qpu_ready.json")
    print(f"Inspect outputs in {out_dir}/")


if __name__ == "__main__":
    main()