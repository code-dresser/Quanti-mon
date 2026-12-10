import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conv_VAE_color import ConvVAE32
from src.models.latent_qgan import QuantumLatentGenerator, compute_rbf_mmd
from src.postprocess.pixel_crisp import crisp_pixel_art

# Highlight slot #00 (your blue plant-shoulder favorite) + 5 diverse standouts
SPOTLIGHT_SLOTS = [0, 2, 7, 9, 12, 19]


@torch.no_grad()
def decode_latents(
    vae: ConvVAE32, z_std: torch.Tensor, latent_mean: torch.Tensor, latent_std: torch.Tensor
) -> np.ndarray:
    z_raw = z_std * latent_std + latent_mean
    return vae.decode(z_raw).permute(0, 2, 3, 1).cpu().numpy()


def main() -> None:
    qpu_path = Path("assets/qpu_results/ibm_qpu_top25.json")
    if not qpu_path.exists():
        raise FileNotFoundError(f"Missing {qpu_path}. Run scripts/11_run_ibm_qpu.py --live in .venv-qpu first.")

    data = json.loads(qpu_path.read_text(encoding="utf-8"))
    backend = data["backend"]
    job_id = data["job_id"]
    shots = data["shots"]

    vae_ckpt = torch.load("checkpoints/conv_vae_gan_32.pt", map_location="cpu", weights_only=True)
    q_ckpt = torch.load("checkpoints/latent_qgan_v2.pt", map_location="cpu", weights_only=True)

    vae = ConvVAE32(latent_dim=int(vae_ckpt["latent_dim"]))
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.eval()

    latent_mean = q_ckpt["latent_mean"]
    latent_std = q_ckpt["latent_std"]
    real_z_std = (vae_ckpt["latents_mu"].float() - latent_mean) / latent_std

    seeds_u = torch.tensor(data["eval_seeds_u"], dtype=torch.float32)
    ideal_z = torch.tensor(data["ideal_z_std"], dtype=torch.float32)
    qpu_z = torch.tensor(data["qpu_z_std"], dtype=torch.float32)

    # 1. Cross-framework verification: PennyLane (PyTorch) vs. Qiskit Statevector
    q_gen = QuantumLatentGenerator(n_qubits=8, n_layers=int(q_ckpt["n_layers"]))
    q_gen.load_state_dict(q_ckpt["quantum_state"])
    q_gen.eval()
    with torch.no_grad():
        pl_z = q_gen(seeds_u)
    parity_err = float((pl_z - ideal_z).abs().max().item())
    print(f"[Cross-Framework Parity] PennyLane vs. Qiskit max |diff|: {parity_err:.2e}")

    # 2. Latent alignment drift (Ideal vs. Real IBM QPU)
    mmd_ideal = compute_rbf_mmd(real_z_std, ideal_z)
    mmd_qpu = compute_rbf_mmd(real_z_std, qpu_z)
    l2_drifts = data["metrics"]["latent_l2_per_seed"]
    print(f"Backend: {backend} | Job ID: {job_id} | Shots: {shots}")
    print(f"25-Seed Subset RBF-MMD -> Ideal Sim: {mmd_ideal:.4f} | Real IBM QPU: {mmd_qpu:.4f}")

    ideal_raw = decode_latents(vae, ideal_z, latent_mean, latent_std)
    qpu_raw = decode_latents(vae, qpu_z, latent_mean, latent_std)

    out_dir = Path("data/outputs/qpu_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. Full 5x5 Real IBM QPU Roster (16c Crisp Shader)
    fig, axes = plt.subplots(5, 5, figsize=(7.0, 7.0), dpi=150)
    for i, (ax, raw) in enumerate(zip(axes.flat, qpu_raw)):
        ax.imshow(crisp_pixel_art(raw, n_colors=16), interpolation="nearest")
        ax.set_title(f"#{i:02d} Δz:{l2_drifts[i]:.2f}", fontsize=6.8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Quanti-mons Generated on Real IBM QPU ({backend}, {shots} shots)", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "qpu_top25_16c.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Side-by-side Spotlight: Ideal Simulator vs. Real IBM QPU (Raw + 16c Crisp)
    fig, axes = plt.subplots(len(SPOTLIGHT_SLOTS), 4, figsize=(8.6, len(SPOTLIGHT_SLOTS) * 1.95), dpi=150)
    headers = ["Ideal Sim\n(Raw VAE)", f"Real {backend}\n(Raw VAE)", "Ideal Sim\n(16c Crisp)", f"Real {backend}\n(16c Crisp)"]
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, fontsize=9, fontweight="bold")

    for r, idx in enumerate(SPOTLIGHT_SLOTS):
        axes[r, 0].imshow(ideal_raw[idx], interpolation="nearest")
        axes[r, 1].imshow(qpu_raw[idx], interpolation="nearest")
        axes[r, 2].imshow(crisp_pixel_art(ideal_raw[idx], n_colors=16), interpolation="nearest")
        axes[r, 3].imshow(crisp_pixel_art(qpu_raw[idx], n_colors=16), interpolation="nearest")
        axes[r, 0].set_ylabel(f"#{idx:02d}\nΔz={l2_drifts[idx]:.2f}", fontsize=8, rotation=0, labelpad=26)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Sim-to-Silicon Transfer: Ideal Statevector vs. Real {backend}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "ideal_vs_qpu_spotlight.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Observable Scatter Plot (<Z>, <ZZ>, <X>: Ideal vs. Hardware Attenuation)
    ideal_exp = np.array(data["ideal_expvals"])
    qpu_exp = np.array(data["qpu_expvals"])

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=150)
    groups = [
        ("Single-Qubit <Z>", slice(0, 8), "#2563eb"),
        ("Entangled <ZZ>", slice(8, 16), "#9333ea"),
        ("Single-Qubit <X>", slice(16, 24), "#059669"),
    ]
    for ax, (title, sl, color) in zip(axes, groups):
        x_vals = ideal_exp[:, sl].ravel()
        y_vals = qpu_exp[:, sl].ravel()
        mae = np.abs(y_vals - x_vals).mean()
        slope = np.polyfit(x_vals, y_vals, 1)[0]
        ax.scatter(x_vals, y_vals, s=16, alpha=0.65, color=color, edgecolors="none")
        ax.plot([-1, 1], [-1, 1], "k--", lw=1, alpha=0.5, label="Ideal y=x")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("Ideal Statevector")
        ax.set_ylabel(f"Real {backend}")
        ax.set_title(f"{title}\nMAE={mae:.3f} | Slope={slope:.2f}", fontsize=9.5, fontweight="bold")
    fig.suptitle(f"Hardware Noise Attenuation on {backend} (25 Seeds x 24 Observables)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "observable_drift.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved all QPU visuals to {out_dir}/")


if __name__ == "__main__":
    main()