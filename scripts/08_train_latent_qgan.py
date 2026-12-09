import argparse
import copy
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conv_VAE_color import ConvVAE32
from src.models.latent_qgan import (
    ClassicalLatentGenerator,
    LatentCritic,
    QuantumLatentGenerator,
    UnconstrainedClassicalGenerator,
    compute_rbf_mmd,
    latent_gradient_penalty,
    sample_quantum_noise,
)


@torch.no_grad()
def save_decoded_grid(
    vae: ConvVAE32,
    z_std: torch.Tensor,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    out_path: Path,
    title: str,
) -> None:
    z_raw = z_std * latent_std + latent_mean
    imgs = vae.decode(z_raw).cpu().permute(0, 2, 3, 1).numpy()

    fig, axes = plt.subplots(5, 5, figsize=(6.5, 6.5), dpi=150)
    for ax, img in zip(axes.flat, imgs):
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_latent_wgan(
    name: str,
    gen: torch.nn.Module,
    real_z_std: torch.Tensor,
    eval_u: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr_g: float,
    lr_c: float,
    n_critic: int = 5,
    lambda_gp: float = 5.0,
) -> tuple[LatentCritic, float, int]:
    n_params = sum(p.numel() for p in gen.parameters() if p.requires_grad)
    print(f"\n=== Training {name} ({n_params} trainable params) for {epochs} epochs ===")

    critic = LatentCritic(latent_dim=real_z_std.size(1))
    opt_g = torch.optim.Adam(gen.parameters(), lr=lr_g, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_c, betas=(0.0, 0.9))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=epochs, eta_min=lr_g * 0.08)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=epochs, eta_min=lr_c * 0.08)

    loader = DataLoader(TensorDataset(real_z_std), batch_size=batch_size, shuffle=True, drop_last=True)

    best_mmd = float("inf")
    best_epoch = 0
    best_gen_state = copy.deepcopy(gen.state_dict())
    best_critic_state = copy.deepcopy(critic.state_dict())

    step = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        gen.train()
        critic.train()
        for (real_batch,) in loader:
            bs = real_batch.size(0)

            # 1. Update Latent Critic (no_grad skips building PennyLane's autograd tape )
            u = sample_quantum_noise(bs, n_qubits=8)
            with torch.no_grad():
                fake_batch = gen(u)

            c_real = critic(real_batch).mean()
            c_fake = critic(fake_batch).mean()
            gp = latent_gradient_penalty(critic, real_batch, fake_batch)
            loss_c = (c_fake - c_real) + lambda_gp * gp

            opt_c.zero_grad()
            loss_c.backward()
            opt_c.step()
            step += 1

            # 2. Update Generator every n_critic steps
            if step % n_critic == 0:
                u = sample_quantum_noise(bs, n_qubits=8)
                loss_g = -critic(gen(u)).mean()
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()

        sched_g.step()
        sched_c.step()

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            gen.eval()
            with torch.no_grad():
                mmd = compute_rbf_mmd(real_z_std, gen(eval_u))

            if mmd < best_mmd and epoch >= 20:
                best_mmd = mmd
                best_epoch = epoch
                best_gen_state = copy.deepcopy(gen.state_dict())
                best_critic_state = copy.deepcopy(critic.state_dict())

            if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
                elapsed = time.time() - t0
                extra = ""
                if hasattr(gen, "scale"):
                    s_abs = gen.scale.detach().abs()
                    extra = f" | scale mean/max: {s_abs.mean():.2f}/{s_abs.max():.2f}"
                print(
                    f"[{name}] Epoch {epoch:3d}/{epochs} | MMD: {mmd:.4f} "
                    f"(best {best_mmd:.4f}@{best_epoch}){extra} | {elapsed:.1f}s"
                )

    gen.load_state_dict(best_gen_state)
    critic.load_state_dict(best_critic_state)
    print(f"--> Restored {name} best weights from Epoch {best_epoch} (val MMD={best_mmd:.4f})")
    return critic, best_mmd, best_epoch


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Z+ZZ+X 8-qubit Latent QGAN + Classical benchmarks.")
    parser.add_argument("--vae-ckpt", default="checkpoints/conv_vae_gan_32.pt")
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--lr-q", type=float, default=6e-3)
    parser.add_argument("--lr-cl", type=float, default=3e-3)
    parser.add_argument("--lr-c", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path("data/outputs/latent_qgan_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen VAE-GAN decoder and pre-encoded 24D latent cloud
    ckpt = torch.load(args.vae_ckpt, map_location="cpu", weights_only=True)
    latent_dim = int(ckpt["latent_dim"])
    vae = ConvVAE32(latent_dim=latent_dim)
    vae.load_state_dict(ckpt["model_state"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    latents_mu = ckpt["latents_mu"].float()
    latent_mean = latents_mu.mean(dim=0)
    latent_std = latents_mu.std(dim=0).clamp(min=1e-4)
    real_z_std = (latents_mu - latent_mean) / latent_std
    print(f"Loaded {len(real_z_std)} real {latent_dim}D latents from {args.vae_ckpt}")

    # Fixed seeds: 25 for grid comparison, 512 for deterministic Best-MMD tracking, 512 held-out test
    fixed_u = sample_quantum_noise(25, n_qubits=8)
    val_u = sample_quantum_noise(512, n_qubits=8)
    test_u = sample_quantum_noise(512, n_qubits=8)

    # 2. Naive Gaussian Prior
    torch.manual_seed(args.seed)
    naive_z = torch.randn(512, latent_dim)
    naive_mmd = compute_rbf_mmd(real_z_std, naive_z)
    save_decoded_grid(
        vae, naive_z[:25], latent_mean, latent_std,
        out_dir / "01_naive_gaussian.png", f"Naive Gaussian Prior (MMD={naive_mmd:.4f})",
    )

    # 3. Parameter-Matched Classical Baseline (156 params)
    torch.manual_seed(args.seed)
    cl_small = ClassicalLatentGenerator(noise_dim=8, latent_dim=latent_dim, hidden=4)
    train_latent_wgan(
        "classical_156p", cl_small, real_z_std, val_u,
        epochs=args.epochs, batch_size=args.batch_size, lr_g=args.lr_cl, lr_c=args.lr_c,
    )

    # 4. Unconstrained Classical Reference (~6.3k params)
    torch.manual_seed(args.seed)
    cl_big = UnconstrainedClassicalGenerator(noise_dim=8, latent_dim=latent_dim, hidden=64)
    train_latent_wgan(
        "classical_6k", cl_big, real_z_std, val_u,
        epochs=args.epochs, batch_size=args.batch_size, lr_g=1e-3, lr_c=args.lr_c,
    )

    # 5. 8-Qubit Z+ZZ+X Quantum Latent GAN (160 params)
    torch.manual_seed(args.seed)
    q_gen = QuantumLatentGenerator(n_qubits=8, n_layers=args.n_layers)
    q_critic, _, best_q_ep = train_latent_wgan(
        "quantum_8q_zzz_160p", q_gen, real_z_std, val_u,
        epochs=args.epochs, batch_size=args.batch_size, lr_g=args.lr_q, lr_c=args.lr_c,
    )

    # 6. Held-out test evaluation + visual grids
    cl_small.eval(); cl_big.eval(); q_gen.eval(); q_critic.eval()
    with torch.no_grad():
        mmd_cl_small = compute_rbf_mmd(real_z_std, cl_small(test_u))
        mmd_cl_big = compute_rbf_mmd(real_z_std, cl_big(test_u))
        mmd_q = compute_rbf_mmd(real_z_std, q_gen(test_u))

        save_decoded_grid(
            vae, cl_small(fixed_u), latent_mean, latent_std,
            out_dir / "02_classical_156p.png", f"Classical Matched (156p) — MMD={mmd_cl_small:.4f}",
        )
        save_decoded_grid(
            vae, cl_big(fixed_u), latent_mean, latent_std,
            out_dir / "03_classical_6k.png", f"Classical Unconstrained (6.3k p) — MMD={mmd_cl_big:.4f}",
        )
        save_decoded_grid(
            vae, q_gen(fixed_u), latent_mean, latent_std,
            out_dir / "04_quantum_8q_raw.png", f"Quantum 8q Z+ZZ+X (160p, Raw) — MMD={mmd_q:.4f}",
        )

        # Critic-guided rejection sampling: pick top 25 from 64 quantum draws
        pool_u = sample_quantum_noise(64, n_qubits=8)
        pool_z = q_gen(pool_u)
        scores = q_critic(pool_z)
        top_idx = torch.topk(scores, k=25).indices
        save_decoded_grid(
            vae, pool_z[top_idx], latent_mean, latent_std,
            out_dir / "05_quantum_8q_curated.png", f"Quantum 8q Z+ZZ+X (Critic Top 25/64)",
        )

    print("\n=== Held-Out Test 24D Latent Alignment (RBF-MMD, lower is better) ===")
    print(f"  Naive Gaussian Prior         : {naive_mmd:.4f}")
    print(f"  Classical Matched (156 p.)   : {mmd_cl_small:.4f}")
    print(f"  Quantum 8q Z+ZZ+X (160 p.)   : {mmd_q:.4f}  (best @ ep {best_q_ep})")
    print(f"  Classical Unconstrained (6k) : {mmd_cl_big:.4f}")

    torch.save(
        {
            "classical_small_state": cl_small.state_dict(),
            "classical_big_state": cl_big.state_dict(),
            "quantum_state": q_gen.state_dict(),
            "quantum_critic_state": q_critic.state_dict(),
            "fixed_u": fixed_u,
            "curated_top_u": pool_u[top_idx],
            "latent_mean": latent_mean,
            "latent_std": latent_std,
            "n_layers": args.n_layers,
            "mmd": {
                "naive": naive_mmd,
                "classical_156p": mmd_cl_small,
                "quantum_160p": mmd_q,
                "classical_6k": mmd_cl_big,
            },
        },
        Path("checkpoints/latent_qgan_v2.pt"),
    )
    # Export weights + the 25 curated seeds so IBM QPU runs the exact same creatures 1-to-1
    q_gen.export_weights(
        "assets/trained_weights/latent_qgan_8q_v2.json",
        latent_mean,
        latent_std,
        eval_seeds_u=pool_u[top_idx],
    )
    print("Exported pure JSON quantum weights + 25 seeds -> assets/trained_weights/latent_qgan_8q_v2.json")
    print(f"Inspect all grids in {out_dir}/")


if __name__ == "__main__":
    main()