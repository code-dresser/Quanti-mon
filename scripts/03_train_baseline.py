import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

# Allow running directly via `python scripts/03_train_baseline.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.wgan_common import (
    ClassicalGenerator16,
    Critic16,
    SpriteDataset,
    compute_gradient_penalty,
    sample_latent,
)


def save_sample_grid(generator: torch.nn.Module, fixed_z: torch.Tensor, out_path: Path, title: str) -> None:
    generator.eval()
    with torch.no_grad():
        imgs = generator(fixed_z).cpu().squeeze(1).numpy()
    generator.train()

    fig, axes = plt.subplots(5, 5, figsize=(6, 6), dpi=140)
    for ax, img in zip(axes.flat, imgs):
        ax.imshow(img, cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    
def save_loss_plot(w_dists: list[float], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=130)
    ax.plot(w_dists, linewidth=1.2)
    ax.set_title("Classical WGAN-GP — Estimated Wasserstein Distance (Real - Fake)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("W-distance estimate")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    
    
def main() -> None:
    parser = argparse.ArgumentParser(description="Train 16x16 classical WGAN-GP baseline.")
    parser.add_argument("--data", default="data/processed/black-white-upright_humanoid/ink_16x16.npy")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-critic", type=int, default=4)
    parser.add_argument("--lambda-gp", type=float, default=10.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training classical WGAN-GP on {device} using {args.data}")

    out_dir = Path("data/outputs/baseline")
    ckpt_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dataset = SpriteDataset(args.data, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    gen = ClassicalGenerator16(z_dim=7).to(device)
    critic = Critic16().to(device)

    # Standard WGAN-GP Adam betas (0.0, 0.9) prevent momentum overshoot
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr, betas=(0.0, 0.9))

    fixed_z = sample_latent(25, z_dim=7, device=device)
    w_history: list[float] = []
    step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_w = 0.0
        n_batches = 0

        for real in loader:
            real = real.to(device)
            bs = real.size(0)

            # 1. Train Critic
            z = sample_latent(bs, z_dim=7, device=device)
            fake = gen(z).detach()

            c_real = critic(real).mean()
            c_fake = critic(fake).mean()
            gp = compute_gradient_penalty(critic, real, fake)
            loss_c = (c_fake - c_real) + args.lambda_gp * gp

            opt_c.zero_grad()
            loss_c.backward()
            opt_c.step()

            epoch_w += (c_real - c_fake).item()
            n_batches += 1
            step += 1

            # 2. Train Generator every n_critic steps
            if step % args.n_critic == 0:
                z = sample_latent(bs, z_dim=7, device=device)
                loss_g = -critic(gen(z)).mean()
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()

        avg_w = epoch_w / max(1, n_batches)
        w_history.append(avg_w)

        if epoch % 50 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{args.epochs} | W-dist est: {avg_w:+.4f}")

        if epoch % 100 == 0 or epoch == args.epochs:
            save_sample_grid(
                gen,
                fixed_z,
                out_dir / f"samples_epoch_{epoch:04d}.png",
                f"Classical WGAN-GP Baseline — Epoch {epoch}",
            )

    save_loss_plot(w_history, out_dir / "loss_curve.png")
    torch.save(
        {
            "generator": gen.state_dict(),
            "critic": critic.state_dict(),
            "fixed_z": fixed_z.cpu(),
            "data": args.data,
        },
        ckpt_dir / "classical_baseline.pt",
    )
    print(f"Done! Inspect outputs in {out_dir}/")


if __name__ == "__main__":
    main()