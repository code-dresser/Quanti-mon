import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conv_VAE_color import ConvVAE32, PatchDiscriminator32, RGBSpriteDataset


def foreground_l1_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    is_fg = (target.mean(dim=1, keepdim=True) < 0.95).float()
    weights = 1.0 + 2.0 * is_fg
    return (weights * torch.abs(recon - target)).mean()


def edge_l1_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Matches horizontal & vertical pixel differences to preserve 1px outlines and eyes."""
    dx_r = recon[..., :, 1:] - recon[..., :, :-1]
    dx_t = target[..., :, 1:] - target[..., :, :-1]
    dy_r = recon[..., 1:, :] - recon[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    return torch.abs(dx_r - dx_t).mean() + torch.abs(dy_r - dy_t).mean()


def save_diagnostics(
    model: ConvVAE32, all_imgs: torch.Tensor, latents_mu: torch.Tensor, out_dir: Path
) -> None:
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        rng = np.random.default_rng(7)
        idx = rng.choice(len(all_imgs), size=10, replace=False)
        real = all_imgs[idx].to(device)
        mu, _ = model.encode(real)
        recon = model.decode(mu).cpu()
        real_cpu = real.cpu()

        fig, axes = plt.subplots(2, 10, figsize=(13, 2.8), dpi=140)
        for i in range(10):
            axes[0, i].imshow(real_cpu[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[1, i].imshow(recon[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
            axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
        axes[0, 0].set_ylabel("Real", fontsize=9, fontweight="bold")
        axes[1, 0].set_ylabel("Recon", fontsize=9, fontweight="bold")
        fig.suptitle(f"32x32 RGB VAE-GAN — Reconstructions ({model.latent_dim}D Latent)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "reconstructions.png", bbox_inches="tight")
        plt.close(fig)

        pairs = rng.choice(len(latents_mu), size=(5, 2), replace=False)
        alphas = torch.linspace(0.0, 1.0, 8)
        fig, axes = plt.subplots(5, 8, figsize=(10.5, 6.8), dpi=140)
        for r, (a, b) in enumerate(pairs):
            za, zb = latents_mu[a], latents_mu[b]
            interp_z = torch.stack([(1.0 - t) * za + t * zb for t in alphas]).to(device)
            decoded = model.decode(interp_z).cpu()
            for c in range(8):
                axes[r, c].imshow(decoded[c].permute(1, 2, 0).numpy(), interpolation="nearest")
                axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        fig.suptitle("VAE-GAN Latent Space Morphs (Left Real -> Right Real)", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "interpolations.png", bbox_inches="tight")
        plt.close(fig)

        torch.manual_seed(42)
        # Scale naive Gaussian sample to match empirical latent std so comparison is fair
        emp_mean = latents_mu.mean(dim=0, keepdim=True)
        emp_std = latents_mu.std(dim=0, keepdim=True).clamp(min=1e-3)
        naive_z = (emp_mean + emp_std * torch.randn(10, model.latent_dim)).to(device)
        naive_imgs = model.decode(naive_z).cpu()

        base_z = latents_mu[idx].to(device)
        noisy_z = base_z + 0.35 * emp_std.to(device) * torch.randn_like(base_z)
        noisy_imgs = model.decode(noisy_z).cpu()

        fig, axes = plt.subplots(2, 10, figsize=(13, 2.8), dpi=140)
        for i in range(10):
            axes[0, i].imshow(naive_imgs[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[1, i].imshow(noisy_imgs[i].permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
            axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
        axes[0, 0].set_ylabel("Naive\nGaussian", fontsize=8, fontweight="bold")
        axes[1, 0].set_ylabel("Noisy\nLatent", fontsize=8, fontweight="bold")
        fig.suptitle("VAE-GAN: Naive Gaussian Prior vs. On-Manifold Perturbations", fontsize=11, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "prior_vs_noisy.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train crisp 32x32 RGB VAE-GAN codec.")
    parser.add_argument("--data", default="data/processed/multigen-rgb/rgb_32x32.npy")
    parser.add_argument("--latent-dim", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--gan-start", type=int, default=40, help="Epoch to enable PatchGAN sharpening")
    parser.add_argument("--adv-weight", type=float, default=0.015)
    parser.add_argument("--edge-weight", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 32x32 RGB VAE-GAN (latent_dim={args.latent_dim}) on {device}...")

    dataset = RGBSpriteDataset(args.data, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = ConvVAE32(latent_dim=args.latent_dim).to(device)
    disc = PatchDiscriminator32().to(device)

    opt_g = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))

    for epoch in range(1, args.epochs + 1):
        model.train()
        disc.train()
        tot_rec, tot_edge, tot_d, n = 0.0, 0.0, 0.0, 0
        use_gan = epoch > args.gan_start
        beta_now = args.beta * min(1.0, epoch / 30.0)

        for x in loader:
            x = x.to(device)
            bs = x.size(0)

            recon, mu, logvar = model(x)

            # 1. Update PatchGAN Discriminator (Hinge loss)
            d_val = 0.0
            if use_gan:
                for p in disc.parameters():
                    p.requires_grad_(True)
                d_real = disc(x)
                d_fake = disc(recon.detach())
                loss_d = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()
                d_val = loss_d.item()

            # 2. Update VAE Generator
            rec_loss = foreground_l1_loss(recon, x)
            e_loss = edge_l1_loss(recon, x)
            kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss_g = rec_loss + args.edge_weight * e_loss + beta_now * kl_loss

            if use_gan:
                for p in disc.parameters():
                    p.requires_grad_(False)
                # Ramp adversarial weight smoothly over 20 epochs
                ramp = min(1.0, (epoch - args.gan_start) / 20.0)
                adv_loss = -disc(recon).mean()
                loss_g = loss_g + (args.adv_weight * ramp) * adv_loss

            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            tot_rec += rec_loss.item() * bs
            tot_edge += e_loss.item() * bs
            tot_d += d_val * bs
            n += bs

        if epoch % 25 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | L1_fg: {tot_rec/n:.4f} | "
                f"Edge: {tot_edge/n:.4f} | D_loss: {tot_d/n:.3f}"
            )

    model.eval()
    all_imgs = torch.stack([dataset[i] for i in range(len(dataset))])
    latents_list = []
    with torch.no_grad():
        for i in range(0, len(all_imgs), 64):
            mu, _ = model.encode(all_imgs[i : i + 64].to(device))
            latents_list.append(mu.cpu())
    latents_mu = torch.cat(latents_list, dim=0)

    out_dir = Path("data/outputs/vae_gan")
    ckpt_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    save_diagnostics(model, all_imgs, latents_mu, out_dir)
    torch.save(
        {
            "model_state": model.state_dict(),
            "latent_dim": args.latent_dim,
            "latents_mu": latents_mu,
            "latent_mean": latents_mu.mean(dim=0),
            "latent_std": latents_mu.std(dim=0),
            "data": args.data,
        },
        ckpt_dir / "conv_vae_gan_32.pt",
    )
    print(f"Saved VAE-GAN checkpoint + {len(latents_mu)} encoded 24D latents.")
    print(f"Inspect diagnostics in {out_dir}/")


if __name__ == "__main__":
    main()