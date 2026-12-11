import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.wgan_common import ClassicalGenerator16

# Elemental tints (RGB in 0..1) — later driven by real IBM QPU bitstrings
PALETTES = {
    7: ("fire", (0.95, 0.42, 0.20)),
    8: ("water", (0.24, 0.62, 0.92)),
    14: ("ghost", (0.58, 0.34, 0.82)),
    17: ("grass", (0.30, 0.76, 0.42)),
}


def make_concept_guide(
    sprite_16: np.ndarray, tint_rgb: tuple[float, float, float], size: int = 512
) -> Image.Image:
    """Turn a (16, 16) ink sprite in [0, 1] into a smooth, color-washed 512x512 RGB guide."""
    # 1. Strip faint background haze and pad with 2px white margin so limbs aren't clipped
    clean = np.where(sprite_16 > 0.14, sprite_16, 0.0)
    padded = np.pad(clean, pad_width=2, mode="constant", constant_values=0.0)  # (20, 20)

    # 2. Upscale smoothly and blur lightly to remove square-pixel stair-stepping
    mask_img = Image.fromarray((padded * 255).astype(np.uint8), mode="L")
    smooth = mask_img.resize((size, size), Image.Resampling.BICUBIC)
    smooth = smooth.filter(ImageFilter.GaussianBlur(radius=6))
    ink = np.asarray(smooth, dtype=np.float32) / 255.0

    # 3. Blend elemental tint onto pure white canvas; keep darker outlines rich
    rgb = np.ones((size, size, 3), dtype=np.float32)
    tint = np.array(tint_rgb, dtype=np.float32)
    # Body takes the elemental hue; high-ink areas (outlines/eyes) darken naturally
    shade = np.clip(1.0 - 0.55 * ink, 0.25, 1.0)[..., None]
    creature_color = tint[None, None, :] * shade
    alpha = np.clip(ink * 1.45, 0.0, 1.0)[..., None]

    blended = (1.0 - alpha) * rgb + alpha * creature_color
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")


def main() -> None:
    ckpt = torch.load("checkpoints/classical_baseline.pt", map_location="cpu", weights_only=True)
    gen = ClassicalGenerator16(z_dim=7)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()

    with torch.no_grad():
        sprites = gen(ckpt["fixed_z"]).squeeze(1).numpy()  # (25, 16, 16)

    out_dir = Path("data/outputs/refiner_test/guides")
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (elem, tint) in PALETTES.items():
        raw = sprites[idx]
        # Save raw 16x16 upscaled with NEAREST for side-by-side comparison
        raw_img = Image.fromarray(((1.0 - raw) * 255).astype(np.uint8), mode="L").resize(
            (512, 512), Image.Resampling.NEAREST
        )
        raw_img.save(out_dir / f"sample_{idx:02d}_{elem}_raw16.png")

        guide = make_concept_guide(raw, tint)
        guide.save(out_dir / f"sample_{idx:02d}_{elem}_guide.png")
        print(f"Saved guide for seed #{idx:02d} ({elem})")


if __name__ == "__main__":
    main()