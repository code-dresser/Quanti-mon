import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conv_VAE_color import ConvVAE32
from src.postprocess.neural_refiner import refine_openrouter_nanobanana
from src.postprocess.pixel_crisp import crisp_pixel_art

TRANSIENT_CODES = ("429", "502", "503", "504")


@torch.no_grad()
def load_qpu_sprites(qpu_json: str, vae_ckpt_path: str, q_ckpt_path: str) -> tuple[np.ndarray, dict]:
    data = json.loads(Path(qpu_json).read_text(encoding="utf-8"))
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=True)
    q_ckpt = torch.load(q_ckpt_path, map_location="cpu", weights_only=True)

    vae = ConvVAE32(latent_dim=int(vae_ckpt["latent_dim"]))
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.eval()

    qpu_z = torch.tensor(data["qpu_z_std"], dtype=torch.float32)
    z_raw = qpu_z * q_ckpt["latent_std"] + q_ckpt["latent_mean"]
    imgs = vae.decode(z_raw).permute(0, 2, 3, 1).cpu().numpy()
    return imgs, data


def composite_on_white(img: Image.Image) -> np.ndarray:
    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, rgba).convert("RGB"), dtype=np.float32) / 255.0


def refine_with_retry(
    sprite_rgb: np.ndarray,
    model: str,
    resolution: str,
    transparent: bool,
    max_retries: int = 3,
):
    for attempt in range(1, max_retries + 1):
        try:
            return refine_openrouter_nanobanana(
                sprite_rgb,
                model=model,
                resolution=resolution,
                transparent_bg=transparent,
            )
        except (requests.RequestException, RuntimeError) as exc:
            is_transient = isinstance(exc, requests.RequestException) or any(
                code in str(exc) for code in TRANSIENT_CODES
            )
            if is_transient and attempt < max_retries:
                wait = 4.0 * attempt
                print(f"    Transient error ({exc}), retrying in {wait:.0f}s...")
                time.sleep(wait)
                continue
            raise


def save_summary_sheets(
    available: list[int],
    slots_meta: dict[str, dict],
    qpu_raw_all: np.ndarray,
    cache_dir: Path,
    out_dir: Path,
    backend: str,
    model: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Refined Roster Grid (adapts columns for small test runs or full 5x5)
    cols = min(5, len(available))
    rows_n = (len(available) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 1.55, rows_n * 1.65), dpi=160, squeeze=False)
    for ax in axes.flat:
        ax.axis("off")

    for idx_pos, slot in enumerate(available):
        r, c = divmod(idx_pos, cols)
        info = slots_meta[f"{slot:02d}"]
        img_disp = composite_on_white(Image.open(cache_dir / info["file"]))
        axes[r, c].imshow(img_disp, interpolation="nearest")
        axes[r, c].set_title(f"#{slot:02d} IoU:{info['iou']:.2f}", fontsize=7.5, pad=2)
        axes[r, c].axis("on")
        axes[r, c].set_xticks([])
        axes[r, c].set_yticks([])

    fig.suptitle(f"Quanti-mons ({backend} QPU) — {model}", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "qpu_refined_grid.png", bbox_inches="tight")
    plt.close(fig)

    # 2. 3-Stage Progression Sheet (1 item/row for <=6 sprites, 2 items/row for larger batches)
    two_col = len(available) > 6
    n_rows = (len(available) + 1) // 2 if two_col else len(available)
    n_cols = 6 if two_col else 3
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(11.5 if two_col else 6.6, n_rows * 1.75), dpi=150, squeeze=False
    )
    headers = ["QPU Raw", "16c Crisp", "Nano Banana"] * (2 if two_col else 1)
    for c, h in enumerate(headers):
        axes[0, c].set_title(h, fontsize=8.5, fontweight="bold")

    for i, slot in enumerate(available):
        r = i % n_rows if two_col else i
        col_off = (i // n_rows) * 3 if two_col else 0
        raw = qpu_raw_all[slot]
        crisp = crisp_pixel_art(raw, n_colors=16)
        refined_disp = composite_on_white(Image.open(cache_dir / f"slot_{slot:02d}.png"))

        axes[r, col_off].imshow(raw, interpolation="nearest")
        axes[r, col_off].set_ylabel(f"#{slot:02d}", fontsize=8.5, rotation=0, labelpad=14)
        axes[r, col_off + 1].imshow(crisp, interpolation="nearest")
        axes[r, col_off + 2].imshow(refined_disp, interpolation="nearest")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"3-Stage Pipeline — Real {backend} QPU -> Nano Banana", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "qpu_3stage_roster.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-refine cached IBM QPU Quanti-mons via OpenRouter Nano Banana.")
    parser.add_argument("--slots", type=int, nargs="+", default=list(range(25)), help="Slots to refine (default: 0..24)")
    parser.add_argument("--model", default="google/gemini-nano-banana-3", help="OpenRouter image model slug")
    parser.add_argument("--resolution", default="1K", choices=["512", "1K", "2K"], help="Output resolution tier")
    parser.add_argument("--input-mode", choices=["raw", "crisp"], default="raw", help="Feed raw VAE or 16c crisp sprite")
    parser.add_argument("--transparent", action="store_true", help="Request native PNG transparency")
    parser.add_argument("--overwrite", action="store_true", help="Re-generate slots even if already cached")
    parser.add_argument("--delay", type=float, default=0.8, help="Pause between API requests (seconds)")
    args = parser.parse_args()

    qpu_raw_all, qpu_meta = load_qpu_sprites(
        "assets/qpu_results/ibm_qpu_top25.json",
        "checkpoints/conv_vae_gan_32.pt",
        "checkpoints/latent_qgan_v2.pt",
    )
    backend, job_id = qpu_meta["backend"], qpu_meta["job_id"]

    cache_dir = Path("assets/refined/openrouter")
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    slots_meta: dict[str, dict] = manifest.get("slots", {})

    for slot in args.slots:
        slot_key = f"{slot:02d}"
        png_path = cache_dir / f"slot_{slot_key}.png"
        raw = qpu_raw_all[slot]

        if png_path.exists() and slot_key in slots_meta and not args.overwrite:
            print(f"[Slot #{slot_key}] Cached -> IoU={slots_meta[slot_key]['iou']:.2f}")
            continue

        source_in = crisp_pixel_art(raw, n_colors=16) if args.input_mode == "crisp" else raw
        print(f"[Slot #{slot_key}] Refining {backend} sprite via {args.model} (input={args.input_mode})...")
        res = refine_with_retry(
            source_in,
            model=args.model,
            resolution=args.resolution,
            transparent=args.transparent,
        )
        res.image.save(png_path)

        slots_meta[slot_key] = {
            "slot": slot,
            "file": png_path.name,
            "provider": res.provider,
            "input_mode": args.input_mode,
            "resolution": args.resolution,
            "transparent": args.transparent,
            "iou": round(res.silhouette_iou, 4),
            "color_corr": round(res.color_corr, 4),
            "flagged": bool(res.flagged_overachieve),
        }
        manifest = {
            "backend": backend,
            "qpu_job_id": job_id,
            "model": args.model,
            "resolution": args.resolution,
            "slots": slots_meta,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        tag = "DRIFT!" if res.flagged_overachieve else "OK"
        print(f"    -> Saved {png_path.name} | IoU={res.silhouette_iou:.3f} | Color={res.color_corr:.3f} [{tag}]")
        time.sleep(args.delay)

    available = sorted(int(k) for k in slots_meta if (cache_dir / f"slot_{k}.png").exists())
    if not available:
        return

    out_dir = Path("data/outputs/refined/openrouter_batch")
    save_summary_sheets(available, slots_meta, qpu_raw_all, cache_dir, out_dir, backend, args.model)

    ious = [slots_meta[f"{s:02d}"]["iou"] for s in available]
    flagged_cnt = sum(1 for s in available if slots_meta[f"{s:02d}"]["flagged"])
    print(f"\nDone ({len(available)} sprites) | Mean IoU: {np.mean(ious):.3f} | Flagged: {flagged_cnt}")
    print(f"Inspect grids in {out_dir}/")


if __name__ == "__main__":
    main()