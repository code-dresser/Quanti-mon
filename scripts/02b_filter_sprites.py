import argparse
import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def fetch_shape_ids(shapes: list[str], max_id: int) -> list[int]:
    ids: set[int] = set()
    for shape in shapes:
        url = f"https://pokeapi.co/api/v2/pokemon-shape/{shape}/"
        req = urllib.request.Request(url, headers={"User-Agent": "quanti-mons-curator/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for sp in data["pokemon_species"]:
            pid = int(sp["url"].rstrip("/").split("/")[-1])
            if pid <= max_id:
                ids.add(pid)
    return sorted(ids)


def tight_crop_square(img: Image.Image, pad_ratio: float = 0.06) -> Image.Image | None:
    rgba = img.convert("RGBA")
    bbox = rgba.getchannel("A").point(lambda p: 255 if p > 16 else 0).getbbox()
    if bbox is None:
        return None
    cropped = rgba.crop(bbox)
    w, h = cropped.size
    side = max(w, h)
    pad = max(1, int(round(side * pad_ratio)))
    canvas = Image.new("RGBA", (side + 2 * pad, side + 2 * pad), (0, 0, 0, 0))
    canvas.paste(cropped, ((canvas.width - w) // 2, (canvas.height - h) // 2))
    return canvas


def to_ink(square_rgba: Image.Image, size: int = 16) -> np.ndarray:
    arr = np.asarray(square_rgba.resize((size, size), Image.Resampling.BOX), dtype=np.float32) / 255.0
    rgb, alpha = arr[..., :3], arr[..., 3]
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ink = 0.35 + 0.65 * (1.0 - lum)
    return np.where(alpha > 0.15, alpha * ink, 0.0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter cached sprites by PokeAPI body shape.")
    parser.add_argument("--source", default="black-white")
    parser.add_argument("--shapes", nargs="+", default=["upright", "humanoid"])
    parser.add_argument("--max-id", type=int, default=649)
    parser.add_argument("--list-shapes", action="store_true", help="Print all PokeAPI shape names and exit.")
    args = parser.parse_args()

    if args.list_shapes:
        req = urllib.request.Request(
            "https://pokeapi.co/api/v2/pokemon-shape/",
            headers={"User-Agent": "quanti-mons-curator/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            shapes = [r["name"] for r in json.loads(resp.read().decode("utf-8"))["results"]]
        print("Available PokeAPI shapes:", ", ".join(shapes))
        return

    ids = fetch_shape_ids(args.shapes, args.max_id)
    raw_dir = Path("data/raw") / args.source
    tag = "_".join(args.shapes)
    out_dir = Path("data/processed") / f"{args.source}-{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    ink16_list = []
    for pid in ids:
        png = raw_dir / f"{pid:03d}.png"
        if not png.exists():
            continue
        with Image.open(png) as img:
            sq = tight_crop_square(img)
        if sq is not None:
            ink16_list.append(to_ink(sq, 16))

    arr = np.stack(ink16_list)
    out_npy = out_dir / "ink_16x16.npy"
    np.save(out_npy, arr)
    print(f"Saved {len(arr)} sprites ({tag}) -> {out_npy}")

    # Save a 5x5 sample contact sheet of the curated dataset
    fig, axes = plt.subplots(5, 5, figsize=(6, 6), dpi=140)
    for ax, img in zip(axes.flat, arr[:25]):
        ax.imshow(img, cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Curated Dataset ({tag}) — {len(arr)} sprites", fontsize=11, fontweight="bold")
    fig.tight_layout()
    sheet = Path("data") / f"preview_{args.source}_{tag}.png"
    fig.savefig(sheet, bbox_inches="tight")
    plt.close(fig)
    print(f"Contact sheet saved to {sheet}")


if __name__ == "__main__":
    main()