import argparse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SOURCES = {
    "emerald": (
        "https://raw.githubusercontent.com/PokeAPI/sprites/master/"
        "sprites/pokemon/versions/generation-iii/emerald/{id}.png"
    ),
    "icons": (
        "https://raw.githubusercontent.com/PokeAPI/sprites/master/"
        "sprites/pokemon/versions/generation-vii/icons/{id}.png"
    ),
    "black-white": (
        "https://raw.githubusercontent.com/PokeAPI/sprites/master/"
        "sprites/pokemon/versions/generation-v/black-white/{id}.png"
    ),
}

# 12 recognizable Pokémon for the visual readability test
PREVIEW_IDS = [1, 4, 7, 25, 39, 54, 94, 133, 143, 150, 197, 258]


def download_sprite(poke_id: int, source: str, output_dir: Path) -> Path|None:
    '''
    Download a Pokémon sprite from the given source and save it to the output directory.
    args:
        poke_id: The Pokémon ID to download.
        source: The source to download from (must be a key in SOURCES).
        output_dir: The directory to save the downloaded sprite.
    '''
    
    out_path = output_dir / f"{poke_id:03d}.png"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path  # Already downloaded
    
    url = SOURCES[source].format(id=poke_id)
    req = urllib.request.Request(url, headers={"User-Agent": "quanti-mons-fetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            out_path.write_bytes(resp.read())
        return out_path
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
        print(f"Failed to download {poke_id} from {source}: {e}")
        return None
    
def tight_crop_square(img: Image.Image, pad_ratio:float = 0.06) -> Image.Image|None:
    """Crop tightly to non-transparent pixels and center on a square canvas."""
    rgba = img.convert("RGBA")
    alpha = rgba.getchannel("A")
    bbox = alpha.point(lambda p: 255 if p > 16 else 0 ).getbbox()
    if bbox is None:
        return None
    
    cropped = rgba.crop(bbox)
    w,h = cropped.size
    side = max(w,h)
    pad = max(1, int(round(side * pad_ratio)))
    canvas_size = side + 2 * pad
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0,0,0,0))
    offset  = ((canvas_size - w) // 2, (canvas_size - h) // 2)
    canvas.paste(cropped, offset)
    return canvas



def to_representations(square_rgba: Image.Image, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return two (size, size) float32 arrays in [0.0, 1.0]:
      - silhouette: crisp foreground mask (0 = background, 1 = creature)
      - shaded:     ink-style grayscale (0 = background, 0.35-1.0 = body & dark outlines)
    """
    
    # BOX resampling acts as clean area-averaging without Lanczos ringing halos
    resized = square_rgba.resize((size, size), Image.Resampling.BOX)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    
    rgb = arr[..., :3]
    alpha = arr[..., 3]

    # Silhouette: boost slightly so thin limbs don't fade out, clip to [0, 1]
    silhouette = np.clip(alpha * 1.15, 0.0, 1.0)
    
    # Ink-shaded: invert luminance inside the sprite so dark outlines/eyes = high probability
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ink = 0.35 + 0.65 * (1.0 - luminance)
    shaded = np.where(alpha > 0.15, alpha * ink, 0.0)

    return silhouette.astype(np.float32), shaded.astype(np.float32)


def save_contact_sheet(
    records: dict[int, dict[str, object]], source: str, out_path: Path
) -> None:
    ids = [pid for pid in PREVIEW_IDS if pid in records]
    if not ids:
        ids = sorted(records.keys())[:12]

    half = (len(ids) + 1) // 2
    fig, axes = plt.subplots(half, 8, figsize=(14, half * 1.85), dpi=150)
    if half == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Orig", "16×16 Silh", "16×16 Ink", "32×32 Ink"] * 2
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=9, fontweight="bold")

    for idx, pid in enumerate(ids):
        row = idx % half
        col_offset = 0 if idx < half else 4
        rec = records[pid]

        axes[row, col_offset + 0].imshow(rec["orig"], interpolation="nearest")
        axes[row, col_offset + 0].set_ylabel(f"#{pid:03d}", fontsize=8, rotation=0, labelpad=18)

        axes[row, col_offset + 1].imshow(
            rec["sil16"], cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest"
        )
        axes[row, col_offset + 2].imshow(
            rec["ink16"], cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest"
        )
        axes[row, col_offset + 3].imshow(
            rec["ink32"], cmap="gray_r", vmin=0.0, vmax=1.0, interpolation="nearest"
        )

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Quanti-mons Readability Check — Source: {source}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and preprocess Pokémon sprites.")
    parser.add_argument("--source", choices=list(SOURCES), default="emerald")
    parser.add_argument("--max-id", type=int, default=386, help="Max Pokédex ID (386 = Gen 1-3)")
    args = parser.parse_args()

    raw_dir = Path("data/raw") / args.source
    proc_dir = Path("data/processed") / args.source
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading IDs 1..{args.max_id} from '{args.source}'...")
    downloaded: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(download_sprite, pid, args.source, raw_dir): pid
            for pid in range(1, args.max_id + 1)
        }
        for fut in as_completed(futures):
            pid = futures[fut]
            path = fut.result()
            if path is not None:
                downloaded[pid] = path

    print(f"Downloaded/cached {len(downloaded)} sprites. Preprocessing...")

    sil16_list, ink16_list, ink32_list = [], [], []
    preview_records: dict[int, dict[str, object]] = {}

    for pid in sorted(downloaded):
        with Image.open(downloaded[pid]) as img:
            square = tight_crop_square(img)
        if square is None:
            continue

        sil16, ink16 = to_representations(square, 16)
        _, ink32 = to_representations(square, 32)

        sil16_list.append(sil16)
        ink16_list.append(ink16)
        ink32_list.append(ink32)

        if pid in PREVIEW_IDS:
            preview_records[pid] = {
                "orig": square,
                "sil16": sil16,
                "ink16": ink16,
                "ink32": ink32,
            }

    np.save(proc_dir / "sil_16x16.npy", np.stack(sil16_list))
    np.save(proc_dir / "ink_16x16.npy", np.stack(ink16_list))
    np.save(proc_dir / "ink_32x32.npy", np.stack(ink32_list))

    sheet_path = Path("data") / f"preview_{args.source}.png"
    save_contact_sheet(preview_records, args.source, sheet_path)

    print(f"Saved {len(sil16_list)} processed sprites to {proc_dir}/")
    print(f"Open contact sheet to inspect readability: {sheet_path}")


if __name__ == "__main__":
    main()