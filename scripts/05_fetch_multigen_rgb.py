import argparse
import hashlib
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE_URL = "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/versions"

GAMES = {
    "emerald": ("generation-iii/emerald", 386),
    "diamond-pearl": ("generation-iv/diamond-pearl", 493),
    "platinum": ("generation-iv/platinum", 493),
    "heartgold-soulsilver": ("generation-iv/heartgold-soulsilver", 493),
    "black-white": ("generation-v/black-white", 649),
}


def fetch_shapes_id(shapes: list[str],max_id: int = 649) -> list[int]:
    '''Fetch the shape IDs for the given shapes from the PokeAPI.'''
    ids: set[int] = set()
    for shape in shapes:
        url = f"https://pokeapi.co/api/v2/pokemon-shape/{shape}/"
        req = urllib.request.Request(url,headers={"User-Agent": "quanti-mons-multigen/1.0"})
        with urllib.request.urlopen(req,timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))
        for sp in data["pokemon_species"]:
            pid = int(sp["url"].rstrip("/").split("/")[-1])
            if pid <= max_id:
                ids.add(pid)
    return sorted(ids)


def download_one(game: str, pid: int, shiny:bool) -> Path|None:
    rel_path, _ = GAMES[game]
    sub = "shiny" if shiny else ""
    out_dir = Path("data/raw") / game / sub if sub else Path("data/raw") / game
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pid:03d}.png"
    
    
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    
    url = f"{BASE_URL}/{rel_path}/shiny/{pid}.png" if shiny else f"{BASE_URL}/{rel_path}/{pid}.png"
    req = urllib.request.Request(url,headers={"User-Agent": "quanti-mons-multigen/1.0"})
    try:
        with urllib.request.urlopen(req,timeout=15) as response:
            out_path.write_bytes(response.read())
        return out_path
    except(urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
        print(f"Failed to download {url}: {e}")
        return None
    

def sprite_to_rgb(png_path: Path, size: int = 32, pad_ratio: float = 0.0) -> np.ndarray|None:
    '''Convert a sprite PNG to a 32x32 RGB array.'''
    with Image.open(png_path) as img:
        rgba = img.convert("RGBA")
        
    bbox = rgba.getchannel("A").point(lambda x: 255 if x < 16 else 0).getbbox()
    if bbox is None:
        return None
    
    cropped = rgba.crop(bbox)
    w,h = cropped.size
    size = max(w,h)
    pad = max(1, int(round(size * pad_ratio)))
    canvas = Image.new("RGBA", (size + 2*pad, size + 2*pad), (0,0,0,0))
    canvas.paste(cropped, (pad + (size - w)//2, pad + (size - h)//2))
    
    #Resize with BOX, then alpha-blend onto white background
    resized = canvas.resize((32,32), Image.Resampling.BOX)
    arr = np.array(resized,dtype=np.float32) / 255.0
    rgb = arr[...,:3]
    alpha = arr[...,3:4]
    composed =  alpha * rgb + (1-alpha) * 1.0
    return np.clip(composed, 0.0, 1.0).astype(np.float32)

def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated multi-gen 32x32 RGB dataset.")
    parser.add_argument("--shapes", nargs="+", default=["upright", "humanoid"])
    parser.add_argument("--no-shiny", action="store_true", help="Exclude shiny palette variants.")
    args = parser.parse_args()

    ids = fetch_shapes_id(args.shapes, max_id=649)
    print(f"Found {len(ids)} species matching {args.shapes}.")

    tasks: list[tuple[str, int, bool]] = []
    for game, (_, max_gen_id) in GAMES.items():
        for pid in ids:
            if pid <= max_gen_id:
                tasks.append((game, pid, False))
                if not args.no_shiny:
                    tasks.append((game, pid, True))

    print(f"Fetching/checking {len(tasks)} multi-gen sprites...")
    downloaded: list[Path] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download_one, g, pid, sh) for g, pid, sh in tasks]
        for fut in as_completed(futures):
            p = fut.result()
            if p is not None:
                downloaded.append(p)

    # Sort deterministically, preprocess, and deduplicate exact frames across games
    seen_hashes: set[str] = set()
    sprites: list[np.ndarray] = []
    for path in sorted(downloaded):
        arr = sprite_to_rgb(path, size=32)
        if arr is None:
            continue
        digest = hashlib.md5((arr * 255).astype(np.uint8).tobytes()).hexdigest()
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            sprites.append(arr)

    dataset = np.stack(sprites)  # (N, 32, 32, 3)
    out_dir = Path("data/processed/multigen-rgb")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / "rgb_32x32.npy"
    np.save(out_npy, dataset)
    print(f"Saved {len(dataset)} unique 32x32 RGB sprites -> {out_npy}")

    # Save a 6x6 random sample sheet
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(dataset), size=min(36, len(dataset)), replace=False)
    fig, axes = plt.subplots(6, 6, figsize=(7, 7), dpi=140)
    for ax, idx in zip(axes.flat, sample_idx):
        ax.imshow(dataset[idx], interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Multi-Gen 2D RGB Dataset — {len(dataset)} unique sprites", fontsize=11, fontweight="bold")
    fig.tight_layout()
    sheet = Path("data/preview_multigen_rgb.png")
    fig.savefig(sheet, bbox_inches="tight")
    plt.close(fig)
    print(f"Contact sheet saved to {sheet}")


if __name__ == "__main__":
    main()
    