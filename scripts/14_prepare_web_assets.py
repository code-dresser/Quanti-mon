import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.conv_VAE_color import ConvVAE32
from src.postprocess.pixel_crisp import crisp_pixel_art
from src.postprocess.transparency import (
    center_and_pad_rgba,
    strip_32px_background,
    strip_white_background,
)

# Starter metadata matched to 25 ibm_marrakesh creatures (easy to overwrite via AI lore script later)
STARTER_LORE: list[tuple[str, str, str, str]] = [
    # (working_name, official_type, habitat, description)
    ("Mossgolem",  "Water",    "crystal-cavern",    "An armored tide-walker with a glowing amber core and a moss club on its shoulder."),
    ("Fizzimp",    "Fairy",    "starlight-meadow",  "A mischievous magenta sprite whose horns crackle whenever it laughs."),
    ("Twinkit",    "Fire",     "ember-highlands",   "Two inseparable foxes linked by their tails; they debate every turn before dashing."),
    ("Bonkinder",  "Fire",     "ember-highlands",   "Carries a tiny wooden mallet everywhere and taps rocks to hear sparks chime."),
    ("Amethor",    "Rock",     "crystal-cavern",    "Plated in crystalline violet shells that hum softly in deep caves."),
    ("Cinderag",   "Ground",   "ember-highlands",   "Charges headfirst through rocky ridges, kicking up warm amber dust."),
    ("Galehawk",   "Flying",   "whispering-canopy", "Glides down from high cliffs and punches gusts of wind with its feathered fists."),
    ("Capshroom",  "Poison",   "whispering-canopy", "A curious snouted runner that carries a sturdy red-capped mushroom on its back."),
    ("Umbraclaw",  "Dark",     "crystal-cavern",    "Its armored shoulders glow crimson when patrolling dark caverns at dusk."),
    ("Leafblade",  "Grass",    "whispering-canopy", "Hones the pale blade on its forearm against sunlit bamboo stalks."),
    ("Aegisbug",   "Bug",      "ember-highlands",   "Locks its horned crest and tower shield together to block rolling boulders."),
    ("Puffberry",  "Fairy",    "starlight-meadow",  "Floats lazily on warm breezes, leaving a faint scent of sweet berries."),
    ("Axoflutter", "Water",    "starlight-meadow",  "Skims across shallow moonlit pools using its ribbon-like lavender fins."),
    ("Plumekit",   "Normal",   "whispering-canopy", "Perches quietly in tall pines, mimicking the calls of forest travelers."),
    ("Petalbee",   "Bug",      "starlight-meadow",  "Collects shimmering nectar dust on its oversized pastel ears."),
    ("Blushdrake", "Dragon",   "ember-highlands",   "A gentle pastel wyrm whose scales warm up like sunlit sandstone."),
    ("Vergriff",   "Flying",   "whispering-canopy", "Its curved emerald crest slices cleanly through dense canopy gusts."),
    ("Voltiram",   "Electric", "starlight-meadow",  "Fluffy blush wool stores static; brushing it sends tiny sparks dancing."),
    ("Pebblefist", "Fighting", "crystal-cavern",    "Pounds cavern floors with its oversized stone gauntlets to signal friends."),
    ("Tapicryst",  "Psychic",  "crystal-cavern",    "Uses its glowing crystal tail like a lantern while sniffing out shiny pebbles."),
    ("Glaciokaju", "Ice",      "frost-peak",        "Jagged steel-blue spines freeze moisture out of the mountain air on contact."),
    ("Hookpang",   "Steel",    "ember-highlands",   "Swings an iron hook-flail with surprising precision to fish up rare ores."),
    ("Glimmage",   "Psychic",  "starlight-meadow",  "A starry-cloaked trickster that juggles tiny arcs of golden light."),
    ("Cowlwisp",   "Ghost",    "frost-peak",        "Drifts silently through snowy passes under a tattered mossy hood."),
    ("Thornlance", "Grass",    "whispering-canopy", "Guards mossy clearings with its pearlescent horn-lance held at the ready."),
]

TYPE_THEMES = {
    "Normal":   {"ray_a": "#f3f1e8", "ray_b": "#e6e2d3", "pill": "#c4bfa8"},
    "Fire":     {"ray_a": "#ffe6d1", "ray_b": "#ffd3b3", "pill": "#ff9166"},
    "Water":    {"ray_a": "#d6f0ff", "ray_b": "#bce5ff", "pill": "#68b5ff"},
    "Electric": {"ray_a": "#fff6c2", "ray_b": "#ffec99", "pill": "#ffd94a"},
    "Grass":    {"ray_a": "#dff7d6", "ray_b": "#c6efb8", "pill": "#78d478"},
    "Ice":      {"ray_a": "#def9ff", "ray_b": "#c2f0fc", "pill": "#7ee0f0"},
    "Fighting": {"ray_a": "#ffe0dc", "ray_b": "#ffc8c2", "pill": "#e8786d"},
    "Poison":   {"ray_a": "#f2ddff", "ray_b": "#e4c4fa", "pill": "#c47ae8"},
    "Ground":   {"ray_a": "#f6e7cf", "ray_b": "#ebd4b0", "pill": "#e0b36e"},
    "Flying":   {"ray_a": "#e4ecff", "ray_b": "#cfdcff", "pill": "#9ab3ff"},
    "Psychic":  {"ray_a": "#ffe0ee", "ray_b": "#ffc7df", "pill": "#ff7eb3"},
    "Bug":      {"ray_a": "#edf7c8", "ray_b": "#dfeeab", "pill": "#aecd4e"},
    "Rock":     {"ray_a": "#efe8d8", "ray_b": "#e0d5be", "pill": "#c7b483"},
    "Ghost":    {"ray_a": "#e6e0fa", "ray_b": "#d4caf5", "pill": "#9b87d6"},
    "Dragon":   {"ray_a": "#e0e3ff", "ray_b": "#cad0ff", "pill": "#848dff"},
    "Dark":     {"ray_a": "#e3dfe8", "ray_b": "#d1cadb", "pill": "#8c7f99"},
    "Steel":    {"ray_a": "#e6edf5", "ray_b": "#d2dfec", "pill": "#9cb3c9"},
    "Fairy":    {"ray_a": "#ffe3f2", "ray_b": "#ffcae6", "pill": "#f79ac8"},
}


@torch.no_grad()
def load_qpu_raw_sprites(qpu_json: Path, vae_ckpt_path: Path, q_ckpt_path: Path) -> tuple[np.ndarray, dict]:
    data = json.loads(qpu_json.read_text(encoding="utf-8"))
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=True)
    q_ckpt = torch.load(q_ckpt_path, map_location="cpu", weights_only=True)

    vae = ConvVAE32(latent_dim=int(vae_ckpt["latent_dim"]))
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.eval()

    qpu_z = torch.tensor(data["qpu_z_std"], dtype=torch.float32)
    z_raw = qpu_z * q_ckpt["latent_std"] + q_ckpt["latent_mean"]
    imgs = vae.decode(z_raw).permute(0, 2, 3, 1).cpu().numpy()
    return imgs, data


def make_checkerboard(size: int = 256, cell: int = 16) -> Image.Image:
    ys, xs = np.indices((size, size))
    board = ((ys // cell) + (xs // cell)) % 2
    # Medium slate-blue checker makes both white halos AND accidental transparent holes obvious
    c0 = np.array([58, 72, 98, 255], dtype=np.uint8)
    c1 = np.array([78, 96, 128, 255], dtype=np.uint8)
    arr = np.where(board[..., None] == 0, c0, c1)
    return Image.fromarray(arr, mode="RGBA")


def main() -> None:
    qpu_path = Path("assets/qpu_results/ibm_qpu_top25.json")
    manifest_path = Path("assets/refined/openrouter/manifest.json")
    refined_dir = Path("assets/refined/openrouter")

    qpu_raw_all, qpu_meta = load_qpu_raw_sprites(
        qpu_path,
        Path("checkpoints/conv_vae_gan_32.pt"),
        Path("checkpoints/latent_qgan_v2.pt"),
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    slots_meta = manifest["slots"]
    l2_drifts = qpu_meta["metrics"]["latent_l2_per_seed"]

    # Output directories for the web app
    web_root = Path("web")
    sprites_remastered = web_root / "assets/sprites/remastered"
    sprites_crisp = web_root / "assets/sprites/crisp"
    sprites_raw = web_root / "assets/sprites/raw"
    for d in (sprites_remastered, sprites_crisp, sprites_raw):
        d.mkdir(parents=True, exist_ok=True)
    (web_root / "data").mkdir(parents=True, exist_ok=True)

    creatures = []
    qa_images: list[tuple[int, str, Image.Image]] = []

    for slot in range(len(qpu_raw_all)):
        slot_key = f"{slot:02d}"
        dex_num = slot + 1
        dex_id = f"{dex_num:03d}"

        # 1. Strip white background & center the Nano Banana remaster
        src_remaster_path = refined_dir / f"slot_{slot_key}.png"
        remaster_rgba = strip_white_background(Image.open(src_remaster_path))
        remaster_web = center_and_pad_rgba(remaster_rgba, out_size=512, pad_frac=0.07, pixelated=False)
        remaster_web.save(sprites_remastered / f"{dex_id}.png")

        # 2. Export transparent 16c Deterministic Crisp + Raw QPU sprites (pixel-sharp 256x256)
        raw_arr = qpu_raw_all[slot]
        crisp_arr = crisp_pixel_art(raw_arr, n_colors=16)

        crisp_web = center_and_pad_rgba(strip_32px_background(crisp_arr), out_size=256, pad_frac=0.08, pixelated=True)
        raw_web = center_and_pad_rgba(strip_32px_background(raw_arr, white_thresh=246, chroma_thresh=10), out_size=256, pad_frac=0.08, pixelated=True)
        crisp_web.save(sprites_crisp / f"{dex_id}.png")
        raw_web.save(sprites_raw / f"{dex_id}.png")

        # 3. Build Dex entry combining starter lore + real IBM QPU telemetry
        name, q_type, habitat, desc = STARTER_LORE[slot]
        ref_info = slots_meta.get(slot_key, {})
        creatures.append(
            {
                "dex_number": dex_num,
                "dex_id": dex_id,
                "qpu_slot": slot,
                "name": name,
                "type": q_type,
                "habitat": habitat,
                "description": desc,
                "lore_source": "starter",
                "sprites": {
                    "remastered": f"assets/sprites/remastered/{dex_id}.png",
                    "crisp": f"assets/sprites/crisp/{dex_id}.png",
                    "raw": f"assets/sprites/raw/{dex_id}.png",
                },
                "quantum": {
                    "backend": qpu_meta["backend"],
                    "job_id": qpu_meta["job_id"],
                    "shots": qpu_meta["shots"],
                    "latent_drift_l2": round(float(l2_drifts[slot]), 3),
                    "silhouette_iou": ref_info.get("iou"),
                    "color_corr": ref_info.get("color_corr"),
                },
            }
        )
        qa_images.append((dex_num, name, remaster_web))
        print(f"[No. {dex_id}] {name:11s} ({q_type:6s}) -> exported transparent 3-stage PNGs")

    # Save web/data/pokedex.json
    pokedex_payload = {
        "project": "Quanti-mons Creature Dex",
        "hardware": {
            "backend": qpu_meta["backend"],
            "job_id": qpu_meta["job_id"],
            "shots": qpu_meta["shots"],
            "n_qubits": 8,
            "trainable_params": 160,
            "held_out_mmd_quantum": 0.0062,
            "held_out_mmd_classical_156p": 0.0661,
            "held_out_mmd_classical_6k": 0.0051,
        },
        "type_themes": TYPE_THEMES,
        "creatures": creatures,
    }
    json_path = web_root / "data/pokedex.json"
    json_path.write_text(json.dumps(pokedex_payload, indent=2), encoding="utf-8")

    # Render a dark-checkerboard QA sheet so any leftover white halo or missing wool shows immediately
    qa_dir = Path("data/outputs/web_prep")
    qa_dir.mkdir(parents=True, exist_ok=True)
    checker = make_checkerboard(size=256, cell=16)

    fig, axes = plt.subplots(5, 5, figsize=(8.2, 8.5), dpi=160)
    for ax, (dex_num, name, sprite) in zip(axes.flat, qa_images):
        thumb = sprite.resize((256, 256), Image.Resampling.LANCZOS)
        comp = Image.alpha_composite(checker, thumb)
        ax.imshow(comp)
        ax.set_title(f"#{dex_num:03d} {name}", fontsize=7.5, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Transparency QA Sheet (Dark Checkerboard = Transparent)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    qa_path = qa_dir / "transparency_qa_grid.png"
    fig.savefig(qa_path, bbox_inches="tight")
    plt.close(fig)

    print(f"\nExported {len(creatures)} creatures -> {json_path}")
    print(f"Inspect cutouts on dark checkerboard -> {qa_path}")


if __name__ == "__main__":
    main()