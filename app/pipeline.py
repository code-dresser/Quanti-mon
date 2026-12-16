import hashlib
import os
import secrets
import sys
import time
from dataclasses import dataclass

from PIL import Image

from app.config import REMASTER_MODEL, REMASTER_RESOLUTION, ROOT
from app.lore_generator import generate_creature_lore
from app.quantum_engine import QuantumEngine
from app.schemas import CreatureLore, FishRequest

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.postprocess.neural_refiner import refine_openrouter_nanobanana
from src.postprocess.transparency import center_and_pad_rgba, strip_32px_background


@dataclass
class CastOutput:
    lore: CreatureLore
    raw_pil: Image.Image
    crisp_pil: Image.Image
    remastered_pil: Image.Image | None


def resolve_seed(raw_seed: str | None) -> tuple[str, str]:
    """Normalize a trainer name / browser hash, or mint a fresh quantum-foam seed."""
    cleaned = (raw_seed or "").strip()
    if not cleaned:
        cleaned = f"foam-{int(time.time())}-{secrets.token_hex(3)}"
    digest = hashlib.sha256(cleaned.lower().encode("utf-8")).hexdigest()[:16]
    return cleaned, digest


class FishingPipeline:
    def __init__(self, engine: QuantumEngine) -> None:
        self.engine = engine

    def cast(self, req: FishRequest, seed_text: str, seed_hash: str) -> CastOutput:
        # 1. 8-qubit circuit + Conv-VAE + Goldilocks + 16c deterministic shader
        pick, raw_arr, crisp_arr = self.engine.sample(
            seed_text=seed_text,
            pool_size=req.pool_size,
            angle_scale=req.angle_scale,
        )

        raw_pil = center_and_pad_rgba(
            strip_32px_background(raw_arr, white_thresh=246, chroma_thresh=10),
            out_size=256,
            pad_frac=0.08,
            pixelated=True,
        )
        crisp_pil = center_and_pad_rgba(
            strip_32px_background(crisp_arr),
            out_size=256,
            pad_frac=0.08,
            pixelated=True,
        )

        # 2. Nano Banana remaster + highlight-safe RGBA cutout
        remastered_pil: Image.Image | None = None
        iou_log = "n/a"
        if req.remaster and os.environ.get("OPENROUTER_API_KEY"):
            try:
                res = refine_openrouter_nanobanana(
                    raw_arr,
                    model=REMASTER_MODEL,
                    resolution=REMASTER_RESOLUTION,
                    transparent_bg=False,
                    auto_strip_bg=True,
                )
                remastered_pil = center_and_pad_rgba(
                    res.image,
                    out_size=512,
                    pad_frac=0.07,
                    pixelated=False,
                )
                iou_log = f"{res.silhouette_iou:.3f}"
            except Exception as exc:
                print(f"[pipeline] Nano Banana failed, returning 16c fallback: {exc}")

        # 3. Vision AI lore (name, type, habitat, description)
        lore = generate_creature_lore(
            remastered_pil if remastered_pil is not None else crisp_pil,
            seed_hash=seed_hash,
        )

        print(
            f"[cast] seed={seed_hash} name={lore.name} ({lore.type}) | "
            f"d1={float(pick.d1[0]):.2f} d5={float(pick.d5[0]):.2f} iou={iou_log}"
        )
        return CastOutput(
            lore=lore,
            raw_pil=raw_pil,
            crisp_pil=crisp_pil,
            remastered_pil=remastered_pil,
        )
