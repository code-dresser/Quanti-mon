import base64
import io
import json
import os
import re

import requests
from PIL import Image

from app.config import LORE_MODEL, OFFICIAL_TYPES, TYPE_TO_BIOME, VALID_HABITATS
from app.schemas import CreatureLore

SYSTEM_PROMPT = (
    "You are the Pokédex archivist for Quanti-mons, a cozy retro monster-taming game. "
    "Look closely at the pixel-art creature sprite and invent an original, charming Dex entry. "
    "Respond ONLY with a single valid JSON object containing exactly these keys:\n"
    '- "name": catchy 1-word creature name (6-12 letters, TitleCase, no spaces or numbers)\n'
    f'- "type": MUST be exactly one of: {", ".join(OFFICIAL_TYPES)}\n'
    f'- "habitat": MUST be exactly one of: {", ".join(VALID_HABITATS)}\n'
    '- "description": 1 vivid, playful Dex sentence (14-24 words) describing its visible features or quirky habit.\n'
    "Never mention AI, pixels, quantum, or prompts in the description."
)


def _sprite_preview_data_uri(img: Image.Image, size: int = 256) -> str:
    """Composite transparent sprite onto white & downscale to keep vision tokens minimal."""
    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255,255,255,255))
    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    rgb = rgb.resize((size,size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"

def _fallback_lore(seed_hash: str) -> CreatureLore:
    idx = int(seed_hash[:4], 16)
    q_type = OFFICIAL_TYPES[idx % len(OFFICIAL_TYPES)]
    habitat = TYPE_TO_BIOME.get(q_type, "starlight-meadow")
    return CreatureLore(
        name=f"Quantix{seed_hash[:3].upper()}",
        type=q_type,
        habitat=habitat,
        description="A rare drifter pulled straight from the shimmering currents of the Quantum Sea.",
    )
    
def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S)
    return json.loads(cleaned)


def generate_creature_lore(
    sprite_img: Image.Image,
    seed_hash: str,
    model: str = LORE_MODEL,
    api_key: str | None = None,
) -> CreatureLore:
    """Generate validated name, type, habitat, and description from a creature sprite."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return _fallback_lore(seed_hash)

    data_uri = _sprite_preview_data_uri(sprite_img)
    payload = {
        "model": model,
        "temperature": 0.85,
        "max_tokens": 180,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this newly caught Quanti-mon and return its JSON Dex entry."},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ],
    }

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "X-Title": "Quanti-mons",
            },
            json=payload,
            timeout=25,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        data = _extract_json(content)

        raw_type = str(data.get("type", "")).strip().title()
        q_type = raw_type if raw_type in OFFICIAL_TYPES else "Psychic"

        raw_hab = str(data.get("habitat", "")).strip().lower().replace(" ", "-")
        habitat = raw_hab if raw_hab in VALID_HABITATS else TYPE_TO_BIOME.get(q_type, "starlight-meadow")

        name = re.sub(r"[^A-Za-z-]", "", str(data.get("name", "")).strip())[:18] or f"Quantix{seed_hash[:3].upper()}"
        desc = " ".join(str(data.get("description", "")).split())[:220]
        if not desc:
            desc = _fallback_lore(seed_hash).description

        return CreatureLore(name=name, type=q_type, habitat=habitat, description=desc)
    except Exception as exc:
        print(f"[lore_generator] Fallback triggered: {exc}")
        return _fallback_lore(seed_hash)
    