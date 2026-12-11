import base64
import io
import os
import time
import uuid
from dataclasses import dataclass
from src.postprocess.transparency import strip_white_background
import numpy as np
import requests
from PIL import Image

STRICT_REMASTER_PROMPT = (
    "Clean up and polish this exact 32x32 retro monster pixel-art sprite into a crisp "
    "Nintendo DS / Gen 5 Pokemon-style 64x64 pixel-art sprite on a pure solid white background. "
    "STRICT FAITHFULNESS RULES: "
    "1) Preserve the exact silhouette, pose, proportions, and orientation pixel-for-pixel. "
    "2) Preserve every color region and small accent in its exact position — do not shift the palette. "
    "3) ONLY sharpen internal shading, cluster clean pixel ramps, add crisp 1px dark selective outlines, "
    "and clarify existing features already visible in the sprite. "
    "4) Do NOT invent new limbs, weapons, wings, horns, hats, accessories, background elements, or shadows."
)

PIXEL_POKEMON_PROMPT = (
    "official Gen 5 Nintendo DS monster-taming game battle sprite of a cute bipedal creature "
    "facing front-left in 3/4 view, clearly segmented head, torso, arms, legs, and tail separated "
    "by thin 1px internal dark outlines, expressive eyes, distinct rounded 3D cel-shaded volumes "
    "with crisp highlights and deep cool shadows, clean 16-color pixel clusters, pure pixel art"
)

ARTFUL_POKEMON_PROMPT = (
    "Redraw the creature from the reference image as an official, charming Nintendo DS / Gen 5 "
    "monster-taming battle sprite in clean 64x64-style pixel art on a pure solid white background. "
    "ART DIRECTION: Give the creature appealing monster design and clear 3D readability — clearly "
    "segmented head, expressive eyes, torso, arms, legs, and tail separated by crisp dark 1px "
    "pixel-art outlines, rich hue-shifted cel shading, and tidy pixel clusters. "
    "KEEP LIST FROM REFERENCE: Keep the creature's exact overall silhouette, facing direction, "
    "stance, main color zones, and signature accents in their original positions (such as shoulder "
    "tufts, shields, fins, wisps, or crests). Clarify ambiguous pixel smudges into believable "
    "organic anatomy rather than flat patches, without adding unrelated props, text, or shadows."
)

@dataclass
class RefinementResult:
    image: Image.Image
    provider: str
    silhouette_iou: float
    color_corr: float
    flagged_overachieve: bool


def _rgb_array_to_pil(sprite_rgb: np.ndarray) -> Image.Image:
    arr = (np.clip(sprite_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fg_mask(rgb_float: np.ndarray, bg_thresh: float = 0.10) -> np.ndarray:
    return np.max(1.0 - rgb_float, axis=-1) >= bg_thresh


def compute_refinement_fidelity(
    source_rgb_32: np.ndarray,
    refined_img: Image.Image,
    iou_threshold: float = 0.65,
    corr_threshold: float = 0.65,
) -> tuple[float, float, bool]:
    """
    Downscale the refined sprite back to 32x32 and measure:
      - Silhouette IoU (flags if the refiner invented limbs/props or altered the pose)
      - RGB Color Correlation inside the overlapping body
    """
    src = np.clip(source_rgb_32.astype(np.float32), 0.0, 1.0)
    # Composite RGBA onto white if provider returned transparency
    if refined_img.mode == "RGBA":
        bg = Image.new("RGBA", refined_img.size, (255, 255, 255, 255))
        comp = Image.alpha_composite(bg, refined_img).convert("RGB")
    else:
        comp = refined_img.convert("RGB")

    ref_32 = np.asarray(comp.resize((32, 32), Image.Resampling.BOX), dtype=np.float32) / 255.0

    m_src = _fg_mask(src)
    m_ref = _fg_mask(ref_32)
    inter = int((m_src & m_ref).sum())
    union = int((m_src | m_ref).sum())
    iou = inter / max(union, 1)

    overlap = m_src & m_ref
    if overlap.sum() > 8:
        a = src[overlap].ravel()
        b = ref_32[overlap].ravel()
        corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-5 and np.std(b) > 1e-5 else 0.0
    else:
        corr = 0.0

    flagged = (iou < iou_threshold) or (corr < corr_threshold)
    return float(iou), float(corr), flagged


def refine_retro_diffusion(
    sprite_rgb: np.ndarray,
    strength: float = 0.40,
    target_size: int = 64,
    prompt_style: str = "rd_plus__default",
    prompt: str = PIXEL_POKEMON_PROMPT,
    lock_palette: bool = True,
    remove_bg: bool = False,
    seed: int = 42,
    check_cost_only: bool = False,
    api_key: str | None = None,
) -> RefinementResult | dict:
    """
    Native pixel-art img2img cleanup via Retro Diffusion API v2.
    Low strength (0.35-0.45) + input_palette lock keeps silhouette and hues tightly anchored.
    Requires: RD_API_KEY env var (keys start with rdpk-).
    """
    key = api_key or os.environ.get("RD_API_KEY")
    if not key:
        raise ValueError("Set RD_API_KEY environment variable (or pass api_key).")

    # Scale sprite cleanly to target native pixel-art resolution (e.g., 64x64)
    src_pil = _rgb_array_to_pil(sprite_rgb)
    input_pil = src_pil.resize((target_size, target_size), Image.Resampling.NEAREST)
    b64_in = _pil_to_b64(input_pil)

    payload: dict = {
        "prompt": prompt,
        "prompt_style": prompt_style,
        "width": target_size,
        "height": target_size,
        "num_images": 1,
        "input_image": b64_in,
        "strength": float(np.clip(strength, 0.05, 0.95)),
        "seed": int(seed),
    }
    if lock_palette:
        # Passing the 32x32 sprite itself constrains output colors to the sprite's palette
        payload["input_palette"] = _pil_to_b64(src_pil)
    if remove_bg:
        payload["remove_bg"] = True
    if check_cost_only:
        payload["check_cost"] = True

    headers = {
        "X-RD-Token": key,
        "Content-Type": "application/json",
        "Idempotency-Key": str(uuid.uuid4()),
    }

    resp = requests.post(
        "https://api.retrodiffusion.ai/v2/inferences",
        headers=headers,
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    body = resp.json()

    if check_cost_only:
        return body

    # V2 API returns a task_id (202 Accepted) -> poll until succeeded
    if "task_id" in body:
        task_id = body["task_id"]
        poll_headers = {"X-RD-Token": key}
        while True:
            time.sleep(2.0)
            poll = requests.get(
                f"https://api.retrodiffusion.ai/v2/inferences/tasks/{task_id}",
                headers=poll_headers,
                timeout=30,
            )
            poll.raise_for_status()
            task = poll.json()
            if task["status"] in ("pending", "running"):
                continue
            if task["status"] == "succeeded":
                result_data = task["result"]
                break
            raise RuntimeError(f"Retro Diffusion task failed: {task.get('error')}")
    else:
        result_data = body

    img_bytes = base64.b64decode(result_data["base64_images"][0])
    out_img = Image.open(io.BytesIO(img_bytes))
    iou, corr, flagged = compute_refinement_fidelity(sprite_rgb, out_img)
    return RefinementResult(out_img, f"retrodiffusion:{prompt_style}", iou, corr, flagged)


def refine_openrouter_nanobanana(
    sprite_rgb: np.ndarray,
    model: str = "google/gemini-nano-banana-3",
    prompt: str = ARTFUL_POKEMON_PROMPT,
    resolution: str = "1K",
    transparent_bg: bool = False,
    auto_strip_bg: bool = True,
    api_key: str | None = None,
) -> RefinementResult:
    """
    Artful-yet-faithful sprite remaster via OpenRouter's unified /api/v1/images endpoint.
    Defaults to Nano Banana 3 (~$0.04/image). Requires OPENROUTER_API_KEY env var.
    """
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY environment variable (or pass api_key).")

    # Nearest-neighbor upscale 32x32 -> 512x512 so Nano Banana reads every pixel block crisply
    ref_pil = _rgb_array_to_pil(sprite_rgb).resize((512, 512), Image.Resampling.NEAREST)
    data_uri = f"data:image/png;base64,{_pil_to_b64(ref_pil)}"

    effective_prompt = prompt
    if transparent_bg:
        effective_prompt = prompt.replace("pure solid white background", "fully transparent background")

    payload: dict = {
        "model": model,
        "prompt": effective_prompt,
        "aspect_ratio": "1:1",
        "resolution": resolution,
        "output_format": "png",
        "input_references": [
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }
    if transparent_bg:
        payload["background"] = "transparent"

    resp = requests.post(
        "https://openrouter.ai/api/v1/images",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "Quanti-mons",
        },
        json=payload,
        timeout=90,
    )
    if not resp.ok:
        raise RuntimeError(f"OpenRouter API error {resp.status_code}: {resp.text}")

    body = resp.json()
    item = body["data"][0]
    b64_data = item["b64_json"]
    if b64_data.startswith("data:") and "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]

    out_img = Image.open(io.BytesIO(base64.b64decode(b64_data)))
    if transparent_bg:
        out_img = out_img.convert("RGBA")
    elif auto_strip_bg:
        # Strip white backdrop locally (un-cropped so Silhouette IoU stays aligned)
        out_img = strip_white_background(out_img)
    else:
        out_img = out_img.convert("RGB")
        
    cost = (body.get("usage") or {}).get("cost")
    if cost is not None:
        print(f"    [OpenRouter cost: ${float(cost):.4f}]")

    iou, corr, flagged = compute_refinement_fidelity(
        sprite_rgb, out_img, iou_threshold=0.60, corr_threshold=0.60
    )
    return RefinementResult(out_img, f"openrouter:{model}", iou, corr, flagged)