import numpy as np
from PIL import Image, ImageDraw


def strip_white_background(
    img: Image.Image,
    white_thresh: int = 232,
    chroma_thresh: int = 18,
    remove_interior_holes: bool = True,
    hole_white_thresh: int = 246,
    hole_chroma_thresh: int = 8,
    min_hole_area_frac: float = 0.0006,
    hole_dark_border_frac: float = 0.68,
    defringe_px: int = 2,
) -> Image.Image:
    """
    Convert a white-background sprite into clean RGBA transparency without erasing
    interior white highlights, eyes, blades, or white fur.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    rgb = arr[..., :3]
    h, w = rgb.shape[:2]

    min_rgb = rgb.min(axis=-1)
    max_rgb = rgb.max(axis=-1)
    chroma = max_rgb - min_rgb
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)

    # 1. Exterior flood-fill from all 4 borders through near-white low-chroma pixels
    bg_cand = (min_rgb >= white_thresh) & (chroma <= chroma_thresh)
    mask_pil = Image.fromarray(np.where(bg_cand, 255, 0).astype(np.uint8), mode="L").copy()

    for x in range(w):
        if mask_pil.getpixel((x, 0)) == 255:
            ImageDraw.floodfill(mask_pil, (x, 0), 128)
        if mask_pil.getpixel((x, h - 1)) == 255:
            ImageDraw.floodfill(mask_pil, (x, h - 1), 128)
    for y in range(h):
        if mask_pil.getpixel((0, y)) == 255:
            ImageDraw.floodfill(mask_pil, (0, y), 128)
        if mask_pil.getpixel((w - 1, y)) == 255:
            ImageDraw.floodfill(mask_pil, (w - 1, y), 128)

    bg_mask = np.asarray(mask_pil) == 128

    # 2. Remove trapped interior background gaps ONLY if bounded mostly by dark outlines
    if remove_interior_holes:
        min_hole_area = max(24, int(min_hole_area_frac * h * w))
        strict_cand = (~bg_mask) & (min_rgb >= hole_white_thresh) & (chroma <= hole_chroma_thresh)
        if strict_cand.any():
            strict_pil = Image.fromarray(np.where(strict_cand, 255, 0).astype(np.uint8), mode="L").copy()
            for _ in range(64):
                cur = np.asarray(strict_pil)
                rem = np.flatnonzero(cur == 255)
                if rem.size == 0:
                    break
                y0, x0 = divmod(int(rem[0]), w)
                ImageDraw.floodfill(strict_pil, (x0, y0), 128)

                comp = np.asarray(strict_pil) == 128
                if int(comp.sum()) >= min_hole_area:
                    p = np.pad(comp, 1, mode="constant", constant_values=False)
                    dilated = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
                    ring = dilated & (~comp)
                    if ring.any() and float((luma[ring] < 125.0).mean()) >= hole_dark_border_frac:
                        bg_mask |= comp

                ImageDraw.floodfill(strict_pil, (x0, y0), 64)

    # 3. Peel 1-2px of bright desaturated anti-aliasing fuzz outside the dark outline
    for _ in range(defringe_px):
        p = np.pad(bg_mask, 1, mode="constant", constant_values=True)
        touches_bg = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        fringe = (~bg_mask) & touches_bg & (min_rgb >= 195) & (chroma <= 26)
        if not fringe.any():
            break
        bg_mask |= fringe

    arr[bg_mask, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


def strip_32px_background(img_rgb: np.ndarray, white_thresh: int = 242, chroma_thresh: int = 12) -> Image.Image:
    """Border flood-fill transparency tailored for 32x32 Raw QPU and 16c Crisp sprites."""
    arr_u8 = (np.clip(img_rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return strip_white_background(
        Image.fromarray(arr_u8, mode="RGB"),
        white_thresh=white_thresh,
        chroma_thresh=chroma_thresh,
        remove_interior_holes=False,
        defringe_px=0,
    )


def center_and_pad_rgba(
    img_rgba: Image.Image,
    out_size: int = 512,
    pad_frac: float = 0.08,
    pixelated: bool = False,
) -> Image.Image:
    """Crop a transparent sprite to its tight content box and center it on a square canvas."""
    rgba = img_rgba.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is None:
        return Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))

    cropped = rgba.crop(bbox)
    cw, ch = cropped.size
    inner_max = max(1, int(round(out_size * (1.0 - 2.0 * pad_frac))))
    scale = inner_max / max(cw, ch)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))

    resample = Image.Resampling.NEAREST if pixelated else Image.Resampling.LANCZOS
    resized = cropped.resize((new_w, new_h), resample)

    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    offset_x = (out_size - new_w) // 2
    offset_y = (out_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas