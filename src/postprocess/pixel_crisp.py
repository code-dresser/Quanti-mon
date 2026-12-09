import numpy as np


def _kmeans_pp_quantize(pixels: np.ndarray, k: int, n_iters: int = 15) -> np.ndarray:
    """Deterministic K-Means++ color quantization on (N, 3) float32 foreground pixels."""
    n = len(pixels)
    if n == 0 or k >= n:
        return pixels.copy()

    # Anchor centroid 0 on darkest pixel, then pick farthest colors (protects small accent hues)
    centroids = np.empty((k, 3), dtype=np.float32)
    centroids[0] = pixels[np.argmin(pixels.sum(axis=1))]

    min_sq_dist = np.sum((pixels - centroids[0]) ** 2, axis=1)
    for i in range(1, k):
        next_idx = int(np.argmax(min_sq_dist))
        centroids[i] = pixels[next_idx]
        sq_dist = np.sum((pixels - centroids[i]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_dist)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iters):
        dists = np.sum((pixels[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = pixels[labels == c]
            if len(members) > 0:
                centroids[c] = members.mean(axis=0)

    return centroids[labels]


def crisp_pixel_art(
    img_rgb: np.ndarray,
    bg_thresh: float = 0.14,
    wisp_thresh: float = 0.07,
    wisp_chroma: float = 0.06,
    n_colors: int = 16,
    sat_boost: float = 1.32,
    contrast: float = 1.15,
    outline: bool = True,
    outline_darkness: float = 0.28,
    remove_isolated_specks: bool = True,
) -> np.ndarray:
    """
    Deterministic retro pixel-art cleanup for a (H, W, 3) float32 RGB sprite in [0, 1].
    Uses a chroma-aware hysteresis mask to keep faint colored wisps while stripping gray halos.
    """
    img = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)

    # 1. Core body mask + chroma-aware wisp mask (keeps pale colored wisps, drops gray halos)
    dist_from_white = np.max(1.0 - img, axis=-1)
    chroma = np.max(img, axis=-1) - np.min(img, axis=-1)
    fg_mask = (dist_from_white >= bg_thresh) | (
        (dist_from_white >= wisp_thresh) & (chroma >= wisp_chroma)
    )

    # 2. Drop truly isolated 1px dust specks (0 neighbors in 8-neighborhood)
    if remove_isolated_specks and fg_mask.any():
        padded = np.pad(fg_mask.astype(np.int32), 1, mode="constant")
        neighbors_8 = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        )
        fg_mask = fg_mask & (neighbors_8 >= 1)

    out = np.ones_like(img)
    if not fg_mask.any():
        return out

    # 3. Lift saturation & contrast on foreground pixels to remove VAE gray-wash
    fg_pixels = img[fg_mask]
    luma = (0.299 * fg_pixels[:, 0] + 0.587 * fg_pixels[:, 1] + 0.114 * fg_pixels[:, 2])[:, None]
    fg_pixels = luma + sat_boost * (fg_pixels - luma)
    fg_pixels = 0.5 + contrast * (fg_pixels - 0.5)
    fg_pixels = np.clip(fg_pixels, 0.0, 1.0)

    # 4. Snap to an indexed retro palette (16 colors = authentic GBA/DS sprite limit)
    if n_colors > 0:
        fg_pixels = _kmeans_pp_quantize(fg_pixels, k=n_colors)

    out[fg_mask] = fg_pixels

    # 5. Add a 1px colored dark outline ("sel-out") on background pixels touching the sprite
    if outline:
        p_mask = np.pad(fg_mask, 1, mode="constant")
        p_rgb = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="constant")

        up = p_mask[:-2, 1:-1]
        dn = p_mask[2:, 1:-1]
        lt = p_mask[1:-1, :-2]
        rt = p_mask[1:-1, 2:]
        touch_count = up.astype(np.float32) + dn + lt + rt
        border_mask = (~fg_mask) & (touch_count > 0)

        if border_mask.any():
            neighbor_rgb_sum = (
                p_rgb[:-2, 1:-1] * up[..., None]
                + p_rgb[2:, 1:-1] * dn[..., None]
                + p_rgb[1:-1, :-2] * lt[..., None]
                + p_rgb[1:-1, 2:] * rt[..., None]
            )
            avg_edge = neighbor_rgb_sum[border_mask] / touch_count[border_mask, None]
            out[border_mask] = np.clip(avg_edge * outline_darkness, 0.04, 0.30)

    return out