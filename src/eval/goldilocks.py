import hashlib
from dataclasses import dataclass
from collections import deque
import numpy as np
import torch


@dataclass
class GoldilocksSelection:
    indices: list[int]
    u: torch.Tensor        # (K, 8) winning quantum input angles
    z_std: torch.Tensor    # (K, 24) winning standardized latents
    d1: np.ndarray         # (K,) distance to nearest real sprite (novelty)
    d5: np.ndarray         # (K,) mean distance to 5 nearest real sprites (cleanliness)
    complexity: np.ndarray        # (K,) perimeter / sqrt(area) silhouette complexity
    appeal: np.ndarray            # (K,) composite anti-blob appeal score
    nearest_real_idx: np.ndarray  # (K,) index of closest real training sprite


def _largest_component_frac(mask: np.ndarray) -> float:
    """Fraction of foreground pixels belonging to the largest 8-connected body."""
    total = int(mask.sum())
    if total == 0:
        return 0.0

    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    best = 0

    ys, xs = np.nonzero(mask)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        q = deque([(start_y, start_x)])
        visited[start_y, start_x] = True
        size = 0
        while q:
            y, x = q.popleft()
            size += 1
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = x + dx
                    if 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if size > best:
            best = size
            if best * 2 >= total:
                # Can't be beaten by any remaining component
                break

    return best / total


def score_silhouette(
    img_rgb: np.ndarray,
    bg_thresh: float = 0.14,
    wisp_thresh: float = 0.07,
    wisp_chroma: float = 0.06,
) -> tuple[float, float, float, float]:
    """
    Compute deterministic anti-blob shape metrics on a (32, 32, 3) float32 sprite in [0, 1].
    Returns (area_frac, complexity, cohesion, vibrancy).
    """
    img = np.clip(img_rgb.astype(np.float32), 0.0, 1.0)
    dist_from_white = np.max(1.0 - img, axis=-1)
    chroma = np.max(img, axis=-1) - np.min(img, axis=-1)
    fg_mask = (dist_from_white >= bg_thresh) | (
        (dist_from_white >= wisp_thresh) & (chroma >= wisp_chroma)
    )

    area = int(fg_mask.sum())
    if area < 16:
        return 0.0, 0.0, 0.0, 0.0

    area_frac = area / float(fg_mask.size)

    # Exact 4-connected boundary edge count (scale-invariant: square = 4.0, limbed monster = 5.5-7.8)
    padded = np.pad(fg_mask, 1, mode="constant", constant_values=False)
    edges_v = np.abs(padded[1:, :].astype(np.int32) - padded[:-1, :].astype(np.int32)).sum()
    edges_h = np.abs(padded[:, 1:].astype(np.int32) - padded[:, :-1].astype(np.int32)).sum()
    complexity = float(edges_v + edges_h) / float(np.sqrt(area))

    cohesion = _largest_component_frac(fg_mask)
    vibrancy = float(chroma[fg_mask].mean())
    return area_frac, complexity, cohesion, vibrancy

class GoldilocksSelector:
    """
    Filters Quantum Latent Generator outputs in 24D standardized VAE space:
      - Keeps candidates inside the healthy mid-ring manifold band (d5 in [2.75, 4.35])
      - Enforces a novelty floor (d1 >= novelty_floor) so it won't copy training sprites
      - Ranks survivors by silhouette complexity (P / sqrt(A)), footprint, cohesion, and vibrancy
      - Applies greedy latent spacing in batch mode for a diverse Top-K roster
    """

    def __init__(self, real_z_std: torch.Tensor) -> None:
        self.real_z_std = real_z_std.detach().cpu().float()

        # Self-calibrate against real inter-sprite spacing
        with torch.no_grad():
            real_dists = torch.cdist(self.real_z_std, self.real_z_std, p=2)
            real_dists.fill_diagonal_(float("inf"))
            sorted_real, _ = torch.sort(real_dists, dim=1)
            real_d1 = sorted_real[:, 0].numpy()
            real_d5 = sorted_real[:, :5].mean(dim=1).numpy()

        # Typical spacing between distinct poses/species in the real cloud
        self.real_d1_median = float(np.median(real_d1))
        self.real_d5_median = float(np.median(real_d5))
        self.novelty_floor = max(1.20, float(np.percentile(real_d1, 60)))

    @torch.no_grad()
    def score_candidates(self, cand_z_std: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = cand_z_std.detach().cpu().float()
        dists = torch.cdist(z, self.real_z_std, p=2)
        sorted_d, sorted_idx = torch.sort(dists, dim=1)
        d1 = sorted_d[:, 0].numpy()
        d5 = sorted_d[:, :5].mean(dim=1).numpy()
        nearest_idx = sorted_idx[:, 0].numpy()
        return d1, d5, nearest_idx
    
    
    def compute_appeal(
        self,
        d1: np.ndarray,
        d5: np.ndarray,
        cand_imgs: np.ndarray,
        novelty_floor: float,
        d5_band: tuple[float, float] = (2.75, 4.35),
        area_band: tuple[float, float] = (0.17, 0.56),
        min_cohesion: float = 0.80,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score decoded sprites: rewards distinct limbed silhouettes in the manifold mid-ring."""
        n = len(cand_imgs)
        complexities = np.zeros(n, dtype=np.float32)
        appeals = np.zeros(n, dtype=np.float32)
        d5_lo, d5_hi = d5_band
        d5_target = 0.5 * (d5_lo + d5_hi)
        area_lo, area_hi = area_band

        for i in range(n):
            area_frac, comp, cohesion, vibrancy = score_silhouette(cand_imgs[i])
            complexities[i] = comp

            # Base appeal: cap complexity at 8.2 so jagged static cannot beat clean limbs
            score = min(comp, 8.2) + 2.5 * vibrancy - 0.20 * abs(float(d5[i]) - d5_target)

            # Soft-to-hard penalties for dead-center bricks, tiny/huge footprints, or torn noise
            if d1[i] < novelty_floor:
                score -= 5.0 + 3.0 * (novelty_floor - float(d1[i]))
            if d5[i] < d5_lo:
                score -= 4.0 * (d5_lo - float(d5[i]))
            elif d5[i] > d5_hi:
                score -= 4.0 * (float(d5[i]) - d5_hi)

            if area_frac < area_lo:
                score -= 25.0 * (area_lo - area_frac)
            elif area_frac > area_hi:
                score -= 20.0 * (area_frac - area_hi)

            if cohesion < min_cohesion:
                score -= 15.0 * (min_cohesion - cohesion)

            appeals[i] = score

        return complexities, appeals

    def select_top_k(
        self,
        cand_u: torch.Tensor,
        cand_z_std: torch.Tensor,
        cand_imgs: np.ndarray | None = None,
        k: int = 25,
        novelty_floor: float | None = None,
        d5_band: tuple[float,float] = (2.75,4.35),
        min_pair_dist: float | None = None,
    ) -> GoldilocksSelection:
        floor = self.novelty_floor if novelty_floor is None else novelty_floor
        # Default pairwise spacing prevents picking near-clones in a 25-sprite roster
        spacing = max(3.2, 1.45 * self.real_d1_median) if min_pair_dist is None else min_pair_dist

        d1, d5, nearest_idx = self.score_candidates(cand_z_std)
        z_cpu = cand_z_std.detach().cpu().float()

        # Rank cleanly: passing novelty floor first, ordered by lowest d5 (cleanest anatomy)
        if cand_imgs is not None:
            complexities, appeals = self.compute_appeal(
                d1, d5, cand_imgs, novelty_floor=floor, d5_band=d5_band
            )
            order = sorted(range(len(d1)), key=lambda i: float(appeals[i]), reverse=True)
        else:
            complexities = np.zeros(len(d1), dtype=np.float32)
            appeals = -d5.astype(np.float32)
            passing = [i for i in range(len(d1)) if d1[i] >= floor]
            if len(passing) < k:
                passing = list(range(len(d1)))
            order = sorted(passing, key=lambda i: float(d5[i]))

        chosen: list[int] = []
        current_spacing = spacing
        while len(chosen) < k and current_spacing >= 0.0:
            for idx in order:
                if idx in chosen:
                    continue
                if not chosen:
                    chosen.append(idx)
                else:
                    prev_z = z_cpu[chosen]
                    min_dist = float(torch.cdist(z_cpu[idx : idx + 1], prev_z, p=2).min().item())
                    if min_dist >= current_spacing:
                        chosen.append(idx)
                if len(chosen) == k:
                    break
            current_spacing = current_spacing * 0.80 if current_spacing > 0.5 else -1.0

        return GoldilocksSelection(
            indices=chosen,
            u=cand_u[chosen].detach().cpu(),
            z_std=z_cpu[chosen],
            d1=d1[chosen],
            d5=d5[chosen],
            complexity=complexities[chosen],
            appeal=appeals[chosen],
            nearest_real_idx=nearest_idx[chosen],
        )

    @torch.no_grad()
    def generate_personal(
        self,
        q_gen: torch.nn.Module,
        vae: torch.nn.Module,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        seed_input: str | int,
        pool_size: int = 32,
        angle_scale: float = 0.88,
    ) -> tuple[GoldilocksSelection, np.array]:
        """
        On-demand single Quanti-mon generator.
        Hashes any name/seed into a deterministic truncated mini-pool (24 quantum draws)
        and returns the single cleanest, genuinely novel creature.
        """
        if isinstance(seed_input, str):
            digest = hashlib.sha256(seed_input.strip().lower().encode("utf-8")).digest()
            int_seed = int.from_bytes(digest[:4], "big")
        else:
            int_seed = int(seed_input)

        rng = torch.Generator().manual_seed(int_seed)
        # Mild input truncation (angle_scale=0.88) trims extreme corner artifacts
        u_pool = (torch.rand(pool_size, 8, generator=rng) * 2.0 - 1.0) * (np.pi * angle_scale)
        z_pool = q_gen(u_pool)
        imgs_pool = vae.decode(z_pool * latent_std + latent_mean).permute(0, 2, 3, 1).cpu().numpy()
        pick = self.select_top_k(u_pool, z_pool, cand_imgs=imgs_pool, k=1, min_pair_dist=0.0)
        return pick, imgs_pool[pick.indices[0]]