import hashlib
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class GoldilocksSelection:
    indices: list[int]
    u: torch.Tensor        # (K, 8) winning quantum input angles
    z_std: torch.Tensor    # (K, 24) winning standardized latents
    d1: np.ndarray         # (K,) distance to nearest real sprite (novelty)
    d5: np.ndarray         # (K,) mean distance to 5 nearest real sprites (cleanliness)
    nearest_real_idx: np.ndarray  # (K,) index of closest real training sprite


class GoldilocksSelector:
    """
    Filters Quantum Latent Generator outputs in 24D standardized VAE space:
      - Cleanliness: low d5 (lands in a well-trained, crisp region of the decoder)
      - Novelty:     d1 >= novelty_floor (won't accidentally copy a training sprite)
      - Diversity:   greedy minimum spacing between selected candidates in batch mode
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
        self.novelty_floor = float(np.percentile(real_d1, 60))

    @torch.no_grad()
    def score_candidates(self, cand_z_std: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = cand_z_std.detach().cpu().float()
        dists = torch.cdist(z, self.real_z_std, p=2)
        sorted_d, sorted_idx = torch.sort(dists, dim=1)
        d1 = sorted_d[:, 0].numpy()
        d5 = sorted_d[:, :5].mean(dim=1).numpy()
        nearest_idx = sorted_idx[:, 0].numpy()
        return d1, d5, nearest_idx

    def select_top_k(
        self,
        cand_u: torch.Tensor,
        cand_z_std: torch.Tensor,
        k: int = 25,
        novelty_floor: float | None = None,
        min_pair_dist: float | None = None,
    ) -> GoldilocksSelection:
        floor = self.novelty_floor if novelty_floor is None else novelty_floor
        # Default pairwise spacing prevents picking near-clones in a 25-sprite roster
        spacing = max(3.0, 1.35 * self.real_d1_median) if min_pair_dist is None else min_pair_dist

        d1, d5, nearest_idx = self.score_candidates(cand_z_std)
        z_cpu = cand_z_std.detach().cpu().float()

        # Rank cleanly: passing novelty floor first, ordered by lowest d5 (cleanest anatomy)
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
            nearest_real_idx=nearest_idx[chosen],
        )

    @torch.no_grad()
    def generate_personal(
        self,
        q_gen: torch.nn.Module,
        seed_input: str | int,
        pool_size: int = 24,
        angle_scale: float = 0.88,
    ) -> GoldilocksSelection:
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
        return self.select_top_k(u_pool, z_pool, k=1, min_pair_dist=0.0)