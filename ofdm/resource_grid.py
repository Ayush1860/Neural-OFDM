"""Resource grid (n_sc x n_sym) with comb pilot patterns."""
import numpy as np

from config import SystemConfig


class ResourceGrid:
    def __init__(self, cfg: SystemConfig, pilot_spacing: int, modulator):
        self.cfg = cfg
        self.spacing = pilot_spacing
        self.pilot_sc = np.arange(pilot_spacing // 2, cfg.n_sc, pilot_spacing)
        self.pilot_sym = np.array(cfg.pilot_symbols)

        mask = np.zeros((cfg.n_sc, cfg.n_sym), dtype=bool)
        mask[np.ix_(self.pilot_sc, self.pilot_sym)] = True
        self.pilot_mask = mask
        self.data_mask = ~mask
        self.n_pilots = int(mask.sum())
        self.n_data = int(self.data_mask.sum())

        # Fixed QPSK pilot sequence (same for every slot).
        rng = np.random.default_rng(cfg.pilot_seed)
        q = rng.integers(0, 2, size=(self.n_pilots, 2))
        pilots = ((1 - 2 * q[:, 0]) + 1j * (1 - 2 * q[:, 1])) / np.sqrt(2)
        self.pilot_grid = np.zeros((cfg.n_sc, cfg.n_sym), dtype=complex)
        self.pilot_grid[mask] = pilots

    @property
    def overhead(self) -> float:
        return self.n_pilots / self.pilot_mask.size

    def build(self, data_syms: np.ndarray) -> np.ndarray:
        """data_syms: (B, n_data) -> grid (B, n_sc, n_sym)."""
        grid = np.broadcast_to(self.pilot_grid, (data_syms.shape[0],) + self.pilot_grid.shape).copy()
        grid[:, self.data_mask] = data_syms
        return grid
