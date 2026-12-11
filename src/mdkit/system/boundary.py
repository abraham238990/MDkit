"""Periodic boundary conditions for a cubic (or square) box."""

from __future__ import annotations

import numpy as np


def wrap_positions(positions: np.ndarray, box_size: float) -> np.ndarray:
    """Fold positions back into the primary cell [0, L)."""
    return positions - box_size * np.floor(positions / box_size)


def minimum_image(dr: np.ndarray, box_size: float) -> np.ndarray:
    """Apply the minimum image convention to displacement vectors."""
    return dr - box_size * np.round(dr / box_size)
