"""Orthographic depth cueing shared by WebGL and the flat projection."""

from dataclasses import dataclass

import numpy as np


# Fractions of the projected scene depth, from back to front. These are also
# sent to the WebGL shaders. Suppress depth cueing on planar structures.
ATOM_RANGE = (-.575, .392)
SURFACE_RANGE = (-.545, .466)
FULL_DEPTH_ANGSTROM = 3.


def scene_bounds(positions, radii, cell, show_cell, surface):
    """World-space bounds, before rotation and viewport clipping."""
    low, high = [], []
    if len(positions):
        low.append((positions - radii[:, None]).min(axis=0))
        high.append((positions + radii[:, None]).max(axis=0))
    if show_cell and np.any(cell):
        low.append(np.minimum(cell, 0).sum(axis=0))
        high.append(np.maximum(cell, 0).sum(axis=0))
    if surface is not None and len(surface):
        low.append(surface.min(axis=0))
        high.append(surface.max(axis=0))
    if not low:
        return np.zeros(3), np.ones(3)
    lo, hi = np.min(low, axis=0), np.max(high, axis=0)
    return (lo + hi) / 2, hi - lo


@dataclass(frozen=True)
class DepthFade:
    """A camera-specific smoothstep curve evaluated at depths in Å."""

    amount: float
    center: float
    span: float

    @classmethod
    def from_scene(cls, bounds, eye, depths, config):
        origin, extent = bounds
        if config.viewport is not None:
            origin = config.viewport.origin
        amount = config.depth_fade * min(1., float(np.ptp(depths)) / FULL_DEPTH_ANGSTROM) if len(depths) else 0.
        return cls(amount, float(np.dot(origin, eye)), max(1., float(extent @ np.abs(eye))))

    def fog(self, depth, limits=ATOM_RANGE):
        low, high = limits
        t = np.clip(((depth - self.center) / self.span - low) / (high - low), 0., 1.)
        return self.amount * (1. - t * t * (3. - 2. * t))
