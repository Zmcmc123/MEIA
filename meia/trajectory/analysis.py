"""Frame-wise observables on source atoms, before display wrapping or replication."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from ase.geometry import find_mic, minkowski_reduce
from scipy.spatial import cKDTree

from ..i18n import LocalizedError


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    y: np.ndarray
    x_label: str
    y_label: str
    name: str
    frames: int


def _error(key):
    return LocalizedError(key, message_key="analysis." + key)


def atom_groups(text, size, count):
    groups = []
    for line in re.split(r"[;；\n]+", text.strip()):
        if not line.strip():
            continue
        tokens = re.split(r"[,，\s]+", line.strip())
        if len(tokens) != size or not all(s.isdecimal() for s in tokens):
            raise _error("indices")
        row = tuple(int(s)-1 for s in tokens)
        if len(set(row)) != size or min(row) < 0 or max(row) >= count:
            raise _error("indices")
        if row not in groups:
            groups.append(row)
    if not groups:
        raise _error("indices")
    return groups


def source_frames(active, indices, progress=None):
    for pos, index in enumerate(indices):
        if active.trajectory is None:
            atoms = active.atoms
        else:
            tr = active.trajectory
            atoms = active.cell_options.apply(tr.raw(index), tr.frames[index].step)
        yield index, atoms
        if progress and ((pos+1) % max(1, len(indices)//100) == 0 or pos+1 == len(indices)):
            progress((pos+1) / len(indices))


def geometry_series(active, indices, groups, mic, dt=0., progress=None):
    out = []
    times = []
    rows = np.asarray(groups)
    angle = rows.shape[1] == 3
    for index, atoms in source_frames(active, indices, progress):
        frame = active.trajectory.frames[index]
        times.append(frame.time if frame.time is not None else
                     frame.step * dt if dt and frame.step is not None else None)
        vectors = atoms.positions[rows[:, ::2]] - atoms.positions[rows[:, 1], None, :]
        if mic and atoms.pbc.any():
            vectors = find_mic(vectors.reshape(-1, 3), atoms.cell, atoms.pbc)[0].reshape(vectors.shape)
        if angle:
            if np.any(np.linalg.norm(vectors, axis=-1) < 1e-10):
                raise _error("degenerate")
            first, second = vectors[:, 0], vectors[:, 1]
            out.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(first, second), axis=1),
                                              np.sum(first*second, axis=1))))
        else:
            out.append(np.linalg.norm(vectors[:, 0], axis=1))
    physical = None not in times
    x = np.asarray(times)/1000 if physical else np.asarray(indices)+1
    return [Curve(x, y, "time" if physical else "frame", "degrees" if angle else "angstrom",
                  "–".join(str(i+1) for i in row), len(indices))
            for row, y in zip(groups, np.asarray(out).T)]


def radial_limit(atoms):
    if not atoms.pbc.any():
        return None
    if np.linalg.matrix_rank(atoms.cell.array[atoms.pbc]) < atoms.pbc.sum():
        raise _error("volume_required")
    reduced, _ = minkowski_reduce(atoms.cell.array, pbc=atoms.pbc)
    return float(np.linalg.norm(np.asarray(reduced)[atoms.pbc], axis=1).min() / 2)


def _pair_counts(atoms, a, b, edges):
    # The radial bins are [low, high). Count directed pairs and remove only
    # the diagonal, including distinct atoms occupying the same coordinate.
    cell = atoms.cell.array
    if not atoms.pbc.any() or (np.all(cell == np.diag(np.diag(cell))) and np.all(np.diag(cell) > 0)):
        points = atoms.positions.copy()
        box = None
        if atoms.pbc.any():
            lengths = np.diag(cell)
            box = np.where(atoms.pbc, lengths, 0.)
            points[:, atoms.pbc] = (points[:, atoms.pbc] % lengths[atoms.pbc]) % lengths[atoms.pbc]
        counts = cKDTree(points[a], boxsize=box).count_neighbors(
            cKDTree(points[b], boxsize=box), np.nextafter(edges[1:], 0.), cumulative=False)
    else:
        counts = np.zeros(len(edges)-1, dtype=np.int64)
        for i in a:
            distances = find_mic(atoms.positions[b]-atoms.positions[i], atoms.cell, atoms.pbc)[1]
            counts += np.histogram(distances[distances < edges[-1]], edges)[0]
    counts[0] -= len(np.intersect1d(a, b))
    return counts


def rdf(active, indices, left, right, rmax, bins, volume=None, progress=None):
    symbols = np.array(active.atoms.get_chemical_symbols())
    a, b = (np.flatnonzero(symbols == s) for s in (left, right))
    pairs = len(a)*len(b) - (len(a) if left == right else 0)
    if not pairs:
        raise _error("few")
    if not 0 < rmax < np.inf or not 1 <= bins <= 4096:
        raise _error("invalid_bins")
    edges = np.linspace(0, rmax, bins+1)
    shells = (4*np.pi/3)*np.diff(edges**3)
    total = np.zeros(bins)
    for _, atoms in source_frames(active, indices, progress):
        limit = radial_limit(atoms)
        if limit is not None and rmax > limit + 1e-10:
            raise LocalizedError("radius", message_key="analysis.radius", message_params={"limit":f"{limit:.6g}"})
        v = abs(np.linalg.det(atoms.cell.array)) if atoms.cell.rank == 3 else volume
        if v is None or not 0 < v < np.inf:
            raise _error("volume_required")
        total += _pair_counts(atoms, a, b, edges) * v / (pairs*shells)
    return [Curve((edges[:-1]+edges[1:])/2, total/len(indices), "radius_axis", "gr",
                  f"{left}–{right}", len(indices))]


def density(active, indices, elements, axis, bins, progress=None):
    """Number per slab volume in equal fractional bins, individually normalized per cell."""
    if axis not in (0, 1, 2) or not 1 <= bins <= 4096:
        raise _error("invalid_bins")
    symbols = np.asarray(active.atoms.get_chemical_symbols())
    groups = elements or ["*"]
    rows = [np.flatnonzero(symbols == s) if s != "*" else np.arange(len(symbols)) for s in groups]
    periodic_box = active.atoms.cell.rank == 3
    heights = 0.
    total = np.zeros((len(rows), bins))
    if periodic_box and abs(np.linalg.det(active.atoms.cell.array)) <= 1e-12:
        raise _error("volume_required")
    if not periodic_box:
        # No fictitious transverse area. A bounded second pass sets the common range.
        low, high = np.inf, -np.inf
        for _, atoms in source_frames(active, indices):
            low = min(low, atoms.positions[:, axis].min())
            high = max(high, atoms.positions[:, axis].max())
        if high == low:
            low, high = low-.5, high+.5
    for _, atoms in source_frames(active, indices, progress):
        if periodic_box:
            volume = abs(np.linalg.det(atoms.cell.array))
            if volume <= 1e-12:
                raise _error("volume_required")
            heights += 1/np.linalg.norm(np.linalg.inv(atoms.cell.array)[:, axis])
            coord = atoms.get_scaled_positions(wrap=True)[:, axis]
            if np.any((coord < -1e-9) | (coord > 1+1e-9)):
                raise _error("outside")
            coord = coord.clip(0., 1.)
            scale = volume/bins
        else:
            coord = (atoms.positions[:, axis]-low)/(high-low)
            scale = (high-low)/bins
        for row, selection in zip(total, rows):
            row += np.histogram(coord[selection], bins=bins, range=(0.,1.))[0]/scale
    x = (np.arange(bins)+.5)/bins
    x = x*heights/len(indices) if periodic_box else low+x*(high-low)
    return [Curve(x, y/len(indices), "position", "number" if periodic_box else "linear", name, len(indices))
            for name, y in zip(groups, total)]
