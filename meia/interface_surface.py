"""Single-frame, gas-side height surfaces over the a–b plane of a slab."""

from dataclasses import dataclass
import math

import numpy as np
from matplotlib.tri import Triangulation
from scipy import fft

from .bond_rules import distance_neighbors
from .i18n import LocalizedError

# 水识别使用的 O–H、O–C 共价距离上限（Å）。
WATER_OXYGEN_HYDROGEN_MAX_DISTANCE = 1.25
WATER_OXYGEN_CARBON_MAX_DISTANCE = 1.55
# outer 分组的原子到参考密度面的最大距离（Å）。
OUTER_SURFACE_TOLERANCE = 2.2
# 穿点曲面只描述单层界面：站点高度之间出现超过该值（Å）的空隙即视为多层。
FIT_LAYER_GAP = 2.0
# 插值高度允许超出站点 z 范围的余量（Å），超出视为数值不稳定的假曲面。
FIT_HEIGHT_MARGIN = 5.0


def _error(key):
    return LocalizedError(key, message_key="surface." + key)


@dataclass(frozen=True)
class SurfaceSettings:
    enabled: bool = False
    mode: str = "density"
    group: str = "water"
    indices: tuple[int, ...] = ()
    sigma: float = 3.0
    threshold: float = 0.016
    offset: float = 0.0
    length: float = 3.0
    opacity: float = 0.51
    mark: bool = False
    # Retain the v7 snapshot key for the mesh shared by all views and exports.
    svg_detail: str = "editable"

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.mark) is not bool:
            raise _error("invalid")
        if self.mode not in ("density", "fit") or self.group not in ("water", "outer", "custom"):
            raise _error("invalid")
        if self.svg_detail not in ("editable", "fine", "original"):
            raise _error("invalid")
        for name, low, high in (("sigma", 1, 5), ("threshold", .001, .08),
                                ("offset", -6, 6), ("length", .5, 8), ("opacity", .05, 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not low <= value <= high:
                raise _error("invalid")
            object.__setattr__(self, name, float(value))
        if not isinstance(self.indices, tuple) or any(type(i) is not int or i < 0 for i in self.indices):
            raise _error("invalid")
        if len(set(self.indices)) != len(self.indices) or (self.group != "custom" and self.indices):
            raise _error("invalid")


@dataclass(frozen=True)
class SurfaceMesh:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray


@dataclass(frozen=True)
class InterfaceSurface(SurfaceMesh):
    indices: tuple[int, ...]
    coverage: float
    max_residual: float | None


@dataclass(frozen=True)
class _Slab:
    """Coordinates are distances along a, b and the unit normal pointing towards c."""
    basis: np.ndarray
    lengths: np.ndarray
    area: float
    shear: np.ndarray  # lateral displacement per Å of normal height

    @classmethod
    def from_atoms(cls, atoms):
        if not all(atoms.pbc[:2]):
            return None
        a, b, c = atoms.cell.array
        if not np.isfinite(atoms.cell.array).all() or np.linalg.matrix_rank(atoms.cell.array) < 3:
            return None
        normal = np.cross(a, b)
        area = np.linalg.norm(normal)
        normal /= area
        if normal @ c < 0:
            normal = -normal
        lengths = np.array([np.linalg.norm(a), np.linalg.norm(b), normal @ c])
        basis = np.array([a / lengths[0], b / lengths[1], normal])
        shear = np.linalg.solve(basis.T, c)[:2] / lengths[2]
        shear[np.abs(shear) < 1e-12] = 0.
        return cls(basis, lengths, area, shear)

    def project(self, positions, periodic):
        points = positions @ np.linalg.inv(self.basis)
        top = points[:, 2].max()
        if periodic:
            z, top = _unwrap_heights(points[:, 2], self.lengths[2])
            # Move through the full c vector, including its in-plane displacement.
            points[:, :2] += (z - points[:, 2])[:, None] * self.shear
            points[:, 2] = z
        # Centre one a–b tile over the film, then work along the physical normal.
        origin = np.median(points[:, 2]) * self.shear
        points[:, :2] = (points[:, :2] - origin) % self.lengths[:2]
        return points, top, origin @ self.basis[:2]


def _water_indices(atoms):
    cutoff = max(WATER_OXYGEN_HYDROGEN_MAX_DISTANCE, WATER_OXYGEN_CARBON_MAX_DISTANCE)
    i, j, distance, _ = distance_neighbors(atoms, cutoff)
    numbers = atoms.numbers
    oh = np.flatnonzero((numbers[i] == 1) & (numbers[j] == 8) & (distance < WATER_OXYGEN_HYDROGEN_MAX_DISTANCE))
    ordered = oh[np.lexsort((j[oh], distance[oh], i[oh]))]
    _, first = np.unique(i[ordered], return_index=True)
    count = np.bincount(j[ordered[first]], minlength=len(atoms))
    bonded_to_carbon = i[(numbers[i] == 8) & (numbers[j] == 6) & (distance < WATER_OXYGEN_CARBON_MAX_DISTANCE)]
    count[bonded_to_carbon] = 0
    return np.flatnonzero((numbers == 8) & (count == 2))


def _unwrap_heights(z, period):
    """Put the cut in the largest gas gap and retain the nearest displayed slab image."""
    wrapped = np.sort(z % period)
    gaps = np.diff(np.r_[wrapped, wrapped[0] + period])
    gap = int(gaps.argmax())
    cut = wrapped[gap] + gaps[gap] / 2
    continuous = (z - cut) % period + cut
    shift = round(float(np.median(z - continuous)) / period) * period
    return continuous + shift, cut + period + shift


def _axis(size, preview):
    if preview:
        return np.linspace(0, size, min(32, max(16, math.ceil(size / .5))) + 1)
    return np.linspace(0, size, min(129, max(17, math.ceil(size / .16) + 1)))


def _density(points, slab, pbc_z, top, sigma, threshold, preview):
    """Periodic Gaussian convolution of a cloud-in-cell atom number density."""
    a, b, c = slab.lengths
    x, y = _axis(a, preview), _axis(b, preview)
    bottom = top - c if pbc_z else points[:, 2].min() - 6 * sigma
    if not pbc_z:
        top = points[:, 2].max() + 6 * sigma
    height = top - bottom
    nz = min(512, max(32, math.ceil(height / .15)))
    if preview:
        nz = min(96, max(32, 8 * math.ceil(height / 3.2)))
    shape = np.array((len(x)-1, len(y)-1, nz))
    steps = np.array((a, b, height)) / shape
    local = points - (0, 0, bottom)
    if pbc_z:
        local[:, :2] -= local[:, 2, None] * slab.shear
    frac = local / steps
    base = np.floor(frac).astype(int)
    rem = frac - base
    # Keep the smaller moving grid in single precision through both transforms.
    grid = np.zeros(shape, dtype=np.float32 if preview else np.float64)
    for corner in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(corner, rem, 1-rem), axis=1)
        np.add.at(grid, tuple(((base + corner) % shape).T), weight)
    density = _smooth_density(grid, slab, steps, sigma, pbc_z)
    above = density >= threshold
    valid = above.any(axis=2) & ~above[:, :, -1]
    ix, iy = np.nonzero(valid)
    iz = nz - above[ix, iy, ::-1].argmax(axis=1)
    h = np.full(shape[:2], np.nan)
    lower, upper = density[ix, iy, iz], density[ix, iy, iz+1]
    h[ix, iy] = bottom + (iz + (lower-threshold)/(lower-upper))*steps[2]
    return x, y, np.pad(h.T, ((0, 1), (0, 1)), mode="wrap")


def _smooth_density(grid, slab, steps, sigma, periodic):
    """Isotropic Cartesian Gaussian on a fractional FFT grid, sampled along the normal."""
    nx, ny, nz = grid.shape
    fx = fft.fftfreq(nx, steps[0])[:, None]
    fy = fft.rfftfreq(ny, steps[1])[None, :]
    fz = fft.fftfreq(nz, steps[2])
    # The inverse plane metric converts lattice frequencies to physical |k|².
    cos = slab.basis[0] @ slab.basis[1]
    sin = slab.area / np.prod(slab.lengths[:2])
    k2 = fx**2 + ((fy - cos * fx) / sin)**2
    scale = -2 * np.pi**2 * sigma**2
    spectrum = fft.rfftn(grid, axes=(0, 2, 1))
    spectrum *= (np.exp(scale * k2) / (np.prod(steps) * sin))[:, :, None]
    if periodic and np.any(slab.shear):
        # A tilted c changes both the reciprocal normal frequency and the
        # in-plane origin of each slice. Keep only one extra 2D filter in memory.
        shift = fx * slab.shear[0] + fy * slab.shear[1]
        for i, f in enumerate(fz):
            spectrum[:, :, i] *= np.exp(scale * (f - shift)**2)
        planes = fft.ifft(spectrum, axis=2, overwrite_x=True)
        phase = -2j * np.pi * steps[2] * shift
        end = fft.irfft2(planes[:, :, 0] * np.exp(phase*nz), s=(nx, ny))
        for i in range(1, nz):
            planes[:, :, i] *= np.exp(phase*i)
        values = fft.irfft2(planes, s=(nx, ny), axes=(0, 1))
    else:
        spectrum *= np.exp(scale * fz**2)
        values = fft.irfftn(spectrum, s=(nx, nz, ny), axes=(0, 2, 1))
        end = values[:, :, 0]
    return np.concatenate((values, end[:, :, None]), axis=2)


def _sample_height(x, y, z, points):
    xy = points[:, :2] % (x[-1], y[-1])
    fx, fy = (xy / (x[1], y[1])).T
    i = np.minimum(fx.astype(int), len(x)-2)
    j = np.minimum(fy.astype(int), len(y)-2)
    u, v = fx-i, fy-j
    return ((1-u)*(1-v)*z[j, i] + u*(1-v)*z[j, i+1]
            + (1-u)*v*z[j+1, i] + u*v*z[j+1, i+1])


def _kernel(x, y, sites, slab, length):
    a, b = slab.lengths[:2]
    u = (x[:, None]-sites[:, 0]) * np.pi / a
    v = (y[:, None]-sites[:, 1]) * np.pi / b
    dx, dy = np.sin(u) * a / np.pi, np.sin(v) * b / np.pi
    # Periodic chord lengths with the local oblique cross term. The cosine
    # factors keep the signed cross term continuous at both tile boundaries.
    cos = slab.basis[0] @ slab.basis[1]
    d2 = dx**2 + dy**2 + 2*cos*dx*dy*np.cos(u)*np.cos(v)
    r = np.sqrt(5 * np.maximum(0., d2)) / length
    return (1+r+r*r/3)*np.exp(-r)


def _fit(sites, slab, length, preview):
    # Sites from several liquid layers cannot describe a single interface height.
    if np.diff(np.sort(sites[:, 2])).max(initial=0.0) > FIT_LAYER_GAP:
        raise _error("multilayer")
    # Duplicate horizontal coordinates at different heights are not a height field.
    xy, first, inverse = np.unique(sites[:, :2].round(8), axis=0, return_index=True, return_inverse=True)
    if np.any(np.abs(sites[:, 2]-sites[first[inverse], 2]) > 1e-6):
        raise _error("overlap")
    sites = sites[first]
    if len(xy) < 3:
        raise _error("few")
    if len(xy) > 512:
        raise _error("fit_limit")
    mean = sites[:, 2].mean()
    matrix = _kernel(*sites[:, :2].T, sites, slab, length)
    try:
        weights = np.linalg.solve(matrix, sites[:, 2]-mean)
    except np.linalg.LinAlgError as exc:
        raise _error("overlap") from exc
    x = np.union1d(_axis(slab.lengths[0], preview), sites[:, 0])
    y = np.union1d(_axis(slab.lengths[1], preview), sites[:, 1])
    if len(x)*len(y) > 100_000:
        raise _error("fit_limit")
    h = np.empty((len(y), len(x)))
    for j, v in enumerate(y):
        h[j] = mean + _kernel(x, np.full_like(x, v), sites, slab, length) @ weights
    residual = np.abs(h[np.searchsorted(y, sites[:, 1]), np.searchsorted(x, sites[:, 0])] - sites[:, 2]).max()
    # Interpolating through the sites alone is not enough: a runaway surface can
    # still pass through them, so heights must stay near the site range.
    if (not np.isfinite(h).all() or residual > 1e-5
            or h.min() < sites[:, 2].min() - FIT_HEIGHT_MARGIN
            or h.max() > sites[:, 2].max() + FIT_HEIGHT_MARGIN):
        raise _error("unstable")
    return x, y, h, float(residual)


def build_surface(atoms, settings, *, preview=False):
    """Compute an upper surface in one source cell. Indices are zero-based."""
    if not (settings.enabled or settings.mark):
        return None
    slab = _Slab.from_atoms(atoms)
    if slab is None:
        raise _error("cell")
    indices = np.asarray(settings.indices, dtype=int) if settings.group == "custom" else _water_indices(atoms)
    if not len(indices) or indices.max() >= len(atoms):
        raise _error("empty")
    points, top, origin = slab.project(atoms.positions[indices], atoms.pbc[2])
    if settings.group == "outer":
        reference = _density(points, slab, atoms.pbc[2], top, settings.sigma, settings.threshold, preview)
        outer = np.abs(points[:, 2] - _sample_height(*reference, points)) <= OUTER_SURFACE_TOLERANCE
        indices, points = indices[outer], points[outer]
        if not len(points):
            raise _error("empty")
    residual = None
    if settings.mode == "fit":
        x, y, h, residual = _fit(points, slab, settings.length, preview)
    else:
        x, y, h = _density(points, slab, atoms.pbc[2], top, settings.sigma, settings.threshold, preview)
        h += settings.offset
    mesh = None
    if (preview or settings.svg_detail != "original") and np.isfinite(h).any():
        intervals = 12 if preview else (18 if settings.svg_detail == "editable" else 36)
        sites = points[:, :2] if settings.mode == "fit" else None
        mesh = _simplified_mesh(x, y, h, slab.basis, intervals, sites)
    if mesh is None:
        mesh = _grid_mesh(x, y, h, slab.basis)
    return InterfaceSurface(mesh.vertices + origin, mesh.faces, mesh.colors, tuple(map(int, indices)),
                            float(np.isfinite(h).mean()), residual)


def _sample_axis(axis, transitions, spacing):
    # Keep both endpoints of every mask change so that holes keep their boundary.
    edges = np.flatnonzero(transitions)
    count = min(len(axis) - 1, math.ceil(axis[-1] / spacing))
    targets = np.linspace(0, axis[-1], count + 1)
    midpoints = (axis[:-1] + axis[1:]) / 2
    return np.unique(np.r_[np.searchsorted(midpoints, targets), edges, edges + 1])


def _simplified_mesh(x, y, h, basis, intervals, sites):
    valid = np.isfinite(h)
    spacing = max(x[-1], y[-1]) / intervals
    cols = _sample_axis(x, np.any(valid[:, 1:] != valid[:, :-1], axis=0), spacing)
    rows = _sample_axis(y, np.any(valid[1:] != valid[:-1], axis=1), spacing)
    if len(cols) == len(x) and len(rows) == len(y):
        return None
    if sites is None:
        return _grid_mesh(x[cols], y[rows], h[np.ix_(rows, cols)], basis)

    # Add individual fit sites without multiplying all their x and y coordinates.
    row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
    grid_ids = row_grid.ravel() * len(x) + col_grid.ravel()
    site_ids = np.searchsorted(y, sites[:, 1]) * len(x) + np.searchsorted(x, sites[:, 0])
    row, col = np.divmod(np.union1d(grid_ids, site_ids), len(x))
    vertices = np.column_stack((x[col], y[row], h[row, col]))
    try:
        faces = Triangulation(vertices[:, 0], vertices[:, 1]).triangles
    except RuntimeError:
        # A degenerate triangulation can still use the original structured grid.
        return None
    # Very close sites may be treated as coincident by the triangulator.
    if len(np.unique(faces)) != len(vertices):
        return None
    return _shade_mesh(vertices, faces, basis)


def _grid_mesh(x, y, h, basis):
    xx, yy = np.meshgrid(x, y)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), h.ravel()))
    idx = np.arange(h.size).reshape(h.shape)
    p, q, r, s = (idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1])
    faces = np.concatenate([np.stack(tri, axis=-1).reshape(-1, 3) for tri in ((p,q,r), (p,r,s))])
    faces = faces[np.isfinite(vertices[faces, 2]).all(axis=1)]
    return _shade_mesh(vertices, faces, basis)


def _shade_mesh(vertices, faces, basis):
    # Shade in an orthonormal slab frame after restoring the true a–b angle.
    vertices = vertices @ basis
    if np.linalg.det(basis) < 0:
        faces = faces[:, [0, 2, 1]]
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-25)
    light_dir = .34*basis[0] - .72*np.cross(basis[2], basis[0]) + .60*basis[2]
    light = np.clip((normals @ light_dir - .47) / .25, 0, 1)
    dark, pale = np.array([105, 126, 193]), np.array([215, 223, 247])
    colors = (dark + light[:, None]*(pale-dark)) / 255
    used, remap = np.unique(faces.ravel(), return_inverse=True)
    return SurfaceMesh(vertices[used], remap.reshape(-1, 3), colors)


def slab_water_indices(atoms):
    """Cheap exclusions before doing the same minimum-image O–H test as the surface."""
    if (np.count_nonzero(atoms.numbers == 8) < 6
            or np.count_nonzero(atoms.numbers == 1) < 12
            or _Slab.from_atoms(atoms) is None):
        return ()
    return tuple(map(int, _water_indices(atoms)))


def interface_views(atoms, context, *, reasons=None):
    """Estimate camera targets along the slab normal and explain unavailable views."""
    views = {}
    if reasons is None:
        reasons = {}

    def unavailable(reason):
        for kind in ("gas", "solid"):
            if kind not in views:
                reasons[kind] = reason
        return views

    slab = _Slab.from_atoms(atoms)
    if slab is None:
        return unavailable("cell")
    surface = context.surface
    has_surface = surface is not None and len(surface.faces) and context.surface_settings.enabled
    water = [i for i in context.water_oxygens if i not in context.hidden_atom_indices]
    normal = slab.basis[2]
    period = slab.lengths[2]

    def focus(kind, height):
        az, el = (1.77, .064) if kind == "gas" else (1.44, .12)
        x = slab.basis[0]
        eye = np.cos(el)*(np.sin(az)*x - np.cos(az)*np.cross(normal, x)) + np.sin(el)*normal
        a, b, c = atoms.cell.array
        center = (a + b)/2 + height/period*c
        views[kind] = dict(center=center.tolist(), eye=eye.tolist(), up=normal.tolist(),
                           span=13.2 if kind == "gas" else 15.5)

    if has_surface:
        focus("gas", float(np.median(surface.vertices @ normal)))
    if len(water) < 6:
        return unavailable("water")
    heights = atoms.positions @ normal
    liquid = heights[water]
    if atoms.pbc[2]:
        liquid, _ = _unwrap_heights(liquid, period)
    # Exclude isolated molecules in the vapour. Reject gas-like sparse clouds.
    low, high = np.percentile(liquid, [4, 96])
    if len(water) / (slab.area * max(2., high-low)) < .009:
        return unavailable("sparse")

    # Repeated substrate elements, not isolated solutes, must border the film.
    support = ~np.isin(atoms.numbers, [1, 2, 6, 7, 8, 9, 10, 17, 18, 36, 54])
    support[list(context.hidden_atom_indices)] = False
    solid = heights[support]
    if len(solid) >= 4:
        if atoms.pbc[2]:
            solid = low + 1.5 - (low + 1.5 - solid) % period
        contact = solid[(solid >= low - 4) & (solid <= low + 1.5)]
        if len(contact) >= 3 and np.count_nonzero(solid < low - 2) >= 2:
            focus("solid", float((low + np.percentile(contact, 90)) / 2))
    if "solid" not in views:
        reasons["solid"] = "substrate"

    # The dry side must have a real gap, not a second solid wall or bulk water.
    gap = period - np.ptp(liquid) if atoms.pbc[2] else period - high
    above = heights[support] - high
    if atoms.pbc[2]:
        above %= period
    if not has_surface:
        if gap < 4:
            reasons["gas"] = "gap"
        elif np.count_nonzero((above >= 0) & (above < 4)) >= 3:
            reasons["gas"] = "wall"
        else:
            focus("gas", float(high + .7))
    return views
