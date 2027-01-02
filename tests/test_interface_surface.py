"""气液界面曲面：等密度面、穿点插值与 SVG 网格导出。"""

from dataclasses import replace
import json
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms

from meia.components.atom_viewer import _viewer_payload
from meia.export import export_figure
from meia.i18n import I18n, Locale, LocalizedError
from meia.interface_surface import SurfaceSettings, _grid_mesh, _simplified_mesh, build_surface
from meia.presets import PresetError, load_default_style, parse_preset, workspace_snapshot_to_json
from meia.preview import PreviewKey
from meia.renderer import render_2d
from meia.viewer import create_3d_figure
from meia.state import VisualizationState, resolve_render_context
from meia.workspace import build_workspace_snapshot


def slab():
    # Deliberately cross the c boundary; lateral replicas complete the slab.
    oxygens = np.array([(x, y, z + .17*np.sin(x+y)) for z in (9., 11.8, 14.6)
                        for x in (.7, 3.5, 6.3) for y in (1., 3.8, 6.6)])
    positions = np.vstack([oxygens, oxygens+[.9, 0, 0], oxygens+[-.25, .9, 0]])
    atoms = Atoms("O27H54", positions=positions, cell=[8.4, 8.4, 14], pbc=True)
    atoms.wrap()
    return atoms


def test_density_participation_gas_side_offset_and_periodic_edges():
    atoms = slab()
    before = atoms.positions.copy()
    settings = SurfaceSettings(enabled=True, sigma=1.5)
    surface = build_surface(atoms, settings)
    assert surface.indices == tuple(range(27))
    assert surface.coverage == 1
    assert np.ptp(surface.vertices[:, 2]) > .01
    assert np.ptp(surface.vertices[:, 2]) < 2
    x0 = surface.vertices[np.isclose(surface.vertices[:, 0], 0), 2]
    x1 = surface.vertices[np.isclose(surface.vertices[:, 0], 8.4), 2]
    np.testing.assert_allclose(x0, x1)
    raised = build_surface(atoms, replace(settings, offset=1.25))
    np.testing.assert_allclose(raised.vertices[:, 2], surface.vertices[:, 2]+1.25)
    empty = build_surface(atoms, replace(settings, group="custom", indices=(0,), threshold=.08))
    assert empty.coverage == 0 and empty.faces.shape == (0, 3)
    np.testing.assert_array_equal(atoms.positions, before)


@pytest.mark.parametrize("detail", ["editable", "fine", "original"])
def test_fit_anchors_are_mesh_vertices_and_outer_water_excludes_bulk(detail):
    atoms = slab()
    surface = build_surface(atoms, SurfaceSettings(enabled=True, group="outer", mode="fit", sigma=1.5, svg_detail=detail))
    assert set(surface.indices) == set(range(18, 27))
    assert surface.max_residual < 1e-6
    for i in surface.indices:
        delta = (surface.vertices - atoms.positions[i]) / atoms.cell.lengths()
        assert np.any(np.linalg.norm(delta - np.round(delta), axis=1) < 1e-6)


def test_invalid_geometry_and_disabled_nonperiodic_structure():
    atoms = Atoms("O3", positions=[[1,1,2], [1,1,3], [2,2,4]], cell=[6,6,12], pbc=True)
    settings = SurfaceSettings(enabled=True, mode="fit", group="custom", indices=(0,1,2))
    with pytest.raises(LocalizedError, match="overlap"):
        build_surface(atoms, settings)
    atoms.pbc = False
    assert build_surface(atoms, SurfaceSettings()) is None
    with pytest.raises(LocalizedError, match="cell"):
        build_surface(atoms, settings)


def test_fit_rejects_multilayer_water_and_points_to_outer_group():
    """多层水做穿点只会得到离谱的假曲面：直接拒绝并提示改用 outer。"""
    with pytest.raises(LocalizedError) as captured:
        build_surface(slab(), SurfaceSettings(enabled=True, mode="fit", group="water"))
    assert captured.value.message_key == "surface.multilayer"
    assert "Surface water oxygens" in I18n(Locale.EN).error_text(
        captured.value, "surface.failed"
    )


def test_roundtrip_preview_key_and_shared_mesh_export():
    atoms = slab()
    style = load_default_style().style
    state = VisualizationState(style=style, surface=SurfaceSettings(
        enabled=True, mode="fit", group="custom", indices=(18, 21, 25, 26), mark=True, opacity=.63, svg_detail="fine",
    ))
    snapshot = build_workspace_snapshot(atoms, "slab.xyz", state, "surface", "0.11.0")
    payload = json.loads(workspace_snapshot_to_json(snapshot))
    assert parse_preset(json.dumps(payload)).state.surface == state.surface
    del payload["interface_surface"]["svg_detail"]
    assert parse_preset(json.dumps(payload)).state.surface == replace(state.surface, svg_detail="editable")
    payload["interface_surface"]["unknown"] = True
    with pytest.raises(PresetError):
        parse_preset(json.dumps(payload))
    del payload["interface_surface"]
    assert parse_preset(json.dumps(payload)).state.surface == SurfaceSettings()
    assert PreviewKey.build("s", state, np.eye(3)) != PreviewKey.build(
        "s", replace(state, surface=SurfaceSettings()), np.eye(3))
    ctx = resolve_render_context(atoms, state)
    plot = create_3d_figure(atoms, ctx,
                            figure_messages=I18n("en").bundle("figure3d"))
    mesh = next(t for t in plot.data if t.type == "mesh3d")
    np.testing.assert_allclose(mesh.z, ctx.surface.vertices[:, 2])
    assert mesh.opacity == .63
    fig = render_2d(atoms, ctx)
    try:
        root = ET.fromstring(export_figure(fig, "svg", ctx.config))
        assert any(node.get("id", "").startswith("meia-interface-surface-") for node in root.iter())
        assert len([n for n in root.iter() if n.get("id","").startswith("surface_marker_")]) == 4
    finally:
        plt.close(fig)


@pytest.mark.parametrize("detail", ["editable", "fine", "original"])
def test_shared_mesh_detail_and_atom_depth_order(detail):
    atoms = slab()
    settings = SurfaceSettings(enabled=True, sigma=1.5, svg_detail=detail)
    state = VisualizationState(style=load_default_style().style, surface=settings)
    ctx = resolve_render_context(atoms, state)
    plot = create_3d_figure(atoms, ctx, figure_messages=I18n("en").bundle("figure3d"))
    scene = _viewer_payload(plot)
    np.testing.assert_array_equal(scene["surface"]["faces"], ctx.surface.faces)
    np.testing.assert_allclose(scene["surface"]["vertices"], ctx.surface.vertices)
    fig = render_2d(atoms, ctx)
    try:
        root = ET.fromstring(export_figure(fig, "svg", ctx.config))
        groups = [node for node in root.iter() if node.get("id", "").startswith("meia-interface-surface-")]
        paths = [path for group in groups for path in group.findall(".//{*}path")]
        assert len(paths) == len(ctx.surface.faces)
        if detail == "editable":
            assert 0 < len(paths) <= 1000
        elif detail == "fine":
            assert 1000 < len(paths) <= 3000
        else:
            assert len(paths) > 3000
        visible = [c for c in fig.axes[0].collections if c.get_visible()]
        assert sum(len(c.get_paths()) for c in visible) == len(ctx.surface.faces)
        ids = [node.get("id", "") for node in root.iter()]
        atoms_in_order = [i for i, gid in enumerate(ids) if gid.startswith("atom_")]
        surfaces_in_order = [i for i, gid in enumerate(ids) if gid.startswith("meia-interface-surface-")]
        assert min(atoms_in_order) < max(surfaces_in_order)
        assert max(atoms_in_order) > min(surfaces_in_order)
    finally:
        plt.close(fig)


def test_simplified_mesh_preserves_holes_at_both_detail_levels():
    from matplotlib.tri import Triangulation

    axis = np.arange(45.)
    height = np.ones((45, 45))
    height[6:15, 18:26] = np.nan
    height[8, 17] = np.nan
    height[20:24, :6] = np.nan
    full = _grid_mesh(axis, axis, height, np.eye(3))
    editable = _simplified_mesh(axis, axis, height, np.eye(3), 18, None)
    fine = _simplified_mesh(axis, axis, height, np.eye(3), 36, None)
    assert len(editable.faces) < len(fine.faces) < len(full.faces)
    # Probe both triangles in every original cell, including all hole edges.
    x, y = np.meshgrid(axis[:-1], axis[:-1])
    def covered(mesh):
        triangulation = Triangulation(*mesh.vertices[:, :2].T, triangles=mesh.faces)
        finder = triangulation.get_trifinder()
        return [(finder(x + dx, y + dy) >= 0) for dx, dy in ((.7, .3), (.3, .7))]
    np.testing.assert_array_equal(covered(editable), covered(full))
    np.testing.assert_array_equal(covered(fine), covered(full))


def test_trajectory_preview_mesh_follows_surface_by_default_and_is_frame_specific(monkeypatch):
    from io import StringIO

    from ase.io import write

    from meia.trajectory.playback import coordinate_window, window_size
    from meia.trajectory.readers import Trajectory
    from meia.workspace import ActiveWorkspace

    atoms = slab()
    next_frame = atoms.copy()
    next_frame.positions[:, 2] += .5
    stream = StringIO()
    write(stream, [atoms, next_frame], format="extxyz")
    tr = Trajectory("pair.extxyz", stream.getvalue().encode())
    active = ActiveWorkspace(tr.raw(0), tr.name, "upload", tr)
    surface = SurfaceSettings(enabled=True, sigma=1.5, opacity=.65)
    animated = VisualizationState(style=load_default_style().style, surface=surface)
    state = replace(animated, surface=replace(surface, enabled=False))
    meta, plain = coordinate_window(active, [0, 1], 0., state=state)
    assert all("mesh" not in row for row in meta["records"])
    assert 24 <= window_size(active, animated) <= 64
    assert window_size(active, animated, smooth=True) == window_size(active, state)
    with monkeypatch.context() as patch:
        patch.setattr("meia.trajectory.playback.build_surface",
                      lambda *a, **kw: pytest.fail("Unexpected surface calculation in smooth mode"))
        assert coordinate_window(active, [0, 1], 0., state=animated, smooth=True) == (meta, plain)
    meta, payload = coordinate_window(active, [0, 1], 0., state=animated)
    assert meta["opacity"] == .65
    offset = 2 * len(atoms) * 3 * (2 if meta["shifts"] else 1)
    heights = []
    for record in meta["records"]:
        nv, nf = record["mesh"]
        offset += record["pairs"]*2
        vertices = np.frombuffer(payload, "<f4", nv*3, offset*4).reshape(-1, 3)
        offset += nv*3
        faces = np.frombuffer(payload, "<i4", nf*3, offset*4).reshape(-1, 3)
        offset += nf*3
        assert 0 < nf < len(build_surface(atoms, surface).faces)
        assert faces.min() >= 0 and faces.max() < nv
        heights.append(vertices[:, 2].mean())
    assert len(payload) == offset*4
    assert heights[1]-heights[0] == pytest.approx(.5, abs=1e-4)
    snapshot = build_workspace_snapshot(atoms, tr.name, animated, "test", "0.14.0")
    legacy = json.loads(workspace_snapshot_to_json(snapshot))
    assert "animate" not in legacy["interface_surface"]
    for old in (True, False):
        legacy["interface_surface"]["animate"] = old
        assert parse_preset(json.dumps(legacy)).state.surface == animated.surface
    legacy["interface_surface"]["animate"] = "false"
    with pytest.raises(PresetError):
        parse_preset(json.dumps(legacy))
    no_layer = replace(animated, surface=replace(animated.surface, group="custom", indices=(0,), threshold=.08))
    meta, _ = coordinate_window(active, [0], 0., state=no_layer)
    assert meta["records"][0]["mesh"] == [0, 0]


def skew_slab():
    # The last water layer crosses the tilted c face. Every O keeps the two H
    # from the same molecule, including those wrapped through an oblique edge.
    cell = np.array([[8.4, 0, 0], [3.6, 8.4, 0], [2., -1.1, 14.]])
    xyz = slab()
    xyz.positions[xyz.positions[:, 2] < 3, 2] += 14.
    xyz.positions[:, 0] += xyz.positions[:, 1] * 3.6 / 8.4
    xyz.cell = cell
    xyz.wrap()
    return xyz


@pytest.mark.parametrize("periodic_c", [True, False])
def test_skew_interface_views_use_plane_normal_and_actual_area(periodic_c):
    from meia.interface_surface import interface_views

    # 27 waters, area 81, thickness 6. The product of edge lengths would fail
    # the density threshold in this equivalent, highly sheared lattice.
    a = Atoms(cell=[[9, 0, 0], [63, 9, 0], [5, -3, 24]], pbc=[True, True, periodic_c])
    for z in (7., 10., 13.):
        for x in (1., 4., 7.):
            for y in (1., 4., 7.):
                a += Atoms("OH2", positions=[[x, y, z], [x+.95, y, z], [x-.2, y+.94, z]])
    for z in (2., 5.):
        a += Atoms("Si4", positions=[[x, y, z] for x in (2., 6.) for y in (2., 6.)])
    a.rotate(37, 'x', rotate_cell=True)
    ctx = resolve_render_context(a, VisualizationState(style=load_default_style().style))
    views = interface_views(a, ctx)
    assert set(views) == {"solid", "gas"}
    normal = np.cross(a.cell[0], a.cell[1]) / 81
    for kind, height in (("gas", 13.7), ("solid", 6.)):
        np.testing.assert_allclose(views[kind]["up"], normal, atol=1e-10)
        assert np.dot(views[kind]["center"], normal) == pytest.approx(height)
        assert np.linalg.norm(views[kind]["eye"]) == pytest.approx(1.)


@pytest.mark.parametrize("preview", [False, True])
def test_skew_density_periodic_edges_and_full_lattice_shifts(preview):
    atoms = skew_slab()
    original = atoms.copy()
    settings = SurfaceSettings(enabled=True, sigma=1.5, svg_detail="original")
    mesh = build_surface(atoms, settings, preview=preview)
    assert atoms == original
    assert mesh.indices == tuple(range(27)) and mesh.coverage == 1
    assert np.all(np.isfinite(mesh.vertices)) and len(mesh.faces)
    for vector in atoms.cell.array[:2]:
        # Opposite boundaries are translated by the actual lattice vectors.
        xy = mesh.vertices[:, :2] @ np.linalg.inv(atoms.cell.array[:2, :2])
        col = int(vector[1] != 0)
        lo = np.isclose(xy[:, col], xy[:, col].min())
        hi = np.isclose(xy[:, col], xy[:, col].max())
        np.testing.assert_allclose(mesh.vertices[hi]-vector, mesh.vertices[lo], atol=1e-8)
    atoms.positions[::3] += atoms.cell[1] - atoms.cell[0]
    atoms.positions[:8] += atoms.cell[2]
    shifted = build_surface(atoms, settings, preview=preview)
    np.testing.assert_allclose(shifted.vertices, mesh.vertices, atol=2e-5)
    atoms.rotate(57, 'y', rotate_cell=True)
    raised = build_surface(atoms, replace(settings, offset=1.25), preview=preview)
    normal = np.cross(*atoms.cell.array[:2])
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(raised.vertices @ normal, mesh.vertices[:, 2] + 1.25, atol=2e-5)


def test_skew_outer_fit_retains_anchors_including_c_image():
    atoms = skew_slab()
    surface = build_surface(atoms, SurfaceSettings(enabled=True, mode="fit", group="outer", sigma=1.5))
    assert set(surface.indices) == set(range(18, 27))
    for site in atoms.positions[list(surface.indices)]:
        delta = (surface.vertices - site) @ np.linalg.inv(atoms.cell.array)
        assert np.min(np.linalg.norm(delta - np.rint(delta), axis=1)) < 1e-6


def test_invalid_slab_is_rejected_before_surface_or_water_search():
    from meia.interface_surface import slab_water_indices
    atoms = slab()
    atoms.cell[1] = atoms.cell[0]*2
    assert not slab_water_indices(atoms)
    with pytest.raises(LocalizedError, match="cell"):
        build_surface(atoms, SurfaceSettings(enabled=True))


def test_skew_fft_matches_direct_gaussian_sum_over_periodic_images():
    from itertools import product
    from meia.interface_surface import _Slab, _smooth_density

    # Use a source exactly on the grid to isolate the metric and c translation
    # from the interpolation used to deposit arbitrary atom positions.
    atoms = Atoms(cell=[[8, 0, 0], [-3, 6, 0], [2, 1.5, 7]], pbc=True)
    slab = _Slab.from_atoms(atoms)
    grid = np.zeros((28, 27, 32))
    site = (5, 8, 30)
    grid[site] = 1.
    sigma = 1.15
    steps = slab.lengths / grid.shape
    rho = _smooth_density(grid, slab, steps, sigma, True)
    origin = (np.array(site)/grid.shape) @ atoms.cell.array
    images = origin + np.array(list(product(range(-3, 4), repeat=3))) @ atoms.cell.array
    for ijk in [(6, 9, 0), (5, 8, 30), (10, 15, 32), (24, 1, 7)]:
        point = (np.array(ijk)*steps) @ slab.basis
        r2 = np.sum((images-point)**2, axis=1)
        expected = np.exp(-r2/(2*sigma**2)).sum() / (2*np.pi*sigma**2)**1.5
        assert rho[ijk] == pytest.approx(expected, abs=1e-10)


def test_unavailable_closeups_report_specific_localized_reasons():
    from meia.interface_surface import interface_views

    a = skew_slab()
    state = VisualizationState(style=load_default_style().style)
    def check(atoms, **expected):
        context = resolve_render_context(atoms, state)
        reasons = {}
        targets = interface_views(atoms, context, reasons=reasons)
        assert reasons == expected
        assert set(targets) == {"gas", "solid"} - set(expected)
        for reason in reasons.values():
            for locale in Locale:
                assert I18n(locale).text("viewer.preset." + reason)

    check(a, solid="substrate")
    check(a[:5], gas="water", solid="water")
    wall = a + Atoms("Si3", positions=[[1, 1, 2.8], [4, 1, 2.8], [7, 1, 2.8]])
    check(wall, gas="wall", solid="substrate")
    a.pbc[0] = False
    check(a, gas="cell", solid="cell")
    a.pbc[0] = True
    bulk = a.copy()
    # Restore the unwrapped top layer before closing the vacuum gap.
    bulk.positions[bulk.positions[:, 2] < 3] += bulk.cell[2]
    bulk.cell[2, 2] = 8.4
    check(bulk, gas="gap", solid="substrate")
    a.cell[0] *= 10
    check(a, gas="sparse", solid="sparse")
