"""The WebGL transport shares source ids, radii and clipped splits with 2D."""

from dataclasses import replace
import json

import numpy as np
import pytest
from ase import Atoms

from meia.components.atom_viewer import _viewer_payload
from meia.interface_surface import interface_views
from meia.presets import (PresetError, load_default_style, parse_preset,
                          style_preset_to_json, workspace_snapshot_to_json)
from meia.preview import PreviewKey
from meia.state import initial_state, resolve_render_context
from meia.style import AtomColorOverride, AtomColorStrength, HiddenAtom
from meia.workspace import build_style_preset, build_workspace_snapshot


def test_independent_palettes_and_raw_strengths(figure3d):
    atoms = Atoms("SiOH", positions=[[0, 0, 0], [1.62, 0, 0], [2.58, 0, 0]])
    state = initial_state(atoms, load_default_style())
    config = resolve_render_context(atoms, state).config
    assert config.get_atom_colors(["Si", "O"]) == ["#5386C6", "#E5A6A6"]
    assert [e["color"] for e in config.element_legend(["Si", "O"], three_d=True)] == [
        "#F31B1B", "#5386C6"]
    style3d = replace(state.style.atom_cell, element_colors_3d={"O": "#1122FF"},
                      brightness_3d=.9)
    changed = replace(state, style=replace(state.style, atom_cell=style3d))
    assert PreviewKey.build("xyz", changed, np.eye(3)) == PreviewKey.build("xyz", state, np.eye(3))
    style3d = replace(style3d, depth_fade=.8)
    changed = replace(changed, style=replace(changed.style, atom_cell=style3d))
    assert PreviewKey.build("xyz", changed, np.eye(3)) != PreviewKey.build("xyz", state, np.eye(3))
    changed = replace(changed, atom_selection=replace(
        state.atom_selection, color_overrides=(AtomColorOverride(0, "Si", "#424242"),),
        color_strengths=(AtomColorStrength(1, "O", .3),)))
    context = resolve_render_context(atoms, changed)
    scene = _viewer_payload(figure3d(atoms, context))
    json.dumps(scene, allow_nan=False)
    assert scene["colors"] == ["#424242", "#1122FF", "#FDFDFD"]
    assert scene["strengths"] == [1., .3, 1.]
    assert scene["protected"] == [True, True, False]
    assert scene["radii"] == pytest.approx([.666, .396, .186])
    assert scene["brightness"] == .9 and scene["fade"] == .8
    assert scene["views"] == {}
    assert context.config.custom_colors["O"] == "#E5A6A6"
    assert scene["bonds"][0][2][0] == pytest.approx((1.62 + .666 - .396) / 2)
    assert len(scene["bonds"]) == 2

    preset = build_style_preset(changed, "paper", "0.13.0")
    assert parse_preset(style_preset_to_json(preset)).style.atom_cell == style3d
    snapshot = build_workspace_snapshot(atoms, "xyz", changed, "paper", "0.13.0")
    assert parse_preset(workspace_snapshot_to_json(snapshot)).state.style.atom_cell == style3d


def test_viewer_empty_after_hiding(figure3d):
    atoms = Atoms("H", positions=[[0, 0, 0]])
    state = initial_state(atoms, load_default_style())
    state = replace(state, atom_selection=replace(
        state.atom_selection, hidden_atoms=(HiddenAtom(0, "H"),)))
    scene = _viewer_payload(figure3d(atoms, resolve_render_context(atoms, state)))
    assert scene["legend"] == scene["points"] == scene["source"] == []
    assert scene["bondRadius"] == 0
    json.dumps(scene, allow_nan=False)


def test_measurement_geometry_uses_only_periodic_vectors(figure3d):
    atoms = Atoms("HO", positions=[[0, 0, 0], [.96, 0, 0]],
                  cell=[[4, 0, 0], [0, 0, 10], [10, 4, 0]], pbc=[True, False, True])
    state = initial_state(atoms, load_default_style())
    scene = _viewer_payload(figure3d(atoms, resolve_render_context(atoms, state)))
    assert scene["symbols"] == ["H", "O"]
    cell = scene["measurementCell"]
    basis = np.array(cell["basis"])
    assert basis.shape == (2, 3)
    assert np.allclose(basis @ np.array(cell["dual"]).T, np.eye(2))
    assert np.allclose(basis[:, 2], 0)
    assert np.linalg.norm(basis, axis=1).max() < 5
    atoms.pbc = False
    scene = _viewer_payload(figure3d(atoms, resolve_render_context(atoms, state)))
    assert scene["measurementCell"] is None


@pytest.mark.parametrize("key,value", [
    ("element_colors_3d", {"Si": "oops"}), ("element_colors_3d", []),
    ("element_colors_3d", {"XYZ": "#313131"}), ("brightness_3d", 1.9),
    ("depth_fade", False), ("depth_fade", -.1), ("show_legend", 1),
])
def test_appearance_rejects_invalid_preset_values(key, value):
    data = json.loads(style_preset_to_json(load_default_style()))
    data["atoms"][key] = value
    with pytest.raises(PresetError):
        parse_preset(json.dumps(data))


def test_interface_shortcuts_need_water_and_evidence_of_separate_phases():
    atoms = Atoms(cell=[9, 9, 24], pbc=True)
    for z in (7., 10., 13.):
        for x in (1., 4., 7.):
            for y in (1., 4., 7.):
                atoms += Atoms("OH2", positions=[[x,y,z], [x+.95,y,z], [x-.2,y+.94,z]])
    style = load_default_style()

    def views(a):
        return interface_views(a, resolve_render_context(a, initial_state(a, style)))

    assert set(views(atoms)) == {"gas"}
    bulk = atoms.copy()
    bulk.cell[2, 2] = 9.
    bulk.wrap()
    assert not views(bulk)
    for z in (2., 5.):
        atoms += Atoms("Si4", positions=[[x, y, z] for x in (2.,6.) for y in (2.,6.)])
    targets = views(atoms)
    assert set(targets) == {"gas", "solid"}
    assert 5 <= targets["solid"]["center"][2] <= 7
    assert targets["gas"]["center"][2] > 12


def test_depth_exemptions_follow_source_indices_and_only_persist_in_snapshot(figure3d):
    from meia.periodic_display import PeriodicRange
    from meia.state import AtomSelectionOperation, apply_atom_selection_operation, replace_selected_indices

    atoms = Atoms("SiOH", positions=[[1,1,1], [2.62,1,1], [3.58,1,1]], cell=[7,7,7], pbc=True)
    original = initial_state(atoms, load_default_style())
    cell = replace(original.style.cell_periodic, a=PeriodicRange(0, 2))
    original = replace(original, style=replace(original.style, cell_periodic=cell))

    def apply(settings, indices, **kwargs):
        selection = replace_selected_indices(settings, indices, len(atoms))
        return apply_atom_selection_operation(atoms, selection, AtomSelectionOperation(**kwargs), ())

    selection = apply(original.atom_selection, (1, 0), fade_exempt=True)
    assert selection.fade_exempt_indices == (0, 1)
    selection = apply(selection, (0,), fade_exempt=False)
    selection = apply(selection, ())
    assert selection.selected_atom_indices == () and selection.fade_exempt_indices == (1,)
    state = replace(original, atom_selection=selection)
    assert PreviewKey.build("a", original, np.eye(3)) != PreviewKey.build("a", state, np.eye(3))
    scene = _viewer_payload(figure3d(atoms, resolve_render_context(atoms, state)))
    assert scene["source"].count(1) == 2
    assert scene["protected"] == [i == 1 for i in scene["source"]]
    assert scene["strengths"] == [1.] * 6
    assert "fade_exempt_indices" not in style_preset_to_json(build_style_preset(state, "style", "0.13.0"))
    snapshot = build_workspace_snapshot(atoms, "a", state, "snapshot", "0.13.0")
    payload = workspace_snapshot_to_json(snapshot)
    assert parse_preset(payload).state.atom_selection == selection
    data = json.loads(payload)
    for bad in ([3], [-1], [True], "1", [1.5]):
        data["atom_selection"]["fade_exempt_indices"] = bad
        with pytest.raises(PresetError):
            parse_preset(json.dumps(data))
    dimmed = apply(selection, (1,), strength=.4)
    assert dimmed.fade_exempt_indices == (1,)
    assert apply(dimmed, (1,), fade_exempt=False).color_strengths == dimmed.color_strengths


def test_applied_viewport_matches_webgl_pan_and_clips_svg_groups(figure3d):
    from matplotlib import pyplot as plt
    from xml.etree import ElementTree
    from meia.export import export_figure
    from meia.projection import project_atoms
    from meia.renderer import render_2d
    from meia.state import apply_camera_only
    from meia.view_state import CameraState, Viewport, ViewerEventError, accept_apply_camera_event

    camera = CameraState(eye=(0, 0, 1), up=(0, 1, 0))
    viewport = dict(origin=[0, 0, 0], pan=[1, -1], width=10, height=5)
    event = dict(event_type="apply_camera", event_id="evt", structure_id="s", view_revision="v",
                 camera=camera.to_plotly_dict(), viewport=viewport)

    def accept(data):
        return accept_apply_camera_event(data, current_structure_id="s", component_revision="v",
                                         processed_event_id=None)

    for bad in [None, {}, dict(viewport, pan=[0]), dict(viewport, width=True),
                dict(viewport, height=0), dict(viewport, origin=[np.nan,0,0]), dict(viewport, extra=0)]:
        with pytest.raises(ViewerEventError):
            accept(dict(event, viewport=bad))

    accepted = accept(event)
    assert accepted.viewport == Viewport(**viewport)
    atoms = Atoms("OHOO", positions=[[0,0,0],[.95,0,0],[4.2,1,0],[7,0,0]], cell=[10]*3)
    original = initial_state(atoms, load_default_style())
    state = apply_camera_only(original, accepted.camera, accepted.viewport)
    context = resolve_render_context(atoms, state)
    proj = project_atoms(atoms, context.config)
    assert proj.width / proj.height == pytest.approx(2)
    # The WebGL test uses the same viewport, with a downward screen y axis.
    x, y = proj.positions_2d[0]
    assert x / proj.width * 800 == pytest.approx(480)
    assert (1 - y / proj.height) * 400 == pytest.approx(280)
    assert _viewer_payload(figure3d(atoms, context))["viewport"]["width"] == 10
    fig = render_2d(atoms, context)
    try:
        svg = export_figure(fig, "svg", context.config)
        root = ElementTree.fromstring(svg)
        sources = {n.get("data-meia-source-atom-index") for n in root.iter()
                   if n.get("data-meia-source-atom-index") is not None}
        assert sources == {"0", "1", "2"}  # third atom is partially visible
        assert b'clip-path=' in svg and b'data-atom-a=' in svg
        # Hidden full paths are still selectable in Illustrator. Inspect actual
        # geometry, including the third atom and the cell, not just its mask.
        rect = root.find(".//{*}clipPath/{*}rect")
        start = np.array([float(rect.get(axis)) for axis in ("x", "y")])
        end = start + [float(rect.get(axis)) for axis in ("width", "height")]
        paths = root.findall(".//{*}path[@clip-path]")
        assert paths
        for path in paths:
            points = np.array([float(s) for s in path.get("d").split()
                               if s not in {"M", "L", "C", "z"}]).reshape(-1, 2)
            assert (points >= start - 1e-5).all() and (points <= end + 1e-5).all()
        assert b'meia-element-legend' in svg and b'meia-lattice-axes' in svg
    finally:
        plt.close(fig)
    snapshot = build_workspace_snapshot(atoms, "s", state, "crop", "0.13.0")
    assert parse_preset(workspace_snapshot_to_json(snapshot)).state.viewport == state.viewport
    assert "viewport" not in style_preset_to_json(build_style_preset(state, "style", "0.13.0"))
    full = apply_camera_only(state, camera)
    assert full.viewport is None
    assert PreviewKey.build("s", full, np.eye(3)) != PreviewKey.build("s", state, np.eye(3))


def test_shared_fade_tracks_view_depth_and_preserves_overrides_and_half_bonds(figure3d):
    from meia.geometry import compute_bond_geometries
    from meia.projection import project_periodic_display
    from meia.state import apply_camera_only
    from meia.style import apply_color_strength
    from meia.view_state import CameraState

    atoms = Atoms("OHOHOOO", positions=[
        [0,0,-4], [.95,0,-4], [0,0,4], [.95,0,4], [4,0,-4], [6,0,-4], [8,0,-4]])
    state = initial_state(atoms, load_default_style())
    state = apply_camera_only(state, CameraState(eye=(0,0,1), up=(0,1,0)))
    state = replace(state, atom_selection=replace(
        state.atom_selection, fade_exempt_indices=(1,), selected_atom_indices=(4,),
        color_overrides=(AtomColorOverride(5, "O", "#112233"),),
        color_strengths=(AtomColorStrength(6, "O", .4),)))

    def project(state):
        context = resolve_render_context(atoms, state)
        return context, project_periodic_display(atoms, context.periodic_display, context.config, frozenset())

    context, proj = project(state)
    scene = _viewer_payload(figure3d(atoms, context))
    lo, hi = scene["atomRange"]
    depth = (-4 - scene["bounds"]["origin"][2]) / scene["bounds"]["span"][2]
    t = np.clip((depth - lo) / (hi - lo), 0, 1)
    strength = 1 - scene["fade"] * (1 - t * t * (3 - 2*t))
    assert 0 < strength < .25
    assert proj.color_strengths == pytest.approx([strength, 1., 1., 1., 1., 1., .4])
    assert proj.colors[0] == apply_color_strength(proj.colors[2], strength)
    assert proj.colors[5] == "#112233"
    assert proj.outline_colors[0] == apply_color_strength(context.config.stroke_color, strength)
    bonds = compute_bond_geometries(context.periodic_display.bond_instances, proj, context.config)
    bond = next(b for b in bonds if {b.atom_i, b.atom_j} == {0, 1})
    assert bond.rect_a_color == proj.colors[bond.atom_i]
    assert bond.rect_b_color == proj.colors[bond.atom_j]
    _, reverse = project(apply_camera_only(state, CameraState(eye=(0,0,-1), up=(0,1,0))))
    assert reverse.color_strengths[0] == 1 and reverse.color_strengths[2] == pytest.approx(strength)
    _, off = project(replace(state, style=replace(
        state.style, atom_cell=replace(state.style.atom_cell, depth_fade=0))))
    assert off.color_strengths == pytest.approx([1.]*6 + [.4])
