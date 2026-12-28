"""2D 渲染：键开关、深度排序、强度着色与导出裁剪边界。"""

import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Polygon

from meia.bond_rules import BondPairRule, BondSettings, resolve_bonds
from meia.state import RenderConfig
from meia.geometry import compute_bond_geometries
from meia.periodic_display import CellPeriodicSettings, build_periodic_display
from meia.projection import project_atoms, project_periodic_display
from meia.renderer import render, render_2d
from meia.style import BondModuleSettings, ExportSettings, ViewSettings


def test_render_2d_draws_default_pair_rules_from_the_context(context_for):
    """默认风格补齐的元素对规则经渲染上下文进入 2D，键由六个对象组成。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.98, 0.0, 0.0]])

    fig = render_2d(atoms, context_for(atoms, cell_periodic=CellPeriodicSettings(show_unit_cell=0)))

    ax = fig.axes[0]
    assert len([patch for patch in ax.patches if isinstance(patch, Circle)]) == 2
    assert len([a for a in ax.get_children() if getattr(a, "_meia_bond_id", None)]) == 6
    plt.close(fig)


def test_render_2d_removes_bond_artists_when_bonds_are_switched_off(context_for):
    atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    context = context_for(
        atoms,
        cell_periodic=CellPeriodicSettings(show_unit_cell=0),
        bonds=BondModuleSettings(
            draw_bonds=False,
            pair_rules=(BondPairRule("C", "O", 1.0, 1.4),),
        ),
    )

    fig = render_2d(atoms, context)
    assert [
        patch
        for patch in fig.axes[0].patches
        if isinstance(patch, Polygon) or type(patch) is Ellipse
    ] == []
    plt.close(fig)


def test_whole_bond_shares_one_depth_between_endpoint_atoms(make_projection, bond_instance):
    """整根键的六个对象共享中点深度，并整体位于远、近两个端点原子之间。"""
    config = RenderConfig(show_unit_cell=0)
    projection = make_projection(depths=[0.0, 2.0])
    fig = render(projection, compute_bond_geometries([bond_instance()], projection, config), config)
    ax = fig.axes[0]
    far_atom, near_atom = sorted(
        (patch for patch in ax.patches if isinstance(patch, Circle)),
        key=lambda patch: patch.center[0],
    )
    bond_artists = [a for a in ax.get_children() if getattr(a, "_meia_bond_id", None)]
    lines = list(ax.lines)

    assert [artist._meia_bond_role for artist in bond_artists] == [
        "cap-a", "cap-b", "rect-a", "rect-b", "outline-1", "outline-2",
    ]
    zorders = {artist.get_zorder() for artist in bond_artists}
    zorders |= {line.get_zorder() for line in lines}
    assert len(zorders) == 1
    assert far_atom.get_zorder() < zorders.pop() < near_atom.get_zorder()
    assert len(lines) == 2
    assert all(line.get_linewidth() == 0.25 for line in lines)
    plt.close(fig)


def test_2d_strength_updates_atom_outline_half_bond_and_whole_bond_outline():
    """整键描边必须取两端较低强度，同时保留六对象键结构。"""
    atoms = Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]])
    config = RenderConfig(
        show_unit_cell=0,
        custom_colors={"H": "#E6E6E5", "O": "#DFA3A3"},
        atom_color_strengths={0: 0.30},
    )
    settings = BondSettings(
        pair_rules=(BondPairRule("H", "O", 0.0, 1.2),),
    )
    resolution = resolve_bonds(atoms, settings)
    display = build_periodic_display(
        atoms,
        resolution.matched,
        CellPeriodicSettings(show_unit_cell=0),
    )
    projection = project_periodic_display(atoms, display, config, frozenset())

    geometries = compute_bond_geometries(
        display.bond_instances,
        projection,
        config,
    )
    figure = render(projection, geometries, config)

    assert projection.colors == ["#F7F7F7", "#DFA3A3"]
    assert projection.outline_colors == ["#BDBAB9", "#231815"]
    assert np.allclose(projection.color_strengths, [0.30, 1.0])
    assert len(geometries) == 1
    assert geometries[0].stroke_color == "#BDBAB9"

    atom_circles = [patch for patch in figure.axes[0].patches if type(patch) is Circle]
    bond_caps = [patch for patch in figure.axes[0].patches if type(patch) is Ellipse]
    bond_lines = [artist for artist in figure.axes[0].lines if isinstance(artist, Line2D)]
    assert [to_hex(circle.get_edgecolor()).upper() for circle in atom_circles] == [
        "#BDBAB9",
        "#231815",
    ]
    assert len(bond_caps) == 2
    assert {to_hex(cap.get_edgecolor()).upper() for cap in bond_caps} == {"#BDBAB9"}
    assert len(bond_lines) == 2
    assert {to_hex(line.get_color()).upper() for line in bond_lines} == {"#BDBAB9"}

    plt.close(figure)


def test_rotated_preview_tight_bbox_matches_reference_without_per_ellipse_queries(sample_atoms, context_for, monkeypatch):
    context = context_for(
        sample_atoms,
        view=ViewSettings(rotation="27x,19z"),
        cell_periodic=CellPeriodicSettings(show_unit_cell=1),
        export=ExportSettings(dpi=100),
    )
    reference, ax = plt.subplots(figsize=(8, 6), dpi=context.config.dpi)
    render_2d(sample_atoms, context, fig=reference, ax=ax)
    actual = render_2d(sample_atoms, context)
    try:
        calls = []
        original = Ellipse.get_window_extent

        def measured(ellipse, renderer=None):
            calls.append(ellipse)
            return original(ellipse, renderer)

        monkeypatch.setattr(Ellipse, "get_window_extent", measured)
        # Also exercise a cropped view with atoms and cell lines beyond the axes.
        for fraction in (1.0, 0.5):
            for figure in (reference, actual):
                axes = figure.axes[0]
                axes.set_xlim(0, axes.get_xlim()[1] * fraction)
                figure.draw_without_rendering()
            expected = reference.get_tightbbox().extents
            calls.clear()
            np.testing.assert_allclose(actual.get_tightbbox().extents, expected)
            if fraction == 1.0:
                assert not calls
            else:
                assert calls
        np.testing.assert_allclose(actual.axes[0].dataLim.extents, ax.dataLim.extents)
    finally:
        plt.close(actual)
        plt.close(reference)


def test_lattice_axis_directions_share_the_atom_rotation_and_flag_end_on_axes():
    """屏幕方向与原子坐标同一旋转（v @ R）并归一化；沿视线方向的正轴保留深度符号。"""
    from meia.renderer import lattice_axis_directions

    vectors = np.diag([2.0, 3.0, 4.0])
    assert lattice_axis_directions(vectors, np.eye(3)) == [(1.0, 0.0), (0.0, 1.0), "toward"]
    tilted = lambda ratio: (ratio, 0.0, np.sqrt(1.0 - ratio * ratio))
    assert lattice_axis_directions([tilted(0.11)], np.eye(3)) == ["toward"]
    assert lattice_axis_directions([-np.asarray(tilted(0.11))], np.eye(3)) == ["away"]
    assert lattice_axis_directions([[0, 0, 0]], np.eye(3)) == [None]
    assert lattice_axis_directions([tilted(0.13)], np.eye(3)) == [(1.0, 0.0)]
    # 沿 a、b、c 各放一个原子：指示方向必须等于这些原子相对原点的屏幕方向。
    atoms = Atoms("Si4", positions=[[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], cell=[6, 7, 8], pbc=True)
    proj = project_atoms(atoms, RenderConfig())
    for axis in range(3):
        step = proj.positions_2d[axis + 1] - proj.positions_2d[0]
        direction = lattice_axis_directions(vectors, proj.rotation_matrix)[axis]
        if np.hypot(*step) < 1e-9:
            assert direction == ("toward" if proj.rotation_matrix[axis, 2] > 0 else "away")
        else:
            np.testing.assert_allclose(direction, step / np.hypot(*step))


def test_render_2d_draws_lattice_axes_only_when_enabled_with_a_cell(context_for):
    """仅当 show_axes 为真且晶胞非零时绘制；指示是 figure 级的单一 gid 分组。"""
    from meia.renderer import LATTICE_AXES_GID, LATTICE_RESERVE_PT, lattice_axes_paths

    slab = Atoms("Si2", positions=[[0, 0, 0], [1.36, 1.36, 1.36]], cell=[5.43] * 3, pbc=True)
    molecule = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    for atoms, periodic, drawn in (
        (slab, CellPeriodicSettings(show_axes=True), True),
        (slab, CellPeriodicSettings(), False),
        (molecule, CellPeriodicSettings(show_axes=True), False),
    ):
        context = context_for(atoms, cell_periodic=periodic)
        fig = render_2d(atoms, context)
        try:
            overlay = getattr(fig, "_meia_lattice_axes", None)
            assert (overlay is not None) is drawn
            assert (context.lattice_axes is not None) is drawn
            if drawn:
                assert overlay.artist.get_gid() == LATTICE_AXES_GID
                assert fig.artists == [overlay.artist]
            else:
                assert not fig.artists
        finally:
            plt.close(fig)
    paths = lattice_axes_paths([(1.0, 0.0), (0.0, 1.0), "toward"])
    assert len(set(color for _, color in paths)) >= 3
    # 指示可指向任意方向：全部图元都落在围绕原点的预留方形内。
    assert np.abs(np.vstack([path.vertices for path, _ in paths])).max() <= LATTICE_RESERVE_PT / 2
