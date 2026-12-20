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
from meia.projection import project_periodic_display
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
