"""晶轴指示在三种导出格式中的位置属性：不遮挡、落在图内、位于左下角、关闭时不改变输出。"""

import io
import re
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import rcParams
from PIL import Image
from ase import Atoms

from meia.export import export_figure
from meia.periodic_display import CellPeriodicSettings
from meia.renderer import LATTICE_EXPORT_GAP_PT, LATTICE_RESERVE_PT, place_lattice_axes, render_2d
from meia.view_state import Viewport
from meia.state import RenderConfig, VisualizationState, resolve_render_context
from meia.style import AtomCellSettings, PortableStyle


PAD_IN = rcParams["savefig.pad_inches"]
DPI = 96
CELL = [5.43] * 3


def _render(show_axes, cell=CELL, *, legend=False, viewport=None):
    atoms = Atoms("Si2", positions=[[0, 0, 0], [1.36, 1.36, 1.36]], cell=cell, pbc=True)
    state = VisualizationState(viewport=viewport, style=PortableStyle(
        atom_cell=AtomCellSettings(show_legend=legend),
        cell_periodic=CellPeriodicSettings(show_axes=show_axes),
    ))
    return render_2d(atoms, resolve_render_context(atoms, state))


def _stable(data):
    """去掉 SVG 导出时间戳后的字节。"""
    return re.sub(rb"<dc:date>.*?</dc:date>", b"", data, flags=re.S)


def _geometry(fig):
    """返回 (导出裁剪框, 结构内容, 指示墨迹) 的英寸包围盒 (x0, y0, w, h)。"""
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    overlay = fig._meia_lattice_axes
    return (
        fig.get_tightbbox(renderer).padded(PAD_IN).bounds,
        overlay.content_bbox.bounds,
        overlay.artist.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()).bounds,
    )


def _exported_size_pt(fmt, data):
    if fmt == "svg":
        root = ET.fromstring(data)
        return float(root.get("width")[:-2]), float(root.get("height")[:-2])
    if fmt == "pdf":
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", data)
        return float(box.group(1)), float(box.group(2))
    with Image.open(io.BytesIO(data)) as image:
        return image.size[0] * 72 / DPI, image.size[1] * 72 / DPI


@pytest.mark.parametrize("fmt", ["svg", "png", "pdf"])
def test_export_keeps_lattice_axes_in_the_bottom_left_without_covering_the_structure(fmt):
    """P1–P3：指示与结构内容至少间隔 2 pt，完整落在图内并紧贴左下角的边距。"""
    fig = _render(True)
    try:
        crop, content, ink = _geometry(fig)
        data = export_figure(fig, fmt, RenderConfig(dpi=DPI))
        # 图像就是“结构内容 + 指示”的紧凑裁剪框：宽度不被指示撑开，高度只向下延伸。
        assert crop[0] <= content[0] and content[0] + content[2] <= crop[0] + crop[2]
        assert crop[1] <= ink[1] and ink[1] + ink[3] <= content[1]
        assert _exported_size_pt(fmt, data) == pytest.approx((crop[2] * 72, crop[3] * 72), abs=72 / DPI + 0.1)
        assert (content[1] - ink[1] - ink[3]) * 72 >= LATTICE_EXPORT_GAP_PT - 1e-6  # P1
        assert ink[0] - crop[0] >= PAD_IN and ink[1] - crop[1] == pytest.approx(PAD_IN, abs=1e-6)  # P2
        assert ink[0] + ink[2] <= crop[0] + PAD_IN + LATTICE_RESERVE_PT / 72  # P3：左下角方形内
        left, bottom = ink[0] - crop[0], ink[1] - crop[1]
        assert bottom == pytest.approx(PAD_IN, abs=1e-6)
        if fmt == "svg":
            group = next(n for n in ET.fromstring(data).iter() if n.attrib.get("id") == "meia-lattice-axes")
            points = np.array([float(v) for d in (n.get("d") for n in group) for v in re.findall(r"[-\d.]+", d)]).reshape(-1, 2)
            assert points[:, 0].min() >= left * 72 - 0.05 and points[:, 1].max() <= (crop[3] - bottom) * 72 + 0.05
        elif fmt == "png":
            with Image.open(io.BytesIO(data)) as image:
                alpha = np.asarray(image.convert("RGBA"))[:, :, 3]
            band = alpha[int(np.ceil((crop[3] - content[1] + crop[1]) * DPI)) + 1:]  # 结构以下的窄带
            assert band.any()
            assert np.nonzero(band.any(axis=0))[0].max() <= (left + ink[2]) * DPI + 1
    finally:
        plt.close(fig)


@pytest.mark.parametrize("fmt", ["svg", "png", "pdf"])
def test_export_is_unchanged_when_lattice_axes_are_switched_off(fmt):
    """P4：开关关闭或晶胞为零时不添加任何 figure 级图元；零晶胞下开关两种取值逐字节一致。"""
    zero = [0.0, 0.0, 0.0]
    figs = [_render(False), _render(True, cell=zero), _render(False, cell=zero)]
    try:
        assert all(not fig.artists for fig in figs)
        off, on_zero, off_zero = [_stable(export_figure(fig, fmt, RenderConfig(dpi=DPI))) for fig in figs]
        assert on_zero == off_zero
        assert b"meia-lattice-axes" not in off
    finally:
        for fig in figs:
            plt.close(fig)


@pytest.mark.parametrize("fmt", ["svg", "png", "pdf"])
def test_legend_shares_lattice_row_in_tight_exports(fmt):
    fig = _render(True, legend=True)
    try:
        crop, content, ink = _geometry(fig)
        legend = fig.legends[0]
        assert [s.get_text() for s in legend.texts] == ["Si"]
        from matplotlib.font_manager import fontManager
        font = legend.texts[0].get_fontproperties()
        assert font.get_style() == "normal" and font.get_weight() == "bold"
        if "Arial" in fontManager.get_font_names():
            assert font.get_name() == "Arial"
        bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        assert ink[0] + ink[2] < bbox.x0 < bbox.x1 < crop[0] + crop[2]
        assert ink[1] < bbox.y1 and bbox.y0 < ink[1] + ink[3]
        assert crop[1] <= bbox.y0 < bbox.y1 < content[1]
        data = export_figure(fig, fmt, RenderConfig(dpi=DPI))
        assert _exported_size_pt(fmt, data) == pytest.approx((crop[2]*72, crop[3]*72), abs=1)
        if fmt == "svg":
            assert b'meia-element-legend' in data and b'meia-lattice-axes' in data
    finally:
        plt.close(fig)


@pytest.mark.parametrize("width,height", [(32., 13.), (48., 10.), (7., 14.)])
@pytest.mark.parametrize("axes,legend", [(True, True), (True, False), (False, True)])
def test_zoomed_preview_key_follows_actual_viewport_and_preserves_export(width, height, axes, legend):
    viewport = Viewport((1., 1., 1.), (.4, -.6), width, height)
    fig = _render(axes, legend=legend, viewport=viewport)
    try:
        ax = fig.axes[0]
        original = ax.get_position().frozen()
        before = _stable(export_figure(fig, "svg", RenderConfig(dpi=DPI)))
        place_lattice_axes(fig, "preview")
        fig.canvas.draw()
        bottom = ax.get_position().y0 * fig.get_figheight() * 72
        assert ax.bbox.width / ax.bbox.height == pytest.approx(width / height)
        height_pt = LATTICE_RESERVE_PT if axes else 18
        center = bottom - LATTICE_EXPORT_GAP_PT - height_pt / 2
        if legend:
            box = fig.legends[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            assert (box.y0 + box.y1) * 36 == pytest.approx(center)
            assert 0 < box.y0 * 72 < box.y1 * 72 < bottom
        if axes:
            artist = fig._meia_lattice_axes.artist
            y = artist.get_transform().transform((0., 0.))[1] * 72 / fig.dpi
            assert y == pytest.approx(center)
            assert artist.get_tightbbox(fig.canvas.get_renderer()).y1 * 72 / fig.dpi < bottom
        place_lattice_axes(fig, "export")
        assert ax.get_position().bounds == pytest.approx(original.bounds)
        assert _stable(export_figure(fig, "svg", RenderConfig(dpi=DPI))) == before
    finally:
        plt.close(fig)


@pytest.mark.parametrize("axis", "abc")
@pytest.mark.parametrize("sign", [1, -1])
def test_signed_lattice_marker_in_vector_export(axis, sign):
    from dataclasses import replace
    from matplotlib.path import Path
    from meia.view_state import camera_for_lattice_axis
    from meia.renderer import lattice_axis_directions

    atoms = Atoms("Si", positions=[[0, 0, 0]], cell=CELL, pbc=True)
    camera = camera_for_lattice_axis(atoms.cell, axis)
    camera = replace(camera, eye=tuple(sign * v for v in camera.eye))
    state = VisualizationState(style=PortableStyle(cell_periodic=CellPeriodicSettings(show_axes=True)))
    ctx = resolve_render_context(atoms, state)
    rotation = camera.rotation_matrix()
    directions = lattice_axis_directions(atoms.cell, rotation)
    assert directions["abc".index(axis)] == ("toward" if sign > 0 else "away")
    fig = render_2d(atoms, replace(ctx, config=replace(ctx.config, rotation_matrix=rotation)))
    try:
        artist = fig._meia_lattice_axes.artist
        # The white disk and signed symbol sit above the arrows, followed by the labels.
        symbol = artist.get_paths()[-4]
        assert np.array_equal(artist.get_facecolors()[-5], [1, 1, 1, 1])
        assert (Path.CURVE4 in symbol.codes) == (sign > 0)
        assert sum(symbol.codes == Path.MOVETO) == (1 if sign > 0 else 2)
        root = ET.fromstring(export_figure(fig, "svg", ctx.config))
        group = next(tag for tag in root.iter() if tag.get("id") == "meia-lattice-axes")
        assert ("C" in group[-4].get("d")) == (sign > 0)
        assert len(set(e.get("style") for e in group[-3:])) == 3
    finally:
        plt.close(fig)
