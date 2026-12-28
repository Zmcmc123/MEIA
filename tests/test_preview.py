"""2D 预览像素契约、预览指纹与按显示复杂度决定的刷新策略。"""

from dataclasses import replace
from functools import partial
from io import BytesIO
import re

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ase import Atoms

from meia.style import AtomColorStrength, AtomSelectionSettings
from meia.state import (
    VisualizationState,
    replace_atom_selection,
    resolve_render_context,
)
from meia.preview import (
    DisplayComplexity,
    measure_display_complexity,
    PREVIEW_CSS_HEIGHT,
    PREVIEW_CSS_WIDTH,
    PREVIEW_PIXEL_HEIGHT,
    PREVIEW_PIXEL_WIDTH,
    ExportRecord,
    PreviewArtifact,
    PreviewKey,
    PreviewStatus,
    current_export,
    preview_image_html,
    preview_status,
    render_preview_png,
    should_render_preview,
)
from meia.i18n import I18n, Locale
from meia.periodic_display import CellPeriodicSettings
from meia.presets import visual_state_fingerprint
from meia.renderer import render_2d
from meia.export import export_figure
from meia.interface_surface import SurfaceSettings
from meia.presets import load_default_style


def _water_slab():
    oxygens = np.array(
        [(x, y, z) for z in (9.0, 11.8, 14.6) for x in (0.7, 3.5, 6.3) for y in (1.0, 3.8, 6.6)]
    )
    positions = np.vstack([oxygens, oxygens + [0.9, 0, 0], oxygens + [-0.25, 0.9, 0]])
    atoms = Atoms("O27H54", positions=positions, cell=[8.4, 8.4, 14], pbc=True)
    atoms.wrap()
    return atoms


def test_svg_export_bytes_are_stable_across_renders():
    """带曲面裁剪路径的 SVG 重复导出时，除时间戳外字节必须一致。"""
    atoms = _water_slab()
    context = resolve_render_context(
        atoms,
        VisualizationState(style=load_default_style().style, surface=SurfaceSettings(enabled=True, sigma=1.5)),
    )
    outputs = []
    for _ in range(2):
        fig = render_2d(atoms, context)
        try:
            outputs.append(export_figure(fig, "svg", context.config))
        finally:
            plt.close(fig)

    assert all(re.search(rb"<dc:date>", item) for item in outputs)
    assert all(b"clipPath" in item for item in outputs)
    strip_date = partial(re.sub, rb"<dc:date>.*?</dc:date>", b"<dc:date/>", flags=re.S)
    assert strip_date(outputs[0]) == strip_date(outputs[1])


def test_preview_is_exactly_two_device_pixels_per_css_pixel(sample_atoms, context_for):
    """页面窗口应固定为 900×675，实际位图为两倍分辨率。"""
    fig = render_2d(sample_atoms, context_for(sample_atoms, cell_periodic=CellPeriodicSettings(show_unit_cell=0)))

    payload = render_preview_png(fig, transparent=True)

    with Image.open(BytesIO(payload)) as image:
        assert image.format == "PNG"
        assert image.size == (1800, 1350)
        assert image.getpixel((0, 0))[3] == 0  # The white backing belongs to HTML only.
    assert (PREVIEW_CSS_WIDTH, PREVIEW_CSS_HEIGHT) == (900, 675)
    assert (PREVIEW_PIXEL_WIDTH, PREVIEW_PIXEL_HEIGHT) == (1800, 1350)

    plt.close(fig)


def test_preview_html_preserves_two_x_source_without_streamlit_resampling():
    """HTML 只缩放显示尺寸，不改写 2× PNG 的内部像素。"""
    payload = b"synthetic-png"

    markup = preview_image_html(
        payload,
        alt_text=I18n(Locale.EN).text("preview.alt"),
    )

    assert 'width="900"' in markup
    assert 'height="675"' in markup
    assert "data:image/png;base64,c3ludGhldGljLXBuZw==" in markup
    assert "meia-2d-preview" in markup
    assert "background-color:#fff" in markup and "color-scheme:light" in markup
    assert 'alt="Flattened 2D atomic-structure preview"' in markup


def test_preview_key_changes_for_style_or_camera_but_not_object_identity():
    state = VisualizationState()
    same_value = VisualizationState()
    camera = np.eye(3)

    assert PreviewKey.build("structure-a", state, camera) == PreviewKey.build(
        "structure-a", same_value, camera.copy()
    )

    changed = replace_atom_selection(
        state,
        AtomSelectionSettings(
            color_strengths=(AtomColorStrength(0, "H", 0.3),)
        ),
    )
    assert PreviewKey.build("structure-a", changed, camera) != PreviewKey.build(
        "structure-a", state, camera
    )

    changed_camera = camera.copy()
    changed_camera[0, 0] = 0.5
    assert PreviewKey.build("structure-a", state, changed_camera) != PreviewKey.build(
        "structure-a", state, camera
    )


def test_visual_state_fingerprint_is_deterministic_without_changing_preset_encoding():
    state = VisualizationState()
    before = visual_state_fingerprint(state)
    after = visual_state_fingerprint(replace(state))

    assert before == after
    assert len(before) == 64


def test_preview_cache_distinguishes_missing_current_and_stale():
    current = PreviewKey("structure-a", "state-a", "camera-a")
    old = PreviewKey("structure-a", "state-old", "camera-a")
    artifact = PreviewArtifact(old, b"png")

    assert preview_status(None, current) is PreviewStatus.MISSING
    assert preview_status(artifact, current) is PreviewStatus.STALE
    assert preview_status(replace(artifact, key=current), current) is PreviewStatus.CURRENT


def test_export_record_matches_preview_key_and_format():
    """导出记录只对同一预览指纹与格式有效；失败记录同样参与匹配。"""
    key = PreviewKey("structure-a", "state-a", "camera-a")
    ok = ExportRecord(key, "svg", export_bytes=b"<svg/>")
    failed = ExportRecord(key, "png", error=RuntimeError("x"))

    assert current_export(ok, key, "svg") is ok and ok.failed is False
    assert current_export(failed, key, "png") is failed and failed.failed is True
    assert current_export(ok, key, "png") is None
    assert current_export(ok, replace(key, camera_sha256="b"), "svg") is None
    assert current_export(None, key, "svg") is None


def test_small_preview_refreshes_automatically_but_large_preview_requires_click():
    small = DisplayComplexity.from_counts(10, 10, 5, 0)
    large = DisplayComplexity.from_counts(900, 900, 650, 200)

    assert should_render_preview(small, PreviewStatus.MISSING) is True
    assert should_render_preview(small, PreviewStatus.STALE) is True
    assert should_render_preview(small, PreviewStatus.CURRENT) is False
    assert should_render_preview(large, PreviewStatus.MISSING) is False
    assert should_render_preview(large, PreviewStatus.STALE) is False
    assert (
        should_render_preview(
            large,
            PreviewStatus.STALE,
            refresh_requested=True,
        )
        is True
    )


def test_display_complexity_uses_render_artist_and_instance_thresholds():
    ordinary = DisplayComplexity.from_counts(900, 900, 500, 200)
    assert ordinary.estimated_2d_artist_count == 4_100
    assert ordinary.manual_2d_recommended is False
    assert ordinary.large_3d_interaction is False

    large_2d = DisplayComplexity.from_counts(900, 900, 650, 200)
    assert large_2d.estimated_2d_artist_count == 5_000
    assert large_2d.manual_2d_recommended is True

    large_3d = DisplayComplexity.from_counts(1_000, 5_000, 0, 0)
    assert large_3d.large_3d_interaction is True
    assert large_3d.extreme_3d_interaction is False

    extreme = DisplayComplexity.from_counts(1_000, 20_000, 0, 0)
    assert extreme.extreme_3d_interaction is True


def test_measure_display_complexity_counts_real_visible_context_without_mutation():
    atoms = Atoms(
        "OHH",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
    )
    snapshot = atoms.positions.copy()
    context = resolve_render_context(atoms, VisualizationState())

    measured = measure_display_complexity(len(atoms), context)

    assert measured.source_atom_count == 3
    assert measured.atom_instance_count == 3
    assert measured.visible_bond_instance_count == 2
    assert measured.hydrogen_bond_instance_count == 0
    assert measured.estimated_2d_artist_count == 15
    assert np.array_equal(atoms.positions, snapshot)


def test_preview_places_lattice_axes_in_the_canvas_corner(sample_atoms, context_for):
    """预览是固定 4:3 画布：指示放在左下角边距处，且不与结构坐标区重叠。"""
    from meia.renderer import LATTICE_PREVIEW_MARGIN_PT, LATTICE_RESERVE_PT, place_lattice_axes

    fig = render_2d(sample_atoms, context_for(sample_atoms, cell_periodic=CellPeriodicSettings(show_axes=True)))
    try:
        place_lattice_axes(fig, "preview")
        ink = fig._meia_lattice_axes.artist.get_tightbbox(fig.canvas.get_renderer())
        ink = ink.transformed(fig.dpi_scale_trans.inverted())
        low, high = LATTICE_PREVIEW_MARGIN_PT / 72, (LATTICE_PREVIEW_MARGIN_PT + LATTICE_RESERVE_PT) / 72
        assert low <= ink.x0 and low <= ink.y0 and ink.x1 <= high and ink.y1 <= high
        fig.axes[0].apply_aspect()
        assert not ink.overlaps(fig.axes[0].get_tightbbox().transformed(fig.dpi_scale_trans.inverted()))
    finally:
        plt.close(fig)
