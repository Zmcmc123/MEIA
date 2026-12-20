"""2D 预览像素契约、预览指纹与按显示复杂度决定的刷新策略。"""

from dataclasses import replace
from io import BytesIO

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
    PreviewArtifact,
    PreviewKey,
    PreviewStatus,
    preview_image_html,
    preview_status,
    render_preview_png,
    should_render_preview,
)
from meia.i18n import I18n, Locale
from meia.periodic_display import CellPeriodicSettings
from meia.presets import visual_state_fingerprint
from meia.renderer import render_2d


def test_preview_is_exactly_two_device_pixels_per_css_pixel(sample_atoms, context_for):
    """页面窗口应固定为 900×675，实际位图为两倍分辨率。"""
    fig = render_2d(sample_atoms, context_for(sample_atoms, cell_periodic=CellPeriodicSettings(show_unit_cell=0)))

    payload = render_preview_png(fig, transparent=True)

    with Image.open(BytesIO(payload)) as image:
        assert image.format == "PNG"
        assert image.size == (1800, 1350)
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
    artifact = PreviewArtifact(old, b"png", "svg", b"svg")

    assert preview_status(None, current) is PreviewStatus.MISSING
    assert preview_status(artifact, current) is PreviewStatus.STALE
    assert (
        preview_status(replace(artifact, key=current), current)
        is PreviewStatus.CURRENT
    )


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
