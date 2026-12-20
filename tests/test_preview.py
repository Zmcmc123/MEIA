"""Streamlit 2D 高清预览的固定像素契约。"""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from PIL import Image

from meia.config import RenderConfig
from meia.i18n import I18n, Locale
from meia.preview import (
    PREVIEW_CSS_HEIGHT,
    PREVIEW_CSS_WIDTH,
    PREVIEW_PIXEL_HEIGHT,
    PREVIEW_PIXEL_WIDTH,
    preview_image_html,
    render_preview_png,
)
from meia.renderer import render_2d


def test_preview_is_exactly_two_device_pixels_per_css_pixel(sample_atoms):
    """页面窗口应固定为 900×675，实际位图为两倍分辨率。"""
    fig = render_2d(sample_atoms, RenderConfig(dpi=600, show_unit_cell=0))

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


def test_rotated_preview_skips_interior_curves_when_cropping(sample_atoms, monkeypatch):
    config = RenderConfig(rotation="27x,19z", show_unit_cell=1, dpi=100)
    reference, ax = plt.subplots(figsize=(8, 6), dpi=config.dpi)
    render_2d(sample_atoms, config, fig=reference, ax=ax)
    actual = render_2d(sample_atoms, config)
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
