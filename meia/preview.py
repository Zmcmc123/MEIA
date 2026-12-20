"""Streamlit 2D 预览：固定像素窗口、预览产物的指纹与刷新策略。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from html import escape
import io
import json

import matplotlib.pyplot as plt
import numpy as np

from .display_complexity import DisplayComplexity
from .presets import visual_state_fingerprint
from .visual_state import VisualizationState


PREVIEW_CSS_WIDTH = 900
PREVIEW_CSS_HEIGHT = 675
PREVIEW_PIXEL_WIDTH = 1800
PREVIEW_PIXEL_HEIGHT = 1350


def preview_image_html(payload: bytes, *, alt_text: str) -> str:
    """把 2× PNG 嵌入固定 CSS 窗口，避免 Streamlit 二次降采样。"""
    if not isinstance(alt_text, str) or not alt_text.strip():
        raise ValueError("alt_text must be a non-empty string")
    encoded = base64.b64encode(payload).decode("ascii")
    return (
        '<img class="meia-2d-preview" '
        f'src="data:image/png;base64,{encoded}" '
        f'alt="{escape(alt_text.strip(), quote=True)}" '
        f'width="{PREVIEW_CSS_WIDTH}" height="{PREVIEW_CSS_HEIGHT}" '
        f'style="display:block;width:{PREVIEW_CSS_WIDTH}px;'
        f'height:{PREVIEW_CSS_HEIGHT}px;max-width:none;" />'
    )


def render_preview_png(
    fig: plt.Figure,
    *,
    transparent: bool,
) -> bytes:
    """生成与 900×675 CSS 窗口对应的 2× PNG 预览。"""
    width_inches, height_inches = fig.get_size_inches()
    dpi_x = PREVIEW_PIXEL_WIDTH / float(width_inches)
    dpi_y = PREVIEW_PIXEL_HEIGHT / float(height_inches)
    if not np.isclose(dpi_x, dpi_y, atol=1e-12):
        raise ValueError("2D preview figure must keep a 4:3 aspect ratio")

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=dpi_x,
        transparent=transparent,
        bbox_inches=None,
        pad_inches=0,
    )
    return buffer.getvalue()


class PreviewStatus(str, Enum):
    MISSING = "missing"
    CURRENT = "current"
    STALE = "stale"


@dataclass(frozen=True)
class PreviewKey:
    structure_id: str
    visual_state_sha256: str
    camera_sha256: str

    @classmethod
    def build(
        cls,
        structure_id: str,
        state: VisualizationState,
        rotation_matrix: np.ndarray,
    ) -> "PreviewKey":
        if not isinstance(structure_id, str) or not structure_id:
            raise ValueError("structure_id must be a non-empty string")
        matrix = np.asarray(rotation_matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("rotation_matrix must be a finite 3x3 matrix")
        camera_payload = json.dumps(
            matrix.tolist(),
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return cls(
            structure_id=structure_id,
            visual_state_sha256=visual_state_fingerprint(state),
            camera_sha256=sha256(camera_payload).hexdigest(),
        )


@dataclass(frozen=True)
class PreviewArtifact:
    key: PreviewKey
    preview_png: bytes
    export_format: str
    export_bytes: bytes


def preview_status(
    artifact: PreviewArtifact | None,
    current_key: PreviewKey,
) -> PreviewStatus:
    if artifact is None:
        return PreviewStatus.MISSING
    if artifact.key == current_key:
        return PreviewStatus.CURRENT
    return PreviewStatus.STALE


def should_render_preview(
    complexity: DisplayComplexity,
    status: PreviewStatus,
    *,
    refresh_requested: bool = False,
) -> bool:
    if not isinstance(complexity, DisplayComplexity):
        raise TypeError("complexity must be DisplayComplexity")
    status = PreviewStatus(status)
    if complexity.manual_2d_recommended:
        return bool(refresh_requested)
    return status is not PreviewStatus.CURRENT
