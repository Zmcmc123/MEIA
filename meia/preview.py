"""Streamlit 2D 预览：固定像素窗口、预览产物的指纹、显示负载与刷新策略。"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING
from hashlib import sha256
from html import escape
import io
import json

import matplotlib.pyplot as plt
import numpy as np

from .presets import visual_state_fingerprint
from .state import VisualizationState

if TYPE_CHECKING:
    from .state import RenderContext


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
    """与一个预览指纹绑定的 2× PNG 预览。"""

    key: PreviewKey
    preview_png: bytes


@dataclass(frozen=True)
class ExportRecord:
    """一次图像导出的结果，绑定预览指纹与导出格式。

    成功时携带字节；失败时携带异常，供页面说明原因并在用户要求前不再重试。
    """

    key: PreviewKey
    export_format: str
    export_bytes: bytes | None = None
    error: BaseException | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None


def current_export(record: object, key: PreviewKey, export_format: str) -> ExportRecord | None:
    """返回与当前预览指纹和导出格式一致的导出记录，否则为 None。"""
    if (
        isinstance(record, ExportRecord)
        and record.key == key
        and record.export_format == export_format
    ):
        return record
    return None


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


MANUAL_2D_ARTIST_THRESHOLD = 5_000
LARGE_3D_ATOM_THRESHOLD = 5_000
EXTREME_3D_ATOM_THRESHOLD = 20_000


def _non_negative_count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class DisplayComplexity:
    """用于选择交互策略的确定性显示复杂度。"""

    source_atom_count: int
    atom_instance_count: int
    visible_bond_instance_count: int
    hydrogen_bond_instance_count: int

    def __post_init__(self) -> None:
        for name in (
            "source_atom_count",
            "atom_instance_count",
            "visible_bond_instance_count",
            "hydrogen_bond_instance_count",
        ):
            object.__setattr__(
                self,
                name,
                _non_negative_count(getattr(self, name), name),
            )

    @classmethod
    def from_counts(
        cls,
        source_atom_count: int,
        atom_instance_count: int,
        visible_bond_instance_count: int,
        hydrogen_bond_instance_count: int,
    ) -> DisplayComplexity:
        return cls(
            source_atom_count=source_atom_count,
            atom_instance_count=atom_instance_count,
            visible_bond_instance_count=visible_bond_instance_count,
            hydrogen_bond_instance_count=hydrogen_bond_instance_count,
        )

    @property
    def estimated_2d_artist_count(self) -> int:
        return (
            self.atom_instance_count
            + 6 * self.visible_bond_instance_count
            + self.hydrogen_bond_instance_count
        )

    @property
    def manual_2d_recommended(self) -> bool:
        return self.estimated_2d_artist_count >= MANUAL_2D_ARTIST_THRESHOLD

    @property
    def large_3d_interaction(self) -> bool:
        return self.atom_instance_count >= LARGE_3D_ATOM_THRESHOLD

    @property
    def extreme_3d_interaction(self) -> bool:
        return self.atom_instance_count >= EXTREME_3D_ATOM_THRESHOLD


def measure_display_complexity(
    source_atom_count: int,
    context: RenderContext,
) -> DisplayComplexity:
    """统计隐藏原子过滤后的完整显示实例。"""
    hidden = frozenset(context.hidden_atom_indices)
    atom_instance_count = sum(
        instance.source_atom_index not in hidden
        for instance in context.periodic_display.atom_instances
    )
    visible_bond_instance_count = sum(
        instance.source_bond.visible
        and instance.source_bond.i not in hidden
        and instance.source_bond.j not in hidden
        for instance in context.periodic_display.bond_instances
    )
    return DisplayComplexity.from_counts(
        source_atom_count,
        atom_instance_count,
        visible_bond_instance_count,
        sum(1 for hydrogen_bond in context.hydrogen_bonds if hydrogen_bond.visible),
    )
