"""Streamlit 2D 预览与导出：固定像素窗口、产物指纹、显示负载、刷新策略与渲染流程。"""

from __future__ import annotations

import base64
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING
from hashlib import sha256
from html import escape
import io
import json

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from . import DEFAULT_EXPORT_STEM, STYLE_JSON_SUFFIX, WORKSPACE_JSON_SUFFIX, __version__
from .export import export_figure
from .i18n import I18n
from .measurements import Measurement
from .presets import visual_state_fingerprint
from .renderer import place_lattice_axes, render_2d
from .state import VisualizationState
from .workspace import ActiveWorkspace, cached_download_bytes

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
    # Keep dark outlines, axis arrows and legend text on the same white paper
    # as 3D, even when the PNG itself has alpha and the page uses a dark theme.
    encoded = base64.b64encode(payload).decode("ascii")
    return (
        '<img class="meia-2d-preview" '
        f'src="data:image/png;base64,{encoded}" '
        f'alt="{escape(alt_text.strip(), quote=True)}" '
        f'width="{PREVIEW_CSS_WIDTH}" height="{PREVIEW_CSS_HEIGHT}" '
        f'style="display:block;width:{PREVIEW_CSS_WIDTH}px;'
        f'height:{PREVIEW_CSS_HEIGHT}px;max-width:none;'
        'background-color:#fff;color:#31333f;color-scheme:light;border-radius:8px;" />'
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
        # A lighting-only change must not invalidate an expensive 2D preview.
        cell = replace(state.style.atom_cell, element_colors_3d={}, brightness_3d=.97)
        state_2d = replace(state, style=replace(state.style, atom_cell=cell))
        return cls(
            structure_id=structure_id,
            visual_state_sha256=visual_state_fingerprint(state_2d),
            camera_sha256=sha256(camera_payload).hexdigest(),
        )


@dataclass(frozen=True)
class PreviewArtifact:
    """与一个预览指纹绑定的 2× PNG 预览。"""

    key: PreviewKey
    preview_png: bytes
    measurements: tuple[Measurement, ...] = ()


@dataclass(frozen=True)
class ExportRecord:
    """一次图像导出的结果，绑定预览指纹与导出格式。

    成功时携带字节；失败时携带异常，供页面说明原因并在用户要求前不再重试。
    """

    key: PreviewKey
    export_format: str
    export_bytes: bytes | None = None
    error: BaseException | None = None
    measurements: tuple[Measurement, ...] = ()

    @property
    def failed(self) -> bool:
        return self.error is not None


def current_export(record: object, key: PreviewKey, export_format: str, measurements=()) -> ExportRecord | None:
    """返回与当前预览指纹和导出格式一致的导出记录，否则为 None。"""
    if (
        isinstance(record, ExportRecord)
        and record.key == key
        and record.export_format == export_format
        and record.measurements == measurements
    ):
        return record
    return None


def preview_status(
    artifact: PreviewArtifact | None,
    current_key: PreviewKey,
    measurements: tuple[Measurement, ...] = (),
) -> PreviewStatus:
    if artifact is None:
        return PreviewStatus.MISSING
    if artifact.key == current_key and artifact.measurements == measurements:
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


PREVIEW_ARTIFACT_KEY = "meia_2d_preview_artifact"
EXPORT_RECORD_KEY = "meia_image_export_record"
QUICK_DOWNLOAD_KEY = "meia_quick_download_2d"


def _request_2d(fmt: str) -> None:
    st.session_state[QUICK_DOWNLOAD_KEY] = fmt


def cached_preview(session_state, structure_id: str) -> PreviewArtifact | None:
    """返回仍属于当前结构的预览产物；换结构后丢弃旧预览。"""
    artifact = session_state.get(PREVIEW_ARTIFACT_KEY)
    if isinstance(artifact, PreviewArtifact) and artifact.key.structure_id == structure_id:
        return artifact
    session_state.pop(PREVIEW_ARTIFACT_KEY, None)
    return None


def _show_preview(status: PreviewStatus, png: bytes | None, i18n: I18n) -> None:
    st.caption(i18n.text(f"preview.{status.value}"))
    if png:
        st.markdown(preview_image_html(png, alt_text=i18n.text("preview.alt")), unsafe_allow_html=True)
        st.caption(i18n.text("preview.pixel_density", width=PREVIEW_CSS_WIDTH, height=PREVIEW_CSS_HEIGHT))


def _generate_2d_outputs(
    atoms,
    output_context,
    preview_key: PreviewKey,
    export_format: str,
    *,
    preview_needed: bool,
    export_needed: bool,
    i18n: I18n,
    measurements=(),
) -> None:
    """渲染一次 2D 图，分别缓存预览 PNG 与导出字节。

    导出失败只记录原因：预览保留，之后的 rerun 不再重渲染，直到用户点击重试。
    """
    session_state = st.session_state
    figure_2d = None
    error = None
    try:
        with st.spinner(i18n.text("preview.rendering")):
            figure_2d = (render_2d(atoms, output_context, measurements=measurements)
                         if measurements else render_2d(atoms, output_context))
        if preview_needed:
            # 特写的图例行紧跟取景框；全景仍用预览画布左下角。
            place_lattice_axes(figure_2d, "preview")
            preview_png = render_preview_png(figure_2d, transparent=output_context.config.transparent)
            if not preview_png:
                raise ValueError("preview image data was not generated")
            session_state[PREVIEW_ARTIFACT_KEY] = PreviewArtifact(preview_key, preview_png, measurements)
        if export_needed:
            place_lattice_axes(figure_2d, "export")
            with st.spinner(i18n.text("export.preparing_image", format=export_format.upper())):
                export_bytes = export_figure(figure_2d, export_format, output_context.config)
            if not export_bytes:
                raise ValueError("export image data was not generated")
            session_state[EXPORT_RECORD_KEY] = ExportRecord(
                preview_key, export_format, export_bytes=export_bytes, measurements=measurements)
    except Exception as exc:
        error = exc
    finally:
        if figure_2d is not None:
            plt.close(figure_2d)
    if error is None:
        return
    preview_is_current = preview_status(
        session_state.get(PREVIEW_ARTIFACT_KEY), preview_key, measurements) is PreviewStatus.CURRENT
    if preview_needed and not preview_is_current:
        st.error(i18n.error_text(error, "export.generation_failed"))  # 预览本身失败：下次运行重试
    else:
        session_state[EXPORT_RECORD_KEY] = ExportRecord(
            preview_key, export_format, error=error, measurements=measurements)


def prepare_2d_download(atoms, output_context, structure_id, state, fmt, i18n, *,
                        measurements=(), preview_measurements=()) -> bytes | None:
    """仅当下载与已应用的标注一致时，才共用一次渲染来刷新预览。"""
    session = st.session_state
    key = PreviewKey.build(structure_id, state, output_context.config.rotation_matrix)
    record = current_export(session.get(EXPORT_RECORD_KEY), key, fmt, measurements)
    if record is None or record.failed:
        stale = preview_status(cached_preview(session, structure_id), key, preview_measurements) is not PreviewStatus.CURRENT
        _generate_2d_outputs(atoms, output_context, key, fmt,
                             preview_needed=stale and measurements == preview_measurements,
                             export_needed=True, i18n=i18n,
                             measurements=measurements)
        record = current_export(session.get(EXPORT_RECORD_KEY), key, fmt, measurements)
    return record.export_bytes if record is not None and not record.failed else None


def render_2d_section(
    atoms,
    output_context,
    structure_id: str,
    state: VisualizationState,
    complexity: DisplayComplexity,
    *,
    i18n: I18n,
    include_2d: bool = True,
    measurements: tuple[Measurement, ...] = (),
    refresh_requested: bool = False,
    manual: bool = False,
) -> ExportRecord | None:
    """渲染“2D 扁平化输出”区块，返回与当前预览一致的图像导出记录（可能是失败记录）。"""
    session_state = st.session_state
    st.subheader(i18n.text("preview.title"))
    preview_key = PreviewKey.build(structure_id, state, output_context.config.rotation_matrix)
    status = preview_status(cached_preview(session_state, structure_id), preview_key, measurements)
    if complexity.manual_2d_recommended:
        st.caption(i18n.text(
            "preview.complexity",
            source=complexity.source_atom_count,
            instances=complexity.atom_instance_count,
            artists=complexity.estimated_2d_artist_count,
        ))
    if manual or complexity.manual_2d_recommended:
        refresh_requested = st.button(
            i18n.text("preview.refresh"), key="meia_refresh_2d_preview", use_container_width=True
        ) or (refresh_requested and status is not PreviewStatus.CURRENT)

    preview_needed = refresh_requested if manual else should_render_preview(
        complexity, status, refresh_requested=refresh_requested)
    if preview_needed:
        _generate_2d_outputs(
            atoms, output_context, preview_key, state.style.export.format,
            preview_needed=True, export_needed=False, i18n=i18n, measurements=measurements,
        )

    artifact = cached_preview(session_state, structure_id)
    _show_preview(preview_status(artifact, preview_key, measurements), artifact.preview_png if artifact else None, i18n)
    record = session_state.get(EXPORT_RECORD_KEY)
    if not isinstance(record, ExportRecord) or record.key != preview_key:
        record = None
    if include_2d:
        for column, fmt in zip(st.columns(3), ("png", "svg", "pdf")):
            column.button(i18n.text("export.quick_2d", format=fmt.upper()),
                          key="meia_download_2d_" + fmt, on_click=_request_2d, args=(fmt,), use_container_width=True)
        if record is not None and record.failed:
            st.error(i18n.error_text(record.error, "export.generation_failed"))
            st.button(i18n.text("export.retry"), key="meia_retry_export",
                      on_click=_request_2d, args=(record.export_format,))
    return record


def render_export_downloads(
    container,
    active: ActiveWorkspace,
    state: VisualizationState,
    export_name: str,
    i18n: I18n,
) -> None:
    """独立提供通用风格与工作状态 JSON 下载。"""
    with container:
        safe_name = export_name.strip() or DEFAULT_EXPORT_STEM
        try:
            style_bytes, workspace_bytes = cached_download_bytes(
                st.session_state, active, state, safe_name, __version__
            )
        except Exception as exc:
            st.error(i18n.error_text(exc, "export.generation_failed"))
            return

        st.download_button(
            label=i18n.text("export.download_style"),
            data=style_bytes,
            file_name=f"{safe_name}{STYLE_JSON_SUFFIX}",
            mime="application/json",
        )
        if active.trajectory:
            st.caption(i18n.text("md.snapshot_hint"))
        st.download_button(
            label=i18n.text("md.download_snapshot" if active.trajectory else "export.download_workspace"),
            data=workspace_bytes,
            file_name=f"{safe_name}{WORKSPACE_JSON_SUFFIX}",
            mime="application/json",
        )
