"""AtomViewer Streamlit Components v1 Python Adapter。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import streamlit.components.v1 as components

from ...i18n import Locale
from ...view_state import CameraState


_BUILD_DIR = Path(__file__).parent / "frontend" / "dist"
if not (_BUILD_DIR / "index.html").is_file():
    raise RuntimeError(
        "AtomViewer 前端产物缺失；请在 "
        "meia/components/atom_viewer/frontend 运行 npm run build"
    )

_component = components.declare_component(
    "meia_atom_viewer",
    path=str(_BUILD_DIR),
)

# 必须与 frontend/src/viewer-messages.mjs 的 REQUIRED_VIEWER_MESSAGE_KEYS 完全一致：
# 任何一键缺失都会让 iframe 内显示未翻译的技术错误。
REQUIRED_MESSAGE_KEYS = frozenset(
    {
        "preset.full",
        "preset.gas",
        "preset.solid",
        "preset.unavailable",
        "preset.cell",
        "preset.water",
        "preset.sparse",
        "preset.substrate",
        "preset.gap",
        "preset.wall",
        "download",
        "download.svg_hint",
        "error.webgl",
        "error.export",
        "camera.apply",
        "camera.applied",
        "camera.waiting",
        "controls.aria",
        "angle_step.label",
        "orbit.aria",
        "orbit.up",
        "orbit.left",
        "orbit.down",
        "orbit.right",
        "axis.aria",
        "measure.history",
        "measure.remove",
        "measure.removeAll",
        "measure.show",
        "measure.unavailable",
        "measure.with_marks",
        "measure.without_marks",
        "measure.distance",
        "measure.angle",
        "measure.distance_hint",
        "measure.angle_hint",
        "measure.again",
        "measure.numbers",
        "measure.atom_numbers",
        "measure.angle_numbers",
        "measure.by_number",
        "measure.undo",
        "measure.clear",
        "measure.mic",
        "measure.direct",
        "measure.mic_hint",
        "measure.invalid_cell",
        "measure.invalid_input",
        "measure.duplicate",
        "measure.undefined",
        "measure.shifted",
        "measure.exit",
        "selection.tools_aria",
        "selection.mode.on",
        "selection.mode.off",
        "selection.hint.active",
        "selection.hint.inactive",
        "selection.count.one",
        "selection.count.other",
        "selection.pending",
        "selection.clear",
        "selection.confirm",
        "selection.confirming",
        "canvas.aria",
        "selection.overlay_aria",
        "error.zoom",
        "error.camera",
        "error.load",
        "error.adjust",
    }
)


def _validated_messages(messages: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(messages, Mapping) or not messages or not all(
        isinstance(message_key, str) and isinstance(text, str) and text
        for message_key, text in messages.items()
    ):
        raise TypeError("messages must be a non-empty string mapping")
    missing = sorted(REQUIRED_MESSAGE_KEYS - messages.keys())
    if missing:
        raise ValueError(
            "messages are missing keys required by the 3D viewer frontend: "
            f"{missing}"
        )
    # 只下发前端声明的键；应用自己的 viewer.* 文案不会进入 iframe。
    return {key: messages[key] for key in sorted(REQUIRED_MESSAGE_KEYS)}


def _validated_axis_vectors(axis_vectors: Any) -> list[list[float]] | None:
    """把晶格矢量 a、b、c 归一化为标准 JSON 标量；``None`` 表示没有晶格矢量。"""
    if axis_vectors is None:
        return None
    try:
        vectors = np.asarray(axis_vectors, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("axis_vectors must be a finite 3x3 array") from exc
    if vectors.shape != (3, 3) or not np.isfinite(vectors).all():
        raise ValueError("axis_vectors must be a finite 3x3 array")
    return [[float(value) for value in row] for row in vectors]


def _viewer_payload(figure):
    """Send each instance once. Do not transfer Plotly templates or line duplicates."""
    meta = getattr(figure.layout, "meta", None)
    if not isinstance(meta, Mapping) or "meia_webgl" not in meta:
        return json.loads(figure.to_json())
    scene = dict(meta["meia_webgl"])
    for trace in figure.data:
        if trace.meta and trace.meta.get("meia_role") == "atoms":
            scene["points"] = np.column_stack((trace.x, trace.y, trace.z)).tolist()
            scene["source"] = trace.meta["meia_source_atom_indices"]
            scene["labels"] = list(trace.text)
        elif trace.type == "mesh3d":
            scene["surface"] = dict(
                vertices=np.column_stack((trace.x, trace.y, trace.z)).tolist(),
                faces=np.column_stack((trace.i, trace.j, trace.k)).tolist(),
                opacity=trace.opacity,
            )
    return scene


def render_atom_viewer(
    *,
    figure: Any,
    structure_id: str,
    view_revision: str,
    applied_camera: CameraState,
    locale: Locale | str,
    messages: Mapping[str, str],
    axis_cameras: Mapping[str, CameraState],
    key: str,
    selected_atom_indices: Sequence[int] | None = None,
    extreme_3d_interaction: bool = False,
    axis_vectors: Any = None,
    show_axes: bool = False,
    export_3d: bool = True,
    export_measurements: bool = False,
    export_name: str = "meia",
    export_request: Mapping[str, Any] | None = None,
    export_dpi: int = 600,
    export_2d_bytes: bytes | None = None,
    applied_event_id: str | None = None,
    applied_measurements: Sequence[Mapping[str, Any]] = (),
    trajectory: dict | None = None,
    coordinates: bytes | None = None,
) -> Any:
    """渲染 3D 组件并返回其最新用户确认事件。

    ``axis_cameras`` 提供 a/b/c 三个晶格轴的预设相机，必须由调用方按当前晶胞构造。
    ``messages`` 需包含前端要求的全部词条（见 ``REQUIRED_MESSAGE_KEYS``），组件只接收这些键。
    ``axis_vectors`` 是晶格矢量 a、b、c 的笛卡尔分量（3×3，每行一个，Å），
    ``None`` 或 ``show_axes`` 为假时前端不绘制晶轴方向指示。
    """
    if not isinstance(extreme_3d_interaction, bool):
        raise TypeError("extreme_3d_interaction must be a boolean")
    if not isinstance(show_axes, bool):
        raise TypeError("show_axes must be a boolean")
    # 只序列化绘制用的实例和网格，跳过 Python 图对象中的重复轨迹。
    figure_payload = figure if trajectory and isinstance(figure, dict) else _viewer_payload(figure)
    return _component(
        figure=figure_payload,
        **({"trajectory": trajectory, "coordinates": coordinates} if trajectory else {}),
        export_3d=export_3d,
        export_measurements=export_measurements,
        export_name=export_name,
        export_request=export_request,
        export_dpi=export_dpi,
        export_2d_bytes=export_2d_bytes,
        structure_id=structure_id,
        view_revision=view_revision,
        applied_camera=applied_camera.to_plotly_dict(),
        applied_event_id=applied_event_id,
        applied_measurements=list(applied_measurements),
        axis_cameras={
            axis: camera.to_plotly_dict()
            for axis, camera in axis_cameras.items()
        },
        selected_atom_indices=list(selected_atom_indices or ()),
        extreme_3d_interaction=extreme_3d_interaction,
        axis_vectors=_validated_axis_vectors(axis_vectors),
        show_axes=show_axes,
        locale=Locale(locale).value,
        messages=_validated_messages(messages),
        key=key,
        default=None,
    )


def send_trajectory_chunk(key, token, request, data=None, error=None, window=None):
    """Keep the keyed iframe mounted while answering a single prefetch request."""
    return _component(key=key, default=None, md_chunk={"token": token, "request": request, "error": error, "window": window},
                      frames=data)
