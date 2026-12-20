"""AtomViewer Streamlit Components v1 Python Adapter。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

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
        "selection.tools_aria",
        "selection.mode.on",
        "selection.mode.off",
        "selection.unavailable",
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
    batch_selection_enabled: bool = False,
    extreme_3d_interaction: bool = False,
) -> Any:
    """渲染 3D 组件并返回其最新用户确认事件。

    ``axis_cameras`` 提供 a/b/c 三个晶格轴的预设相机，必须由调用方按当前晶胞构造。
    ``messages`` 需包含前端要求的全部词条（见 ``REQUIRED_MESSAGE_KEYS``），组件只接收这些键。
    """
    if not isinstance(extreme_3d_interaction, bool):
        raise TypeError("extreme_3d_interaction must be a boolean")
    # Components v1 使用 stdlib json.dumps；Plotly 的 to_plotly_json 可能
    # 保留 NumPy 数组，因此先通过 Plotly 自身编码器跨越 JSON 边界。
    figure_payload = json.loads(figure.to_json())
    return _component(
        figure=figure_payload,
        structure_id=structure_id,
        view_revision=view_revision,
        applied_camera=applied_camera.to_plotly_dict(),
        axis_cameras={
            axis: camera.to_plotly_dict()
            for axis, camera in axis_cameras.items()
        },
        selected_atom_indices=list(selected_atom_indices or ()),
        batch_selection_enabled=bool(batch_selection_enabled),
        extreme_3d_interaction=extreme_3d_interaction,
        locale=Locale(locale).value,
        messages=_validated_messages(messages),
        key=key,
        default=None,
    )
