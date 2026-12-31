"""3D Viewer 相机、已应用视角与组件事件（相机、批量原子选择）的纯函数。"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from .i18n import LocalizedError


Vector3 = tuple[float, float, float]
LatticeAxis = Literal["a", "b", "c"]
DEFAULT_EYE_DISTANCE = sqrt(3 * 1.25**2)


class CameraValidationError(LocalizedError):
    """Plotly 相机无法安全转换为正交旋转时抛出。"""

    def __init__(self, technical_message: str) -> None:
        super().__init__(
            technical_message,
            message_key="camera.invalid",
            message_params={"detail": technical_message},
        )


class ViewerEventError(LocalizedError):
    """Viewer 事件格式、结构身份或相机值无效时抛出。"""

    def __init__(self, technical_message: str) -> None:
        super().__init__(
            technical_message,
            message_key="viewer.invalid_event",
            message_params={"detail": technical_message},
        )


def _vector_from_mapping(
    value: Mapping[str, Any],
    name: str,
    default: Vector3,
) -> Vector3:
    raw = value.get(name, {})
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise CameraValidationError(f"camera {name} must be a mapping")

    result = []
    for axis, fallback in zip(("x", "y", "z"), default):
        try:
            component = float(raw.get(axis, fallback))
        except (TypeError, ValueError) as exc:
            raise CameraValidationError(
                f"camera {name}.{axis} must be numeric"
            ) from exc
        if not np.isfinite(component):
            raise CameraValidationError(f"camera {name}.{axis} must be finite")
        result.append(component)
    return tuple(result)  # type: ignore[return-value]


@dataclass(frozen=True)
class CameraState:
    """与 Plotly scene.camera 对应的规范化正交相机。"""

    eye: Vector3 = (1.25, 1.25, 1.25)
    up: Vector3 = (0.0, 0.0, 1.0)
    center: Vector3 = (0.0, 0.0, 0.0)
    projection: Literal["orthographic"] = "orthographic"

    def __post_init__(self) -> None:
        if self.projection != "orthographic":
            raise CameraValidationError("camera projection must be orthographic")
        for name in ("eye", "up", "center"):
            try:
                vector = np.asarray(getattr(self, name), dtype=float)
            except (TypeError, ValueError) as exc:
                raise CameraValidationError(
                    f"camera {name} must be a finite 3-vector"
                ) from exc
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise CameraValidationError(
                    f"camera {name} must be a finite 3-vector"
                )
            object.__setattr__(self, name, tuple(float(x) for x in vector))
        # 无法转换为正交旋转的相机在构造阶段就拒绝，而不是等到渲染或还原。
        self.rotation_matrix()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CameraState":
        if not isinstance(value, Mapping):
            raise CameraValidationError("camera must be a mapping")
        projection = value.get("projection", "orthographic")
        if isinstance(projection, Mapping):
            projection = projection.get("type", "orthographic")
        return cls(
            eye=_vector_from_mapping(value, "eye", cls.eye),
            up=_vector_from_mapping(value, "up", cls.up),
            center=_vector_from_mapping(value, "center", cls.center),
            projection=projection,
        )

    def rotation_matrix(self) -> np.ndarray:
        """返回适用于 ``positions @ matrix`` 的正交旋转矩阵。"""
        eye = np.asarray(self.eye, dtype=float)

        # Plotly 的 eye 是相对 center 的相机向量；平移会同时移动 eye 与 center，
        # 视线方向只由二者之差决定，因此旋转矩阵不受平移影响。
        view = np.asarray(self.center, dtype=float) - eye
        if np.linalg.norm(view) <= 1e-12:
            raise CameraValidationError("camera eye vector must be non-zero")
        view = view / np.linalg.norm(view)

        right = np.cross(view, self.up)
        if np.linalg.norm(right) <= 1e-12:
            raise CameraValidationError("camera up must not be parallel to view")
        right = right / np.linalg.norm(right)

        corrected_up = np.cross(right, view)
        corrected_up = corrected_up / np.linalg.norm(corrected_up)
        rotation = np.column_stack((right, corrected_up, -view))

        if not np.isfinite(rotation).all():
            raise CameraValidationError("camera produced an invalid rotation matrix")
        return rotation

    def to_plotly_dict(self) -> dict[str, Any]:
        """返回仅含 JSON 标量的 Plotly scene.camera 字典。"""
        return {
            "eye": dict(zip(("x", "y", "z"), self.eye)),
            "up": dict(zip(("x", "y", "z"), self.up)),
            "center": dict(zip(("x", "y", "z"), self.center)),
            "projection": {"type": self.projection},
        }


def camera_to_rotation_matrix(
    camera: CameraState | Mapping[str, Any],
) -> np.ndarray:
    """把 Plotly 相机转换成适用于 ``positions @ matrix`` 的旋转矩阵。"""
    state = camera if isinstance(camera, CameraState) else CameraState.from_mapping(camera)
    return state.rotation_matrix()


def rotation_matrix_to_camera(
    rotation_matrix: np.ndarray,
    eye_distance: float = DEFAULT_EYE_DISTANCE,
) -> CameraState:
    """把 MEIA 行向量旋转矩阵反向转换为 Plotly 正交相机。"""
    rotation = np.asarray(rotation_matrix, dtype=float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise CameraValidationError("rotation matrix must be a finite 3x3 array")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10):
        raise CameraValidationError("rotation matrix must be orthogonal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-10):
        raise CameraValidationError("rotation matrix must be right-handed")
    if not np.isfinite(eye_distance) or eye_distance <= 0:
        raise CameraValidationError("eye distance must be finite and positive")

    depth = rotation[:, 2]
    up = rotation[:, 1]
    return CameraState(
        eye=tuple(float(x) for x in depth * eye_distance),
        up=tuple(float(x) for x in up),
        center=(0.0, 0.0, 0.0),
    )


def camera_for_lattice_axis(
    cell: Sequence[Sequence[float]],
    axis: LatticeAxis,
    *,
    eye_distance: float = DEFAULT_EYE_DISTANCE,
) -> CameraState:
    """在正晶格轴方向放置相机，并构造稳定的屏幕上方。"""
    axis_indices = {"a": 0, "b": 1, "c": 2}
    if axis not in axis_indices:
        raise CameraValidationError(f"unsupported lattice axis: {axis!r}")
    if not np.isfinite(eye_distance) or eye_distance <= 0:
        raise CameraValidationError("eye distance must be finite and positive")

    lattice = np.asarray(cell, dtype=float)
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        raise CameraValidationError("cell must be a finite 3x3 array")

    index = axis_indices[axis]
    direction = lattice[index].copy()
    if np.linalg.norm(direction) <= 1e-12:
        direction = np.eye(3)[index]
    direction /= np.linalg.norm(direction)

    # a/b 视角尽量以 c 轴向上，c 视角以 b 轴向上。
    preferred_indices = (2, 1, 0) if axis != "c" else (1, 0, 2)
    candidates = [lattice[item] for item in preferred_indices]
    candidates.extend(np.eye(3)[item] for item in preferred_indices)
    up = None
    for candidate in candidates:
        projected = candidate - np.dot(candidate, direction) * direction
        length = np.linalg.norm(projected)
        if length > 1e-12:
            up = projected / length
            break
    if up is None:
        raise CameraValidationError("cannot construct camera up from cell")

    return CameraState(
        eye=tuple(float(value) for value in direction * eye_distance),
        up=tuple(float(value) for value in up),
        center=(0.0, 0.0, 0.0),
    )


@dataclass(frozen=True)
class Viewport:
    """Applied orthographic window in Å, excluding toolbars and the legend."""

    origin: Vector3
    pan: tuple[float, float]
    width: float
    height: float

    def __post_init__(self) -> None:
        def number(value):
            return type(value) in (int, float) and abs(value) <= 1e12 and isfinite(value)

        for name, size in (("origin", 3), ("pan", 2)):
            values = getattr(self, name)
            if (not isinstance(values, (tuple, list)) or len(values) != size
                    or not all(map(number, values))):
                raise CameraValidationError(f"invalid viewport {name}")
            object.__setattr__(self, name, tuple(map(float, values)))
        for name in ("width", "height"):
            value = getattr(self, name)
            if not number(value) or value <= 1e-9:
                raise CameraValidationError(f"invalid viewport {name}")
            object.__setattr__(self, name, float(value))

    @classmethod
    def from_mapping(cls, value):
        if not isinstance(value, Mapping) or set(value) != {"origin", "pan", "width", "height"}:
            raise CameraValidationError("invalid viewport fields")
        return cls(**value)


@dataclass(frozen=True)
class ApplyCameraEvent:
    """浏览器点击“应用当前视角”后提交的规范化事件。"""

    event_id: str
    structure_id: str
    view_revision: str
    camera: CameraState
    viewport: Viewport | None = None


@dataclass(frozen=True)
class AtomSelectionBatchEvent:
    """浏览器确认前端临时选区后提交的完整批量选择。"""

    event_id: str
    structure_id: str
    view_revision: str
    atom_indices: tuple[int, ...]
    replicas: tuple[tuple[int, tuple[int, int, int]], ...] = ()


def _identity_string(value: object, name: str) -> str:
    """事件身份字段必须是非空字符串；否则属于格式错误而非迟到事件。"""
    if not isinstance(value, str) or not value.strip():
        raise ViewerEventError(f"viewer {name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class AcceptedCameraEvent:
    """通过身份校验且已转换矩阵的相机事件。"""

    event_id: str
    camera: CameraState
    rotation_matrix: np.ndarray
    viewport: Viewport | None = None


@dataclass(frozen=True)
class AppliedViewState:
    """Python 侧唯一获准驱动 3D 与 2D 的完整视角。"""

    camera: CameraState
    rotation_matrix: np.ndarray
    event_id: str | None
    view_revision: str


def update_applied_view(
    current: AppliedViewState,
    accepted: AcceptedCameraEvent,
) -> AppliedViewState:
    """用一次已验证事件原子化替换已应用视角。"""
    return dataclasses.replace(
        current,
        camera=accepted.camera,
        rotation_matrix=accepted.rotation_matrix.copy(),
        event_id=accepted.event_id,
        view_revision=f"camera:{accepted.event_id}",
    )


def store_applied_view_state(
    session_state: Any,
    applied: AppliedViewState,
) -> None:
    """集中写入 Streamlit session state 的已应用视角字段。"""
    session_state["meia_applied_camera"] = applied.camera
    session_state["meia_applied_rotation_matrix"] = applied.rotation_matrix.copy()
    session_state["meia_processed_viewer_event_id"] = applied.event_id
    session_state["meia_view_revision"] = applied.view_revision


def load_applied_view_state(session_state: Any) -> AppliedViewState:
    """从固定 session state 键重建完整已应用视角。"""
    return AppliedViewState(
        camera=session_state["meia_applied_camera"],
        rotation_matrix=np.asarray(
            session_state["meia_applied_rotation_matrix"],
            dtype=float,
        ).copy(),
        event_id=session_state["meia_processed_viewer_event_id"],
        view_revision=session_state["meia_view_revision"],
    )


def parse_apply_camera_event(value: object) -> ApplyCameraEvent | None:
    """解析自定义组件返回值，不向调用方泄漏原始事件字典。"""
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("event_type") != "apply_camera":
        raise ViewerEventError("unsupported viewer event")

    event_id = _identity_string(value.get("event_id"), "event_id")
    structure_id = _identity_string(value.get("structure_id"), "structure_id")
    view_revision = _identity_string(value.get("view_revision"), "view_revision")

    try:
        raw_camera = value["camera"]
        camera = CameraState.from_mapping(raw_camera)
        viewport = Viewport.from_mapping(value["viewport"]) if "viewport" in value else None
    except (KeyError, CameraValidationError, TypeError) as exc:
        raise ViewerEventError(f"invalid viewer camera: {exc}") from exc
    return ApplyCameraEvent(
        event_id=event_id,
        structure_id=structure_id,
        view_revision=view_revision,
        camera=camera,
        viewport=viewport,
    )


def parse_atom_selection_batch_event(
    value: object,
) -> AtomSelectionBatchEvent | None:
    """解析一次前端确认的完整多选集合，不接受隐式索引转换。"""
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("event_type") != "select_atoms":
        raise ViewerEventError("unsupported viewer event")

    event_id = _identity_string(value.get("event_id"), "event_id")
    structure_id = _identity_string(value.get("structure_id"), "structure_id")
    view_revision = _identity_string(value.get("view_revision"), "view_revision")
    raw_indices = value.get("atom_indices")
    if not isinstance(raw_indices, list) or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in raw_indices
    ):
        raise ViewerEventError(
            "viewer atom_indices must contain non-negative integers"
        )
    indices = tuple(raw_indices)
    if indices != tuple(sorted(set(indices))):
        raise ViewerEventError("viewer atom_indices must be canonical")
    raw_replicas = value.get("atom_replicas", [])
    sources = set(indices)
    if not isinstance(raw_replicas, list) or any(
        not isinstance(row, list) or len(row) != 4 or any(type(n) is not int for n in row)
        or row[0] not in sources for row in raw_replicas
    ):
        raise ViewerEventError("invalid selected atom replicas")
    replicas = tuple((i, (a, b, c)) for i, a, b, c in raw_replicas)
    if len(set(replicas)) != len(replicas):
        raise ViewerEventError("duplicate selected atom replicas")
    return AtomSelectionBatchEvent(
        event_id=event_id,
        structure_id=structure_id,
        view_revision=view_revision,
        atom_indices=indices,
        replicas=replicas,
    )


def _belongs_to_current_render(event, current_structure_id, component_revision) -> bool:
    """事件必须属于当前构型，且由前端在收到当前组件修订后的渲染中发出。

    Streamlit 会一直返回组件最后一次 setComponentValue 的值：组件参数
    （还原、应用预设或快照）变化后的首轮 rerun 里，旧事件仍然滞留；
    这类可预期的迟到事件静默丢弃，格式错误仍由解析层报告。
    """
    return (
        event.structure_id == current_structure_id
        and event.view_revision == component_revision
    )


def accept_apply_camera_event(
    value: object,
    *,
    current_structure_id: str,
    component_revision: str,
    processed_event_id: str | None,
) -> AcceptedCameraEvent | None:
    """校验结构、组件修订与事件 ID，并生成唯一一次的已接受相机更新。"""
    event = parse_apply_camera_event(value)
    if event is None or event.event_id == processed_event_id:
        return None
    if not _belongs_to_current_render(event, current_structure_id, component_revision):
        return None

    return AcceptedCameraEvent(
        event_id=event.event_id,
        camera=event.camera,
        rotation_matrix=camera_to_rotation_matrix(event.camera),
        viewport=event.viewport,
    )


def accept_atom_selection_batch_event(
    value: object,
    *,
    current_structure_id: str,
    component_revision: str,
    processed_event_id: str | None,
    atom_count: int,
) -> AtomSelectionBatchEvent | None:
    """接受一次属于当前构型、当前组件修订且尚未处理的完整多选集合。"""
    event = parse_atom_selection_batch_event(value)
    if event is None or event.event_id == processed_event_id:
        return None
    if not _belongs_to_current_render(event, current_structure_id, component_revision):
        return None
    if any(index >= atom_count for index in event.atom_indices):
        raise ViewerEventError("viewer atom_indices contain an out-of-range index")
    return event
