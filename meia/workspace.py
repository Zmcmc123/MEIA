"""Streamlit 会话中的活动结构，以及两类 v7 JSON 的显式转换。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from ase import Atoms

from .i18n import LocalizedError
from .interface_surface import build_surface

from .presets import (
    PresetError,
    PresetKind,
    PresetMetadata,
    SCHEMA_VERSION,
    SnapshotStructure,
    StylePreset,
    WorkspaceSnapshot,
    style_preset_to_json,
    visual_state_fingerprint,
    workspace_snapshot_to_json,
)
from .periodic_display import normalize_periodic_settings
from .state import VisualizationState
from .trajectory.readers import CellOptions, Trajectory
from .trajectory.snapshot import PlaybackSettings, TrajectorySnapshot


class WorkspaceError(LocalizedError):
    """工作区或快照确认边界无效。"""


def canonical_structure_bytes(atoms: Atoms) -> bytes:
    """用坐标、晶胞、PBC 和有序元素生成稳定的内存结构表示。"""
    if not isinstance(atoms, Atoms):
        raise TypeError("活动结构必须是 ASE Atoms")
    value = {
        "symbols": atoms.get_chemical_symbols(),
        "positions_angstrom": [
            [float(component) for component in row] for row in atoms.positions
        ],
        "cell_angstrom": [
            [float(component) for component in row] for row in atoms.cell.array
        ],
        "pbc": [bool(value) for value in atoms.pbc],
    }
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def structure_identity(atoms: Atoms) -> str:
    """返回与磁盘来源无关、随结构字段变化的 SHA-256 身份。"""
    return sha256(canonical_structure_bytes(atoms)).hexdigest()


@dataclass(frozen=True)
class ActiveWorkspace:
    """当前页面唯一有权用于渲染和导出的内存结构。"""

    atoms: Atoms
    source_name: str
    origin: str
    trajectory: Trajectory | None = field(default=None, repr=False)
    frame: int = 0
    cell_options: CellOptions = field(default_factory=CellOptions, repr=False)
    original: Atoms | None = field(default=None, repr=False)
    # 由规范化后的副本推导，构造时只计算一次；不接受外部传入。
    structure_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.atoms, Atoms):
            raise TypeError("活动结构必须是 ASE Atoms")
        if not isinstance(self.source_name, str) or not self.source_name.strip():
            raise ValueError("结构来源名称不能为空")
        if self.origin not in {"upload", "snapshot"}:
            raise ValueError("活动结构来源只能是 upload 或 snapshot")
        object.__setattr__(self, "atoms", self.atoms.copy())
        object.__setattr__(self, "source_name", self.source_name.strip())
        object.__setattr__(self, "structure_id", structure_identity(self.atoms))

    @property
    def view_id(self):
        return self.trajectory.token if self.trajectory else self.structure_id

    def at_frame(self, index, options=None):
        source = self.trajectory
        raw = source.raw(index) if source else (self.original if self.original is not None else self.atoms)
        step = source.frames[index].step if source else None
        options = options or self.cell_options
        return replace(self, atoms=options.apply(raw, step), frame=index, cell_options=options,
                       original=None if source else raw)

    @property
    def frame_name(self):
        if not self.trajectory:
            return self.source_name
        step = self.trajectory.frames[self.frame].step
        suffix = "" if step is None else f"_step{step}"
        return f"{self.source_name.rsplit('.', 1)[0]}_frame{self.frame + 1:05d}{suffix}.extxyz"

    @classmethod
    def from_upload(cls, atoms: Atoms, source_name: str) -> "ActiveWorkspace":
        return cls(atoms=atoms, source_name=source_name, origin="upload")

    @classmethod
    def from_snapshot(cls, snapshot: WorkspaceSnapshot) -> "ActiveWorkspace":
        if not isinstance(snapshot, WorkspaceSnapshot):
            raise TypeError("只能从 WorkspaceSnapshot 激活工作区")
        return cls(
            atoms=snapshot.structure.to_atoms(),
            source_name=snapshot.structure.source_name,
            origin="snapshot",
        )


@dataclass(frozen=True)
class PendingSnapshot:
    """已严格解析、但尚未得到用户覆盖确认的工作状态快照。"""

    snapshot: WorkspaceSnapshot

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, WorkspaceSnapshot):
            raise TypeError("待确认内容必须是 WorkspaceSnapshot")

    @property
    def source_name(self) -> str:
        return self.snapshot.structure.source_name

    @property
    def atom_count(self) -> int:
        return len(self.snapshot.structure.symbols)


def stage_snapshot(snapshot: WorkspaceSnapshot) -> PendingSnapshot:
    return PendingSnapshot(snapshot)


class SnapshotImportStatus(str, Enum):
    """当前上传内容在快照导入流程中所处的状态。"""

    IDLE = "idle"
    PENDING = "pending"
    CANCELLED = "cancelled"


@dataclass
class SnapshotImport:
    """快照的两步确认流程，整个流程只占一个 session_state 键。

    取消或导入成功后记住该文件的内容哈希：再次选择同一文件不再自动
    暂存，只保留重试入口；换一个文件则从头开始。
    """

    pending: PendingSnapshot | None = None
    payload_sha256: str | None = None
    handled_sha256: str | None = None
    cancelled: bool = False

    def sync(
        self,
        snapshot: WorkspaceSnapshot | None,
        payload_sha256: str | None,
    ) -> SnapshotImportStatus:
        """按当前上传内容推进流程，返回本次运行应呈现的状态。"""
        if snapshot is None or payload_sha256 is None:
            self.pending = self.payload_sha256 = self.handled_sha256 = None
            self.cancelled = False
            return SnapshotImportStatus.IDLE
        if payload_sha256 == self.handled_sha256:
            self.pending = None
            self.payload_sha256 = None
            return SnapshotImportStatus.CANCELLED if self.cancelled else SnapshotImportStatus.IDLE
        if payload_sha256 != self.payload_sha256 or not isinstance(self.pending, PendingSnapshot):
            self.pending = stage_snapshot(snapshot)
            self.payload_sha256 = payload_sha256
        return SnapshotImportStatus.PENDING

    def _mark_handled(self) -> str | None:
        handled, self.payload_sha256 = self.payload_sha256, None
        self.pending = None
        return handled

    def cancel(self) -> None:
        """放弃待确认快照，并记住它以免同一文件被再次自动暂存。"""
        self.handled_sha256 = self._mark_handled()
        self.cancelled = True

    def complete(self) -> None:
        self.handled_sha256 = self._mark_handled()
        self.cancelled = False

    def retry(self) -> None:
        """下次同步时重新暂存最近取消的文件。"""
        self.handled_sha256 = None
        self.cancelled = False


@dataclass(frozen=True)
class UploadedStructure:
    """本会话由上传得到的工作区和源文件内容指纹。"""

    workspace: ActiveWorkspace
    payload_sha256: str
    local_path: Path | None = None

    def matches(self, filename: str, payload_sha256: str) -> bool:
        return self.payload_sha256 == payload_sha256 and self.workspace.source_name == filename


@dataclass(frozen=True)
class PendingUpload:
    """已解析的替换候选。每次新上传或重试都使用新的确认表单。"""

    upload: UploadedStructure
    cancelled: bool = False
    token: str = field(default_factory=lambda: uuid4().hex)


def activate_snapshot(snapshot: WorkspaceSnapshot) -> ActiveWorkspace:
    return ActiveWorkspace.from_snapshot(snapshot)


def confirm_pending_snapshot(
    pending: PendingSnapshot,
    *,
    confirmed: bool,
    source: Trajectory | None = None,
) -> tuple[ActiveWorkspace, VisualizationState]:
    if not isinstance(pending, PendingSnapshot):
        raise TypeError("待确认工作状态快照无效")
    if confirmed is not True:
        raise WorkspaceError(
            "必须明确确认后才能覆盖当前结构",
            message_key="workspace.confirmation_required",
        )
    snapshot = pending.snapshot
    atoms = snapshot.structure.to_atoms()
    try:
        build_surface(atoms, snapshot.state.surface)
        normalized_periodic = normalize_periodic_settings(
            atoms,
            snapshot.state.style.cell_periodic,
        )
    except LocalizedError as exc:
        raise PresetError(
            f"工作状态快照无法应用：{exc}",
            message_key=exc.message_key or "workspace.apply_failed",
            message_params=exc.message_params,
        ) from exc
    except (TypeError, ValueError) as exc:
        raise PresetError(
            f"工作状态快照无法应用：{exc}",
            message_key="workspace.apply_failed",
        ) from exc
    normalized_state = replace(
        snapshot.state,
        style=replace(
            snapshot.state.style,
            cell_periodic=normalized_periodic,
        ),
    )
    activated = activate_snapshot(snapshot)
    if source is not None:
        reference = snapshot.trajectory
        if reference is None or not reference.matches(source):
            raise WorkspaceError("Trajectory mismatch", message_key="md.snapshot_mismatch")
        linked = source.for_snapshot(reference.elements)
        options = reference.cell_options(linked)
        record = linked.frames[reference.frame]
        restored = options.apply(linked.raw(reference.frame), record.step)
        if structure_identity(restored) != activated.structure_id:
            raise WorkspaceError("Frame mismatch", message_key="md.snapshot_mismatch")
        activated = ActiveWorkspace(restored, linked.name, "snapshot", linked, reference.frame, options)
    return activated, normalized_state


def _metadata(kind: PresetKind, name: str, meia_version: str) -> PresetMetadata:
    return PresetMetadata(
        schema_version=SCHEMA_VERSION,
        preset_kind=kind,
        name=name,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        meia_version=meia_version,
    )


def build_style_preset(
    state: VisualizationState,
    name: str,
    meia_version: str,
) -> StylePreset:
    if not isinstance(state, VisualizationState):
        raise TypeError("通用风格必须来自 VisualizationState")
    return StylePreset(
        _metadata(PresetKind.STYLE, name, meia_version),
        state.style,
    )


def build_workspace_snapshot(
    atoms: Atoms,
    source_name: str,
    state: VisualizationState,
    name: str,
    meia_version: str,
) -> WorkspaceSnapshot:
    if not isinstance(state, VisualizationState):
        raise TypeError("工作状态快照必须来自 VisualizationState")
    return WorkspaceSnapshot(
        metadata=_metadata(PresetKind.WORKSPACE_SNAPSHOT, name, meia_version),
        structure=SnapshotStructure.from_atoms(atoms, source_name),
        state=state,
    )


DOWNLOAD_BYTES_KEY = "meia_download_bytes"


@dataclass(frozen=True)
class DownloadBytes:
    """两份 JSON 下载内容的会话缓存及其键。"""

    key: tuple
    style_bytes: bytes
    workspace_bytes: bytes


def download_bytes_key(active: ActiveWorkspace, state: VisualizationState, name: str, meia_version: str) -> tuple:
    """缓存键：结构身份、可视化状态指纹、导出名与版本；任一变化都重建。"""
    return (active.structure_id, active.frame_name, visual_state_fingerprint(state), name, meia_version)


def cached_download_bytes(
    session_state,
    active: ActiveWorkspace,
    state: VisualizationState,
    name: str,
    meia_version: str,
) -> tuple[bytes, bytes]:
    """返回风格预设与工作状态快照的 JSON 字节，状态不变时不重新构建和序列化。"""
    key = download_bytes_key(active, state, name, meia_version)
    if active.trajectory:
        source = active.trajectory
        timestep = session_state.get("meia_dt_" + source.token, 0.)
        playback = session_state.get("meia_playback_" + source.token, PlaybackSettings(0, len(source.frames)-1))
        key += (source.token, active.frame, active.cell_options.token, timestep, playback)
    cached = session_state.get(DOWNLOAD_BYTES_KEY)
    if isinstance(cached, DownloadBytes) and cached.key == key:
        return cached.style_bytes, cached.workspace_bytes
    style_bytes = style_preset_to_json(
        build_style_preset(state, name, meia_version)
    ).encode("utf-8")
    snapshot = build_workspace_snapshot(active.atoms, active.frame_name, state, name, meia_version)
    if active.trajectory:
        snapshot = replace(snapshot, trajectory=TrajectorySnapshot.capture(active, timestep, playback))
    workspace_bytes = workspace_snapshot_to_json(snapshot).encode("utf-8")
    session_state[DOWNLOAD_BYTES_KEY] = DownloadBytes(key, style_bytes, workspace_bytes)
    return style_bytes, workspace_bytes
