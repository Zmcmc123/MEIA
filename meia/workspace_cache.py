"""One portable workspace JSON per structure, separate from the user's inputs."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from . import WORKSPACE_JSON_SUFFIX, __version__
from .presets import WorkspaceSnapshot, parse_preset
from .workspace import ActiveWorkspace, cached_download_bytes, structure_identity

_ENTRY = re.compile(r"meia-([0-9a-f]{64})" + re.escape(WORKSPACE_JSON_SUFFIX))


def desktop_cache_dir() -> Path:
    if root := os.environ.get("MEIA_CACHE_DIR"):
        return Path(root).expanduser().absolute() / "workspaces"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "MEIA" / "workspaces"
    if sys.platform == "win32":
        return Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "MEIA" / "Cache" / "workspaces"
    return Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "meia" / "workspaces"


def cache_filename(active: ActiveWorkspace, path: Path | None = None) -> str:
    """Keep local files distinct even when names and contents coincide."""
    if path is not None:
        identity = os.fsencode(path.absolute())
    else:
        if active.trajectory:
            fingerprint = active.trajectory.sha256
        elif active.original is not None:
            fingerprint = structure_identity(active.original)
        else:
            fingerprint = active.structure_id
        identity = f"{active.source_name}\0{fingerprint}".encode("utf-8")
    return f"meia-{sha256(identity).hexdigest()}{WORKSPACE_JSON_SUFFIX}"


class WorkspaceCache:
    """Desktop files persist. Other clients have independent, temporary directories."""

    def __init__(self, *, desktop: bool):
        self.desktop = desktop
        self._temporary = None
        self.directory = desktop_cache_dir() if desktop else None
        self.current: str | None = None
        self.labels: dict[str, str] = {}
        # Session only. A snapshot never grants access to a server path.
        self.trajectories = {}

    def activate(self, active: ActiveWorkspace, *, name=None, path=None) -> None:
        if name is not None:
            self.current = name
            return
        if active.trajectory and isinstance(active.trajectory.source, Path):
            path = active.trajectory.source
        self.current = cache_filename(active, path)
        if path is not None:
            self.labels[self.current] = f"{path.parent.name}/{path.name}"
        else:
            self.labels.setdefault(self.current, active.source_name)

    def entries(self, unknown: str) -> dict[str, str]:
        """Read names once on discovery. Always read the chosen JSON afresh."""
        names = set()
        if self.directory is not None and self.directory.exists():
            for path in self.directory.iterdir():
                if not _ENTRY.fullmatch(path.name) or path.is_symlink() or not path.is_file():
                    continue
                if path.name not in self.labels:
                    try:
                        with path.open("rb") as stream:
                            label = json.load(stream)["name"]
                        if not isinstance(label, str) or not label.strip():
                            continue
                    except (OSError, ValueError, KeyError, TypeError):
                        continue
                    self.labels[path.name] = label
                names.add(path.name)
        if self.current:
            names.add(self.current)
        labels = {}
        for name in sorted(names):
            label = self.labels[name]
            labels[name] = label if "/" in label else f"{unknown}/{label}"
        counts = Counter(labels.values())
        return {name: label if counts[label] == 1 else f"{label} · {name[5:13]}"
                for name, label in sorted(labels.items(), key=lambda item: item[1].casefold())}

    def save(self, session, active: ActiveWorkspace, state) -> None:
        if self.current is None:
            self.activate(active)
        name = self.current
        if not _ENTRY.fullmatch(name):
            raise ValueError("Invalid workspace cache entry")
        # Use the v7 preset name for the short display label. No absolute path,
        # sidecar index or changes to the manual export format are needed.
        _, payload = cached_download_bytes(session, active, state, self.labels[name], __version__)
        if self.directory is None:
            self._temporary = tempfile.TemporaryDirectory(prefix="meia-workspaces-")
            self.directory = Path(self._temporary.name)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(dir=self.directory, prefix=".meia-", delete=False)
        try:
            with stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stream.name, self.directory / name)
        finally:
            Path(stream.name).unlink(missing_ok=True)
        if active.trajectory:
            self.trajectories[name] = active.trajectory.fork()

    def read(self, name: str) -> WorkspaceSnapshot:
        if self.directory is None or not _ENTRY.fullmatch(name):
            raise ValueError("Invalid workspace cache entry")
        path = self.directory / name
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(name)
        snapshot = parse_preset(path.read_bytes())
        if not isinstance(snapshot, WorkspaceSnapshot):
            raise ValueError("Expected a workspace snapshot")
        return snapshot
