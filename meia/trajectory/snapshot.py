"""Portable playback metadata. A snapshot never grants access to a file path."""
from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
import re
import unicodedata

from ase.data import atomic_numbers

from .readers import CellOptions, FORMATS, valid_cell


@dataclass(frozen=True)
class PlaybackSettings:
    # Frame indices in the document and the player protocol are zero based.
    start: int
    end: int
    stride: int = 1
    reverse: bool = False
    loop: bool = True
    fps: int = 30
    unit: str = "fs"
    smooth: bool = False

    @classmethod
    def parse(cls, value, count):
        if not isinstance(value, dict) or value.keys() != {f.name for f in fields(cls)}:
            raise ValueError("Invalid playback fields")
        item = cls(**value)
        if (any(type(x) is not int for x in (item.start, item.end, item.stride, item.fps))
                or not 0 <= item.start <= item.end < count or not 1 <= item.stride <= count
                or item.fps not in (1, 2, 5, 10, 15, 24, 30) or item.unit not in ("fs", "ps")
                or any(type(x) is not bool for x in (item.reverse, item.loop, item.smooth))):
            raise ValueError("Invalid playback settings")
        return item


def _matrix(row):
    if (not isinstance(row, list) or len(row) != 9
            or any(type(v) not in (float, int) for v in row)):
        raise ValueError("Invalid snapshot cell")
    return tuple(valid_cell(row).ravel().tolist())


@dataclass(frozen=True)
class TrajectorySnapshot:
    source_name: str
    sha256: str
    count: int
    frame: int
    timestep_fs: float
    elements: tuple[str, ...]
    pbc: tuple[bool, ...] | None
    fixed: tuple[float, ...] | None
    cells: tuple[tuple[int, tuple[float, ...]], ...]
    playback: PlaybackSettings

    @classmethod
    def capture(cls, active, timestep_fs, playback):
        tr = active.trajectory
        opts = active.cell_options
        cells = ()
        if opts.cells is not None:
            steps = dict.fromkeys(f.step for f in tr.frames)
            cells = tuple((step, tuple(opts.cells[step].ravel().tolist())) for step in steps)
        return cls(tr.name, tr.sha256, len(tr.frames), active.frame, timestep_fs,
                   tuple(tr.mapping[k] for k in tr.types), opts.pbc, opts.fixed, cells, playback)

    @classmethod
    def parse(cls, value):
        if not isinstance(value, dict) or value.keys() != {f.name for f in fields(cls)}:
            raise ValueError("Invalid trajectory fields")
        name, digest = value["source_name"], value["sha256"]
        count, frame, dt = value["count"], value["frame"], value["timestep_fs"]
        if (not isinstance(name, str) or len(name) > 255 or Path(name).suffix.lower() not in FORMATS
                or any(unicodedata.category(c) == "Cc" or c in "/\\" for c in name)
                or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
                or type(count) is not int or type(frame) is not int or not 0 <= frame < count
                or type(dt) not in (int, float) or not isfinite(dt) or dt < 0):
            raise ValueError("Invalid trajectory reference")
        elements, pbc = value["elements"], value["pbc"]
        if (not isinstance(elements, list) or any(not isinstance(s, str) or not atomic_numbers.get(s)
                                                  for s in elements)):
            raise ValueError("Invalid trajectory elements")
        if pbc is not None and (not isinstance(pbc, list) or len(pbc) != 3 or any(type(x) is not bool for x in pbc)):
            raise ValueError("Invalid trajectory PBC")
        fixed = None if value["fixed"] is None else _matrix(value["fixed"])
        if not isinstance(value["cells"], list) or len(value["cells"]) > count or (fixed and value["cells"]):
            raise ValueError("Invalid cell series")
        cells = {}
        for record in value["cells"]:
            if (not isinstance(record, list) or len(record) != 2 or type(record[0]) is not int
                    or record[0] in cells):
                raise ValueError("Invalid cell step")
            cells[record[0]] = _matrix(record[1])
        return cls(name, digest, count, frame, float(dt), tuple(elements), tuple(pbc) if pbc else None,
                   fixed, tuple(cells.items()), PlaybackSettings.parse(value["playback"], count))

    def matches(self, source):
        return (source is not None and source.sha256 == self.sha256 and len(source.frames) == self.count
                and source.kind == FORMATS[Path(self.source_name).suffix.lower()] and source.unchanged())

    def cell_options(self, source):
        cells = {step: valid_cell(matrix) for step, matrix in self.cells}
        if cells and set(cells) != {f.step for f in source.frames}:
            raise ValueError("Trajectory cell steps do not match")
        return CellOptions(fixed=self.fixed, cells=cells or None, pbc=self.pbc)
