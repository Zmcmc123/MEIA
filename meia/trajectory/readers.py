"""Index text records once, then decode just the requested ASE Atoms."""
from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read

from ..io import _validate_structure

FORMATS = {".xyz": "xyz", ".extxyz": "xyz", ".pdb": "pdb",
           ".lammpstrj": "dump", ".dump": "dump"}
_NUMBER = rb"([+\-]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][+\-]?\d+)?)"
_STEP = re.compile(rb"\b(?:i\s*=|step\s*=?|timestep\s*=)\s*(-?\d+)\b", re.I)
_TIME = re.compile(rb"\btime\s*=\s*" + _NUMBER, re.I)
_ENERGY = re.compile(rb"\b(?:E|energy)\s*=\s*" + _NUMBER, re.I)


@dataclass(frozen=True, slots=True)
class Frame:
    start: int
    end: int
    count: int
    step: int | None = None
    time: float | None = None
    energy: float | None = None


def _metadata(pattern, line):
    match = pattern.search(line)
    if match:
        value = float(match[1].lower().replace(b"d", b"e"))
        if np.isfinite(value):
            return value
    return None


def _skip_atoms(stream, count, columns=0):
    if count < 1:
        raise ValueError("Empty frame")
    for _ in range(count):
        row = stream.readline()
        if not row:
            raise EOFError
    if not row.endswith(b"\n") and len(row.split()) < columns:
        raise EOFError


def _scan(stream, kind):
    """Only a truncated tail can be dropped. Never resync past a bad record."""
    frames, header = [], b""
    time_scale = dump_time = None
    try:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.strip():
                continue
            comment = b""
            if kind == "xyz":
                count = int(line)
                comment = stream.readline()
                _skip_atoms(stream, count, 4)
            elif kind == "pdb":
                count = 0
                while not line.startswith((b"ENDMDL", b"END")):
                    if line.startswith((b"ATOM  ", b"HETATM")):
                        count += 1
                    elif line.startswith(b"REMARK"):
                        comment += line
                    elif line.startswith(b"CRYST1") and not frames:
                        header = line
                    line = stream.readline()
                    if not line:
                        if count and not frames:
                            break  # ordinary single-model file
                        if count:
                            raise EOFError
                        return frames, header, False
                if not count:
                    continue  # END following the final ENDMDL
            else:
                if line.strip() == b"ITEM: UNITS":
                    time_scale = {b"metal": 1000., b"real": 1.}.get(stream.readline().strip())
                    if time_scale is None:
                        raise ValueError("Expected LAMMPS metal/real units (Å)")
                    continue
                if line.strip() == b"ITEM: TIME":
                    value = stream.readline().strip()
                    if not value:
                        raise EOFError
                    if time_scale:
                        dump_time = float(value) * time_scale
                        if not np.isfinite(dump_time):
                            raise ValueError("Invalid ITEM: TIME")
                    continue
                if line.strip() != b"ITEM: TIMESTEP":
                    raise ValueError("Expected ITEM: TIMESTEP")
                value = stream.readline()
                if not value:
                    raise EOFError
                step = int(value)
                for section in (b"NUMBER OF ATOMS", b"BOX BOUNDS", b"ATOMS"):
                    line = stream.readline()
                    if not line:
                        raise EOFError
                    if not line.startswith(b"ITEM: " + section):
                        raise ValueError(f"Expected ITEM: {section.decode()}")
                    if section == b"NUMBER OF ATOMS":
                        value = stream.readline()
                        if not value:
                            raise EOFError
                        count = int(value)
                    elif section == b"BOX BOUNDS":
                        _skip_atoms(stream, 3)
                _skip_atoms(stream, count, len(line.split()) - 2)
                frames.append(Frame(start, stream.tell(), count, step, dump_time))
                dump_time = None
                continue
            step = _STEP.search(comment)
            frames.append(Frame(start, stream.tell(), count, int(step[1]) if step else None,
                                _metadata(_TIME, comment), _metadata(_ENERGY, comment)))
    except EOFError:
        if not frames:
            raise ValueError("Incomplete first frame") from None
        return frames, header, True
    return frames, header, False


def valid_cell(cell):
    array = np.asarray(cell, float).reshape(3, 3)
    if not np.isfinite(array).all() or np.linalg.matrix_rank(array) != 3:
        raise ValueError("Invalid 3 × 3 cell (Å)")
    return array


def manual_cell(text):
    values = text.replace(",", " ").split()
    if len(values) == 3:
        lengths = np.asarray(values, float)
        if not (lengths > 0).all():
            raise ValueError("Expected three positive lengths (Å)")
        return valid_cell(np.diag(lengths))
    return valid_cell(values)


def cp2k_input_cell(data):
    """Read one explicit fixed cell. Never evaluate CP2K inputs or follow includes."""
    from ase.units import Bohr

    lines = [re.split(r"[!#]", line)[0].strip().upper() for line in data.decode("utf-8-sig").splitlines()]
    if lines.count("&CELL") != 1:
        raise ValueError("Expected one explicit &CELL block")
    vectors = {}
    for line in lines[lines.index("&CELL") + 1:]:
        if not line or line.split()[0] == "PERIODIC":
            continue
        if line in ("&END", "&END CELL"):
            break
        key, *fields = line.split()
        if key == "MULTIPLE_UNIT_CELL" and fields == ["1"] * 3:
            continue
        if key not in ("A", "B", "C", "ABC") or key in vectors:
            raise ValueError("Expected A, B, C or orthogonal ABC in &CELL")
        units = fields.pop(0) if fields and fields[0].startswith("[") else "[ANGSTROM]"
        if units not in ("[ANGSTROM]", "[BOHR]") or len(fields) != 3:
            raise ValueError("Expected three components in Å or bohr")
        vectors[key] = np.array([float(x.replace("D", "E")) for x in fields]) * (
            Bohr if units == "[BOHR]" else 1.)
    else:
        raise ValueError("Missing &END CELL")
    if set(vectors) == {"ABC"} and (vectors["ABC"] > 0).all():
        return valid_cell(np.diag(vectors["ABC"]))
    if set(vectors) == {"A", "B", "C"}:
        return valid_cell([vectors[key] for key in "ABC"])
    raise ValueError("Incomplete or ambiguous &CELL")


def read_cells(data, frames):
    """Match CP2K .cell by step, independent of print stride."""
    cells = {}
    for line in data.splitlines():
        if not line.strip() or line.lstrip().startswith(b"#"):
            continue
        fields = line.split()
        step = int(fields[0])
        if step in cells:
            raise ValueError(f"Duplicate .cell step {step}")
        cells[step] = valid_cell(fields[2:11])
    for frame in frames:
        if frame.step not in cells:
            raise ValueError(f"No matching .cell record for step {frame.step}")
    return cells


def _box(lines):
    words = lines[4].split()[3:]
    values = np.array([row.split() for row in lines[5:8]], float)
    if words[:2] == ["abc", "origin"]:
        cell, origin = values[:, :3], values[:, 3]
    else:
        lo, hi = values[:, 0].copy(), values[:, 1].copy()
        xy = xz = yz = 0.
        if words[:3] == ["xy", "xz", "yz"]:
            xy, xz, yz = values[:, 2]
            lo[0] -= min(0, xy, xz, xy + xz)
            hi[0] -= max(0, xy, xz, xy + xz)
            lo[1] -= min(0, yz)
            hi[1] -= max(0, yz)
        elif values.shape != (3, 2):
            raise ValueError("Unknown BOX BOUNDS")
        x, y, z = hi - lo
        if min(x, y, z) <= 0:
            raise ValueError("Invalid BOX BOUNDS")
        cell, origin = [[x, 0, 0], [xy, y, 0], [xz, yz, z]], lo
    return valid_cell(cell), origin, [flag == "pp" for flag in words[-3:]] if len(words) >= 3 else False


def _columns(text):
    lines = text.splitlines()
    columns = lines[8].split()[2:]
    if "id" not in columns:
        raise ValueError("LAMMPS dump requires id for stable tracking")
    # Do not materialize velocities and other unused fields as a dense array
    # of fixed-width Unicode strings. Convert only the selected columns below.
    rows = [line.split() for line in lines[9:]]
    if not rows or any(len(row) != len(columns) for row in rows) or len(set(columns)) != len(columns):
        raise ValueError("Invalid ITEM: ATOMS columns")
    return lines, dict(zip(columns, zip(*rows)))


def _dump(text, mapping):
    lines, cols = _columns(text)
    cell, origin, pbc = _box(lines)
    ids = np.asarray(cols["id"], dtype=np.int64)
    order = ids.argsort()
    symbols = cols.get("element")
    if symbols is None:
        symbols = [mapping[int(t)] for t in cols["type"]]
    # Prefer the native cartesian columns when multiple representations exist.
    for suffix in ("", "s", "u", "su"):
        keys = [axis + suffix for axis in "xyz"]
        if all(k in cols for k in keys):
            xyz = np.asarray([cols[k] for k in keys], dtype=float).T
            # MEIA draws a zero-origin cell. Shift absolute coords exactly once.
            xyz = xyz @ cell if "s" in suffix else xyz - origin
            break
    else:
        raise ValueError("Expected x/y/z, xs/ys/zs, xu/yu/zu or xsu/ysu/zsu")
    atoms = Atoms(symbols, positions=xyz, cell=cell, pbc=pbc)
    atoms.info["box_origin"] = origin.tolist()
    if all(axis in cols for axis in ("ix", "iy", "iz")):
        atoms.new_array("image", np.asarray([cols[k] for k in ("ix", "iy", "iz")], dtype=int).T)
    return atoms[order], ids[order]


def _xyz(text):
    lines = text.splitlines()
    if "Properties=" in lines[1] or "Lattice=" in lines[1]:
        return read(StringIO(text), format="extxyz", index=0)
    fields = [line.split() for line in lines[2:]]
    return Atoms([row[0].capitalize() for row in fields],
                 positions=[row[1:4] for row in fields])


def _pdb(text, header):
    if "CRYST1" not in text:
        text = header.decode() + text
    ids = np.array([int(line[6:11]) for line in text.splitlines() if line.startswith(("ATOM  ", "HETATM"))])
    atoms = read(StringIO(text), format="proteindatabank", index=0, read_arrays=False)
    order = ids.argsort()
    return atoms[order], ids[order]


@dataclass(frozen=True)
class CellOptions:
    fixed: tuple[float, ...] | None = None
    cells: dict | None = None
    pbc: tuple[bool, bool, bool] | None = None

    token: str = field(default_factory=lambda: uuid4().hex, compare=False, repr=False)

    def apply(self, atoms, step):
        result = atoms.copy()
        if self.cells is not None:
            result.cell = self.cells[step]
        elif self.fixed is not None:
            result.cell = valid_cell(self.fixed)
        if self.pbc is not None:
            result.pbc = self.pbc
        if result.pbc.any() and np.linalg.matrix_rank(result.cell.array[result.pbc]) != result.pbc.sum():
            raise ValueError("Invalid periodic lattice vectors (Å)")
        return result


class _IndexStream:
    """Fingerprint exactly the bytes being indexed without another disk pass."""

    def __init__(self, stream):
        self.stream = stream
        self.tell = stream.tell
        self.digest = sha256()

    def readline(self):
        line = self.stream.readline()
        self.digest.update(line)
        return line


class Trajectory:
    """Per-upload reader. Retain bytes (or an opt-in local file) and bounded raw frames."""

    def __init__(self, name: str, source: bytes | Path):
        self.name, self.source = name, source
        self.kind = FORMATS[Path(name).suffix.lower()]
        self.token = uuid4().hex
        self._stat = self._signature()
        with self.open() as stream:
            indexed = _IndexStream(stream)
            self.frames, self.header, self.truncated = _scan(indexed, self.kind)
            self.sha256 = indexed.digest.hexdigest()
        if not self.frames:
            raise ValueError("No complete frames")
        self.mapping = {}
        self.types = {}
        if self.kind == "dump":
            _, cols = _columns(self.text(0))
            if "element" not in cols:
                if "type" not in cols:
                    raise ValueError("Expected element or type")
                values, counts = np.unique(np.asarray(cols["type"], dtype=int), return_counts=True)
                self.types = dict(zip(values.tolist(), counts.tolist()))
        self._cache = OrderedDict()
        self.limit = min(12, max(1, 100_000 // self.frames[0].count))
        self.ids = self.numbers = None

    def fork(self):
        """Share the immutable index, keeping mutable frame caches independent."""
        source = copy(self)
        source.token = uuid4().hex
        source._cache = OrderedDict()
        return source

    def for_snapshot(self, elements):
        source = self.fork()
        source.ids = source.numbers = None
        source.set_elements(elements)
        return source

    def _signature(self):
        if isinstance(self.source, Path):
            s = self.source.stat()
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

    def unchanged(self):
        """A moved or replaced on-disk file must be selected and indexed again."""
        try:
            return (not isinstance(self.source, Path)
                    or (not self.source.is_symlink() and self._signature() == self._stat))
        except OSError:
            return False

    def open(self):
        if not isinstance(self.source, Path):
            return BytesIO(self.source)
        if not self.unchanged():
            raise ValueError("File changed. Reload trajectory.")
        return self.source.open("rb")

    def text(self, index):
        record = self.frames[index]
        with self.open() as stream:
            stream.seek(record.start)
            return stream.read(record.end - record.start).decode("utf-8", "replace")

    def set_elements(self, symbols):
        if len(symbols) != len(self.types) or any(not atomic_numbers.get(s) for s in symbols):
            raise ValueError("Expected one valid element per type")
        if self._cache:
            raise ValueError("Mapping is fixed after import")
        self.mapping = dict(zip(self.types, symbols))

    def raw(self, index):
        if not 0 <= index < len(self.frames):
            raise IndexError(index)
        if not self.unchanged():
            raise ValueError("File changed. Reload trajectory.")
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index].copy()
        if self.ids is None and index:
            self.raw(0)
        record = self.frames[index]
        try:
            if record.count != self.frames[0].count:
                raise ValueError("Atom count changed")
            text = self.text(index)
            if self.kind == "dump":
                atoms, ids = _dump(text, self.mapping)
            elif self.kind == "pdb":
                atoms, ids = _pdb(text, self.header)
            else:
                atoms = _xyz(text)
                ids = np.arange(1, len(atoms) + 1)
                if "id" in atoms.arrays:
                    ids = atoms.arrays["id"].astype(np.int64)
                    order = ids.argsort()
                    atoms, ids = atoms[order], ids[order]
            if len(atoms) != record.count or len(np.unique(ids)) != record.count:
                raise ValueError("Missing or duplicate atom IDs")
            if self.ids is not None and (not np.array_equal(ids, self.ids)
                                         or not np.array_equal(atoms.numbers, self.numbers)):
                raise ValueError("Atom identity or element changed")
            _validate_structure(Path(self.name), self.kind, atoms)
            if atoms.pbc.any() and np.linalg.matrix_rank(atoms.cell.array[atoms.pbc]) != atoms.pbc.sum():
                raise ValueError("Invalid periodic lattice vectors")
            if self.ids is None:
                self.ids, self.numbers = ids, atoms.numbers.copy()
            atoms.set_array("id", ids)
        except (IndexError, ValueError, KeyError, TypeError, RuntimeError, AssertionError) as exc:
            raise ValueError(f"{self.name} · frame {index + 1}: {exc}") from exc
        self._cache[index] = atoms
        if len(self._cache) > self.limit:
            self._cache.popitem(last=False)
        return atoms.copy()
