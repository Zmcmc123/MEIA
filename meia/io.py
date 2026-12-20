"""原子构型文件读取的统一入口。"""

from __future__ import annotations

from os import PathLike
from pathlib import Path
import re
from typing import Union

import numpy as np
from ase import Atoms
from ase.data import atomic_masses, atomic_numbers
from ase.io import read
from ase.io.formats import UnknownFileTypeError, filetype

from .i18n import LocalizedError


LAMMPS_DATA_EXTENSIONS = {".data", ".lmp"}
LAMMPS_ATOM_STYLES = {"atomic", "charge", "full", "molecular", "bond", "angle"}
SUPPORTED_STRUCTURE_EXTENSIONS = {
    ".vasp", ".cif", ".xyz", ".lmp", ".data", ".pdb", ".mol", ".sdf",
}
EXTENSIONLESS_VASP_FILENAMES = {"poscar", "contcar"}
_ATOMS_HEADER = re.compile(r"^\s*Atoms\s*(?:#\s*([A-Za-z]+))?\s*$")
_ATOM_TYPES_HEADER = re.compile(r"^\s*(\d+)\s+atom types\b", re.IGNORECASE)
# 元素质量表（原子序数 = 下标 + 1），用于把 Masses 段的质量映射到最接近的元素。
_TYPE_MASSES = np.array([atomic_masses[number] for number in range(1, 119)])


class StructureReadError(LocalizedError):
    """构型文件无法在 ASE 读取边界上解析。"""


def is_supported_structure_filename(filename: str) -> bool:
    """检查用户可见文件名，同时支持无后缀 POSCAR/CONTCAR。"""
    path = Path(filename)
    return (
        path.name.lower() in EXTENSIONLESS_VASP_FILENAMES
        or path.suffix.lower() in SUPPORTED_STRUCTURE_EXTENSIONS
    )


def read_structure(filepath: Union[str, PathLike]) -> Atoms:
    """通过 ASE 读取构型的最后一帧，并在读取边界校验坐标、晶胞与元素。"""
    path = Path(filepath)
    source_format = _source_format(path)
    try:
        if path.suffix.lower() in LAMMPS_DATA_EXTENSIONS:
            atoms = read(path, format="lammps-data", **_lammps_reader_options(path))
        else:
            # 多帧文件只取最后一帧；显式写出 index，避免依赖 ASE 的默认值。
            atoms = read(path, index=-1)
    except StructureReadError:
        raise
    except Exception as exc:
        raise StructureReadError(
            f"无法读取构型 {path}：{type(exc).__name__}: {exc}",
            message_key="file.structure_read_error",
            message_params={
                "filename": str(path),
                "format": source_format,
                "error_type": type(exc).__name__,
                "detail": str(exc),
            },
        ) from exc
    _validate_structure(path, source_format, atoms)
    return atoms


def _source_format(path: Path) -> str:
    """返回用于错误说明的格式名。"""
    if path.suffix.lower() in LAMMPS_DATA_EXTENSIONS:
        return "LAMMPS data"
    try:
        return filetype(str(path), read=False)
    except (UnknownFileTypeError, OSError, ValueError):
        return path.suffix.lstrip(".").lower() or "unknown"


def _validate_structure(path: Path, source_format: str, atoms: Atoms) -> None:
    """拒绝虚拟原子以及非有限坐标/晶胞，错误中带格式与原子序号。"""
    virtual = np.flatnonzero(np.asarray(atoms.numbers) == 0)
    if len(virtual):
        raise StructureReadError(
            f"{path} 包含虚拟原子 X：原子 {(virtual + 1).tolist()}",
            message_key="file.virtual_atoms",
            message_params={
                "filename": str(path),
                "format": source_format,
                "atoms": ", ".join(str(index) for index in (virtual + 1)[:10]),
            },
        )
    positions = np.asarray(atoms.positions, dtype=float)
    bad_rows = np.flatnonzero(~np.isfinite(positions).all(axis=1))
    if len(bad_rows):
        first = int(bad_rows[0])
        column = int(np.flatnonzero(~np.isfinite(positions[first]))[0])
        raise StructureReadError(
            f"{path} 的原子 {first + 1} 坐标包含非有限数值：{positions[first, column]!r}",
            message_key="file.non_finite_coordinates",
            message_params={
                "filename": str(path),
                "format": source_format,
                "atom": first + 1,
                "value": repr(float(positions[first, column])),
            },
        )
    cell = np.asarray(atoms.cell, dtype=float)
    if not np.isfinite(cell).all():
        raise StructureReadError(
            f"{path} 的晶胞参数包含非有限数值：{cell.tolist()}",
            message_key="file.non_finite_cell",
            message_params={"filename": str(path), "format": source_format},
        )


def _lammps_reader_options(path: Path) -> dict:
    """流式扫描 LAMMPS data，返回 ASE 读取所需的 ``style`` 与 ``Z_of_type``。

    优先使用 ``Atoms # style`` 标注；否则按列数区分 atomic/full，并用第二、三列
    是否落在 ``N atom types``（或 Masses 段的条目数）范围内区分 charge 与
    molecular，无法唯一判定时报错而不猜测。ASE 3.22 不使用 Masses 段推断元素
    （默认按类型号给 H、He、Li…），这里由质量或行尾注释给出每个类型的元素。
    """
    atom_type_count: int | None = None
    masses: dict[int, tuple[float, str]] = {}
    in_masses = False
    style = "full"
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = _ATOMS_HEADER.match(line)
            if match is not None:
                declared = (match.group(1) or "").lower()
                if declared in LAMMPS_ATOM_STYLES:
                    style = declared
                else:
                    style = _infer_lammps_atom_style(
                        _lammps_atom_rows(handle),
                        path,
                        atom_type_count if atom_type_count is not None else len(masses),
                    )
                if masses:
                    break
                continue
            content, _, comment = line.partition("#")
            words = content.split()
            types_header = _ATOM_TYPES_HEADER.match(line)
            if types_header is not None:
                atom_type_count = int(types_header.group(1))
                continue
            if words[:1] == ["Masses"]:
                in_masses = True
            elif in_masses and words:
                if words[0].isdigit():
                    try:
                        masses[int(words[0])] = (float(words[1]), comment.strip())
                    except (IndexError, ValueError):
                        in_masses = False
                else:
                    in_masses = False

    options = {"style": style}
    if masses:
        numbers = [0] * (max(masses) + 1)
        for type_id, (mass, comment) in masses.items():
            numbers[type_id] = _element_number(mass, comment)
        options["Z_of_type"] = numbers
    return options


def _element_number(mass: float, comment: str) -> int:
    """由 Masses 行的注释符号或最接近的质量确定原子序数。"""
    token = comment.split()[0].capitalize() if comment.split() else ""
    symbol = token
    if symbol not in atomic_numbers and symbol[:1] in atomic_numbers and (
        len(symbol) == 1 or not symbol[1:].isalpha()
    ):
        symbol = symbol[0]
    if symbol in atomic_numbers:
        return atomic_numbers[symbol]
    difference = np.abs(_TYPE_MASSES - mass)
    difference[_TYPE_MASSES <= 0] = np.inf
    return int(np.argmin(difference)) + 1


def _lammps_atom_rows(handle) -> list[list[str]]:
    """读取 Atoms 段的数据行，直到空行或下一段标题。"""
    rows = []
    for line in handle:
        words = line.split("#", 1)[0].split()
        if not words:
            if rows:
                break
            continue
        if not words[0].lstrip("+-").isdigit():
            break
        rows.append(words)
    return rows


def _infer_lammps_atom_style(
    rows: list[list[str]],
    path: Path,
    atom_type_count: int | None,
) -> str:
    if not rows:
        return "full"
    width = len(rows[0])
    if width in {5, 8}:
        return "atomic"
    if width in {7, 10}:
        return "full"
    if width in {6, 9}:
        # charge: id type q x y z；molecular/bond/angle: id mol type x y z。
        second = [row[1] for row in rows]
        third = [row[2] for row in rows]
        if not all(_is_integer(value) for value in third):
            return "charge"
        second_are_types = atom_type_count is not None and _within_types(
            second, atom_type_count
        )
        third_are_types = atom_type_count is not None and _within_types(
            third, atom_type_count
        )
        if third_are_types and not second_are_types:
            return "molecular"
        if second_are_types and not third_are_types:
            return "charge"
        raise StructureReadError(
            f"无法判断 LAMMPS data 的原子风格：{path} 的 Atoms 行有 {width} 列",
            message_key="file.lammps_style_ambiguous",
            message_params={"filename": str(path), "columns": width},
        )
    # 其余列数交由 ASE 报错。
    return "full"


def _is_integer(value: str) -> bool:
    return value.lstrip("+-").isdigit()


def _within_types(values: list[str], atom_type_count: int) -> bool:
    """所有值都是 1..atom_type_count 的整数（即像原子类型编号）。"""
    return all(
        _is_integer(value) and 1 <= int(value) <= atom_type_count for value in values
    )
