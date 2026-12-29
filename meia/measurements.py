"""与浏览器共享周期基，按有序原子镜像重建 2D 图片中的测量。"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from ase.geometry import minkowski_reduce


def measurement_cell(atoms):
    """只传递周期子空间的约化基和对偶基，供前端在点选时求最小镜像。"""
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not pbc.any():
        return None
    cell = atoms.cell.array
    try:
        if np.linalg.matrix_rank(cell[pbc]) != pbc.sum():
            return {"invalid": True}
        reduced, _ = minkowski_reduce(cell, pbc=pbc)
        basis = np.asarray(reduced)[pbc]
        dual = np.linalg.pinv(basis).T
    except (np.linalg.LinAlgError, RuntimeError, ValueError, FloatingPointError):
        # 晶胞无法约化时仍允许对已显示的实例做直接测量。
        return {"invalid": True}
    return {"basis": basis.tolist(), "dual": dual.tolist()}


@dataclass(frozen=True)
class Measurement:
    number: int
    keys: tuple[tuple[int, int, int, int], ...]
    mic: bool
    atom_numbers: bool = False

    def spec(self) -> dict:
        """向组件回传已应用的实例身份与开关，避免把投影结果当作记录。"""
        return {"id": self.number, "keys": [list(k) for k in self.keys], "mic": self.mic,
                "atomNumbers": self.atom_numbers}


def _visible_instance_keys(context):
    hidden = context.hidden_atom_indices
    return {(a.source_atom_index, *a.image_shift) for a in context.periodic_display.atom_instances
            if a.source_atom_index not in hidden}


def visible_measurements(records, context) -> tuple[Measurement, ...]:
    """隐藏原子或改变周期范围时暂时跳过缺失的实例。"""
    if not records:
        return ()
    visible = _visible_instance_keys(context)
    return tuple(record for record in records if all(key in visible for key in record.keys))


def parse_measurements(raw, context) -> tuple[Measurement, ...]:
    """只接受当前可见的源编号与晶胞偏移。坐标、读数和标签全部重新计算。"""
    if not isinstance(raw, list):
        raise ValueError("invalid measurements")
    if not raw:
        return ()
    visible = _visible_instance_keys(context)
    parsed, used = [], set()
    for item in raw:
        if not isinstance(item, dict) or set(item) - {"atomNumbers"} != {"id", "keys", "mic"}:
            raise ValueError("invalid measurement fields")
        number, keys, mic = item["id"], item["keys"], item["mic"]
        atom_numbers = item.get("atomNumbers", False)
        if (type(number) is not int or number <= 0 or number in used or type(mic) is not bool
                or not isinstance(keys, list) or len(keys) not in (2, 3)
                or type(atom_numbers) is not bool):
            raise ValueError("invalid measurement header")
        if not all(isinstance(k, list) and len(k) == 4 and all(type(i) is int for i in k)
                   and tuple(k) in visible for k in keys):
            raise ValueError("invalid atom image")
        anchors = tuple(map(tuple, keys))
        if len(set(anchors)) != len(keys):
            raise ValueError("repeated atom image")
        used.add(number)
        parsed.append(Measurement(number, anchors, mic, atom_numbers))
    return tuple(parsed)


def _nearest(delta, cell):
    # 与 measurement.mjs 相同的候选顺序，等距时优先原显示像。
    basis, dual = np.asarray(cell["basis"]), np.asarray(cell["dual"])
    wrapped = delta - np.floor(delta @ dual.T + .5) @ basis
    shifts = np.asarray(list(product((0, -1, 1), repeat=len(basis))))
    candidates = np.vstack((delta, wrapped + shifts @ basis))
    return candidates[np.argmin((candidates ** 2).sum(axis=1))]


def measurement_geometry(atoms, record, cell):
    """返回所点实例、实际使用的镜像、角弧及不随视角改变的三维读数。"""
    picks = np.array([atoms.positions[i] + np.array(shift) @ atoms.cell.array
                      for i, *shift in record.keys])
    points = picks.copy()
    vertex = 1 if len(points) == 3 else 0
    center = picks[vertex]
    if record.mic:
        if not cell or cell.get("invalid"):
            raise ValueError("invalid measurement cell")
        for i in range(len(points)):
            if i != vertex:
                points[i] = center + _nearest(points[i] - center, cell)
    arc = np.empty((0, 3))
    if len(points) == 2:
        label = f"{np.linalg.norm(points[1] - center):.3f} Å"
    else:
        a, c = points[[0, 2]] - center
        radius = min(np.linalg.norm(a), np.linalg.norm(c))
        if radius < 1e-10:
            raise ValueError("angle with zero-length arm")
        normal = np.cross(a, c)
        theta = np.arctan2(np.linalg.norm(normal), a @ c)
        label = f"{np.degrees(theta):.2f}°"
        if 0 < theta < np.pi:
            u = a / np.linalg.norm(a)
            v = np.cross(normal / np.linalg.norm(normal), u)
            t = np.linspace(0, theta, 25)[:, None]
            arc = center + .38 * radius * (np.cos(t)*u + np.sin(t)*v)
    return picks, points, arc, label
