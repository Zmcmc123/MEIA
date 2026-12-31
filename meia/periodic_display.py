"""周期显示状态与元素无关的成键图展开。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from itertools import product
from numbers import Integral
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping, NamedTuple, Sequence

import numpy as np
from ase import Atoms

from .bond_rules import (
    AtomBondOverride,
    DEGENERATE_CELL_LENGTH_ANGSTROM,
    ElementPair,
    OverrideVisibility,
    ResolvedBond,
    degenerate_pbc_axes,
    normalize_element_pair,
)
from .i18n import I18n, LocalizedError


LatticeShift = tuple[int, int, int]
AtomInstanceKey = tuple[int, LatticeShift]
MAX_PERIODIC_ATOM_INSTANCES = 50_000
# 超过该原子数的有限分量改用确定性的双扫 BFS 近似图中心；
# 仅这类超大分量的展开结果可能与精确算法不同。
LARGE_COMPONENT_ATOM_COUNT = 2_000
_PERIODIC_AXES = ("a", "b", "c")
_ZERO_SHIFT: LatticeShift = (0, 0, 0)


@dataclass(frozen=True)
class PeriodicRange:
    """一个晶格轴上左闭右开的周期平移范围。"""

    start: int = 0
    end: int = 1

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (self.start, self.end)
        ):
            raise LocalizedError(
                "周期边界必须是整数",
                message_key="periodic.boundary_integer",
                message_params={
                    "start": repr(self.start),
                    "end": repr(self.end),
                },
            )
        if self.end <= self.start:
            raise LocalizedError(
                "周期边界终点必须大于起点",
                message_key="periodic.range_invalid",
                message_params={"start": self.start, "end": self.end},
            )


@dataclass(frozen=True)
class CellPeriodicSettings:
    """晶胞图层与三个晶格轴的周期显示状态。"""

    show_unit_cell: int = 2
    unwrap_bonded_groups: bool = True
    a: PeriodicRange = field(default_factory=PeriodicRange)
    b: PeriodicRange = field(default_factory=PeriodicRange)
    c: PeriodicRange = field(default_factory=PeriodicRange)
    show_axes: bool = False
    wrap_into_cell: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.show_unit_cell, bool)
            or not isinstance(self.show_unit_cell, int)
            or self.show_unit_cell not in {0, 1, 2}
        ):
            raise LocalizedError(
                "晶胞显示模式只能是 0、1 或 2",
                message_key="periodic.invalid_cell_mode",
                message_params={"value": repr(self.show_unit_cell)},
            )
        if not isinstance(self.unwrap_bonded_groups, bool):
            raise LocalizedError(
                "跨边界成键组展开开关必须是布尔值",
                message_key="periodic.unwrap_boolean",
                message_params={"value": repr(self.unwrap_bonded_groups)},
            )
        if not isinstance(self.wrap_into_cell, bool):
            raise LocalizedError(
                "移回主晶胞开关必须是布尔值",
                message_key="periodic.wrap_boolean",
                message_params={"value": repr(self.wrap_into_cell)},
            )
        if not isinstance(self.show_axes, bool):
            raise LocalizedError(
                "晶轴方向显示开关必须是布尔值",
                message_key="periodic.axes_boolean",
                message_params={"value": repr(self.show_axes)},
            )
        if not all(
            isinstance(value, PeriodicRange) for value in (self.a, self.b, self.c)
        ):
            raise TypeError("周期范围必须是 PeriodicRange")


def lattice_axis_vectors(atoms: Atoms) -> np.ndarray | None:
    """晶格矢量 a、b、c 的笛卡尔分量（Å，3×3，每行一个）；晶胞全为零时返回 ``None``。"""
    cell = np.asarray(atoms.cell.array, dtype=float)
    if not np.isfinite(cell).all() or not (np.linalg.norm(cell, axis=1) > DEGENERATE_CELL_LENGTH_ANGSTROM).any():
        return None
    return cell


@dataclass(frozen=True)
class AtomDisplayInstance:
    """一个请求晶胞副本中的原子显示实例。"""

    source_atom_index: int
    replica_translation: LatticeShift
    image_shift: LatticeShift
    position: np.ndarray
    instance_id: str


@dataclass(frozen=True)
class BondDisplayInstance:
    """两个已请求原子镜像之间的成键实例。"""

    source_bond: ResolvedBond
    atom_i_key: AtomInstanceKey
    atom_j_key: AtomInstanceKey
    bond_instance_id: str


@dataclass(frozen=True)
class PeriodicDisplayDiagnostic:
    """周期图无法唯一展开或晶胞异常时的可追溯诊断。"""

    code: str
    atom_indices: tuple[int, ...]
    conflicting_bond_ids: tuple[str, ...]
    conflicting_element_pairs: tuple[ElementPair, ...] = ()
    details: tuple[str, ...] = ()


@dataclass(frozen=True)
class PeriodicDisplay:
    """周期显示引擎的完整、确定性输出。"""

    base_image_shifts: tuple[LatticeShift, ...]
    base_shift_reasons: tuple[str, ...]
    replica_translations: tuple[LatticeShift, ...]
    atom_instances: tuple[AtomDisplayInstance, ...]
    bond_instances: tuple[BondDisplayInstance, ...]
    diagnostics: tuple[PeriodicDisplayDiagnostic, ...]
    atom_by_key: Mapping[AtomInstanceKey, AtomDisplayInstance]
    extra_image_count: int = 0
    omitted_forced_bonds: int = 0


@dataclass(frozen=True)
class _GraphEdge:
    edge_id: int
    bond: ResolvedBond
    i: int
    j: int
    offset: LatticeShift


class PeriodicLink(NamedTuple):
    """Only connectivity is needed to identify species during playback."""
    i: int
    j: int
    offset: LatticeShift


_AdjacencyEntry = tuple[int, int, LatticeShift]


def estimate_periodic_atom_instances(
    atoms: Atoms,
    settings: CellPeriodicSettings,
) -> int:
    """估算三个周期范围内需要显示的原子实例总数。"""
    if not isinstance(atoms, Atoms):
        raise TypeError("周期显示必须绑定 ASE Atoms")
    if not isinstance(settings, CellPeriodicSettings):
        raise TypeError("周期显示设置必须是 CellPeriodicSettings")
    copies = 1
    for axis_range in (settings.a, settings.b, settings.c):
        copies *= axis_range.end - axis_range.start
    return len(atoms) * copies


def normalize_periodic_settings(
    atoms: Atoms,
    settings: CellPeriodicSettings,
) -> CellPeriodicSettings:
    """禁用非 PBC 轴与零长度晶胞轴的重复，并拒绝超过安全上限的实例数量。"""
    if not isinstance(atoms, Atoms):
        raise TypeError("周期显示必须绑定 ASE Atoms")
    if not isinstance(settings, CellPeriodicSettings):
        raise TypeError("周期显示设置必须是 CellPeriodicSettings")
    degenerate = degenerate_pbc_axes(atoms)
    active = [bool(atoms.pbc[index]) and not degenerate[index] for index in range(3)]
    normalized = replace(
        settings,
        a=settings.a if active[0] else PeriodicRange(),
        b=settings.b if active[1] else PeriodicRange(),
        c=settings.c if active[2] else PeriodicRange(),
    )
    estimated = estimate_periodic_atom_instances(atoms, normalized)
    if estimated > MAX_PERIODIC_ATOM_INSTANCES:
        raise LocalizedError(
            "预计显示原子数超过 50,000",
            message_key="periodic.atom_limit",
            message_params={
                "count": f"{estimated:,}",
                "limit": f"{MAX_PERIODIC_ATOM_INSTANCES:,}",
            },
        )
    return normalized


def add_shifts(*shifts: LatticeShift) -> LatticeShift:
    return tuple(sum(values) for values in zip(*shifts))  # type: ignore[return-value]


def negate_shift(shift: LatticeShift) -> LatticeShift:
    return tuple(-value for value in shift)  # type: ignore[return-value]


def _subtract_shifts(first: LatticeShift, second: LatticeShift) -> LatticeShift:
    return add_shifts(first, negate_shift(second))


def shift_token(shift: LatticeShift) -> str:
    return "_".join(str(value) for value in shift)


def _internal_error(check: str) -> LocalizedError:
    return LocalizedError(
        f"周期图内部一致性检查失败：{check}",
        message_key="periodic.internal_error",
        message_params={"check": check},
    )


def _validate_graph_edges(
    atom_count: int,
    matched_bonds: Iterable[ResolvedBond],
) -> tuple[_GraphEdge, ...]:
    try:
        bonds = tuple(matched_bonds)
    except TypeError as exc:
        raise TypeError("已匹配化学键必须可迭代") from exc

    validated: list[tuple[ResolvedBond, int, int, LatticeShift]] = []
    for bond in bonds:
        if not isinstance(bond, ResolvedBond):
            raise TypeError("周期图边必须是 ResolvedBond")
        if any(
            isinstance(index, bool) or not isinstance(index, Integral)
            for index in (bond.i, bond.j)
        ):
            raise TypeError("化学键原子索引必须是整数")
        i, j = int(bond.i), int(bond.j)
        if not (0 <= i < atom_count and 0 <= j < atom_count):
            raise ValueError("化学键原子索引超出当前构型范围")
        try:
            raw_offset = tuple(bond.offset)
        except TypeError as exc:
            raise TypeError("化学键周期偏移必须可迭代") from exc
        if len(raw_offset) != 3:
            raise ValueError("化学键周期偏移必须恰好包含三个整数")
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in raw_offset
        ):
            raise TypeError("化学键周期偏移必须是三个整数")
        offset = tuple(int(value) for value in raw_offset)
        validated.append((bond, i, j, offset))  # type: ignore[arg-type]

    validated.sort(
        key=lambda item: (
            item[1],
            item[2],
            item[3],
            item[0].bond_id,
        )
    )
    return tuple(
        _GraphEdge(edge_id, bond, i, j, offset)
        for edge_id, (bond, i, j, offset) in enumerate(validated)
    )


def _build_adjacency(
    atom_count: int,
    edges: Sequence[_GraphEdge | ResolvedBond | PeriodicLink],
) -> tuple[tuple[_AdjacencyEntry, ...], ...]:
    adjacency: list[list[_AdjacencyEntry]] = [[] for _ in range(atom_count)]
    for edge_id, edge in enumerate(edges):
        adjacency[edge.i].append((edge_id, edge.j, edge.offset))
        adjacency[edge.j].append(
            (edge_id, edge.i, negate_shift(edge.offset))
        )
    return tuple(
        tuple(sorted(entries, key=lambda item: (item[1], item[2], item[0])))
        for entries in adjacency
    )


def _connected_components(
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """按最小原子索引升序返回连通分量，各分量内部升序（线性标号 BFS）。"""
    labels = [-1] * len(adjacency)
    components = []
    for start in range(len(adjacency)):
        if labels[start] >= 0:
            continue
        component = [start]
        labels[start] = start
        for current in component:  # 列表边遍历边追加，等价于 FIFO 队列
            for _, neighbor, _ in adjacency[current]:
                if labels[neighbor] < 0:
                    labels[neighbor] = start
                    component.append(neighbor)
        components.append(tuple(sorted(component)))
    return tuple(components)


def _has_periodic_edge(
    component: tuple[int, ...],
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> bool:
    return any(
        offset != _ZERO_SHIFT
        for atom in component
        for _, _, offset in adjacency[atom]
    )


def _eccentricities(
    component: tuple[int, ...],
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> np.ndarray:
    """分量内每个原子的图偏心距（全对最短路径，由 SciPy 在 C 层计算）。"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    nodes = np.asarray(component)
    rows: list[int] = []
    columns: list[int] = []
    for row, atom in enumerate(component):
        rows.extend([row] * len(adjacency[atom]))
        columns.extend(
            int(np.searchsorted(nodes, neighbor)) for _, neighbor, _ in adjacency[atom]
        )
    graph = csr_matrix(
        (np.ones(len(rows)), (rows, columns)),
        shape=(len(component), len(component)),
    )
    return shortest_path(graph, unweighted=True, directed=False).max(axis=1)


def _bfs_levels(
    source: int,
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> tuple[list[list[int]], dict[int, int | None]]:
    """按层 BFS，返回各层原子与父节点表。"""
    parents: dict[int, int | None] = {source: None}
    levels = [[source]]
    while True:
        frontier = []
        for current in levels[-1]:
            for _, neighbor, _ in adjacency[current]:
                if neighbor not in parents:
                    parents[neighbor] = current
                    frontier.append(neighbor)
        if not frontier:
            return levels, parents
        levels.append(frontier)


def _approximate_center(
    component: tuple[int, ...],
    atomic_numbers: np.ndarray,
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> int:
    """双扫 BFS：取近似直径路径的中点为根，并列时沿用原子序数大、索引小的次序。"""
    levels, _ = _bfs_levels(component[0], adjacency)
    first = min(levels[-1])
    levels, parents = _bfs_levels(first, adjacency)
    last = min(levels[-1])
    path = []
    while last is not None:
        path.append(last)
        last = parents[last]
    middle = path[(len(path) - 1) // 2 : len(path) // 2 + 1]
    return min(middle, key=lambda atom: (-int(atomic_numbers[atom]), atom))


def _graph_center(
    component: tuple[int, ...],
    atomic_numbers: np.ndarray,
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> int:
    """返回有限分量的根原子：偏心距最小，其次原子序数大者，再次索引小者。

    不超过 LARGE_COMPONENT_ATOM_COUNT 的分量精确计算；更大的分量仅使用
    确定性的双扫近似，其展开结果可能与精确算法不同。
    """
    if len(component) > LARGE_COMPONENT_ATOM_COUNT:
        return _approximate_center(component, atomic_numbers, adjacency)
    eccentricity = _eccentricities(component, adjacency)
    position = min(
        range(len(component)),
        key=lambda index: (
            eccentricity[index],
            -int(atomic_numbers[component[index]]),
            component[index],
        ),
    )
    return component[position]


def _propagate_shifts(
    root: int,
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> tuple[dict[int, LatticeShift], bool]:
    """从根原子沿拓扑边传播整数位移；返回位移表以及是否存在缠绕矛盾。"""
    shifts = {root: _ZERO_SHIFT}
    contradiction = False
    queue = deque([root])
    while queue:
        current = queue.popleft()
        for _, neighbor, signed_offset in adjacency[current]:
            expected = add_shifts(shifts[current], signed_offset)
            if neighbor not in shifts:
                shifts[neighbor] = expected
                queue.append(neighbor)
            elif shifts[neighbor] != expected:
                contradiction = True
    return shifts, contradiction


def finite_bonded_groups(
    atom_count: int, topology_bonds: Sequence[ResolvedBond | PeriodicLink],
) -> Iterator[dict[int, tuple[int, ...]]]:
    """从源拓扑逐组返回有限基团的邻居表，独立于显示像及晶胞副本。

    跨界键可以属于单个分子。只有沿闭合路径回到同一源原子的不同
    周期像时，连通分量才延伸到无限多个晶胞，不能作为独立分子计数。
    """
    adjacency = _build_adjacency(atom_count, topology_bonds)
    for component in _connected_components(adjacency):
        if _has_periodic_edge(component, adjacency):
            _, winding = _propagate_shifts(component[0], adjacency)
            if winding:
                continue
        yield {i: tuple(j for _, j, _ in adjacency[i]) for i in component}


def _find_bridges(
    component: tuple[int, ...],
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> frozenset[int]:
    discovery: dict[int, int] = {}
    low: dict[int, int] = {}
    bridges: set[int] = set()
    root = component[0]
    discovery[root] = 0
    low[root] = 0
    parent_edge: dict[int, int | None] = {root: None}
    parent_atom: dict[int, int] = {}
    timer = 1
    stack: list[tuple[int, int]] = [(root, 0)]

    # The parent relation is an edge id, not an atom id. This is the invariant
    # that lets a parallel edge to the parent lower low[current] normally.
    while stack:
        current, next_entry = stack[-1]
        if next_entry < len(adjacency[current]):
            edge_id, neighbor, _ = adjacency[current][next_entry]
            stack[-1] = (current, next_entry + 1)
            if edge_id == parent_edge[current]:
                continue
            if neighbor in discovery:
                low[current] = min(low[current], discovery[neighbor])
                continue
            discovery[neighbor] = timer
            low[neighbor] = timer
            timer += 1
            parent_edge[neighbor] = edge_id
            parent_atom[neighbor] = current
            stack.append((neighbor, 0))
            continue

        stack.pop()
        incoming_edge = parent_edge[current]
        if incoming_edge is None:
            continue
        parent = parent_atom[current]
        low[parent] = min(low[parent], low[current])
        if low[current] > discovery[parent]:
            bridges.add(incoming_edge)

    return frozenset(bridges)


def _two_edge_connected_blocks(
    component: tuple[int, ...],
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
    bridges: frozenset[int],
) -> tuple[tuple[int, ...], ...]:
    """删除桥边后的连通块，按最小原子索引升序（线性标号 BFS）。"""
    labels = dict.fromkeys(component, -1)
    blocks = []
    for start in component:
        if labels[start] >= 0:
            continue
        block = [start]
        labels[start] = start
        for current in block:
            for edge_id, neighbor, _ in adjacency[current]:
                if edge_id not in bridges and labels[neighbor] < 0:
                    labels[neighbor] = start
                    block.append(neighbor)
        blocks.append(tuple(sorted(block)))
    return tuple(blocks)


def _block_cycle_residuals(
    block: tuple[int, ...],
    block_edges: tuple[_GraphEdge, ...],
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> tuple[
    dict[int, LatticeShift],
    tuple[tuple[_GraphEdge, LatticeShift], ...],
]:
    block_atoms = set(block)
    block_edge_ids = {edge.edge_id for edge in block_edges}
    root = min(block)
    shifts = {root: _ZERO_SHIFT}
    tree_edges: set[int] = set()
    queue = deque([root])
    while queue:
        current = queue.popleft()
        for edge_id, neighbor, signed_offset in adjacency[current]:
            if (
                edge_id not in block_edge_ids
                or neighbor not in block_atoms
                or neighbor in shifts
            ):
                continue
            shifts[neighbor] = add_shifts(shifts[current], signed_offset)
            tree_edges.add(edge_id)
            queue.append(neighbor)

    residuals = []
    for edge in block_edges:
        if edge.edge_id in tree_edges:
            continue
        residual = _subtract_shifts(
            add_shifts(shifts[edge.i], edge.offset),
            shifts[edge.j],
        )
        residuals.append((edge, residual))
    return shifts, tuple(residuals)


def _integer_vector_rank(vectors: Iterable[LatticeShift]) -> int:
    """在有理数域上精确计算三维整数向量张成空间的秩。"""
    nonzero = [vector for vector in vectors if vector != _ZERO_SHIFT]
    if not nonzero:
        return 0
    first = nonzero[0]

    def cross(
        left: LatticeShift,
        right: LatticeShift,
    ) -> LatticeShift:
        return (
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        )

    second = next(
        (vector for vector in nonzero[1:] if cross(first, vector) != _ZERO_SHIFT),
        None,
    )
    if second is None:
        return 1
    normal = cross(first, second)
    if any(sum(a * b for a, b in zip(normal, vector)) != 0 for vector in nonzero):
        return 3
    return 2


def _periodic_component_shifts(
    component: tuple[int, ...],
    edges: tuple[_GraphEdge, ...],
    adjacency: tuple[tuple[_AdjacencyEntry, ...], ...],
) -> tuple[
    dict[int, LatticeShift],
    dict[int, str],
    tuple[PeriodicDisplayDiagnostic, ...],
] | None:
    bridges = _find_bridges(component, adjacency)
    blocks = _two_edge_connected_blocks(component, adjacency, bridges)
    atom_to_block = {
        atom_index: block_index
        for block_index, block in enumerate(blocks)
        for atom_index in block
    }
    edges_by_block: dict[int, list[_GraphEdge]] = {
        block_index: [] for block_index in range(len(blocks))
    }
    # 移回主晶胞后可能有大量跨边界小分子。每个分量只访问自己的边。
    component_edges = {edge_id for atom in component for edge_id, _, _ in adjacency[atom]}
    for edge_id in sorted(component_edges - bridges):
        edge = edges[edge_id]
        block_index = atom_to_block[edge.i]
        # After removing all bridges, every remaining edge must stay inside one
        # block; consequently all winding contradictions live inside blocks.
        if block_index != atom_to_block[edge.j]:
            raise _internal_error("non_bridge_edge_crosses_blocks")
        edges_by_block[block_index].append(edge)

    block_relative_shifts: dict[int, dict[int, LatticeShift]] = {}
    periodic_blocks: set[int] = set()
    periodic_edges: dict[int, tuple[_GraphEdge, ...]] = {}
    ambiguous_blocks: set[int] = set()
    diagnostics = []
    for block_index, block in enumerate(blocks):
        block_edges = tuple(edges_by_block[block_index])
        relative_shifts, cycle_residuals = _block_cycle_residuals(
            block,
            block_edges,
            adjacency,
        )
        block_relative_shifts[block_index] = relative_shifts
        cycle_dimension = len(block_edges) - len(block) + 1
        if len(cycle_residuals) != cycle_dimension:
            raise _internal_error("cycle_dimension")
        residual_span_rank = _integer_vector_rank(
            residual for _, residual in cycle_residuals
        )
        if residual_span_rank == 0:
            continue
        periodic_blocks.add(block_index)
        periodic_edges[block_index] = tuple(
            edge for edge, residual in cycle_residuals if residual != _ZERO_SHIFT
        )
        if cycle_dimension > residual_span_rank:
            ambiguous_blocks.add(block_index)
            diagnostics.append(
                PeriodicDisplayDiagnostic(
                    "ambiguous_periodic_attachment",
                    block,
                    tuple(edge.bond.bond_id for edge, _ in cycle_residuals),
                    tuple(sorted({edge.bond.pair for edge in block_edges})),
                )
            )
    if not periodic_blocks:
        return None

    block_tree: dict[
        int, list[tuple[int, int, int, int, LatticeShift]]
    ] = {block_index: [] for block_index in range(len(blocks))}
    for edge_id in sorted(bridges):
        edge = edges[edge_id]
        first_block = atom_to_block[edge.i]
        second_block = atom_to_block[edge.j]
        block_tree[first_block].append(
            (second_block, edge_id, edge.i, edge.j, edge.offset)
        )
        block_tree[second_block].append(
            (first_block, edge_id, edge.j, edge.i, negate_shift(edge.offset))
        )
    for entries in block_tree.values():
        entries.sort(key=lambda item: (item[0], item[2], item[3], item[1]))

    # Only one periodic block can stay in place; every other block, including
    # further periodic blocks, unfolds from it along the block tree so that
    # bridges between periodic blocks stay connected.
    anchor, *detached = sorted(periodic_blocks)
    if detached:
        diagnostics.append(
            PeriodicDisplayDiagnostic(
                "multiple_periodic_blocks",
                tuple(sorted(
                    atom_index for block_index in detached for atom_index in blocks[block_index]
                )),
                tuple(
                    edge.bond.bond_id
                    for block_index in detached
                    for edge in periodic_edges[block_index]
                ),
                tuple(sorted({
                    edge.bond.pair
                    for block_index in detached
                    for edge in periodic_edges[block_index]
                })),
            )
        )
    shifts: dict[int, LatticeShift] = {}
    reasons: dict[int, str] = {}
    anchor_reason = (
        "ambiguous_periodic_attachment"
        if anchor in ambiguous_blocks
        else "periodic_backbone"
    )
    for atom_index in blocks[anchor]:
        shifts[atom_index] = _ZERO_SHIFT
        reasons[atom_index] = anchor_reason

    visited_blocks = {anchor}
    queue = deque([anchor])
    while queue:
        source_block = queue.popleft()
        for target_block, _, source_atom, target_atom, signed_offset in block_tree[
            source_block
        ]:
            if target_block in visited_blocks:
                continue
            target_root_shift = add_shifts(shifts[source_atom], signed_offset)
            relative = block_relative_shifts[target_block]
            adjustment = _subtract_shifts(
                target_root_shift,
                relative[target_atom],
            )
            for atom_index in blocks[target_block]:
                shifts[atom_index] = add_shifts(relative[atom_index], adjustment)
                reasons[atom_index] = "bridge_unwrap"
            visited_blocks.add(target_block)
            queue.append(target_block)

    return shifts, reasons, tuple(diagnostics)


def _in_cell_shifts(atoms: Atoms) -> tuple[LatticeShift, ...]:
    """沿有效周期轴选取分数坐标在 [0, 1) 的像，保留源坐标和原子编号。"""
    active = atoms.pbc & ~np.asarray(degenerate_pbc_axes(atoms))
    if not active.any():
        return (_ZERO_SHIFT,) * len(atoms)
    scaled = atoms.get_scaled_positions(wrap=False)
    scaled[:, ~active] = 0
    # 斜晶胞坐标换算可能把正好落在晶面上的点算到整数略下方。
    shifts = -np.floor(scaled + 1e-12).astype(np.int64)
    return tuple(map(tuple, shifts.tolist()))


def primary_cell_offsets(atoms: Atoms, display: PeriodicDisplay) -> tuple[LatticeShift, ...]:
    """基础像所在晶胞。周期整理后的主副本也可能落在晶胞外。"""
    return tuple(_subtract_shifts(base, inside) for base, inside in
                 zip(display.base_image_shifts, _in_cell_shifts(atoms)))


def _base_image_shifts(
    atoms: Atoms,
    edges: tuple[_GraphEdge, ...],
    settings: CellPeriodicSettings,
) -> tuple[
    tuple[LatticeShift, ...],
    tuple[str, ...],
    tuple[PeriodicDisplayDiagnostic, ...],
]:
    atom_count = len(atoms)
    initial = _in_cell_shifts(atoms) if settings.wrap_into_cell else None
    if not settings.unwrap_bonded_groups:
        if initial is not None:
            return initial, ("wrapped_into_cell",) * atom_count, ()
        return (_ZERO_SHIFT,) * atom_count, ("unwrapping_disabled",) * atom_count, ()

    if initial is not None:
        # 在移回后的坐标系中展开分子。只换算拓扑边，原始键偏移仍用于实例匹配。
        edges = tuple(
            edge if initial[edge.i] == initial[edge.j] else replace(
                edge, offset=add_shifts(initial[edge.i], edge.offset, negate_shift(initial[edge.j]))
            )
            for edge in edges
        )
    adjacency = _build_adjacency(atom_count, edges)
    shifts: dict[int, LatticeShift] = {}
    reasons: dict[int, str] = {}
    diagnostics = []
    atomic_numbers = np.asarray(atoms.numbers)
    for component in _connected_components(adjacency):
        if not _has_periodic_edge(component, adjacency):
            # Without a nonzero-offset edge every root yields zero shifts, so
            # the graph center is irrelevant (result identical to the exact path).
            shifts.update(dict.fromkeys(component, _ZERO_SHIFT))
            reasons.update(dict.fromkeys(component, "finite_component"))
            continue
        periodic = _periodic_component_shifts(component, edges, adjacency)
        if periodic is None:
            root = _graph_center(component, atomic_numbers, adjacency)
            component_shifts, contradiction = _propagate_shifts(root, adjacency)
            if contradiction:  # 二边连通块残差应已覆盖所有矛盾。
                raise _internal_error("contradiction_classification")
            shifts.update(component_shifts)
            reasons.update(dict.fromkeys(component, "finite_component"))
            continue
        component_shifts, component_reasons, component_diagnostics = periodic
        shifts.update(component_shifts)
        reasons.update(component_reasons)
        diagnostics.extend(component_diagnostics)

    if initial is not None:
        for index, shift in enumerate(initial):
            shifts[index] = add_shifts(shift, shifts[index])
    return (
        tuple(shifts[index] for index in range(atom_count)),
        tuple(reasons[index] for index in range(atom_count)),
        tuple(diagnostics),
    )


def _canonical_source_edge(edge: ResolvedBond) -> tuple[int, int, LatticeShift]:
    forward = (edge.i, edge.j, edge.offset)
    reverse = (edge.j, edge.i, negate_shift(edge.offset))
    return min(forward, reverse)


def _replica_translations(settings: CellPeriodicSettings) -> tuple[LatticeShift, ...]:
    return tuple(
        product(
            range(settings.a.start, settings.a.end),
            range(settings.b.start, settings.b.end),
            range(settings.c.start, settings.c.end),
        )
    )


def _atom_instance(atoms, cell, base_shifts, index, replica) -> AtomDisplayInstance:
    shift = add_shifts(base_shifts[index], replica)
    return AtomDisplayInstance(
        source_atom_index=index,
        replica_translation=replica,
        image_shift=shift,
        position=atoms.positions[index] + np.dot(shift, cell),
        instance_id=f"atom_{index:04d}__image_{shift_token(shift)}",
    )


def _bond_instance(
    bond: ResolvedBond, atom_i: AtomDisplayInstance, atom_j: AtomDisplayInstance,
) -> BondDisplayInstance:
    source_i, source_j, source_offset = _canonical_source_edge(bond)
    first, second = sorted((
        (atom_i.source_atom_index, atom_i.image_shift),
        (atom_j.source_atom_index, atom_j.image_shift),
    ))
    return BondDisplayInstance(
        source_bond=bond,
        atom_i_key=(bond.i, atom_i.replica_translation),
        atom_j_key=(bond.j, atom_j.replica_translation),
        bond_instance_id=(
            f"{bond.bond_id}__source_{source_i}_{source_j}"
            f"_offset_{shift_token(source_offset)}"
            f"__display_{first[0]}_{shift_token(first[1])}"
            f"__{second[0]}_{shift_token(second[1])}"
        ),
    )


def exclude_hidden_instances(
    display: PeriodicDisplay, hidden: frozenset[AtomInstanceKey],
) -> PeriodicDisplay:
    """只裁掉指定显示实例和相连的键，保留缓存的拓扑和基础像。"""
    if not hidden:
        return display
    by_key = {key: atom for key, atom in display.atom_by_key.items() if key not in hidden}
    return replace(
        display,
        atom_instances=tuple(by_key.values()),
        bond_instances=tuple(b for b in display.bond_instances
                             if b.atom_i_key not in hidden and b.atom_j_key not in hidden),
        atom_by_key=MappingProxyType(by_key),
    )


def complete_forced_bonds(
    atoms: Atoms,
    display: PeriodicDisplay,
    visible: Sequence[ResolvedBond],
    overrides: Sequence[AtomBondOverride],
    hidden: frozenset[int],
    hidden_instances: frozenset[AtomInstanceKey] = frozenset(),
) -> PeriodicDisplay:
    """只给完全缺失的强制显示键补一个端点，不改周期拓扑或已请求的晶胞。"""
    anchors = {(o.atom_index, o.pair) for o in overrides if o.visibility is OverrideVisibility.SHOW}
    if not anchors:
        return display
    present = {item.source_bond.bond_id for item in display.bond_instances}
    missing = [
        b for b in visible if b.visibility_source == "atom_show" and b.bond_id not in present
        and b.i not in hidden and b.j not in hidden
    ]
    if not missing:
        return display

    # Prefer the original cell, or the nearest requested replica if it is outside the range.
    replica = min(display.replica_translations, key=lambda t: sum(x*x for x in t))
    by_key = dict(display.atom_by_key)
    extra_atoms = []
    extra_bonds = []
    omitted = 0
    cell = np.asarray(atoms.cell, dtype=float)
    shifts = display.base_image_shifts
    for bond in missing:
        # Keep the endpoint with the saved override in place even after deselection.
        anchor_i = (bond.i, bond.pair) in anchors
        anchor, other = (bond.i, bond.j) if anchor_i else (bond.j, bond.i)
        offset = bond.offset if anchor_i else negate_shift(bond.offset)
        fixed = by_key[anchor, replica]
        target = _subtract_shifts(add_shifts(fixed.image_shift, offset), shifts[other])
        if (anchor, replica) in hidden_instances or (other, target) in hidden_instances:
            continue
        image = by_key.get((other, target))
        if image is None:
            if len(by_key) >= MAX_PERIODIC_ATOM_INSTANCES:
                omitted += 1
                continue
            image = _atom_instance(atoms, cell, shifts, other, target)
            by_key[other, target] = image
            extra_atoms.append(image)
        atom_i, atom_j = (fixed, image) if anchor_i else (image, fixed)
        extra_bonds.append(_bond_instance(bond, atom_i, atom_j))
    return replace(
        display,
        atom_instances=display.atom_instances + tuple(extra_atoms),
        bond_instances=display.bond_instances + tuple(extra_bonds),
        atom_by_key=MappingProxyType(by_key),
        extra_image_count=len(extra_atoms),
        omitted_forced_bonds=omitted,
    )


def build_periodic_display(
    atoms: Atoms,
    matched_bonds: Iterable[ResolvedBond],
    settings: CellPeriodicSettings,
    *,
    topology_bonds: Iterable[ResolvedBond] | None = None,
) -> PeriodicDisplay:
    """由拓扑边确定展开，由全部匹配键构建显示实例。"""
    normalized = normalize_periodic_settings(atoms, settings)
    display_edges = _validate_graph_edges(len(atoms), matched_bonds)
    topology_edges = (
        display_edges
        if topology_bonds is None or topology_bonds is matched_bonds
        else _validate_graph_edges(len(atoms), topology_bonds)
    )
    base_shifts, base_reasons, diagnostics = _base_image_shifts(
        atoms,
        topology_edges,
        normalized,
    )
    degenerate_axes = tuple(
        axis
        for axis, is_degenerate in zip(_PERIODIC_AXES, degenerate_pbc_axes(atoms))
        if is_degenerate
    )
    if degenerate_axes:
        diagnostics = (
            PeriodicDisplayDiagnostic("degenerate_cell_axis", (), (), (), degenerate_axes),
            *diagnostics,
        )
    translations = _replica_translations(normalized)
    cell = np.asarray(atoms.cell, dtype=float)

    atom_instances = []
    atom_by_key: dict[AtomInstanceKey, AtomDisplayInstance] = {}
    for replica_translation in translations:
        for source_atom_index in range(len(atoms)):
            instance = _atom_instance(atoms, cell, base_shifts, source_atom_index, replica_translation)
            key = (source_atom_index, replica_translation)
            atom_instances.append(instance)
            atom_by_key[key] = instance

    translation_set = frozenset(translations)
    seen_bonds: set[
        tuple[str, tuple[AtomInstanceKey, AtomInstanceKey]]
    ] = set()
    bond_instances = []
    for edge in display_edges:
        bond = edge.bond
        for replica_translation in translations:
            j_replica = add_shifts(
                replica_translation,
                base_shifts[edge.i],
                edge.offset,
                negate_shift(base_shifts[edge.j]),
            )
            if j_replica not in translation_set:
                continue
            atom_i_key = (edge.i, replica_translation)
            atom_j_key = (edge.j, j_replica)
            canonical_endpoints = tuple(sorted((atom_i_key, atom_j_key)))
            dedupe_key = (bond.bond_id, canonical_endpoints)
            if dedupe_key in seen_bonds:
                continue
            seen_bonds.add(dedupe_key)
            bond_instances.append(_bond_instance(bond, atom_by_key[atom_i_key], atom_by_key[atom_j_key]))

    return PeriodicDisplay(
        base_image_shifts=base_shifts,
        base_shift_reasons=base_reasons,
        replica_translations=translations,
        atom_instances=tuple(atom_instances),
        bond_instances=tuple(bond_instances),
        diagnostics=diagnostics,
        atom_by_key=MappingProxyType(atom_by_key),
    )


def periodic_diagnostic_notice(
    diagnostics: Sequence[PeriodicDisplayDiagnostic],
    i18n: I18n,
) -> str | None:
    """把周期诊断代码转换为可本地化的提示；界面层直接展示返回值。"""
    notices = []
    degenerate = sorted(
        {
            axis
            for item in diagnostics
            if item.code == "degenerate_cell_axis"
            for axis in item.details
        }
    )
    if degenerate:
        notices.append(i18n.text("periodic.degenerate_axis", axes=", ".join(degenerate)))
    detached = [item for item in diagnostics if item.code == "multiple_periodic_blocks"]
    if detached:
        notices.append(
            i18n.text(
                "periodic.multiple_periodic_blocks",
                blocks=len(detached),
                atoms=len({atom for item in detached for atom in item.atom_indices}),
            )
        )
    conflicts = [
        item for item in diagnostics
        if item.code not in {"degenerate_cell_axis", "multiple_periodic_blocks"}
    ]
    if conflicts:
        pair_text = i18n.text("common.list_separator").join(
            f"{element_a}–{element_b}"
            for element_a, element_b in sorted({
                normalize_element_pair(*pair)
                for item in conflicts
                for pair in item.conflicting_element_pairs
            })
        )
        pair_clause = (
            i18n.text("periodic.diagnostic_pairs", pairs=pair_text) if pair_text else ""
        )
        notices.append(
            i18n.text(
                "periodic.diagnostic",
                conflicts=len(conflicts),
                atoms=len({atom for item in conflicts for atom in item.atom_indices}),
                pair_clause=pair_clause,
            )
        )
    return "\n".join(notices) if notices else None
