"""VESTA 风格的元素对成键规则与具体原子可见性例外。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import combinations_with_replacement
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, Sequence, Tuple

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.neighborlist import neighbor_list
from matplotlib.colors import is_color_like
from .i18n import LocalizedError

if TYPE_CHECKING:
    from .state import RenderConfig


# 原子轮廓与化学键共用的默认描边色。
DEFAULT_STROKE_COLOR = "#231815"

ElementPair = Tuple[str, str]
DEFAULT_PAIR_DISTANCE_MULTIPLIERS: Mapping[ElementPair, float] = MappingProxyType(
    {("H", "O"): 1.20}
)
# 标记为周期但晶胞矢量长度不超过该值（Å）的轴没有可用的周期像。
DEGENERATE_CELL_LENGTH_ANGSTROM = 1.0e-8


class BondRuleError(LocalizedError):
    """化学键规则无效。"""

    def __init__(
        self,
        technical_message: str,
        *,
        message_key: str = "bonds.invalid_setting",
        message_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            technical_message,
            message_key=message_key,
            message_params=message_params,
        )


class OverrideVisibility(str, Enum):
    """具体原子对某类键的可见性覆盖。"""

    INHERIT = "inherit"
    SHOW = "show"
    HIDE = "hide"


def _validate_element(symbol: str) -> str:
    if not isinstance(symbol, str) or symbol not in atomic_numbers:
        raise BondRuleError(
            f"非法元素符号：{symbol!r}",
            message_key="bonds.invalid_element",
            message_params={"symbol": repr(symbol)},
        )
    return symbol


def finite_number(
    value: object,
    label: str,
    field: str,
    *,
    error: type[LocalizedError] = BondRuleError,
    prefix: str = "bonds",
) -> float:
    """要求数值类型且有限，错误键为 ``<prefix>.value_numeric`` / ``value_finite``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise error(
            f"{label}必须是数值",
            message_key=f"{prefix}.value_numeric",
            message_params={"field": field, "value": repr(value)},
        )
    result = float(value)
    if not math.isfinite(result):
        raise error(
            f"{label}必须是有限数值",
            message_key=f"{prefix}.value_finite",
            message_params={"field": field, "value": repr(value)},
        )
    return result


def degenerate_pbc_axes(atoms: Atoms) -> tuple[bool, bool, bool]:
    """标记为周期但晶胞矢量长度约为 0 的轴。"""
    lengths = np.asarray(atoms.cell.lengths(), dtype=float)
    return tuple(
        bool(atoms.pbc[index]) and lengths[index] <= DEGENERATE_CELL_LENGTH_ANGSTROM
        for index in range(3)
    )


def periodic_neighbor_source(atoms: Atoms) -> Atoms:
    """返回供 ``neighbor_list`` 使用的构型，零长度周期轴按非周期处理。

    原构型保持不变；仅在存在这类轴时返回屏蔽了对应 pbc 标志的副本，
    避免零长度晶胞产生距离为 0 的虚假自镜像键。
    """
    degenerate = degenerate_pbc_axes(atoms)
    if not any(degenerate):
        return atoms
    masked = atoms.copy()
    masked.pbc = [bool(atoms.pbc[index]) and not degenerate[index] for index in range(3)]
    return masked


def normalize_element_pair(element_a: str, element_b: str) -> ElementPair:
    """把元素对规范化为与输入端点顺序无关的稳定元组。"""
    a = _validate_element(element_a)
    b = _validate_element(element_b)
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def _duplicates(items: Sequence) -> list:
    seen: set = set()
    repeated: set = set()
    for item in items:
        if item in seen:
            repeated.add(item)
        seen.add(item)
    return sorted(repeated)


def _join_pairs(pairs) -> str:
    return ", ".join(f"{element_a}–{element_b}" for element_a, element_b in pairs)


def default_pair_max_distance(
    element_a: str,
    element_b: str,
    *,
    bond_cutoff: float = 1.0,
    pair_distance_multipliers: Mapping[ElementPair, float] | None = None,
) -> float:
    """返回元素对的默认最大距离，单位为 Å。"""
    pair = normalize_element_pair(element_a, element_b)
    multipliers = pair_distance_multipliers or DEFAULT_PAIR_DISTANCE_MULTIPLIERS
    multiplier = multipliers.get(pair, 1.0)
    return float(
        (
            covalent_radii[atomic_numbers[pair[0]]]
            + covalent_radii[atomic_numbers[pair[1]]]
        )
        * bond_cutoff
        * multiplier
    )


@dataclass(frozen=True)
class BondPairRule:
    """一种元素对的闭区间距离规则，单位为 Å。"""

    element_a: str
    element_b: str
    min_distance: float
    max_distance: float
    enabled: bool = True
    participates_in_periodic_unwrap: bool = True

    def __post_init__(self) -> None:
        pair = normalize_element_pair(self.element_a, self.element_b)
        minimum = finite_number(self.min_distance, "最小距离", "minimum distance")
        maximum = finite_number(self.max_distance, "最大距离", "maximum distance")
        if minimum < 0:
            raise BondRuleError(
                "最小距离不能小于 0 Å",
                message_key="bonds.minimum_nonnegative",
                message_params={"value": minimum},
            )
        if maximum < minimum:
            raise BondRuleError(
                f"最大距离不能小于最小距离；收到 minimum={minimum!r}, "
                f"maximum={maximum!r}",
                message_key="bonds.range_invalid",
                message_params={"minimum": minimum, "maximum": maximum},
            )
        if not isinstance(self.enabled, bool):
            raise BondRuleError(
                "元素对显示开关必须是布尔值",
                message_key="bonds.pair_enabled_boolean",
                message_params={"pair": f"{pair[0]}–{pair[1]}", "value": repr(self.enabled)},
            )
        if not isinstance(self.participates_in_periodic_unwrap, bool):
            raise BondRuleError(
                "元素对周期整理开关必须是布尔值",
                message_key="bonds.pair_unwrap_boolean",
                message_params={
                    "pair": f"{pair[0]}–{pair[1]}",
                    "value": repr(self.participates_in_periodic_unwrap),
                },
            )
        object.__setattr__(self, "element_a", pair[0])
        object.__setattr__(self, "element_b", pair[1])
        object.__setattr__(self, "min_distance", minimum)
        object.__setattr__(self, "max_distance", maximum)

    @property
    def pair(self) -> ElementPair:
        return normalize_element_pair(self.element_a, self.element_b)


@dataclass(frozen=True)
class AtomBondOverride:
    """某个具体原子对一种元素对规则的可见性覆盖。"""

    atom_index: int
    atom_symbol: str
    element_a: str
    element_b: str
    visibility: OverrideVisibility = OverrideVisibility.INHERIT

    def __post_init__(self) -> None:
        if isinstance(self.atom_index, bool) or not isinstance(self.atom_index, int):
            raise BondRuleError(
                "具体原子索引必须是整数",
                message_key="bonds.override_index_integer",
                message_params={"value": repr(self.atom_index)},
            )
        if self.atom_index < 0:
            raise BondRuleError(
                "具体原子索引不能小于 0",
                message_key="bonds.override_index_nonnegative",
                message_params={"value": self.atom_index},
            )
        _validate_element(self.atom_symbol)
        pair = normalize_element_pair(self.element_a, self.element_b)
        try:
            visibility = OverrideVisibility(self.visibility)
        except ValueError as exc:
            raise BondRuleError(
                f"非法原子例外状态：{self.visibility!r}",
                message_key="bonds.override_visibility",
                message_params={"value": repr(self.visibility)},
            ) from exc
        object.__setattr__(self, "element_a", pair[0])
        object.__setattr__(self, "element_b", pair[1])
        object.__setattr__(self, "visibility", visibility)

    @property
    def pair(self) -> ElementPair:
        return normalize_element_pair(self.element_a, self.element_b)


@dataclass(frozen=True)
class BondStyle:
    """所有化学键共用的显示样式。"""

    width_ratio: float = 0.45
    stroke_width: float = 0.25
    stroke_color: str = DEFAULT_STROKE_COLOR

    def __post_init__(self) -> None:
        width = finite_number(self.width_ratio, "键宽比例", "bond width ratio")
        stroke = finite_number(self.stroke_width, "键描边粗细", "bond outline width")
        if width <= 0:
            raise BondRuleError(
                "键宽比例必须大于 0",
                message_key="bonds.width_positive",
                message_params={"value": width},
            )
        if stroke < 0:
            raise BondRuleError(
                "键描边粗细不能小于 0",
                message_key="bonds.stroke_nonnegative",
                message_params={"value": stroke},
            )
        if not isinstance(self.stroke_color, str) or not is_color_like(self.stroke_color):
            raise BondRuleError(
                f"非法键描边颜色：{self.stroke_color!r}",
                message_key="bonds.invalid_stroke_color",
                message_params={"value": repr(self.stroke_color)},
            )
        object.__setattr__(self, "width_ratio", width)
        object.__setattr__(self, "stroke_width", stroke)


@dataclass(frozen=True)
class BondStrokeStyle:
    """可持久化的化学键描边样式；键体宽度由尺寸档案独立保存。"""

    stroke_width: float = 0.25
    stroke_color: str = DEFAULT_STROKE_COLOR

    def __post_init__(self) -> None:
        stroke = finite_number(self.stroke_width, "键描边粗细", "bond outline width")
        if stroke < 0:
            raise BondRuleError(
                "键描边粗细不能小于 0",
                message_key="bonds.stroke_nonnegative",
                message_params={"value": stroke},
            )
        if not isinstance(self.stroke_color, str) or not is_color_like(self.stroke_color):
            raise BondRuleError(
                f"非法键描边颜色：{self.stroke_color!r}",
                message_key="bonds.invalid_stroke_color",
                message_params={"value": repr(self.stroke_color)},
            )
        object.__setattr__(self, "stroke_width", stroke)


@dataclass(frozen=True)
class BondSettings:
    """已应用的化学键规则与统一样式。"""

    draw_bonds: bool = True
    pair_rules: Sequence[BondPairRule] = ()
    atom_overrides: Sequence[AtomBondOverride] = ()
    style: BondStyle = field(default_factory=BondStyle)

    def __post_init__(self) -> None:
        if not isinstance(self.draw_bonds, bool):
            raise BondRuleError(
                "化学键总开关必须是布尔值",
                message_key="bonds.draw_boolean",
                message_params={"value": repr(self.draw_bonds)},
            )
        rules = tuple(self.pair_rules)
        overrides = tuple(self.atom_overrides)
        rule_pairs = [rule.pair for rule in rules]
        duplicate_pairs = _duplicates(rule_pairs)
        if duplicate_pairs:
            raise BondRuleError(
                f"元素对规则重复：{duplicate_pairs}",
                message_key="bonds.duplicate_pair",
                message_params={"pairs": _join_pairs(duplicate_pairs)},
            )
        override_keys = [(item.atom_index, item.pair) for item in overrides]
        duplicate_overrides = _duplicates(override_keys)
        if duplicate_overrides:
            raise BondRuleError(
                f"具体原子例外规则重复：{duplicate_overrides}",
                message_key="bonds.duplicate_override",
                message_params={
                    "overrides": ", ".join(
                        f"#{index + 1} {element_a}–{element_b}"
                        for index, (element_a, element_b) in duplicate_overrides
                    )
                },
            )
        missing_pairs = sorted({item.pair for item in overrides} - set(rule_pairs))
        if missing_pairs:
            raise BondRuleError(
                f"具体原子例外缺少对应元素对规则：{missing_pairs}",
                message_key="bonds.override_missing_pair",
                message_params={"pairs": _join_pairs(missing_pairs)},
            )
        object.__setattr__(self, "pair_rules", rules)
        object.__setattr__(self, "atom_overrides", overrides)


@dataclass(frozen=True)
class ResolvedBond:
    """元素对距离匹配完成后的稳定键记录。"""

    i: int
    j: int
    offset: Tuple[int, int, int]
    distance: float
    pair: ElementPair
    bond_id: str
    visible: bool
    visibility_source: str


@dataclass(frozen=True)
class BondResolution:
    """距离匹配结果和最终可见子集。"""

    matched: Tuple[ResolvedBond, ...]
    visible: Tuple[ResolvedBond, ...]
    match_counts: Mapping[ElementPair, int]


def validate_bond_settings(
    atoms: Atoms,
    settings: BondSettings,
    symbols: Sequence[str] | None = None,
) -> None:
    """校验具体原子例外与当前构型一致；``symbols`` 可复用已取得的元素列表。"""
    symbols = atoms.get_chemical_symbols() if symbols is None else symbols
    for override in settings.atom_overrides:
        if override.atom_index >= len(atoms):
            raise BondRuleError(
                f"具体原子索引越界：{override.atom_index}，当前共 {len(atoms)} 个原子",
                message_key="bonds.override_index_out_of_range",
                message_params={"index": override.atom_index + 1, "count": len(atoms)},
            )
        actual = symbols[override.atom_index]
        if actual != override.atom_symbol:
            raise BondRuleError(
                f"具体原子元素不一致：索引 {override.atom_index} "
                f"应为 {actual}，规则中为 {override.atom_symbol}",
                message_key="bonds.override_element_mismatch",
                message_params={
                    "index": override.atom_index + 1,
                    "actual": actual,
                    "expected": override.atom_symbol,
                },
            )
        if actual not in override.pair:
            raise BondRuleError(
                f"具体原子 {actual} 不属于元素对 {override.pair[0]}–{override.pair[1]}",
                message_key="bonds.override_element_not_in_pair",
                message_params={
                    "index": override.atom_index + 1,
                    "element": actual,
                    "pair": _join_pairs([override.pair]),
                },
            )


def initialize_bond_settings(
    atoms: Atoms,
    config: RenderConfig,
    *,
    long_distance_threshold_angstrom: float = 2.0,
) -> BondSettings:
    """按元素对默认阈值，仅为当前实际匹配的类型建立规则。"""
    threshold = finite_number(
        long_distance_threshold_angstrom,
        "长距离键默认阈值",
        "long-distance bond threshold",
    )
    if threshold <= 0:
        raise BondRuleError(
            "长距离键默认阈值必须大于 0 Å",
            message_key="bonds.threshold_positive",
            message_params={"value": threshold},
        )
    allowed = config.get_effective_allowed_pairs()
    symbols = atoms.get_chemical_symbols()
    present = set(symbols)
    candidate_pairs = (
        {
            normalize_element_pair(element_a, element_b)
            for element_a, element_b in allowed
            if element_a in present and element_b in present
        }
        if allowed is not None
        else set(combinations_with_replacement(sorted(present), 2))
    )
    candidate_rules = tuple(
        BondPairRule(
            element_a,
            element_b,
            min_distance=0.0,
            max_distance=default_pair_max_distance(
                element_a,
                element_b,
                bond_cutoff=config.bond_cutoff,
            ),
            enabled=True,
            participates_in_periodic_unwrap=True,
        )
        for element_a, element_b in sorted(candidate_pairs)
    )
    candidate_settings = BondSettings(pair_rules=candidate_rules)
    resolution = resolve_bonds(atoms, candidate_settings)
    minimum_by_pair: dict[ElementPair, float] = {}
    for bond in resolution.matched:
        minimum_by_pair[bond.pair] = min(
            bond.distance,
            minimum_by_pair.get(bond.pair, bond.distance),
        )
    rules = tuple(
        replace(
            rule,
            enabled=minimum_by_pair[rule.pair] <= threshold,
            participates_in_periodic_unwrap=minimum_by_pair[rule.pair] <= threshold,
        )
        for rule in candidate_rules
        if rule.pair in minimum_by_pair
    )
    return BondSettings(
        draw_bonds=True,
        pair_rules=rules,
        style=BondStyle(
            width_ratio=config.bond_width_ratio,
            stroke_width=config.bond_stroke_width,
            stroke_color=config.effective_bond_stroke_color,
        ),
    )


def _canonical_candidate(
    i: int,
    j: int,
    offset: Sequence[int],
) -> tuple[int, int, Tuple[int, int, int]] | None:
    shift = tuple(int(value) for value in offset)
    if i == j:
        if shift == (0, 0, 0):
            return None
        inverse = tuple(-value for value in shift)
        return i, j, min(shift, inverse)
    if i < j:
        return i, j, shift
    return j, i, tuple(-value for value in shift)


def _offset_suffix(offset: Tuple[int, int, int]) -> str:
    if offset == (0, 0, 0):
        return ""
    tokens = [f"m{abs(value)}" if value < 0 else f"p{value}" for value in offset]
    return "_offset_" + "_".join(tokens)


def resolve_bonds(atoms: Atoms, settings: BondSettings) -> BondResolution:
    """按元素对距离与具体原子例外解析当前构型中的化学键。"""
    symbols = atoms.get_chemical_symbols()
    validate_bond_settings(atoms, settings, symbols)
    rules_by_pair = {rule.pair: rule for rule in settings.pair_rules}
    if len(atoms) == 0 or not rules_by_pair:
        return BondResolution((), (), MappingProxyType({}))

    maximum = max(rule.max_distance for rule in settings.pair_rules)
    if maximum <= 0:
        return BondResolution((), (), MappingProxyType({}))

    cutoff = float(np.nextafter(maximum, math.inf))
    first, second, distances, offsets = neighbor_list(
        "ijdS",
        periodic_neighbor_source(atoms),
        cutoff=cutoff,
        self_interaction=False,
    )
    overrides = {
        (override.atom_index, override.pair): override.visibility
        for override in settings.atom_overrides
        if override.visibility is not OverrideVisibility.INHERIT
    }

    candidates: dict[tuple[int, int, Tuple[int, int, int]], float] = {}
    for raw_i, raw_j, raw_distance, raw_offset in zip(
        first, second, distances, offsets
    ):
        canonical = _canonical_candidate(int(raw_i), int(raw_j), raw_offset)
        if canonical is None:
            continue
        previous = candidates.get(canonical)
        distance = float(raw_distance)
        if previous is None or distance < previous:
            candidates[canonical] = distance

    pending = []
    counts: dict[ElementPair, int] = {}
    for (i, j, offset), distance in sorted(candidates.items()):
        pair = normalize_element_pair(symbols[i], symbols[j])
        rule = rules_by_pair.get(pair)
        if rule is None:
            continue
        if not (rule.min_distance <= distance <= rule.max_distance):
            continue

        endpoint_states = (
            overrides.get((i, pair), OverrideVisibility.INHERIT),
            overrides.get((j, pair), OverrideVisibility.INHERIT),
        )
        if OverrideVisibility.HIDE in endpoint_states:
            visible = False
            source = "atom_hide"
        elif OverrideVisibility.SHOW in endpoint_states:
            visible = True
            source = "atom_show"
        else:
            visible = rule.enabled
            source = "pair_enabled" if rule.enabled else "pair_disabled"
        if not settings.draw_bonds:
            visible = False
            source = "global_hidden"

        counts[pair] = counts.get(pair, 0) + 1
        pending.append((i, j, offset, distance, pair, visible, source))

    resolved = []
    for ordinal, (i, j, offset, distance, pair, visible, source) in enumerate(
        pending, start=1
    ):
        base_id = f"bond_{ordinal:04d}_{symbols[i]}{i + 1}_{symbols[j]}{j + 1}"
        resolved.append(
            ResolvedBond(
                i=i,
                j=j,
                offset=offset,
                distance=distance,
                pair=pair,
                bond_id=base_id + _offset_suffix(offset),
                visible=visible,
                visibility_source=source,
            )
        )

    matched = tuple(resolved)
    visible = tuple(bond for bond in matched if bond.visible)
    return BondResolution(matched, visible, MappingProxyType(dict(counts)))


def reapply_bond_visibility(
    resolution: BondResolution,
    settings: BondSettings,
) -> BondResolution:
    """在不重新匹配邻居的前提下，按最终规则更新键显示状态。"""
    rules_by_pair = {rule.pair: rule for rule in settings.pair_rules}
    overrides = {
        (item.atom_index, item.pair): item.visibility
        for item in settings.atom_overrides
        if item.visibility is not OverrideVisibility.INHERIT
    }
    matched = []
    for bond in resolution.matched:
        endpoint_states = (
            overrides.get((bond.i, bond.pair), OverrideVisibility.INHERIT),
            overrides.get((bond.j, bond.pair), OverrideVisibility.INHERIT),
        )
        if OverrideVisibility.HIDE in endpoint_states:
            visible, source = False, "atom_hide"
        elif OverrideVisibility.SHOW in endpoint_states:
            visible, source = True, "atom_show"
        else:
            visible = rules_by_pair[bond.pair].enabled
            source = "pair_enabled" if visible else "pair_disabled"
        if not settings.draw_bonds:
            visible, source = False, "global_hidden"
        matched.append(replace(bond, visible=visible, visibility_source=source))
    matched_tuple = tuple(matched)
    return BondResolution(
        matched_tuple,
        tuple(bond for bond in matched_tuple if bond.visible),
        resolution.match_counts,
    )
