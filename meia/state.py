"""已应用可视化状态与 2D/3D/导出共用的统一渲染上下文。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations_with_replacement
import math
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Dict, Iterable, Mapping, Optional

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from matplotlib.colors import is_color_like, to_hex

from .bond_rules import (
    DEFAULT_STROKE_COLOR,
    AtomBondOverride,
    BondPairRule,
    BondResolution,
    BondSettings,
    BondStyle,
    OverrideVisibility,
    ResolvedBond,
    default_pair_max_distance,
    normalize_element_pair,
    reapply_bond_visibility,
    resolve_bonds,
)
from .i18n import LocalizedError
from .interface_surface import InterfaceSurface, SurfaceSettings
from .periodic_display import (
    AtomInstanceKey,
    CellPeriodicSettings,
    PeriodicDisplay,
    lattice_axis_vectors,
    normalize_periodic_settings,
)
from .style import (
    RECOMMENDED_COLORS,
    AtomCellSettings,
    AtomColorOverride,
    AtomColorStrength,
    AtomHydrogenBondOverride,
    AtomSelectionSettings,
    BondModuleSettings,
    ExportSettings,
    HiddenAtom,
    PairRuleDefaults,
    PortableStyle,
    SizeProfileSettings,
    ViewSettings,
    apply_color_strength,
    illustrated_color,
    normalize_color_strength,
    validate_atom_selection_settings,
)
from .view_state import CameraState, Viewport

if TYPE_CHECKING:
    from .hydrogen_bonds import DisplayHydrogenBond

# 渲染参数
@dataclass
class RenderConfig:
    """由已应用状态解析出的渲染参数，供投影、2D/3D 图与导出共用。"""

    # ── 原子渲染 ──────────────────────────────────────────────
    radius_scale: float = 0.6
    """兼容半径倍率；仅在未提供已解析元素半径映射时使用。"""
    outline_width: float = 0.5
    """原子轮廓粗细"""

    # ── 化学键渲染 ────────────────────────────────────────────
    bond_width_ratio: float = 0.45
    """键宽 / 平均原子显示半径"""

    ellipse_ry_ratio: float = 0.30
    """穹顶深度 = bond_width * ratio（沿键方向的短轴）"""

    # ── 描边 ──────────────────────────────────────────────────
    stroke_color: str = DEFAULT_STROKE_COLOR
    bond_stroke_color: Optional[str] = None
    """化学键专用描边颜色；为 None 时沿用原子轮廓颜色。"""
    bond_stroke_width: float = 0.25
    """化学键椭圆帽与平行线共用的描边线宽"""

    # ── 导出 ──────────────────────────────────────────────────
    transparent: bool = True
    dpi: int = 600

    # ── 视角 ──────────────────────────────────────────────────
    rotation: str = "-90x"

    rotation_matrix: Optional["np.ndarray"] = None
    """直接旋转矩阵；设置后覆盖 rotation 字符串（用于 Plotly 相机视角转换）"""
    show_unit_cell: int = 2

    # ── 颜色 ──────────────────────────────────────────────────
    custom_colors: Optional[Dict[str, str]] = field(default=None)

    scale: float = 1.0
    maxwidth: float = 500

    atom_color_strengths: Mapping[int, float] = field(default_factory=dict)
    atom_color_overrides: Mapping[int, str] = field(default_factory=dict)
    # 新增字段只追加到末尾，保持旧位置参数的含义不变。
    resolved_element_radii_angstrom: Optional[Mapping[str, float]] = None
    atom_default_color_strength: float = 1.0
    element_colors_3d: Mapping[str, str] = field(default_factory=dict)
    brightness_3d: float = 0.97
    depth_fade: float = 0.93
    show_legend: bool = True
    viewport: Viewport | None = None
    fade_exempt_indices: frozenset[int] = frozenset()
    selected_atom_indices: frozenset[int] = frozenset()
    selected_replicas: tuple[AtomInstanceKey, ...] = ()

    def selection_keys(self, indices=None) -> set[AtomInstanceKey]:
        sources = self.selected_atom_indices if indices is None else set(indices)
        keys = {k for k in self.selected_replicas if k[0] in sources}
        explicit = {i for i, _ in keys}
        return keys.union((i, (0, 0, 0)) for i in sources if i not in explicit)

    def protects_color(self, index: int, strength: float) -> bool:
        return bool(strength < 1 or index in self.atom_color_overrides or index in self.fade_exempt_indices)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "atom_default_color_strength",
            normalize_color_strength(self.atom_default_color_strength),
        )
        if self.resolved_element_radii_angstrom is not None:
            if not isinstance(self.resolved_element_radii_angstrom, Mapping):
                raise TypeError("已解析元素半径必须是映射")
            normalized: dict[str, float] = {}
            for symbol, radius in self.resolved_element_radii_angstrom.items():
                if symbol not in atomic_numbers or symbol == "X":
                    raise ValueError(f"resolved element radii invalid symbol: {symbol!r}")
                if (
                    isinstance(radius, bool)
                    or not isinstance(radius, (int, float, np.number))
                    or not math.isfinite(radius)
                    or radius <= 0
                ):
                    raise ValueError(f"resolved element radius for {symbol} must be > 0 and finite")
                normalized[symbol] = float(radius)
            object.__setattr__(
                self,
                "resolved_element_radii_angstrom",
                MappingProxyType(normalized),
            )

    @property
    def effective_bond_stroke_color(self):
        return self.bond_stroke_color or self.stroke_color

    def element_legend(self, symbols, *, three_d=False):
        """One entry per visible element. Selection edits never redefine its key."""
        elements = sorted(set(symbols), key=atomic_numbers.__getitem__)
        colors = self.custom_colors or RECOMMENDED_COLORS
        entries = []
        for symbol, radius in zip(elements, self.get_atom_radii(elements)):
            if three_d:
                color = self.element_colors_3d.get(symbol, illustrated_color(symbol))
            elif symbol in colors:
                color = colors[symbol]
            else:
                z = atomic_numbers[symbol]
                color = to_hex(jmol_colors[z]) if z < len(jmol_colors) else "#999999"
            entries.append(dict(symbol=symbol, radius=float(radius), color=color))
        return entries

    def get_atom_colors(self, symbols) -> list:
        colors = self.custom_colors or RECOMMENDED_COLORS
        result = []
        strengths = self.get_atom_color_strengths(len(symbols))
        specific_colors = self.get_atom_color_overrides(len(symbols))
        for index, sym in enumerate(symbols):
            if index in specific_colors:
                base = specific_colors[index]
            elif sym in colors:
                base = colors[sym]
            else:
                z = atomic_numbers[sym]
                base = to_hex(jmol_colors[z]) if z < len(jmol_colors) else "#999999"
            result.append(apply_color_strength(base, strengths[index]))
        return result

    def get_atom_radii(self, symbols) -> np.ndarray:
        """返回最终原子显示半径；显式解析映射优先于兼容半径倍率。"""
        symbol_tuple = tuple(symbols)
        if not symbol_tuple:
            return np.empty(0, dtype=float)
        if self.resolved_element_radii_angstrom is None:
            numbers = np.asarray(
                [atomic_numbers[symbol] for symbol in symbol_tuple], dtype=int
            )
            return covalent_radii[numbers] * self.radius_scale
        try:
            return np.asarray(
                [float(self.resolved_element_radii_angstrom[symbol]) for symbol in symbol_tuple],
                dtype=float,
            )
        except KeyError as exc:
            raise ValueError(
                f"resolved element radii missing symbol: {exc.args[0]!r}"
            ) from exc

    def get_atom_color_overrides(self, atom_count: int) -> dict[int, str]:
        values: dict[int, str] = {}
        for atom_index, color in self.atom_color_overrides.items():
            if (
                isinstance(atom_index, bool)
                or not isinstance(atom_index, int)
                or not 0 <= atom_index < atom_count
            ):
                raise ValueError(f"具体原子颜色索引越界：{atom_index!r}")
            if not isinstance(color, str) or not is_color_like(color):
                raise ValueError(f"非法具体原子颜色：{color!r}")
            values[atom_index] = to_hex(color).upper()
        return values

    def get_atom_color_strengths(self, atom_count: int) -> np.ndarray:
        values = np.full(
            atom_count,
            self.atom_default_color_strength,
            dtype=float,
        )
        for atom_index, strength in self.atom_color_strengths.items():
            if (
                isinstance(atom_index, bool)
                or not isinstance(atom_index, int)
                or not 0 <= atom_index < atom_count
            ):
                raise ValueError(f"原子色彩强度索引越界：{atom_index!r}")
            values[atom_index] = normalize_color_strength(strength)
        return values

    def get_atom_outline_colors(self, atom_count: int) -> list[str]:
        return [
            apply_color_strength(self.stroke_color, strength)
            for strength in self.get_atom_color_strengths(atom_count)
        ]


# 已应用状态与渲染上下文


@dataclass(frozen=True)
class VisualizationState:
    """可移植风格与具体原子状态的完整已应用状态。"""

    style: PortableStyle = field(default_factory=PortableStyle)
    atom_selection: AtomSelectionSettings = field(
        default_factory=AtomSelectionSettings
    )

    surface: SurfaceSettings = field(default_factory=SurfaceSettings)
    viewport: Viewport | None = None


@dataclass(frozen=True)
class RenderContext:
    """2D、3D 与导出入口共用的唯一渲染参数。"""

    config: RenderConfig
    bond_settings: BondSettings
    bond_resolution: BondResolution
    periodic_topology_bonds: tuple[ResolvedBond, ...]
    periodic_display: PeriodicDisplay
    hydrogen_bonds: tuple[DisplayHydrogenBond, ...]
    hidden_atom_indices: frozenset[int]
    surface_settings: SurfaceSettings = field(default_factory=SurfaceSettings)
    surface: InterfaceSurface | None = None
    # 新增字段只追加到末尾；为 None 表示不绘制晶轴方向指示。
    lattice_axes: np.ndarray | None = None
    """``cell_periodic.show_axes`` 打开且晶胞非零时的晶格矢量 a、b、c（Å，3×3，每行一个）。"""
    water_oxygens: tuple[int, ...] = ()


def lattice_axes_for(atoms: Atoms, cell_periodic: CellPeriodicSettings) -> np.ndarray | None:
    """晶轴指示的数据源：开关关闭或晶胞为零时返回 ``None``，否则返回晶格矢量。"""
    if not cell_periodic.show_axes:
        return None
    return lattice_axis_vectors(atoms)


# 元素对规则合并与上下文解析


def _generated_pair_rule(
    pair: tuple[str, str], defaults: PairRuleDefaults
) -> BondPairRule:
    return BondPairRule(
        pair[0],
        pair[1],
        min_distance=0.0,
        max_distance=default_pair_max_distance(
            pair[0],
            pair[1],
            bond_cutoff=defaults.bond_cutoff,
            pair_distance_multipliers=defaults.multiplier_mapping(),
        ),
        enabled=True,
        participates_in_periodic_unwrap=True,
    )


def _classify_generated_pair_rules(
    candidate_rules: Iterable[BondPairRule],
    resolution: BondResolution,
    defaults: PairRuleDefaults,
) -> tuple[BondPairRule, ...]:
    minimum_by_pair: dict[tuple[str, str], float] = {}
    for bond in resolution.matched:
        minimum_by_pair[bond.pair] = min(
            bond.distance,
            minimum_by_pair.get(bond.pair, bond.distance),
        )
    return tuple(
        replace(
            rule,
            enabled=minimum_by_pair[rule.pair]
            <= defaults.long_distance_threshold_angstrom,
            participates_in_periodic_unwrap=minimum_by_pair[rule.pair]
            <= defaults.long_distance_threshold_angstrom,
        )
        for rule in candidate_rules
        if rule.pair in minimum_by_pair
    )


def merge_pair_rules_for_structure(
    atoms: Atoms,
    bonds: BondModuleSettings,
) -> BondModuleSettings:
    """保留显式规则，并为当前结构中实际匹配的缺失元素对补齐默认规则。"""
    if not isinstance(bonds, BondModuleSettings):
        raise TypeError("化学键模块设置必须是 BondModuleSettings")
    explicit_pairs = {rule.pair for rule in bonds.pair_rules}
    present = sorted(set(atoms.get_chemical_symbols()))
    generated = tuple(
        _generated_pair_rule(pair, bonds.defaults)
        for pair in combinations_with_replacement(present, 2)
        if pair not in explicit_pairs
    )
    resolution = resolve_bonds(atoms, BondSettings(pair_rules=generated))
    additions = _classify_generated_pair_rules(
        generated,
        resolution,
        bonds.defaults,
    )
    return replace(bonds, pair_rules=bonds.pair_rules + additions)


def merge_portable_style_for_structure(
    style: PortableStyle,
    atoms: Atoms,
) -> PortableStyle:
    if not isinstance(style, PortableStyle):
        raise TypeError("通用风格必须是 PortableStyle")
    return replace(style, bonds=merge_pair_rules_for_structure(atoms, style.bonds))


def _ensure_override_pairs(
    bonds: BondModuleSettings,
    overrides: Iterable[AtomBondOverride],
) -> BondModuleSettings:
    existing = {rule.pair for rule in bonds.pair_rules}
    missing = sorted({item.pair for item in overrides} - existing)
    if not missing:
        return bonds
    additions = tuple(_generated_pair_rule(pair, bonds.defaults) for pair in missing)
    return replace(bonds, pair_rules=bonds.pair_rules + additions)


def _resolve_context_bonds(
    atoms: Atoms,
    bonds: BondModuleSettings,
    overrides: Iterable[AtomBondOverride],
    bond_width_ratio: float,
) -> tuple[BondModuleSettings, BondSettings, BondResolution]:
    """一次解析候选规则，并仅保留显式、匹配或具体例外元素对。"""
    overrides = tuple(overrides)
    explicit_pairs = {rule.pair for rule in bonds.pair_rules}
    present = sorted(set(atoms.get_chemical_symbols()))
    generated = tuple(
        _generated_pair_rule(pair, bonds.defaults)
        for pair in combinations_with_replacement(present, 2)
        if pair not in explicit_pairs
    )
    candidates = _ensure_override_pairs(
        replace(bonds, pair_rules=bonds.pair_rules + generated),
        overrides,
    )
    render_style = BondStyle(
        width_ratio=bond_width_ratio,
        stroke_width=candidates.style.stroke_width,
        stroke_color=candidates.style.stroke_color,
    )
    candidate_settings = BondSettings(
        draw_bonds=candidates.draw_bonds,
        pair_rules=candidates.pair_rules,
        atom_overrides=overrides,
        style=render_style,
    )
    resolution = resolve_bonds(atoms, candidate_settings)
    classified_generated = _classify_generated_pair_rules(
        generated,
        resolution,
        bonds.defaults,
    )
    classified_pairs = {rule.pair for rule in classified_generated}
    override_pairs = {item.pair for item in overrides}
    override_only_pairs = override_pairs - explicit_pairs - classified_pairs
    resolved_bonds = replace(
        candidates,
        pair_rules=(
            bonds.pair_rules
            + classified_generated
            + tuple(
                rule
                for rule in candidates.pair_rules
                if rule.pair in override_only_pairs
            )
        ),
    )
    settings = BondSettings(
        draw_bonds=resolved_bonds.draw_bonds,
        pair_rules=resolved_bonds.pair_rules,
        atom_overrides=overrides,
        style=BondStyle(
            width_ratio=bond_width_ratio,
            stroke_width=resolved_bonds.style.stroke_width,
            stroke_color=resolved_bonds.style.stroke_color,
        ),
    )
    return resolved_bonds, settings, reapply_bond_visibility(resolution, settings)


def resolve_render_context(
    atoms: Atoms,
    state: VisualizationState,
) -> RenderContext:
    """一次性解析所有已应用模块，供所有渲染入口共用。"""
    from .render_topology import build_render_topology, compose_render_context

    topology = build_render_topology(atoms, state)
    return compose_render_context(atoms, state, topology)


# 状态操作


def replace_view(state: VisualizationState, view: ViewSettings) -> VisualizationState:
    return replace(state, style=replace(state.style, view=view))


def replace_atom_cell(
    state: VisualizationState, atom_cell: AtomCellSettings
) -> VisualizationState:
    return replace(state, style=replace(state.style, atom_cell=atom_cell))


def replace_atom_and_size_profiles(
    state: VisualizationState,
    atom_cell: AtomCellSettings,
    size_profiles: SizeProfileSettings,
) -> VisualizationState:
    """原子化替换原子样式与其耦合的尺寸档案。"""
    return replace(
        state,
        style=replace(
            state.style,
            atom_cell=atom_cell,
            size_profiles=size_profiles,
        ),
    )


def replace_bonds(
    state: VisualizationState, bonds: BondModuleSettings
) -> VisualizationState:
    return replace(state, style=replace(state.style, bonds=bonds))


def replace_bonds_and_size_profiles(
    state: VisualizationState,
    bonds: BondModuleSettings,
    size_profiles: SizeProfileSettings,
) -> VisualizationState:
    """原子化替换化学键设置与当前档案的键宽。"""
    return replace(
        state,
        style=replace(
            state.style,
            bonds=bonds,
            size_profiles=size_profiles,
        ),
    )


def replace_cell_periodic(
    state: VisualizationState, cell_periodic: CellPeriodicSettings
) -> VisualizationState:
    return replace(state, style=replace(state.style, cell_periodic=cell_periodic))


def replace_atom_selection(
    state: VisualizationState, atom_selection: AtomSelectionSettings
) -> VisualizationState:
    return replace(state, atom_selection=atom_selection)


def replace_export(
    state: VisualizationState, export: ExportSettings
) -> VisualizationState:
    return replace(state, style=replace(state.style, export=export))


def reset_visual_modules_from_style(
    current: VisualizationState,
    baseline: PortableStyle,
    atoms: Atoms,
) -> VisualizationState:
    """以通用风格基准还原视觉模块，保留视角与导出设置并清空具体原子状态。

    只做周期设置等廉价校验；完整拓扑由下一次渲染按需构建。
    """
    normalized = replace(
        baseline,
        cell_periodic=normalize_periodic_settings(atoms, baseline.cell_periodic),
    )
    candidate = replace(
        merge_portable_style_for_structure(normalized, atoms),
        view=current.style.view,
        export=current.style.export,
    )
    return VisualizationState(style=candidate, atom_selection=AtomSelectionSettings(), viewport=current.viewport)


def apply_camera_only(
    state: VisualizationState,
    camera: CameraState,
    viewport: Viewport | None = None,
) -> VisualizationState:
    """只替换已应用相机与取景窗口，不读取或提交任何其他模块。"""
    if not isinstance(camera, CameraState):
        raise TypeError("当前视角必须是 CameraState")
    if viewport is not None and not isinstance(viewport, Viewport):
        raise TypeError("取景窗口必须是 Viewport")
    return replace(replace_view(state, replace(state.style.view, camera=camera)), viewport=viewport)


def apply_portable_style(
    state: VisualizationState,
    style: PortableStyle,
    atoms: Atoms,
) -> VisualizationState:
    """应用通用风格，保留当前所有具体原子状态。"""
    merged = merge_portable_style_for_structure(style, atoms)
    merged = replace(
        merged,
        cell_periodic=normalize_periodic_settings(atoms, merged.cell_periodic),
    )
    merged = replace(
        merged,
        bonds=_ensure_override_pairs(merged.bonds, state.atom_selection.bond_overrides),
    )
    validate_atom_selection_settings(
        atoms,
        state.atom_selection,
        tuple(rule.pair for rule in merged.bonds.pair_rules),
    )
    return replace(state, style=merged, viewport=None)


# 具体原子选择操作


def replace_selected_indices(
    settings: AtomSelectionSettings,
    indices: Iterable[int],
    atom_count: int,
) -> AtomSelectionSettings:
    """只替换规范化选区，保留所有具体原子样式记录。"""
    if (
        isinstance(atom_count, bool)
        or not isinstance(atom_count, int)
        or atom_count < 0
    ):
        raise ValueError("原子数量必须是非负整数")
    selected = tuple(indices)
    if any(
        isinstance(index, bool)
        or not isinstance(index, int)
        or not 0 <= index < atom_count
        for index in selected
    ):
        raise LocalizedError(
            "原子选区包含越界原子序号",
            message_key="selection.indices_out_of_range",
            message_params={"count": atom_count},
        )
    chosen = set(selected)
    return replace(settings, selected_atom_indices=tuple(sorted(chosen)),
                   selected_replicas=tuple(k for k in settings.selected_replicas if k[0] in chosen))


@dataclass(frozen=True)
class AtomSelectionOperation:
    """对当前选区执行的一次原子化样式操作。"""

    color_action: str = "unchanged"
    color: str | None = None
    strength: float | None = None
    bond_visibility: Mapping[tuple[str, str], object | None] = MappingProxyType({})
    visibility_action: str = "unchanged"
    hydrogen_bond_visibility: OverrideVisibility | None = None
    fade_exempt: bool | None = None

    def __post_init__(self) -> None:
        if self.fade_exempt is not None and not isinstance(self.fade_exempt, bool):
            raise ValueError("免远景淡化操作只能是布尔值或 None")
        if self.color_action not in {"unchanged", "set", "inherit"}:
            raise ValueError(f"非法颜色操作：{self.color_action!r}")
        if self.color_action == "set":
            if not isinstance(self.color, str) or not is_color_like(self.color):
                raise ValueError(f"非法原子颜色：{self.color!r}")
            object.__setattr__(self, "color", to_hex(self.color).upper())
        elif self.color is not None:
            raise ValueError("只有“设置颜色”操作可以携带颜色值")
        if self.strength is not None:
            object.__setattr__(
                self, "strength", normalize_color_strength(self.strength)
            )
        if self.visibility_action not in {"unchanged", "hide", "show"}:
            raise ValueError(f"非法原子可见性操作：{self.visibility_action!r}")
        if self.hydrogen_bond_visibility is not None:
            try:
                hydrogen_visibility = OverrideVisibility(
                    self.hydrogen_bond_visibility
                )
            except ValueError as exc:
                raise ValueError(
                    f"非法氢键例外状态：{self.hydrogen_bond_visibility!r}"
                ) from exc
            object.__setattr__(
                self, "hydrogen_bond_visibility", hydrogen_visibility
            )

        canonical: dict[tuple[str, str], OverrideVisibility | None] = {}
        if not isinstance(self.bond_visibility, Mapping):
            raise TypeError("化学键例外操作必须是元素对映射")
        for raw_pair, raw_visibility in self.bond_visibility.items():
            if not isinstance(raw_pair, (tuple, list)) or len(raw_pair) != 2:
                raise ValueError(f"非法元素对：{raw_pair!r}")
            pair = normalize_element_pair(raw_pair[0], raw_pair[1])
            if pair in canonical:
                raise ValueError(f"化学键操作元素对重复：{pair}")
            if raw_visibility is None:
                visibility = None
            else:
                try:
                    visibility = OverrideVisibility(raw_visibility)
                except ValueError as exc:
                    raise ValueError(
                        f"非法化学键例外状态：{raw_visibility!r}"
                    ) from exc
            canonical[pair] = visibility
        object.__setattr__(self, "bond_visibility", MappingProxyType(canonical))


def apply_atom_selection_operation(
    atoms: Atoms,
    settings: AtomSelectionSettings,
    operation: AtomSelectionOperation,
    available_pairs: Iterable[tuple[str, str]],
) -> AtomSelectionSettings:
    """对选区同时应用颜色、强度、远景淡化和可见性操作。"""
    if not isinstance(operation, AtomSelectionOperation):
        raise TypeError("原子操作必须是 AtomSelectionOperation")
    normalized_pairs = tuple(
        sorted({normalize_element_pair(*pair) for pair in available_pairs})
    )
    validate_atom_selection_settings(atoms, settings, normalized_pairs)
    unknown_pairs = set(operation.bond_visibility) - set(normalized_pairs)
    if unknown_pairs:
        raise ValueError(f"化学键操作缺少对应元素对规则：{sorted(unknown_pairs)}")

    symbols = atoms.get_chemical_symbols()
    colors = {item.atom_index: item for item in settings.color_overrides}
    strengths = {item.atom_index: item for item in settings.color_strengths}
    bonds = {
        (item.atom_index, item.pair): item for item in settings.bond_overrides
    }
    fade_exempt = set(settings.fade_exempt_indices)
    if operation.fade_exempt is True:
        fade_exempt.update(settings.selected_atom_indices)
    elif operation.fade_exempt is False:
        fade_exempt.difference_update(settings.selected_atom_indices)
    hidden = {(item.atom_index, item.replica): item for item in settings.hidden_atoms}
    replicas = {}
    for index, shift in settings.selected_replicas:
        replicas.setdefault(index, []).append(shift)
    hydrogen_bonds = {
        item.atom_index: item for item in settings.hydrogen_bond_overrides
    }

    for atom_index in settings.selected_atom_indices:
        symbol = symbols[atom_index]
        if operation.color_action == "set":
            colors[atom_index] = AtomColorOverride(
                atom_index, symbol, operation.color  # type: ignore[arg-type]
            )
        elif operation.color_action == "inherit":
            colors.pop(atom_index, None)

        if operation.strength is not None:
            if operation.strength == settings.default_color_strength:
                strengths.pop(atom_index, None)
            else:
                strengths[atom_index] = AtomColorStrength(
                    atom_index, symbol, operation.strength
                )

        if operation.visibility_action != "unchanged":
            for replica in replicas.get(atom_index, ((0, 0, 0),)):
                if operation.visibility_action == "show":
                    hidden.pop((atom_index, None), None)
                    hidden.pop((atom_index, replica), None)
                elif (atom_index, None) not in hidden:
                    hidden[atom_index, replica] = HiddenAtom(atom_index, symbol, replica)

        if operation.hydrogen_bond_visibility is not None:
            if operation.hydrogen_bond_visibility is OverrideVisibility.INHERIT:
                hydrogen_bonds.pop(atom_index, None)
            else:
                hydrogen_bonds[atom_index] = AtomHydrogenBondOverride(
                    atom_index,
                    symbol,
                    operation.hydrogen_bond_visibility,
                )

    for pair, visibility in operation.bond_visibility.items():
        if visibility is None:
            continue
        for atom_index in settings.selected_atom_indices:
            symbol = symbols[atom_index]
            if symbol not in pair:
                continue
            key = (atom_index, pair)
            if visibility is OverrideVisibility.INHERIT:
                bonds.pop(key, None)
            else:
                bonds[key] = AtomBondOverride(
                    atom_index,
                    symbol,
                    pair[0],
                    pair[1],
                    visibility,
                )

    candidate = replace(
        settings,
        fade_exempt_indices=tuple(fade_exempt),
        color_overrides=tuple(colors.values()),
        color_strengths=tuple(strengths.values()),
        bond_overrides=tuple(bonds.values()),
        hidden_atoms=tuple(hidden.values()),
        hydrogen_bond_overrides=tuple(hydrogen_bonds.values()),
        default_color_strength=settings.default_color_strength,
    )
    validate_atom_selection_settings(atoms, candidate, normalized_pairs)
    return candidate


def parse_atom_index_expression(text: str, atom_count: int) -> tuple[int, ...]:
    """解析一基原子序号表达式，例如 ``1-3, 5``。"""
    if not isinstance(text, str):
        raise LocalizedError(
            "原子序号表达式必须是文本",
            message_key="selection.expression_text",
            message_params={"value": repr(text)},
        )
    if not text.strip():
        return ()
    indices: set[int] = set()
    for raw_token in text.split(","):
        token = raw_token.strip()
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", token)
        if match is None:
            raise LocalizedError(
                f"原子序号格式无效：{token!r}",
                message_key="selection.invalid_token",
                message_params={"token": repr(token)},
            )
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start < 1 or end < start or end > atom_count:
            raise LocalizedError(
                f"原子序号范围无效：{token!r}",
                message_key="selection.invalid_range",
                message_params={"token": repr(token), "count": atom_count},
            )
        indices.update(range(start - 1, end))
    return tuple(sorted(indices))


def initial_state(atoms: Atoms, default_style) -> VisualizationState:
    """从内置 v7 风格建立结构感知的首份已应用状态。"""
    from .presets import StylePreset

    if not isinstance(default_style, StylePreset):
        raise TypeError("default style must be StylePreset")
    style = merge_portable_style_for_structure(default_style.style, atoms)
    return VisualizationState(style=style)
