"""风格与设置的唯一定义处。

通用风格（视角、尺寸档案、原子样式、化学键、氢键、导出）、具体原子选择记录，
以及每个数值设置的界面边界 ``LIMITS`` 都只在这里定义；由具体结构解析出的
已应用状态与渲染上下文见 ``meia.state``。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
import math
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from ase.utils import rotate
from matplotlib.colors import is_color_like, to_hex, to_rgb

from .bond_rules import (
    AtomBondOverride,
    BondPairRule,
    BondStrokeStyle,
    OverrideVisibility,
    finite_number,
    normalize_element_pair,
)
from .i18n import LocalizedError
from .periodic_display import AtomInstanceKey, CellPeriodicSettings, LatticeShift
from .view_state import CameraState, rotation_matrix_to_camera


RECOMMENDED_COLORS: dict[str, str] = {
    "H":  "#E6E6E5",
    "C":  "#3F4F6A",
    "N":  "#6861B0",
    "O":  "#E5A6A6",
    "Si": "#5386C6",
    "Ca": "#9ECC91",
}


@dataclass(frozen=True)
class NumericLimit:
    """一个数值设置的界面默认边界：下限、上限与步长。"""

    minimum: float
    maximum: float
    step: float


class LIMITS:
    """每个数值设置的界面默认边界，是侧栏控件取值的单一来源。

    解析层不据此新增拒绝规则：JSON 契约与错误行为仍由各设置自身的校验决定。
    标注“可扩界”的只是常用编辑范围，控件应扩界以包含当前已应用值。
    """

    # 尺寸档案（可扩界）
    GLOBAL_SCALE = NumericLimit(0.1, 1.5, 0.05)
    UNIFORM_REFERENCE_RADIUS = NumericLimit(0.1, 5.0, 0.05)
    DISPLAY_RADIUS = NumericLimit(0.01, 5.0, 0.01)
    BOND_WIDTH_RATIO = NumericLimit(0.1, 1.0, 0.05)
    # 原子与化学键描边
    BRIGHTNESS_3D_PERCENT = NumericLimit(70, 115, 1)
    DEPTH_FADE_PERCENT = NumericLimit(0, 100, 1)
    OUTLINE_WIDTH = NumericLimit(0.0, 2.0, 0.1)
    BOND_STROKE_WIDTH = NumericLimit(0.0, 2.0, 0.05)
    # 元素对键距与氢键几何
    PAIR_DISTANCE = NumericLimit(0.0, 50.0, 0.05)
    HYDROGEN_BOND_DISTANCE = NumericLimit(0.05, 50.0, 0.05)
    HYDROGEN_BOND_ANGLE = NumericLimit(0.0, 180.0, 1.0)
    # 具体原子色彩强度（界面以百分比滑块编辑）
    COLOR_STRENGTH = NumericLimit(0.0, 1.0, 0.05)
    # 导出
    EXPORT_DPI = NumericLimit(100, 1200, 50)
    # 气液界面
    SURFACE_SIGMA = NumericLimit(1.0, 5.0, 0.1)
    SURFACE_THRESHOLD = NumericLimit(0.001, 0.08, 0.001)
    SURFACE_OFFSET = NumericLimit(-6.0, 6.0, 0.1)
    SURFACE_LENGTH = NumericLimit(0.5, 8.0, 0.1)
    SURFACE_OPACITY = NumericLimit(0.05, 1.0, 0.01)

# 氢键设置
HYDROGEN_BOND_MAX_DISTANCE = 2.5

HYDROGEN_BOND_MIN_ANGLE = 120.0

_finite_threshold = partial(finite_number, error=LocalizedError, prefix="hydrogen")


def validate_hydrogen_thresholds(
    max_hydrogen_oxygen_distance: float,
    min_angle_degrees: float,
) -> tuple[float, float]:
    """校验并返回 H···O 最大距离与 O–H···O 最小夹角。"""
    maximum = _finite_threshold(
        max_hydrogen_oxygen_distance, "H···O 最大距离", "maximum H···O distance"
    )
    angle = _finite_threshold(
        min_angle_degrees, "O–H···O 最小夹角", "minimum O–H···O angle"
    )
    if maximum <= 0:
        raise LocalizedError(
            "H···O 最大距离必须大于 0 Å",
            message_key="hydrogen.distance_positive",
            message_params={"value": maximum},
        )
    if not 0 <= angle <= 180:
        raise LocalizedError(
            "O–H···O 最小夹角必须在 0°–180° 之间",
            message_key="hydrogen.angle_range",
            message_params={"value": angle},
        )
    return maximum, angle


@dataclass(frozen=True)
class HydrogenBondSettings:
    """氢键显示与几何筛选的已应用全局设置。"""

    draw: bool = True
    max_hydrogen_oxygen_distance: float = HYDROGEN_BOND_MAX_DISTANCE
    min_angle_degrees: float = HYDROGEN_BOND_MIN_ANGLE

    def __post_init__(self) -> None:
        if not isinstance(self.draw, bool):
            raise LocalizedError(
                "氢键显示开关必须是布尔值",
                message_key="hydrogen.draw_boolean",
                message_params={"value": repr(self.draw)},
            )
        maximum, angle = validate_hydrogen_thresholds(
            self.max_hydrogen_oxygen_distance, self.min_angle_degrees
        )
        object.__setattr__(self, "max_hydrogen_oxygen_distance", maximum)
        object.__setattr__(self, "min_angle_degrees", angle)


# 通用风格


def _finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{label}必须是数值")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label}必须是有限数值")
    return result


def _default_camera() -> CameraState:
    return rotation_matrix_to_camera(np.asarray(rotate("-90x"), dtype=float))


@dataclass(frozen=True)
class PairRuleDefaults:
    """自动生成缺失元素对时使用的距离默认策略。"""

    bond_cutoff: float = 1.0
    long_distance_threshold_angstrom: float = 2.0
    pair_distance_multipliers: tuple[tuple[str, str, float], ...] = (
        ("H", "O", 1.20),
    )

    def __post_init__(self) -> None:
        cutoff = _finite_number(self.bond_cutoff, "成键阈值")
        if cutoff <= 0:
            raise ValueError("成键阈值必须大于 0")
        threshold = _finite_number(
            self.long_distance_threshold_angstrom,
            "长距离键默认阈值",
        )
        if threshold <= 0:
            raise ValueError("长距离键默认阈值必须大于 0 Å")
        canonical: dict[tuple[str, str], float] = {}
        for item in self.pair_distance_multipliers:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise ValueError("元素对距离乘数必须是（元素，元素，乘数）")
            pair = normalize_element_pair(item[0], item[1])
            multiplier = _finite_number(item[2], "元素对距离乘数")
            if multiplier <= 0:
                raise ValueError("元素对距离乘数必须大于 0")
            if pair in canonical:
                raise ValueError(f"元素对距离乘数重复：{pair}")
            canonical[pair] = multiplier
        object.__setattr__(self, "bond_cutoff", cutoff)
        object.__setattr__(self, "long_distance_threshold_angstrom", threshold)
        object.__setattr__(
            self,
            "pair_distance_multipliers",
            tuple((a, b, value) for (a, b), value in sorted(canonical.items())),
        )

    def multiplier_mapping(self) -> Mapping[tuple[str, str], float]:
        return MappingProxyType(
            {(a, b): value for a, b, value in self.pair_distance_multipliers}
        )


@dataclass(frozen=True)
class ViewSettings:
    """视角表单已应用状态。"""

    rotation: str = "-90x"
    camera: CameraState = field(default_factory=_default_camera)

    def __post_init__(self) -> None:
        if not isinstance(self.rotation, str) or not self.rotation.strip():
            raise ValueError("视角旋转必须是非空字符串")
        try:
            matrix = np.asarray(rotate(self.rotation), dtype=float)
        except Exception as exc:
            raise ValueError(f"非法视角旋转：{self.rotation!r}") from exc
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError(f"非法视角旋转：{self.rotation!r}")
        if not isinstance(self.camera, CameraState):
            raise TypeError("已应用视角必须包含 CameraState")


# Third illustrated prototype with blue Si. Other elements follow Jmol.
ILLUSTRATED_COLORS = {
    "H": "#FDFDFD", "C": "#2F374A", "O": "#F31B1B",
    "Si": "#5386C6", "Ca": "#70B085",
}


def illustrated_color(symbol: str) -> str:
    if symbol in ILLUSTRATED_COLORS:
        return ILLUSTRATED_COLORS[symbol]
    z = atomic_numbers[symbol]
    return to_hex(jmol_colors[z]).upper() if z < len(jmol_colors) else "#999999"


def _element_colors(values: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(values, Mapping):
        raise TypeError("元素配色必须是映射")
    colors: dict[str, str] = {}
    for symbol, color in values.items():
        if symbol not in atomic_numbers:
            raise LocalizedError(
                f"元素配色包含非法元素：{symbol!r}",
                message_key="atom.invalid_element",
                message_params={"symbol": repr(symbol)},
            )
        if not isinstance(color, str) or not is_color_like(color):
            raise LocalizedError(
                f"元素 {symbol} 的颜色无效：{color!r}",
                message_key="atom.invalid_element_color",
                message_params={"symbol": symbol, "value": repr(color)},
            )
        colors[symbol] = to_hex(color).upper()
    return MappingProxyType(colors)


@dataclass(frozen=True)
class AtomCellSettings:
    """原子全局样式与元素配色。"""

    outline_width: float = 0.5
    element_colors: Mapping[str, str] = field(
        default_factory=lambda: dict(RECOMMENDED_COLORS)
    )
    element_colors_3d: Mapping[str, str] = field(default_factory=dict)
    brightness_3d: float = 0.97
    depth_fade: float = 0.93
    show_legend: bool = True

    def __post_init__(self) -> None:
        outline = _finite_number(self.outline_width, "原子描边粗细")
        if outline < 0:
            raise LocalizedError(
                "原子描边粗细不能小于 0",
                message_key="atom.outline_nonnegative",
                message_params={"value": outline},
            )
        object.__setattr__(self, "outline_width", outline)
        object.__setattr__(self, "element_colors", _element_colors(self.element_colors))
        object.__setattr__(self, "element_colors_3d", _element_colors(self.element_colors_3d))
        if type(self.show_legend) is not bool:
            raise TypeError("show_legend must be boolean")
        for key, low, high in (("brightness_3d", 0.70, 1.15), ("depth_fade", 0.0, 1.0)):
            value = _finite_number(getattr(self, key), key)
            if not low <= value <= high:
                raise ValueError(f"{key} outside [{low}, {high}]")
            object.__setattr__(self, key, value)


@dataclass(frozen=True)
class BondModuleSettings:
    """化学键表单的全局已应用状态。"""

    draw_bonds: bool = True
    style: BondStrokeStyle = field(default_factory=BondStrokeStyle)
    defaults: PairRuleDefaults = field(default_factory=PairRuleDefaults)
    pair_rules: tuple[BondPairRule, ...] = ()
    hydrogen_bonds: HydrogenBondSettings = field(
        default_factory=HydrogenBondSettings
    )

    def __post_init__(self) -> None:
        if not isinstance(self.draw_bonds, bool):
            raise ValueError("化学键总开关必须是布尔值")
        if not isinstance(self.style, BondStrokeStyle):
            raise TypeError("化学键描边样式必须是 BondStrokeStyle")
        if not isinstance(self.defaults, PairRuleDefaults):
            raise TypeError("化学键默认策略必须是 PairRuleDefaults")
        if not isinstance(self.hydrogen_bonds, HydrogenBondSettings):
            raise TypeError("氢键设置必须是 HydrogenBondSettings")
        rules = tuple(self.pair_rules)
        if not all(isinstance(rule, BondPairRule) for rule in rules):
            raise TypeError("元素对规则必须由 BondPairRule 组成")
        pairs = [rule.pair for rule in rules]
        if len(pairs) != len(set(pairs)):
            raise ValueError("元素对规则重复")
        object.__setattr__(self, "pair_rules", rules)


@dataclass(frozen=True)
class ExportSettings:
    """文件导出与画布背景已应用状态。"""

    format: str = "svg"
    dpi: int = 600
    transparent: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.format, str) or self.format.lower() not in {
            "svg",
            "png",
            "pdf",
        }:
            raise ValueError(f"不支持的导出格式：{self.format!r}")
        if (
            isinstance(self.dpi, bool)
            or not isinstance(self.dpi, int)
            or self.dpi <= 0
        ):
            raise ValueError("DPI 必须是大于 0 的整数")
        if not isinstance(self.transparent, bool):
            raise ValueError("透明背景必须是布尔值")
        object.__setattr__(self, "format", self.format.lower())


# 尺寸档案
DISPLAY_RADIUS_EDIT_ABS_TOLERANCE = 1.0e-9


def _positive_number(
    value: object,
    label: str,
    field: str,
    *,
    message_key: str | None = None,
    message_params: Mapping[str, object] | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{label}必须是数值")
    number = float(value)
    if not math.isfinite(number):
        raise LocalizedError(
            f"{label}必须是有限数值；收到 {value!r}",
            message_key=message_key or "atom.value_finite",
            message_params=message_params
            or {"field": field, "value": repr(value)},
        )
    if number <= 0:
        raise LocalizedError(
            f"{label}必须大于 0；收到 {value!r}",
            message_key=message_key or "atom.value_positive",
            message_params=message_params
            or {"field": field, "value": repr(value)},
        )
    return number


def _frozen_radius_map(
    values: Mapping[str, float],
    label: str,
) -> Mapping[str, float]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{label}必须是映射")
    normalized: dict[str, float] = {}
    for symbol, value in values.items():
        if symbol not in atomic_numbers or symbol == "X":
            raise LocalizedError(
                f"{label}包含非法元素：{symbol!r}",
                message_key="atom.invalid_element",
                message_params={"symbol": repr(symbol)},
            )
        normalized[symbol] = _positive_number(
            value,
            f"{label}[{symbol}]",
            f"reference_overrides_angstrom[{symbol}]",
        )
    return MappingProxyType(normalized)


class RadiusMode(str, Enum):
    """原子最终显示半径的参考方案。"""

    COVALENT = "covalent"
    UNIFORM = "uniform"


@dataclass(frozen=True)
class CovalentSizeProfile:
    """以 ASE 共价半径为参考的显示尺寸档案。"""

    global_scale: float = 0.6
    reference_overrides_angstrom: Mapping[str, float] = field(default_factory=dict)
    bond_width_ratio: float = 0.45

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "global_scale",
            _positive_number(
                self.global_scale,
                "共价半径全局倍率",
                "covalent.global_scale",
            ),
        )
        object.__setattr__(
            self,
            "reference_overrides_angstrom",
            _frozen_radius_map(
                self.reference_overrides_angstrom,
                "共价半径参考覆盖",
            ),
        )
        object.__setattr__(
            self,
            "bond_width_ratio",
            _positive_number(
                self.bond_width_ratio,
                "共价档案键宽比例",
                "covalent.bond_width_ratio",
            ),
        )


@dataclass(frozen=True)
class UniformSizeProfile:
    """以统一参考半径为基础的显示尺寸档案。"""

    global_scale: float = 1.0
    reference_radius_angstrom: float = 0.35
    reference_overrides_angstrom: Mapping[str, float] = field(default_factory=dict)
    bond_width_ratio: float = 0.45

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "global_scale",
            _positive_number(
                self.global_scale,
                "相等半径全局倍率",
                "uniform.global_scale",
            ),
        )
        object.__setattr__(
            self,
            "reference_radius_angstrom",
            _positive_number(
                self.reference_radius_angstrom,
                "相等半径统一参考值",
                "uniform.reference_radius_angstrom",
            ),
        )
        object.__setattr__(
            self,
            "reference_overrides_angstrom",
            _frozen_radius_map(
                self.reference_overrides_angstrom,
                "相等半径参考覆盖",
            ),
        )
        object.__setattr__(
            self,
            "bond_width_ratio",
            _positive_number(
                self.bond_width_ratio,
                "相等档案键宽比例",
                "uniform.bond_width_ratio",
            ),
        )


@dataclass(frozen=True)
class SizeProfileSettings:
    """同时持有两套独立尺寸档案和当前生效方案。"""

    active_mode: RadiusMode = RadiusMode.COVALENT
    covalent: CovalentSizeProfile = field(default_factory=CovalentSizeProfile)
    uniform: UniformSizeProfile = field(default_factory=UniformSizeProfile)

    def __post_init__(self) -> None:
        try:
            mode = RadiusMode(self.active_mode)
        except (TypeError, ValueError) as exc:
            raise LocalizedError(
                f"非法原子半径模式：{self.active_mode!r}",
                message_key="atom.invalid_radius_mode",
                message_params={"value": repr(self.active_mode)},
            ) from exc
        if not isinstance(self.covalent, CovalentSizeProfile):
            raise TypeError("共价尺寸档案必须是 CovalentSizeProfile")
        if not isinstance(self.uniform, UniformSizeProfile):
            raise TypeError("相等尺寸档案必须是 UniformSizeProfile")
        object.__setattr__(self, "active_mode", mode)


def _profile_for_mode(
    settings: SizeProfileSettings,
    mode: RadiusMode | str | None = None,
) -> CovalentSizeProfile | UniformSizeProfile:
    if not isinstance(settings, SizeProfileSettings):
        raise TypeError("尺寸档案设置必须是 SizeProfileSettings")
    selected_mode = settings.active_mode if mode is None else RadiusMode(mode)
    return settings.covalent if selected_mode is RadiusMode.COVALENT else settings.uniform


def _default_reference_radius(mode: RadiusMode, profile: object, symbol: str) -> float:
    if symbol not in atomic_numbers or symbol == "X":
        raise LocalizedError(
            f"非法元素符号：{symbol!r}",
            message_key="atom.invalid_element",
            message_params={"symbol": repr(symbol)},
        )
    if mode is RadiusMode.COVALENT:
        return float(covalent_radii[atomic_numbers[symbol]])
    if not isinstance(profile, UniformSizeProfile):
        raise TypeError("相等半径解析必须使用 UniformSizeProfile")
    return profile.reference_radius_angstrom


def resolve_display_radii(
    settings: SizeProfileSettings,
    symbols: Iterable[str],
    *,
    mode: RadiusMode | str | None = None,
) -> np.ndarray:
    """解析指定档案的最终显示半径，单位 Å；按唯一元素解析后展开。"""
    selected_mode = settings.active_mode if mode is None else RadiusMode(mode)
    profile = _profile_for_mode(settings, selected_mode)
    symbol_list = tuple(symbols)
    if not symbol_list:
        return np.empty(0, dtype=float)
    unique_symbols, inverse = np.unique(symbol_list, return_inverse=True)
    reference_radii = np.asarray(
        [
            profile.reference_overrides_angstrom.get(
                symbol,
                _default_reference_radius(selected_mode, profile, symbol),
            )
            for symbol in unique_symbols.tolist()
        ],
        dtype=float,
    )
    return reference_radii[inverse] * profile.global_scale


def resolve_active_bond_width(settings: SizeProfileSettings) -> float:
    """返回当前生效档案的键体宽度比例。"""
    return _profile_for_mode(settings).bond_width_ratio


def apply_size_profile_edits(
    current: SizeProfileSettings,
    *,
    mode: RadiusMode | str,
    global_scale: float,
    uniform_reference_radius_angstrom: float | None,
    submitted_display_radii_angstrom: Mapping[str, float],
) -> SizeProfileSettings:
    """应用目标档案草稿，仅把明确提交的元素值解释为元素覆盖。"""
    if not isinstance(current, SizeProfileSettings):
        raise TypeError("当前尺寸档案必须是 SizeProfileSettings")
    if not isinstance(submitted_display_radii_angstrom, Mapping):
        raise TypeError("提交的显示半径必须是映射")
    selected_mode = RadiusMode(mode)
    scale = _positive_number(global_scale, "原子全局倍率", "global_scale")
    old_profile = _profile_for_mode(current, selected_mode)

    if selected_mode is RadiusMode.COVALENT:
        candidate: CovalentSizeProfile | UniformSizeProfile = replace(
            old_profile,
            global_scale=scale,
        )
    else:
        if uniform_reference_radius_angstrom is None:
            raise ValueError("相等半径档案必须提供统一参考值")
        candidate = replace(
            old_profile,
            global_scale=scale,
            reference_radius_angstrom=uniform_reference_radius_angstrom,
        )

    overrides = dict(candidate.reference_overrides_angstrom)
    for symbol, submitted in submitted_display_radii_angstrom.items():
        if symbol not in atomic_numbers or symbol == "X":
            raise LocalizedError(
                f"提交显示半径包含非法元素：{symbol!r}",
                message_key="atom.invalid_element",
                message_params={"symbol": repr(symbol)},
            )
        submitted_radius = _positive_number(
            submitted,
            f"提交显示半径[{symbol}]",
            f"display radius for {symbol}",
            message_key="atom.invalid_radius",
            message_params={"symbol": symbol, "value": repr(submitted)},
        )
        baseline_radius = (
            _default_reference_radius(selected_mode, candidate, symbol) * scale
        )
        if math.isclose(
            submitted_radius,
            baseline_radius,
            rel_tol=0.0,
            abs_tol=DISPLAY_RADIUS_EDIT_ABS_TOLERANCE,
        ):
            overrides.pop(symbol, None)
        else:
            overrides[symbol] = submitted_radius / scale

    candidate = replace(candidate, reference_overrides_angstrom=overrides)
    return SizeProfileSettings(
        active_mode=selected_mode,
        covalent=(
            candidate
            if selected_mode is RadiusMode.COVALENT
            else current.covalent
        ),
        uniform=(
            candidate
            if selected_mode is RadiusMode.UNIFORM
            else current.uniform
        ),
    )


def replace_active_bond_width(
    settings: SizeProfileSettings,
    bond_width_ratio: float,
) -> SizeProfileSettings:
    """只替换当前生效档案的键体宽度比例。"""
    width = _positive_number(bond_width_ratio, "键宽比例", "bond_width_ratio")
    if settings.active_mode is RadiusMode.COVALENT:
        return replace(
            settings,
            covalent=replace(settings.covalent, bond_width_ratio=width),
        )
    return replace(
        settings,
        uniform=replace(settings.uniform, bond_width_ratio=width),
    )


# 具体原子选择记录


def normalize_color_strength(value: object) -> float:
    """校验并规范化 0–1 的绝对色彩强度。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LocalizedError(
            "色彩强度必须是 0–1 之间的数值",
            message_key="atom.color_strength_range",
            message_params={"value": repr(value)},
        )
    strength = float(value)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise LocalizedError(
            "色彩强度必须是 0–1 之间的有限数值",
            message_key="atom.color_strength_range",
            message_params={"value": repr(value)},
        )
    return strength


def apply_color_strength(color: str, strength: object) -> str:
    """从不可变原色向白色混合；重复调用方不会在结果色上累计衰减。"""
    value = normalize_color_strength(strength)
    rgb = to_rgb(color)
    mixed = tuple(value * channel + (1.0 - value) for channel in rgb)
    return to_hex(mixed, keep_alpha=False).upper()


@dataclass(frozen=True, order=True)
class AtomColorStrength:
    """一个按文件顺序定位的具体原子绝对色彩强度。"""

    atom_index: int
    atom_symbol: str
    strength: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.atom_index, bool)
            or not isinstance(self.atom_index, int)
            or self.atom_index < 0
        ):
            raise ValueError("原子索引必须是非负整数")
        if self.atom_symbol not in atomic_numbers:
            raise LocalizedError(
                f"非法元素符号：{self.atom_symbol!r}",
                message_key="atom.invalid_element",
                message_params={"symbol": repr(self.atom_symbol)},
            )
        object.__setattr__(self, "strength", normalize_color_strength(self.strength))


@dataclass(frozen=True, order=True)
class AtomColorOverride:
    """一个按文件顺序定位的具体原子填充基础色。"""

    atom_index: int
    atom_symbol: str
    color: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.atom_index, bool)
            or not isinstance(self.atom_index, int)
            or self.atom_index < 0
        ):
            raise ValueError("原子索引必须是非负整数")
        if self.atom_symbol not in atomic_numbers:
            raise LocalizedError(
                f"非法元素符号：{self.atom_symbol!r}",
                message_key="atom.invalid_element",
                message_params={"symbol": repr(self.atom_symbol)},
            )
        if not isinstance(self.color, str) or not is_color_like(self.color):
            raise LocalizedError(
                f"非法原子颜色：{self.color!r}",
                message_key="atom.invalid_color",
                message_params={"value": repr(self.color)},
            )
        object.__setattr__(self, "color", to_hex(self.color).upper())


def _canonical_color_overrides(
    overrides: Iterable[AtomColorOverride],
) -> tuple[AtomColorOverride, ...]:
    values = tuple(overrides)
    if not all(isinstance(item, AtomColorOverride) for item in values):
        raise TypeError("具体原子颜色必须由 AtomColorOverride 组成")
    by_index: dict[int, AtomColorOverride] = {}
    for item in values:
        if item.atom_index in by_index:
            raise ValueError(f"原子 #{item.atom_index + 1} 的具体颜色重复")
        by_index[item.atom_index] = item
    return tuple(by_index[index] for index in sorted(by_index))


def _canonical_overrides(
    overrides: Iterable[AtomColorStrength],
    default_strength: float = 1.0,
) -> tuple[AtomColorStrength, ...]:
    default = normalize_color_strength(default_strength)
    values = tuple(overrides)
    if not all(isinstance(item, AtomColorStrength) for item in values):
        raise TypeError("具体原子色彩强度必须由 AtomColorStrength 组成")
    by_index: dict[int, AtomColorStrength] = {}
    for item in values:
        if item.atom_index in by_index:
            raise ValueError(f"原子 #{item.atom_index + 1} 的色彩强度重复")
        if item.strength != default:
            by_index[item.atom_index] = item
    return tuple(by_index[index] for index in sorted(by_index))


def validate_atom_color_strengths(
    atoms: Atoms,
    overrides: Sequence[AtomColorStrength],
    default_strength: float = 1.0,
) -> None:
    """验证原子索引与当前构型的元素身份完全一致。"""
    canonical = _canonical_overrides(overrides, default_strength)
    symbols = atoms.get_chemical_symbols()
    for item in canonical:
        if item.atom_index >= len(symbols):
            raise ValueError(f"原子序号 #{item.atom_index + 1} 超出当前构型范围")
        if symbols[item.atom_index] != item.atom_symbol:
            raise ValueError(
                f"原子 #{item.atom_index + 1} 的元素不匹配："
                f"预设为 {item.atom_symbol}，当前为 {symbols[item.atom_index]}"
            )


def color_strength_mapping(
    overrides: Sequence[AtomColorStrength],
    default_strength: float = 1.0,
) -> dict[int, float]:
    """把类型化覆盖转换为渲染配置使用的索引映射。"""
    return {
        item.atom_index: item.strength
        for item in _canonical_overrides(overrides, default_strength)
    }


def atom_color_override_mapping(
    overrides: Sequence[AtomColorOverride],
) -> dict[int, str]:
    """把类型化的具体原子颜色转换为渲染索引映射。"""
    return {item.atom_index: item.color for item in _canonical_color_overrides(overrides)}


def _canonical_bond_overrides(overrides: Iterable[object]) -> tuple[object, ...]:
    values = tuple(overrides)
    if not all(isinstance(item, AtomBondOverride) for item in values):
        raise TypeError("具体原子化学键例外必须由 AtomBondOverride 组成")
    by_key: dict[tuple[int, tuple[str, str]], AtomBondOverride] = {}
    for item in values:
        if item.visibility is OverrideVisibility.INHERIT:
            continue
        key = (item.atom_index, item.pair)
        if key in by_key:
            raise ValueError(
                f"原子 #{item.atom_index + 1} 的 {item.pair[0]}–{item.pair[1]} 键例外重复"
            )
        by_key[key] = item
    return tuple(by_key[key] for key in sorted(by_key))


@dataclass(frozen=True, order=True)
class HiddenAtom:
    """replica 是相对周期整理后基础像的平移。旧快照省略时隐藏全部副本。"""

    atom_index: int
    atom_symbol: str
    replica: LatticeShift | None = None

    def __post_init__(self) -> None:
        if self.replica is not None and (
            not isinstance(self.replica, tuple) or len(self.replica) != 3
            or any(type(v) is not int for v in self.replica)
        ):
            raise ValueError("周期副本偏移必须是三个整数")
        if (
            isinstance(self.atom_index, bool)
            or not isinstance(self.atom_index, int)
            or self.atom_index < 0
        ):
            raise ValueError("原子索引必须是非负整数")
        if self.atom_symbol not in atomic_numbers:
            raise LocalizedError(
                f"非法元素符号：{self.atom_symbol!r}",
                message_key="atom.invalid_element",
                message_params={"symbol": repr(self.atom_symbol)},
            )


@dataclass(frozen=True, order=True)
class AtomHydrogenBondOverride:
    """一个具体原子的氢键可见性例外。"""

    atom_index: int
    atom_symbol: str
    visibility: OverrideVisibility

    def __post_init__(self) -> None:
        if (
            isinstance(self.atom_index, bool)
            or not isinstance(self.atom_index, int)
            or self.atom_index < 0
        ):
            raise ValueError("原子索引必须是非负整数")
        if self.atom_symbol not in atomic_numbers:
            raise ValueError(f"非法元素符号：{self.atom_symbol!r}")
        try:
            visibility = OverrideVisibility(self.visibility)
        except ValueError as exc:
            raise ValueError(f"非法氢键例外状态：{self.visibility!r}") from exc
        object.__setattr__(self, "visibility", visibility)


def _canonical_indexed_records(
    records: Iterable[object],
    record_type: type,
    label: str,
) -> tuple[object, ...]:
    values = tuple(records)
    if not all(isinstance(item, record_type) for item in values):
        raise TypeError(f"{label}必须由 {record_type.__name__} 组成")
    by_index: dict[int, object] = {}
    for item in values:
        atom_index = item.atom_index  # type: ignore[attr-defined]
        if atom_index in by_index:
            raise ValueError(f"原子 #{atom_index + 1} 的{label}重复")
        by_index[atom_index] = item
    return tuple(by_index[index] for index in sorted(by_index))


@dataclass(frozen=True)
class AtomSelectionSettings:
    """当前选区与所有绑定具体原子身份的已应用样式。"""

    selected_atom_indices: tuple[int, ...] = ()
    color_overrides: tuple[AtomColorOverride, ...] = ()
    color_strengths: tuple[AtomColorStrength, ...] = ()
    bond_overrides: tuple[object, ...] = ()
    hidden_atoms: tuple[HiddenAtom, ...] = ()
    hydrogen_bond_overrides: tuple[AtomHydrogenBondOverride, ...] = ()
    default_color_strength: float = 1.0
    fade_exempt_indices: tuple[int, ...] = ()
    # 只记录点选过镜像的源编号，未指定的选区默认指向主副本。
    selected_replicas: tuple[AtomInstanceKey, ...] = ()

    @property
    def hidden_sources(self) -> frozenset[int]:
        return frozenset(h.atom_index for h in self.hidden_atoms if h.replica is None)

    @property
    def hidden_instances(self) -> frozenset[AtomInstanceKey]:
        return frozenset((h.atom_index, h.replica) for h in self.hidden_atoms if h.replica is not None)

    def __post_init__(self) -> None:
        for name in ("selected_atom_indices", "fade_exempt_indices"):
            indices = tuple(getattr(self, name))
            if any(
                isinstance(index, bool) or not isinstance(index, int) or index < 0
                for index in indices
            ):
                raise ValueError("原子选区只能包含非负整数索引")
            object.__setattr__(self, name, tuple(sorted(set(indices))))
        object.__setattr__(
            self, "color_overrides", _canonical_color_overrides(self.color_overrides)
        )
        default_strength = normalize_color_strength(self.default_color_strength)
        object.__setattr__(self, "default_color_strength", default_strength)
        object.__setattr__(
            self,
            "color_strengths",
            _canonical_overrides(self.color_strengths, default_strength),
        )
        object.__setattr__(
            self, "bond_overrides", _canonical_bond_overrides(self.bond_overrides)
        )
        if not all(isinstance(item, HiddenAtom) for item in self.hidden_atoms):
            raise TypeError("隐藏记录必须由 HiddenAtom 组成")
        if len(self.hidden_sources) + len(self.hidden_instances) != len(self.hidden_atoms):
            raise ValueError("原子隐藏记录重复")
        if self.hidden_sources.intersection(i for i, _ in self.hidden_instances):
            raise ValueError("同一原子不能同时隐藏全部和指定副本")
        object.__setattr__(self, "hidden_atoms", tuple(sorted(self.hidden_atoms)))
        selected = set(self.selected_atom_indices)
        for index, replica in self.selected_replicas:
            if (type(index) is not int or index not in selected
                    or not isinstance(replica, tuple) or len(replica) != 3
                    or any(type(v) is not int for v in replica)):
                raise ValueError("选区副本必须包含选中的原子编号和三个整数偏移")
        if len(set(self.selected_replicas)) != len(self.selected_replicas):
            raise ValueError("选区副本重复")
        object.__setattr__(self, "selected_replicas", tuple(sorted(self.selected_replicas)))
        object.__setattr__(
            self,
            "hydrogen_bond_overrides",
            _canonical_indexed_records(
                self.hydrogen_bond_overrides,
                AtomHydrogenBondOverride,
                "氢键例外",
            ),
        )


def resolved_color_strengths(
    settings: AtomSelectionSettings,
    atom_count: int,
):
    """展开默认强度和少量例外，供渲染边界使用。"""
    if not isinstance(settings, AtomSelectionSettings):
        raise TypeError("原子选择设置必须是 AtomSelectionSettings")
    if (
        isinstance(atom_count, bool)
        or not isinstance(atom_count, int)
        or atom_count < 0
    ):
        raise ValueError("原子数量必须是非负整数")
    values = np.full(atom_count, settings.default_color_strength, dtype=float)
    for item in settings.color_strengths:
        if item.atom_index >= atom_count:
            raise ValueError(f"原子序号 #{item.atom_index + 1} 超出当前构型范围")
        values[item.atom_index] = item.strength
    return values


def compact_color_strengths(
    symbols: Sequence[str],
    strengths: Sequence[object],
) -> tuple[float, tuple[AtomColorStrength, ...]]:
    """以最常见强度为默认值，将完整序列压缩为例外。"""
    symbol_values = tuple(symbols)
    normalized = tuple(normalize_color_strength(value) for value in strengths)
    if len(symbol_values) != len(normalized):
        raise ValueError("原子元素数量与色彩强度数量不一致")
    if not normalized:
        return 1.0, ()
    counts: dict[float, int] = {}
    for value in normalized:
        counts[value] = counts.get(value, 0) + 1
    default = max(
        counts,
        key=lambda value: (counts[value], value == 1.0, -value),
    )
    exceptions = tuple(
        AtomColorStrength(index, symbol, value)
        for index, (symbol, value) in enumerate(zip(symbol_values, normalized))
        if value != default
    )
    return default, exceptions


def _validate_atom_identity(
    symbols: Sequence[str], atom_index: int, atom_symbol: str
) -> None:
    if atom_index >= len(symbols):
        raise LocalizedError(
            f"原子序号 #{atom_index + 1} 超出当前构型范围",
            message_key="selection.index_out_of_range",
            message_params={"index": atom_index + 1, "count": len(symbols)},
        )
    if symbols[atom_index] != atom_symbol:
        raise ValueError(
            f"原子 #{atom_index + 1} 的元素不匹配："
            f"设置为 {atom_symbol}，当前为 {symbols[atom_index]}"
        )


def validate_atom_selection_settings(
    atoms: Atoms,
    settings: AtomSelectionSettings,
    available_pairs: Iterable[tuple[str, str]] | None = None,
) -> None:
    """校验选区与所有具体原子设置属于当前构型。"""
    if not isinstance(settings, AtomSelectionSettings):
        raise TypeError("原子选择设置必须是 AtomSelectionSettings")
    symbols = atoms.get_chemical_symbols()
    for atom_index in settings.selected_atom_indices + settings.fade_exempt_indices:
        if atom_index >= len(symbols):
            raise LocalizedError(
                f"原子序号 #{atom_index + 1} 超出当前构型范围",
                message_key="selection.index_out_of_range",
                message_params={"index": atom_index + 1, "count": len(symbols)},
            )
    for item in settings.color_overrides:
        _validate_atom_identity(symbols, item.atom_index, item.atom_symbol)
    validate_atom_color_strengths(
        atoms,
        settings.color_strengths,
        settings.default_color_strength,
    )

    allowed = (
        {normalize_element_pair(*pair) for pair in available_pairs}
        if available_pairs is not None
        else None
    )
    for item in settings.bond_overrides:
        _validate_atom_identity(symbols, item.atom_index, item.atom_symbol)
        if item.atom_symbol not in item.pair:
            raise ValueError(
                f"原子 #{item.atom_index + 1} 不属于元素对 "
                f"{item.pair[0]}–{item.pair[1]}"
            )
        if allowed is not None and item.pair not in allowed:
            raise ValueError(
                f"具体原子例外缺少对应元素对规则：{item.pair}"
            )
    for item in settings.hidden_atoms:
        _validate_atom_identity(symbols, item.atom_index, item.atom_symbol)
    for item in settings.hydrogen_bond_overrides:
        _validate_atom_identity(symbols, item.atom_index, item.atom_symbol)


# 通用风格容器


@dataclass(frozen=True)
class PortableStyle:
    """不绑定具体结构的通用可视化风格。"""

    view: ViewSettings = field(default_factory=ViewSettings)
    size_profiles: SizeProfileSettings = field(default_factory=SizeProfileSettings)
    atom_cell: AtomCellSettings = field(default_factory=AtomCellSettings)
    bonds: BondModuleSettings = field(default_factory=BondModuleSettings)
    cell_periodic: CellPeriodicSettings = field(default_factory=CellPeriodicSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
