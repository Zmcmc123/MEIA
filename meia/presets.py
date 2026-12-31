"""严格 v7 通用风格与工作状态快照 JSON。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime
from enum import Enum
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Mapping, NoReturn, Sequence
import unicodedata

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols

from .style import (AtomCellSettings, AtomColorOverride, AtomColorStrength, AtomHydrogenBondOverride,
                    AtomSelectionSettings, BondModuleSettings, CovalentSizeProfile, ExportSettings, HiddenAtom,
                    HydrogenBondSettings, PairRuleDefaults, PortableStyle, SizeProfileSettings, UniformSizeProfile,
                    ViewSettings, compact_color_strengths, resolved_color_strengths, validate_atom_selection_settings)
from .bond_rules import AtomBondOverride, BondPairRule, BondStrokeStyle, normalize_element_pair
from .periodic_display import CellPeriodicSettings, PeriodicRange
from .view_state import CameraState, Viewport
from .state import VisualizationState, apply_portable_style
from .i18n import LocalizedError
from .interface_surface import SurfaceSettings
from .trajectory.snapshot import TrajectorySnapshot


SCHEMA_VERSION = 7
SOURCE_NAME_MAX_LENGTH = 255
_MEIA_VERSION = re.compile(r"\d+\.\d+\.\d+\Z")  # X.Y.Z 形式的应用版本号；不要求与运行版本一致
_ROOT_KEYS = {"schema_version", "preset_kind", "name", "created_at", "meia_version", "view", "size_profiles",
              "atoms", "bonds", "cell_periodic", "export"}


class PresetError(LocalizedError):
    """预设无效或与当前严格契约不兼容；``message_key`` 必填。"""

    def __init__(self, technical_message: str, *, message_key: str, message_params: Mapping[str, object] | None = None):
        super().__init__(technical_message, message_key=message_key, message_params=message_params)


def _fail(message: str, key: str, **params: object) -> NoReturn:
    """以稳定翻译键抛出 PresetError；``message`` 只用于技术诊断。"""
    raise PresetError(message, message_key=key, message_params=params)


def _require(condition: object, label: str, expected: str) -> None:
    """断言字段 ``label`` 的类型为 ``expected``。"""
    if not condition:
        _fail(f"{label} 必须包含 {expected}", "preset.type_required", field=label, expected=expected)


# ---------------------------------------------------------------------------
# 标量与容器校验：类型、取值范围与容器形状，错误均带稳定翻译键。
# ---------------------------------------------------------------------------


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{label}必须是数值", "preset.number_required", field=label, value=repr(value))
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{label}必须是有限数值", "preset.finite_required", field=label, value=repr(value))
    return result


def _positive_number(value: object, label: str) -> float:
    result = _number(value, label)
    if result <= 0:
        _fail(f"{label}必须大于 0", "preset.positive_required", field=label, value=repr(value))
    return result


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{label}必须是整数", "preset.integer_required", field=label, value=repr(value))
    return value


def _positive_integer(value: object, label: str) -> int:
    if _integer(value, label) <= 0:
        _fail(f"{label} 必须大于 0", "preset.positive_integer_required", field=label, value=repr(value))
    return value


def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        _fail(f"{label}必须是布尔值", "preset.boolean_required", field=label, value=repr(value))
    return value


def _nonempty_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{label}必须是非空字符串", "preset.string_required", field=label, value=repr(value))
    return value.strip()


def _identity(value: object, label: str) -> object:
    """不校验，原样交给数据类自身的 ``__post_init__`` 报错。"""
    return value


def _export_format(value: object, label: str) -> str:
    export_format = _nonempty_string(value, label).lower()
    if export_format not in {"svg", "png", "pdf"}:
        _fail(f"不支持的导出格式：{export_format!r}", "preset.invalid_export_format", value=repr(export_format))
    return export_format


def _positive_number_mapping(value: object, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        _fail(f"{label} 必须是 JSON 对象", "preset.object_required", field=label)
    return {key: _positive_number(item, f"{label}.{key}") for key, item in value.items()}


def _object(value: object, label: str, required: set[str], allowed: set[str] | None = None) -> Mapping[str, Any]:
    """严格对象：``required`` 之外的键一律视为未知字段；``allowed`` 列出可省略的可选键。"""
    if not isinstance(value, Mapping):
        _fail(f"{label} 必须是 JSON 对象", "preset.object_required", field=label)
    missing, unknown = sorted(required - set(value)), sorted(set(value) - (required if allowed is None else allowed))
    if missing:
        _fail(f"{label} 缺少字段：{', '.join(missing)}", "preset.missing_fields", field=label, fields=", ".join(missing))
    if unknown:
        _fail(f"{label} 包含未知字段：{', '.join(unknown)}", "preset.unknown_fields", field=label, fields=", ".join(unknown))
    return value


def _array(value: object, label: str) -> list[Any]:
    if not isinstance(value, list):
        _fail(f"{label} 必须是数组", "preset.array_required", field=label)
    return value


def _two_elements(value: object, label: str) -> tuple[str, str]:
    if not isinstance(value, list) or len(value) != 2 or not all(isinstance(item, str) for item in value):
        _fail(f"{label} 必须是两个元素符号的数组", "preset.element_pair_required", field=label)
    return value[0], value[1]


def _numeric_matrix(value: object, label: str, shape: tuple[int, ...], shape_key: str, **params: object) -> np.ndarray:
    """数值矩阵：先可转换、再形状、最后全有限。"""
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        _fail(f"{label} 必须是数值矩阵", "preset.numeric_matrix_required", field=label)
    if matrix.shape != shape:
        _fail(f"{label} 形状必须为 {shape}", shape_key, shape=repr(matrix.shape), **params)
    if not np.isfinite(matrix).all():
        _fail(f"{label} 必须只包含有限数值", "preset.finite_matrix_required", field=label)
    return matrix


def _reject_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"JSON 对象包含重复字段：{key}", "preset.duplicate_field", field=key)
        result[key] = value
    return result


def _ordered_element_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    """按原子序数编码元素映射，保证跨会话字节稳定。"""
    return {symbol: values[symbol] for symbol in sorted(values, key=atomic_numbers.__getitem__)}


# ---------------------------------------------------------------------------
# 声明式 codec：同一份字段声明驱动容器形状检查、分阶段严格解析与稳定编码。
# ---------------------------------------------------------------------------

_LAST_STAGE = 3  # 取值校验分 0–3 四个阶段；未标注 ``stage`` 的声明继承父阶段，根默认为最后一个阶段


class _Spec:
    """一个 JSON 位置的声明；``attr`` 是对应的数据类属性名，留空表示与 JSON 键同名。"""

    label: str
    attr: str = ""
    flat: bool = False
    stage: int | None = None
    optional: bool = False  # 可选键：缺省时取 ``default``，等于 ``default`` 时不写出
    default: Any = None

    def at(self, inherited: int) -> int:
        return inherited if self.stage is None else self.stage

    def reaches(self, stage: int, inherited: int) -> bool:
        """子树里是否有恰好属于该阶段的声明。"""
        return self.at(inherited) == stage

    def parse_stage(self, value: Any, stage: int, inherited: int) -> None:
        """叶子与数组：只在自己的阶段解析。"""
        if self.at(inherited) == stage:
            self.parse(value)

    def parse(self, value: object) -> object:
        raise NotImplementedError

    def dump(self, value: object) -> object:
        raise NotImplementedError


class _Leaf(_Spec):
    """标量：``read(value, label)`` 校验并转换，``write`` 编码（默认原样）。"""

    def __init__(self, label: str, read: Callable[[object, str], Any], write: Callable[[Any], Any] | None = None,
                 attr: str = "", stage: int | None = None, optional: bool = False, default: Any = None):
        self.label, self.read, self.write, self.attr, self.stage = label, read, write or (lambda value: value), attr, stage
        self.optional, self.default = optional, default

    def parse(self, value: object) -> object:
        return self.read(value, self.label)

    def dump(self, value: object) -> object:
        return self.write(value)


class _Obj(_Spec):
    """对象：声明的键全部必需且不接受未知键；``strict=False`` 时只要求是对象。

    ``make`` 以 JSON 键为关键字参数构造数据类（嵌套数据类改用 ``attr``）；``flat`` 表示子字段直接对应
    父数据类的属性（cell_periodic.ranges → a/b/c）；``order`` 只调整校验顺序，编码顺序始终是声明顺序。
    """

    def __init__(self, label: str, spec_fields: dict[str, _Spec], *, make: Callable[..., Any] | None = None,
                 attr: str = "", strict: bool = True, flat: bool = False, stage: int | None = None,
                 write: Callable[[Any], Any] | None = None, order: Sequence[str] | None = None,
                 invalid: Callable[[dict[str, Any]], PresetError] | None = None):
        self.label, self.fields, self.make, self.attr, self.write, self.invalid = label, spec_fields, make, attr, write, invalid
        self.strict, self.flat, self.stage = strict, flat, stage
        self.order = tuple(spec_fields) if order is None else order

    def container_shape(self, value: object) -> None:
        """只检查本节点自身的形状（类型、必需键、未知键），不下钻。"""
        if self.strict:
            _object(value, self.label, {key for key, spec in self.fields.items() if not spec.optional}, set(self.fields))
        elif not isinstance(value, Mapping):
            _fail(f"{self.label} 必须是 JSON 对象", "preset.object_required", field=self.label)

    def reaches(self, stage: int, inherited: int) -> bool:
        own = self.at(inherited)
        return own == stage or (own > stage and any(spec.reaches(stage, own) for spec in self.fields.values()))

    def parse_stage(self, value: Any, stage: int, inherited: int) -> None:
        own = self.at(inherited)
        if own == stage:
            self.parse(value)  # 整棵子树都属于本阶段：完整解析并构造
        elif self.reaches(stage, inherited):
            self.container_shape(value)
            for key, spec in self.fields.items():
                if key in value or not spec.optional:
                    spec.parse_stage(value[key], stage, own)

    def parse(self, value: object) -> object:
        self.container_shape(value)
        if not self.fields:  # 自由对象：原样交给数据类校验
            return dict(value)
        parsed = {key: self.fields[key].parse(value[key]) if key in value or not self.fields[key].optional
                  else self.fields[key].default
                  for key in self.order}
        if self.make is None:
            return parsed
        kwargs = {(spec.attr or key) if isinstance(spec, _Obj) else key: parsed[key]
                  for key, spec in self.fields.items() if not spec.flat}
        for key, spec in self.fields.items():
            if spec.flat:
                kwargs.update(parsed[key])
        try:
            return self.make(**kwargs)
        except PresetError:
            raise
        except (TypeError, ValueError) as exc:
            if self.invalid is None:
                raise
            raise self.invalid(parsed) from exc

    def dump(self, value: Any) -> dict[str, Any]:
        if self.write is not None:
            return self.write(value)
        return {key: spec.dump(value if spec.flat else getattr(value, spec.attr or key))
                for key, spec in self.fields.items() if not spec.optional or getattr(value, spec.attr or key) != spec.default}


class _Arr(_Spec):
    """数组：``item(label)`` 返回带下标标签的元素声明；``check`` 约束整表，``duplicate`` 拒绝重复项。"""

    def __init__(self, label: str, item: Callable[[str], _Spec], *, stage: int | None = None,
                 check: Callable[[tuple[Any, ...]], None] | None = None,
                 duplicate: tuple[str, str, Callable[[Any], Any], Callable[[Any], str]] | None = None):
        # duplicate: (翻译键, 参数名, 取键, 展示)；按元素顺序在重复项处立即报错。
        self.label, self.item, self.stage, self.check, self.duplicate = label, item, stage, check, duplicate

    def parse(self, value: object) -> tuple[Any, ...]:
        key, param, identify, show = self.duplicate or (None, None, None, None)
        seen: set[Any] = set()
        items = []
        for index, raw in enumerate(_array(value, self.label)):
            item = self.item(f"{self.label}[{index}]").parse(raw)
            if identify is not None:
                if identify(item) in seen:
                    _fail(f"{self.label} 包含重复项：{show(identify(item))}", key, **{param: show(identify(item))})
                seen.add(identify(item))
            items.append(item)
        if self.check is not None:
            self.check(tuple(items))
        return tuple(items)

    def dump(self, value: Any) -> list[Any]:
        return [self.item(self.label).dump(entry) for entry in value]


_raw = partial(_Leaf, read=_identity)  # 原样交给数据类校验
_visibility = partial(_Leaf, read=_identity, write=lambda value: value.value)
_element_pair = partial(_Leaf, read=_two_elements, write=list, attr="pair")
_D, _H, _A = "bonds.pair_rule_defaults.", "bonds.hydrogen_bonds.", "atom_selection."
_DUPLICATE_MULTIPLIER = ("preset.duplicate_pair_multiplier", "pair", lambda item: item[:2], "–".join)


def _vector(label: str) -> _Obj:
    return _Obj(label, {axis: _Leaf(f"{label}.{axis}", _number) for axis in "xyz"})


def _overrides(label: str) -> _Leaf:
    return _Leaf(f"{label}.reference_overrides_angstrom", _positive_number_mapping, _ordered_element_mapping)


def _profile(label: str, make: Callable[..., Any], extra: dict[str, _Leaf] | None = None) -> _Obj:
    """尺寸剖面：global_scale、reference_overrides_angstrom、bond_width_ratio，``extra`` 插在其间。"""
    fields_ = {"global_scale": _Leaf(f"{label}.global_scale", _positive_number), **(extra or {}),
               "reference_overrides_angstrom": _overrides(label),
               "bond_width_ratio": _Leaf(f"{label}.bond_width_ratio", _positive_number)}
    return _Obj(label, fields_, make=make)


def _periodic_range(label: str) -> _Obj:
    return _Obj(label, {"start": _Leaf(f"{label}.start", _integer), "end": _Leaf(f"{label}.end", _integer)}, make=PeriodicRange)


def _multiplier(label: str) -> _Obj:
    return _Obj(label, {"elements": _element_pair(f"{label}.elements"), "multiplier": _Leaf(f"{label}.multiplier", _positive_number)},
                make=lambda elements, multiplier: (*normalize_element_pair(*elements), multiplier),
                write=lambda item: {"elements": list(item[:2]), "multiplier": item[2]})


def _bond_pair_rule(elements, enabled, participates_in_periodic_unwrap, min_distance_angstrom, max_distance_angstrom):
    return BondPairRule(elements[0], elements[1], min_distance_angstrom, max_distance_angstrom, enabled=enabled,
                        participates_in_periodic_unwrap=participates_in_periodic_unwrap)


def _pair_rule(label: str) -> _Obj:
    return _Obj(label, {
        "elements": _element_pair(f"{label}.elements"),
        "enabled": _Leaf(f"{label}.enabled", _boolean),
        "participates_in_periodic_unwrap": _Leaf(f"{label}.participates_in_periodic_unwrap", _boolean),
        "min_distance_angstrom": _Leaf(f"{label}.min_distance_angstrom", _number, attr="min_distance"),
        "max_distance_angstrom": _Leaf(f"{label}.max_distance_angstrom", _number, attr="max_distance"),
    }, order=("elements", "min_distance_angstrom", "max_distance_angstrom", "enabled", "participates_in_periodic_unwrap"),
       make=_bond_pair_rule)


def _invalid_rotation(parsed: dict[str, Any]) -> PresetError:
    rotation = parsed["rotation"]
    return PresetError(f"非法视角旋转：{rotation!r}", message_key="preset.invalid_rotation", message_params={"value": repr(rotation)})


# 通用风格的六个节：声明顺序即编码顺序；stage 0 元素对乘数与成键规则 → 1 视角与尺寸剖面 → 2 导出格式与 dpi。
_STYLE = _Obj("preset", {
    "view": _Obj("view", {
        "rotation": _Leaf("view.rotation", _nonempty_string),
        "camera": _Obj("view.camera", {**{group: _vector(f"view.camera.{group}") for group in ("eye", "up", "center")},
                                       "projection": _Obj("view.camera.projection", {"type": _raw("view.camera.projection.type")})},
                       make=lambda **parts: CameraState.from_mapping(parts), write=lambda camera: camera.to_plotly_dict()),
    }, stage=1, make=ViewSettings, invalid=_invalid_rotation),
    "size_profiles": _Obj("size_profiles", {
        "active_mode": _Leaf("size_profiles.active_mode", _identity, lambda mode: mode.value),
        "covalent": _profile("size_profiles.covalent", CovalentSizeProfile),
        "uniform": _profile("size_profiles.uniform", UniformSizeProfile, {
            "reference_radius_angstrom": _Leaf("size_profiles.uniform.reference_radius_angstrom", _positive_number)}),
    }, stage=1, make=SizeProfileSettings),
    "atoms": _Obj("atoms", {
        "outline_width": _Leaf("atoms.outline_width", _number),
        "element_colors": _Obj("atoms.element_colors", {}, strict=False, write=_ordered_element_mapping),
        "element_colors_3d": _Leaf("atoms.element_colors_3d", _identity, _ordered_element_mapping,
                                   optional=True, default={}),
        "brightness_3d": _Leaf("atoms.brightness_3d", _number, optional=True, default=0.97),
        "depth_fade": _Leaf("atoms.depth_fade", _number, optional=True, default=0.93),
        "show_legend": _Leaf("atoms.show_legend", _boolean, optional=True, default=True),
    }, make=AtomCellSettings, attr="atom_cell"),
    "bonds": _Obj("bonds", {
        "draw_bonds": _Leaf("bonds.draw_bonds", _boolean),
        "style": _Obj("bonds.style", {"stroke_width": _Leaf("bonds.style.stroke_width", _number),
                                      "stroke_color": _raw("bonds.style.stroke_color")}, make=BondStrokeStyle),
        "pair_rule_defaults": _Obj("bonds.pair_rule_defaults", {
            "bond_cutoff": _Leaf(f"{_D}bond_cutoff", _positive_number),
            "long_distance_threshold_angstrom": _Leaf(f"{_D}long_distance_threshold_angstrom", _positive_number),
            "pair_distance_multipliers": _Arr(f"{_D}pair_distance_multipliers", _multiplier, stage=0,
                                              duplicate=_DUPLICATE_MULTIPLIER),
        }, make=PairRuleDefaults, attr="defaults"),
        "hydrogen_bonds": _Obj("bonds.hydrogen_bonds", {
            "draw": _Leaf(f"{_H}draw", _boolean),
            "max_hydrogen_oxygen_distance_angstrom": _Leaf(f"{_H}max_hydrogen_oxygen_distance_angstrom", _positive_number,
                                                           attr="max_hydrogen_oxygen_distance"),
            "min_angle_degrees": _Leaf(f"{_H}min_angle_degrees", _number),
        }, make=lambda draw, max_hydrogen_oxygen_distance_angstrom, min_angle_degrees: HydrogenBondSettings(
            draw, max_hydrogen_oxygen_distance_angstrom, min_angle_degrees)),
        "pair_rules": _Arr("bonds.pair_rules", _pair_rule, stage=0),
    }, make=BondModuleSettings),
    "cell_periodic": _Obj("cell_periodic", {
        "show_unit_cell": _Leaf("cell_periodic.show_unit_cell", _integer),
        "unwrap_bonded_groups": _Leaf("cell_periodic.unwrap_bonded_groups", _boolean),
        # 可选键：旧文件缺省为不显示；等于缺省值时不写出，旧文件的再序列化字节保持不变。
        "show_axes": _Leaf("cell_periodic.show_axes", _boolean, optional=True, default=False),
        "wrap_into_cell": _Leaf("cell_periodic.wrap_into_cell", _boolean, optional=True, default=False),
        "ranges": _Obj("cell_periodic.ranges", {axis: _periodic_range(f"cell_periodic.ranges.{axis}") for axis in "abc"}, flat=True),
    }, make=CellPeriodicSettings),
    "export": _Obj("export", {
        "format": _Leaf("export.format", _export_format, stage=2),
        "dpi": _Leaf("export.dpi", _positive_integer, stage=2),
        "transparent": _Leaf("export.transparent", _boolean),
    }, make=ExportSettings),
}, strict=False, make=lambda **parts: PortableStyle(**parts))

# 旧解析顺序：先按此顺序只检查各固定节自身的容器形状，再分阶段校验取值。
_EARLY_SHAPE = ("view", "size_profiles", "size_profiles.covalent", "size_profiles.uniform", "atoms",
                "atoms.element_colors", "cell_periodic", "cell_periodic.ranges", "bonds", "bonds.style",
                "bonds.pair_rule_defaults", "bonds.hydrogen_bonds", "export")


def _decode_style(root: Mapping[str, Any]) -> PortableStyle:
    """保持既有报错顺序：固定节形状 → 阶段 0–2 的取值 → 其余取值与构造（重复校验无副作用）。"""
    for path in _EARLY_SHAPE:
        node, part = _STYLE, root
        for key in path.split("."):
            node, part = node.fields[key], part[key]
        node.container_shape(part)
    for stage in range(_LAST_STAGE):
        _STYLE.parse_stage(root, stage, _LAST_STAGE)
    return _STYLE.parse(root)


def _check_strengths(items: Sequence[AtomColorStrength], symbols: Sequence[str]) -> None:
    """展开的色彩强度必须逐原子对应结构且不重复；越界与元素不匹配沿用数据层的错误类型。"""
    seen: set[int] = set()
    for item in items:
        if item.atom_index >= len(symbols):
            raise ValueError(f"原子序号 #{item.atom_index + 1} 超出当前构型范围")
        if symbols[item.atom_index] != item.atom_symbol:
            raise ValueError(f"原子 #{item.atom_index + 1} 的元素不匹配：预设为 {item.atom_symbol}，当前为 {symbols[item.atom_index]}")
        if item.atom_index in seen:
            _fail(f"atom_selection.color_strengths 包含重复原子：#{item.atom_index + 1}",
                  "preset.duplicate_color_strength_index", indices=f"#{item.atom_index + 1}")
        seen.add(item.atom_index)


def _selection_settings(symbols: Sequence[str], **parsed: Any) -> AtomSelectionSettings:
    """v7 的 color_strengths 是逐原子展开的绝对值，这里重新压缩为运行语义。"""
    parsed["selected_atom_indices"] = parsed.pop("selected_indices")
    expanded = np.ones(len(symbols), dtype=float)
    for item in parsed.pop("color_strengths"):
        expanded[item.atom_index] = item.strength
    default, compact = compact_color_strengths(symbols, expanded)
    return AtomSelectionSettings(**parsed, color_strengths=compact, default_color_strength=default)


def _bond_override(atom_index, atom_symbol, elements, visibility):
    return AtomBondOverride(atom_index, atom_symbol, elements[0], elements[1], visibility)


def _atom_item(label: str, make: Callable[..., Any], **extra: Callable[[str], _Spec]) -> _Obj:
    """按文件顺序定位的单个原子记录；取值原样交给数据类校验。"""
    return _Obj(label, {"atom_index": _raw(f"{label}.atom_index"), "atom_symbol": _raw(f"{label}.atom_symbol"),
                        **{key: spec(f"{label}.{key}") for key, spec in extra.items()}}, make=make)


def _atom_selection(symbols: Sequence[str]) -> _Obj:
    return _Obj("atom_selection", {
        "selected_indices": _Arr(f"{_A}selected_indices", _raw),
        "fade_exempt_indices": _Leaf(
            f"{_A}fade_exempt_indices",
            lambda value, label: tuple(_integer(i, label) for i in _array(value, label)),
            list, optional=True, default=(),
        ),
        "color_overrides": _Arr(f"{_A}color_overrides", lambda at: _atom_item(at, AtomColorOverride, color=_raw)),
        "color_strengths": _Arr(f"{_A}color_strengths", lambda at: _atom_item(at, AtomColorStrength, strength=_raw),
                                check=partial(_check_strengths, symbols=symbols)),
        "bond_overrides": _Arr(f"{_A}bond_overrides", lambda at: _atom_item(at, _bond_override, elements=_element_pair,
                                                                            visibility=_visibility)),
        "hidden_atoms": _Arr(f"{_A}hidden_atoms", lambda at: _atom_item(
            at, HiddenAtom, replica=lambda label: _Leaf(
                label, lambda v, name: tuple(_array(v, name)), list, optional=True))),
        "selected_replicas": _Leaf(
            f"{_A}selected_replicas",
            lambda v, name: tuple((i, (a, b, c)) for i, a, b, c in
                                  (_array(row, name) for row in _array(v, name))),
            lambda keys: [[i, *shift] for i, shift in keys], optional=True, default=(),
        ),
        "hydrogen_bond_overrides": _Arr(f"{_A}hydrogen_bond_overrides",
                                        lambda at: _atom_item(at, AtomHydrogenBondOverride, visibility=_visibility)),
    }, make=partial(_selection_settings, symbols=symbols))


def _selection_mapping(settings: AtomSelectionSettings, symbols: Sequence[str] | None) -> dict[str, Any]:
    """编码原子选择；给出 ``symbols`` 时按 v7 展开色彩强度，否则用紧凑运行语义（含默认强度）。"""
    lists = _atom_selection(()).fields
    strengths = settings.color_strengths
    if symbols is not None:
        strengths = [AtomColorStrength(index, symbols[index], float(strength))
                     for index, strength in enumerate(resolved_color_strengths(settings, len(symbols))) if strength != 1.0]
    mapping = {"selected_indices": list(settings.selected_atom_indices),
               "color_overrides": lists["color_overrides"].dump(settings.color_overrides)}
    if settings.selected_replicas:
        mapping["selected_replicas"] = lists["selected_replicas"].dump(settings.selected_replicas)
    if settings.fade_exempt_indices:
        mapping["fade_exempt_indices"] = list(settings.fade_exempt_indices)
    if symbols is None:
        mapping["default_color_strength"] = settings.default_color_strength
    mapping["color_strengths"] = lists["color_strengths"].dump(strengths)
    for key in ("bond_overrides", "hidden_atoms", "hydrogen_bond_overrides"):
        mapping[key] = lists[key].dump(getattr(settings, key))
    return mapping


# ---------------------------------------------------------------------------
# 公共数据类。
# ---------------------------------------------------------------------------


class PresetKind(str, Enum):
    """v7 JSON 的两种用户可见预设类型。"""

    STYLE = "style"
    WORKSPACE_SNAPSHOT = "workspace_snapshot"


def _schema_version(value: object, label: str) -> int:
    version = _integer(value, label)
    if version != SCHEMA_VERSION:
        _fail(f"v7 预设的 schema_version 必须是 {SCHEMA_VERSION}", "preset.unsupported_schema",
              version=repr(version), supported=SCHEMA_VERSION)
    return version


def _preset_kind(value: object, label: str) -> PresetKind:
    try:
        return PresetKind(value)
    except (TypeError, ValueError):
        _fail(f"非法预设类型：{value!r}", "preset.invalid_kind", value=repr(value))


def _created_at(value: object, label: str) -> str:
    created_at = _nonempty_string(value, label)
    # Python 3.10 的 fromisoformat 不认末尾 Z，校验时先规范为 +00:00。
    normalized = created_at[:-1] + "+00:00" if created_at.endswith("Z") else created_at
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        _fail("创建时间必须是 ISO 8601 格式", "preset.created_at_iso", value=repr(created_at))
    return created_at


def _meia_version(value: object, label: str) -> str:
    meia_version = _nonempty_string(value, label)
    if not _MEIA_VERSION.fullmatch(meia_version):
        _fail(f"MEIA 版本必须是 X.Y.Z 形式：{meia_version!r}", "preset.invalid_meia_version", value=repr(meia_version))
    return meia_version


_METADATA = _Obj("metadata", {
    "schema_version": _Leaf("schema_version", _schema_version),
    "preset_kind": _Leaf("preset_kind", _preset_kind, lambda kind: kind.value),
    "name": _Leaf("name", _nonempty_string),
    "created_at": _Leaf("created_at", _created_at),
    "meia_version": _Leaf("meia_version", _meia_version),
}, strict=False, make=lambda **values: PresetMetadata(**values))


@dataclass(frozen=True)
class PresetMetadata:
    """v7 通用根元数据；取值规则见 ``_METADATA``。"""

    schema_version: int
    preset_kind: PresetKind
    name: str
    created_at: str
    meia_version: str

    def __post_init__(self) -> None:
        raw = {item.name: getattr(self, item.name) for item in fields(self)}
        for key, spec in _METADATA.fields.items():  # 与 JSON 解析共用同一份取值规则
            object.__setattr__(self, key, spec.parse(raw[key]))


def _validate_complete_palette(style: PortableStyle) -> None:
    actual = set(style.atom_cell.element_colors)
    expected = set(chemical_symbols[1:119])
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    if missing or extra:
        details = ([f"缺少元素 {', '.join(missing)}"] if missing else []) + ([f"非法元素 {', '.join(extra)}"] if extra else [])
        _fail("元素配色必须完整覆盖周期表：" + "；".join(details), "preset.incomplete_palette",
              missing=", ".join(missing) or "none", extra=", ".join(extra) or "none")


@dataclass(frozen=True)
class SnapshotStructure:
    """工作状态快照内嵌的规范化 ASE 结构。"""

    source_name: str
    symbols: tuple[str, ...]
    positions_angstrom: tuple[tuple[float, float, float], ...]
    cell_angstrom: tuple[tuple[float, float, float], ...]
    pbc: tuple[bool, bool, bool]

    def __post_init__(self) -> None:
        source_name = _nonempty_string(self.source_name, "structure.source_name")
        # 来源名只允许是不含路径分隔符和控制字符的文件名。
        if (len(source_name) > SOURCE_NAME_MAX_LENGTH or source_name == "."
                or any(unicodedata.category(char) == "Cc" or char in "/\\" for char in source_name)):
            _fail("structure.source_name 必须是不含路径分隔符和控制字符的文件名", "preset.invalid_source_name",
                  value=repr(self.source_name))
        if not isinstance(self.symbols, (tuple, list)):
            _fail("structure.symbols 必须是元素符号数组", "preset.symbols_required")
        symbols = tuple(self.symbols)
        for symbol in symbols:
            if not isinstance(symbol, str) or symbol not in atomic_numbers:
                _fail(f"structure.symbols 包含非法元素：{symbol!r}", "preset.invalid_symbol",
                      field="structure.symbols", value=repr(symbol))
        positions = _numeric_matrix(self.positions_angstrom, "structure.positions_angstrom", (len(symbols), 3),
                                    "preset.positions_shape", count=len(symbols))
        cell = _numeric_matrix(self.cell_angstrom, "structure.cell_angstrom", (3, 3), "preset.matrix_shape",
                               field="structure.cell_angstrom", expected="(3, 3)")
        if (not isinstance(self.pbc, (tuple, list)) or len(self.pbc) != 3
                or not all(isinstance(value, bool) for value in self.pbc)):
            _fail("structure.PBC 必须是三个布尔值", "preset.pbc_required")
        object.__setattr__(self, "source_name", source_name)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "positions_angstrom", tuple(tuple(map(float, row)) for row in positions))
        object.__setattr__(self, "cell_angstrom", tuple(tuple(map(float, row)) for row in cell))
        object.__setattr__(self, "pbc", tuple(self.pbc))

    @classmethod
    def from_atoms(cls, atoms: Atoms, source_name: str) -> "SnapshotStructure":
        _require(isinstance(atoms, Atoms), "structure", "ASE Atoms")
        return cls(
            source_name=source_name,
            symbols=tuple(atoms.get_chemical_symbols()),
            positions_angstrom=tuple(tuple(float(value) for value in row) for row in atoms.positions),
            cell_angstrom=tuple(tuple(float(value) for value in row) for row in atoms.cell.array),
            pbc=tuple(bool(value) for value in atoms.pbc),
        )

    def to_atoms(self) -> Atoms:
        return Atoms(symbols=list(self.symbols), positions=np.asarray(self.positions_angstrom, dtype=float),
                     cell=np.asarray(self.cell_angstrom, dtype=float), pbc=list(self.pbc))


def _expected_kind(actual: PresetKind, expected: PresetKind) -> PresetError:
    return PresetError(f"预设类型必须是 {expected.value}", message_key="preset.expected_kind",
                       message_params={"expected": expected.value, "actual": actual.value})


@dataclass(frozen=True)
class StylePreset:
    """不包含结构或具体原子设置的 v7 通用风格。"""

    metadata: PresetMetadata
    style: PortableStyle

    def __post_init__(self) -> None:
        _require(isinstance(self.metadata, PresetMetadata), "metadata", "PresetMetadata")
        if self.metadata.preset_kind is not PresetKind.STYLE:
            raise _expected_kind(self.metadata.preset_kind, PresetKind.STYLE)
        _require(isinstance(self.style, PortableStyle), "style", "PortableStyle")
        _validate_complete_palette(self.style)


@dataclass(frozen=True)
class WorkspaceSnapshot:
    """包含规范化结构和具体原子状态的 v7 工作状态快照。"""

    metadata: PresetMetadata
    structure: SnapshotStructure
    state: VisualizationState
    trajectory: TrajectorySnapshot | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.metadata, PresetMetadata), "metadata", "PresetMetadata")
        if self.metadata.preset_kind is not PresetKind.WORKSPACE_SNAPSHOT:
            raise _expected_kind(self.metadata.preset_kind, PresetKind.WORKSPACE_SNAPSHOT)
        _require(isinstance(self.structure, SnapshotStructure), "structure", "SnapshotStructure")
        if self.trajectory is not None:
            _require(isinstance(self.trajectory, TrajectorySnapshot), "trajectory", "TrajectorySnapshot")
        _require(isinstance(self.state, VisualizationState), "state", "VisualizationState")
        _validate_complete_palette(self.state.style)
        atoms = self.structure.to_atoms()
        pairs = tuple(rule.pair for rule in self.state.style.bonds.pair_rules)
        try:
            validate_atom_selection_settings(atoms, self.state.atom_selection, pairs)
            if any(i >= len(atoms) for i in self.state.surface.indices):
                raise ValueError("surface atom index out of range")
        except LocalizedError as exc:
            raise PresetError(str(exc), message_key=exc.message_key or "preset.invalid_value",
                              message_params=exc.message_params) from exc
        except (TypeError, ValueError) as exc:
            _fail(str(exc), "preset.invalid_value_type", error_type=type(exc).__name__)


# ---------------------------------------------------------------------------
# 编码。
# ---------------------------------------------------------------------------


def visual_state_fingerprint(state: VisualizationState) -> str:
    """返回与对象身份无关的完整可视化状态指纹。"""
    if not isinstance(state, VisualizationState):
        raise TypeError("可视化状态必须是 VisualizationState")
    payload = {"style": _STYLE.dump(state.style), "interface_surface": asdict(state.surface),
               "atom_selection": _selection_mapping(state.atom_selection, None)}
    if state.viewport is not None:
        payload["viewport"] = asdict(state.viewport)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _encode_preset(root: Mapping[str, Any]) -> str:
    try:
        return json.dumps(root, ensure_ascii=False, sort_keys=False, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        _fail(f"预设无法编码为 JSON：{exc}", "preset.encode_failed", error_type=type(exc).__name__, detail=str(exc))


def style_preset_to_json(preset: StylePreset) -> str:
    """编码不带任何结构或原子索引的 v7 通用风格。"""
    _require(isinstance(preset, StylePreset), "preset", "StylePreset")
    return _encode_preset(_METADATA.dump(preset.metadata) | _STYLE.dump(preset.style))


def workspace_snapshot_to_json(snapshot: WorkspaceSnapshot) -> str:
    """编码可精确恢复内存结构的 v7 工作状态快照。"""
    _require(isinstance(snapshot, WorkspaceSnapshot), "snapshot", "WorkspaceSnapshot")
    root = _METADATA.dump(snapshot.metadata) | _STYLE.dump(snapshot.state.style)
    if snapshot.state.surface != SurfaceSettings():  # 默认曲面不写出
        root["interface_surface"] = asdict(snapshot.state.surface)
    if snapshot.state.viewport is not None:
        root["viewport"] = asdict(snapshot.state.viewport)
    if snapshot.trajectory is not None:
        root["trajectory"] = asdict(snapshot.trajectory)
    structure = snapshot.structure
    root["structure"] = {
        "source_name": structure.source_name,
        "symbols": list(structure.symbols),
        "positions_angstrom": [list(row) for row in structure.positions_angstrom],
        "cell_angstrom": [list(row) for row in structure.cell_angstrom],
        "pbc": list(structure.pbc),
    }
    root["atom_selection"] = _selection_mapping(snapshot.state.atom_selection, structure.symbols)
    return _encode_preset(root)


# ---------------------------------------------------------------------------
# 解析。
# ---------------------------------------------------------------------------


def _parse_structure(value: object) -> SnapshotStructure:
    structure = _object(value, "structure", {"source_name", "symbols", "positions_angstrom", "cell_angstrom", "pbc"})
    return SnapshotStructure(structure["source_name"], structure["symbols"], structure["positions_angstrom"],
                             structure["cell_angstrom"], structure["pbc"])


def parse_preset(payload: str | bytes) -> StylePreset | WorkspaceSnapshot:
    """严格解析 v7 通用风格或工作状态快照。"""
    try:
        if isinstance(payload, bytes):
            payload = payload.decode("utf-8")
        if not isinstance(payload, str):
            raise TypeError("payload must be str or bytes")
        root_value = json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
    except PresetError:
        raise
    except (UnicodeDecodeError, TypeError, json.JSONDecodeError) as exc:
        _fail(f"预设 JSON 无效：{exc}", "preset.invalid_json", detail=str(exc))
    if not isinstance(root_value, Mapping):
        _fail("预设必须是 JSON 对象", "preset.root_object_required")

    version = root_value.get("schema_version")
    if version != SCHEMA_VERSION:
        _fail(f"不支持的预设格式版本：{version!r}；仅支持 v7", "preset.unsupported_schema",
              version=repr(version), supported=SCHEMA_VERSION)
    value = root_value.get("preset_kind")
    try:
        kind = PresetKind(value)
    except (TypeError, ValueError):
        _fail(f"非法预设类型：{value!r}", "preset.invalid_kind", value=repr(value))
    is_snapshot = kind is PresetKind.WORKSPACE_SNAPSHOT
    try:
        # 只有工作状态快照可以携带结构与原子选择；interface_surface 对两者都是可选键。
        optional = {"interface_surface", "viewport", "trajectory"} if is_snapshot else {"interface_surface"}
        root = _object(root_value, "preset", _ROOT_KEYS | ({"structure", "atom_selection"} if is_snapshot else set())
                       | (optional & root_value.keys()))
        if not is_snapshot:
            return StylePreset(_METADATA.parse(root), _decode_style(root))  # 元数据先于风格校验
        style = _decode_style(root)
        structure = _parse_structure(root["structure"])
        surface = SurfaceSettings()
        if "interface_surface" in root:
            raw_surface = root["interface_surface"]
            if isinstance(raw_surface, Mapping):  # 旧快照的可选显示参数补默认值
                raw_surface = {"svg_detail": surface.svg_detail, **raw_surface}
                # Early trajectory snapshots had a separate animation switch.
                _require(type(raw_surface.pop("animate", True)) is bool, "interface_surface.animate", "boolean")
            surface_fields = dict(_object(raw_surface, "interface_surface", set(asdict(surface))))
            surface_fields["indices"] = tuple(_array(surface_fields["indices"], "interface_surface.indices"))
            surface = SurfaceSettings(**surface_fields)
        return WorkspaceSnapshot(
            metadata=_METADATA.parse(root),
            structure=structure,
            trajectory=TrajectorySnapshot.parse(root["trajectory"]) if "trajectory" in root else None,
            state=VisualizationState(style=style, surface=surface,
                                     viewport=Viewport.from_mapping(root["viewport"]) if "viewport" in root else None,
                                     atom_selection=_atom_selection(structure.symbols).parse(root["atom_selection"])),
        )
    except PresetError:
        raise
    except LocalizedError as exc:
        raise PresetError(f"预设内容无效：{exc}", message_key=exc.message_key, message_params=exc.message_params) from exc
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        _fail(f"预设内容无效：{exc}", "preset.invalid_value_type", error_type=type(exc).__name__)


def load_default_style() -> StylePreset:
    """通过与用户上传相同的严格解析器读取内置默认风格。"""
    path = Path(__file__).with_name("defaults") / "default_style.meia.json"
    try:
        preset = parse_preset(path.read_bytes())
    except PresetError:
        raise
    except OSError as exc:
        _fail(f"默认风格无法读取：{path.resolve()}：{exc}", "preset.default_read_failed", path=str(path.resolve()), detail=str(exc))
    if not isinstance(preset, StylePreset):
        _fail(f"默认风格类型错误：{path.resolve()}", "preset.default_kind_invalid", path=str(path.resolve()))
    return preset


def apply_style_preset(current_state: VisualizationState, preset: StylePreset, atoms: Atoms) -> VisualizationState:
    _require(isinstance(preset, StylePreset), "preset", "StylePreset")
    try:
        return apply_portable_style(current_state, preset.style, atoms)
    except LocalizedError as exc:
        raise PresetError(f"通用风格无法应用：{exc}", message_key=exc.message_key or "preset.apply_failed",
                          message_params=exc.message_params) from exc
    except (TypeError, ValueError) as exc:
        _fail(f"通用风格无法应用：{exc}", "preset.apply_failed")
