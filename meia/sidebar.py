"""Streamlit 侧边栏表单适配层：只构造类型化候选值，不直接写渲染状态。

除原子、化学键、晶胞、选择与导出表单外，也承载气液界面曲面的控件与
会话级曲面缓存。表单统一走 :class:`_Form`：进入 ``st.form``、退出时渲染提交
按钮，提交后候选值构造失败只显示本地化错误。数值控件统一从 ``LIMITS`` 取
边界并扩界承接已应用值；清空的输入回退到已应用值并提示。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
import re
from typing import Any, Iterable, Mapping

import plotly.graph_objects as go
import streamlit as st
from ase import Atoms
from ase.data import atomic_numbers

from .state import (AtomSelectionOperation, VisualizationState, apply_atom_selection_operation,
                    parse_atom_index_expression, replace_selected_indices)
from .bond_rules import (BondPairRule, BondSettings, BondStrokeStyle, BondStyle, OverrideVisibility,
                         default_pair_max_distance, normalize_element_pair, resolve_bonds,
                         validate_bond_settings)
from .i18n import I18n, Locale, LocalizedError
from .interface_surface import SurfaceSettings, build_surface
from .periodic_display import (CellPeriodicSettings, PeriodicRange, estimate_periodic_atom_instances,
                               add_shifts, normalize_periodic_settings, primary_cell_offsets)
from .species import SpeciesGroup
from .style import (LIMITS, AtomCellSettings, AtomSelectionSettings, BondModuleSettings, ExportSettings,
                   HydrogenBondSettings, NumericLimit, RadiusMode, SizeProfileSettings,
                   illustrated_color, apply_size_profile_edits, replace_active_bond_width, resolve_active_bond_width,
                   resolve_display_radii, validate_atom_selection_settings)

VISUAL_STATE_KEY = "meia_visual_state"
ATOM_CELL_DRAFT_TOKEN_KEY = "meia_atom_cell_applied_state_token"
ATOM_SELECTION_DRAFT_REVISION_KEY = "meia_selection_draft_revision"
SURFACE_CACHE_KEY = "meia_cached_surface"

# 大体系原子选择的分页模型。
LARGE_SELECTION_THRESHOLD = 1_000
ATOM_SELECTION_PAGE_SIZE = 200

CELL_LABEL_KEYS = {0: "periodic.cell.hidden", 1: "periodic.cell.edges", 2: "periodic.cell.layered"}
PAIR_VISIBILITY_OPTIONS = (
    ("unchanged", None), ("inherit", OverrideVisibility.INHERIT),
    ("show", OverrideVisibility.SHOW), ("hide", OverrideVisibility.HIDE),
)
PAIR_VISIBILITY_VALUES = dict(PAIR_VISIBILITY_OPTIONS)
PAIR_VISIBILITY_CODES = tuple(code for code, _value in PAIR_VISIBILITY_OPTIONS)
COLOR_ACTIONS = ("set", "inherit")
ATOM_VISIBILITY_ACTIONS = ("hide", "show")


def _non_negative_indices(values: Iterable[int], label: str) -> tuple[int, ...]:
    indices = tuple(values)
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices):
        raise ValueError(f"{label} must contain non-negative integer indices")
    return tuple(sorted(set(indices)))


@dataclass(frozen=True)
class AtomSelectionPage:
    atom_count: int
    page_number: int
    page_size: int
    page_count: int
    indices: tuple[int, ...]


def selection_page(
    atom_count: int,
    page_number: int,
    page_size: int = ATOM_SELECTION_PAGE_SIZE,
) -> AtomSelectionPage:
    if isinstance(atom_count, bool) or not isinstance(atom_count, int) or atom_count < 0:
        raise ValueError("atom_count must be a non-negative integer")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if isinstance(page_number, bool) or not isinstance(page_number, int):
        raise ValueError("page_number must be an integer")
    page_count = (atom_count + page_size - 1) // page_size
    if not 1 <= page_number <= page_count:
        raise ValueError(f"page_number must be between 1 and {page_count}")
    start = (page_number - 1) * page_size
    indices = tuple(range(start, min(start + page_size, atom_count)))
    return AtomSelectionPage(atom_count, page_number, page_size, page_count, indices)


def apply_page_selection(
    current_indices: Iterable[int],
    page_selected_indices: Iterable[int],
    action: str,
    *,
    allowed_indices: Iterable[int] | None = None,
) -> tuple[int, ...]:
    current = set(_non_negative_indices(current_indices, "current_indices"))
    page_selected = set(_non_negative_indices(page_selected_indices, "page_selected_indices"))
    if action not in {"add", "remove"}:
        raise ValueError("page selection action must be 'add' or 'remove'")
    if allowed_indices is not None and not page_selected <= set(
        _non_negative_indices(allowed_indices, "allowed_indices")
    ):
        raise ValueError("page selection contains an index outside the active page")
    merged = current | page_selected if action == "add" else current - page_selected
    return tuple(sorted(merged))


def _resolved_i18n(i18n: I18n | None) -> I18n:
    return i18n if i18n is not None else I18n(Locale.ZH_CN)


def _finite(value: object) -> float | None:
    """把控件值或已应用值转成有限 float；空值、布尔及非数值返回 None。"""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bounds_including_values(
    limit: NumericLimit | None,
    *values: object,
) -> tuple[float, float]:
    """以 LIMITS 为常用编辑范围，并扩界承接已应用值及当前控件草稿。

    整数边界保持整型：Streamlit 要求 min/max/value/step 类型一致。
    """
    if limit is None:
        return None, None
    numbers = [number for number in map(_finite, values) if number is not None]
    minimum = min([limit.minimum, *numbers])
    maximum = max([limit.maximum, *numbers])
    if isinstance(limit.minimum, int) and isinstance(limit.maximum, int):
        return int(math.floor(minimum)), int(math.ceil(maximum))
    return float(minimum), float(maximum)


def _slider(label: str, limit: NumericLimit, applied: float, *, key: str):
    """滑块：边界来自 LIMITS 并扩界包含已应用值。"""
    minimum, maximum = _bounds_including_values(limit, applied, st.session_state.get(key))
    return st.slider(label, minimum, maximum, float(applied), limit.step, key=key)


def _number_input(label, limit, applied, *, key, i18n, integer=False, format=None, disabled=False, initial=None):
    """数值输入框：边界来自 LIMITS；清空或非有限时回退到已应用值并提示。"""
    minimum, maximum = _bounds_including_values(limit, applied, st.session_state.get(key), initial)
    raw = st.number_input(
        label, min_value=minimum, max_value=maximum, value=applied if initial is None else initial,
        step=limit.step if limit is not None else 1,
        format=format, key=key, disabled=disabled,
    )
    if _finite(raw) is None:
        st.warning(i18n.text("common.number_fallback", value=applied))
        raw = applied
    return int(round(raw)) if integer else raw


def _checkbox(label: str, key: str, value: bool = False) -> bool:
    return st.checkbox(label, value=value, key=key)


def _color(label: str, key: str, value: str) -> str:
    return st.color_picker(label, value, key=key)


def _option_text(i18n: I18n, prefix: str):
    """下拉选项文案取自词条 ``<prefix>.<option>``。"""
    return lambda option: i18n.text(f"{prefix}.{option}")


def _choice(label: str, options, key: str, text=None, index: int = 0):
    """下拉选择；``text`` 把选项映射为显示文案，缺省直接显示选项本身。"""
    return st.selectbox(label, options, index=index, key=key, format_func=text or str)


class _Form:
    """统一的表单外壳：进入 ``st.form``，退出时渲染主提交按钮与附加按钮。

    ``result`` 在未提交时返回 None；提交后用 ``build`` 构造候选值，
    构造失败只显示一条本地化错误并返回 None。
    """

    def __init__(self, key, submit_key, i18n, *, error_key, extra=None, disabled=False):
        self.key, self.i18n, self.error_key = key, i18n, error_key
        self.submit_key, self.extra, self.disabled = submit_key, dict(extra or {}), disabled
        self.clicked: set[str] = set()

    def __enter__(self) -> _Form:
        self._form = st.form(self.key, clear_on_submit=False)
        self._form.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            primary = st.form_submit_button(
                self.i18n.text(self.submit_key), type="primary", disabled=self.disabled
            )
            if primary:
                self.clicked.add("apply")
            for name, text_key in self.extra.items():
                if st.form_submit_button(self.i18n.text(text_key)):
                    self.clicked.add(name)
        self._form.__exit__(exc_type, exc, tb)
        return False

    def result(self, build, *, submitted=False):
        if not submitted and "apply" not in self.clicked:
            return None
        try:
            return build()
        except (TypeError, ValueError) as exc:
            st.error(self.i18n.error_text(exc, self.error_key))
            return None


@dataclass(frozen=True)
class AtomFormSubmission:
    """原子表单一次提交的原子样式与尺寸档案候选。"""
    atom_cell: AtomCellSettings
    size_profiles: SizeProfileSettings


@dataclass(frozen=True)
class BondFormSubmission:
    """化学键表单一次提交的键设置与当前尺寸档案候选。"""
    bonds: BondModuleSettings
    size_profiles: SizeProfileSettings


def atom_selection_draft_widget_key(base: str, revision: int) -> str:
    """为选择表单草稿生成可在还原后换代的稳定控件 key。"""
    if revision <= 0:
        return base
    return f"{base}__reset_{revision}"


def _atom_cell_state_token(
    settings: AtomCellSettings,
    size_profiles: SizeProfileSettings,
) -> tuple[object, ...]:
    """对已应用原子模块生成稳定标识，用于区分草稿与新状态。"""

    def items(profile) -> tuple:
        overrides = tuple(sorted(profile.reference_overrides_angstrom.items()))
        return (profile.global_scale, profile.bond_width_ratio,
                getattr(profile, "reference_radius_angstrom", None), overrides)

    return (size_profiles.active_mode.value, items(size_profiles.covalent), items(size_profiles.uniform),
            settings.outline_width, tuple(sorted(settings.element_colors.items())),
            tuple(sorted(settings.element_colors_3d.items())), settings.brightness_3d,
            settings.depth_fade, settings.show_legend)


def _synchronize_atom_cell_drafts(
    current: AtomCellSettings,
    size_profiles: SizeProfileSettings,
) -> None:
    """已应用状态变更后，在创建控件前丢弃上一版草稿。"""
    token = _atom_cell_state_token(current, size_profiles)
    previous = st.session_state.get(ATOM_CELL_DRAFT_TOKEN_KEY)
    if previous is not None and previous != token:
        for key in tuple(st.session_state):
            if key.startswith("meia_atom_cell_") and key != ATOM_CELL_DRAFT_TOKEN_KEY:
                st.session_state.pop(key, None)
    st.session_state[ATOM_CELL_DRAFT_TOKEN_KEY] = token


def render_atom_cell_form(
    current: AtomCellSettings,
    size_profiles: SizeProfileSettings,
    atoms: Atoms,
    default_colors: Mapping[str, str],
    i18n: I18n | None = None,
) -> AtomFormSubmission | None:
    """缓冲双模式半径设置，仅在明确提交时返回完整原子模块状态。"""
    i18n = _resolved_i18n(i18n)
    _synchronize_atom_cell_drafts(current, size_profiles)
    elements = sorted(
        set(atoms.get_chemical_symbols()), key=lambda symbol: atomic_numbers[symbol]
    )
    modes = tuple(mode.value for mode in RadiusMode)
    draft_mode = RadiusMode(_choice(
        i18n.text("atom.radius_mode"), modes, "meia_atom_cell_radius_mode",
        _option_text(i18n, "atom.radius_mode"), index=modes.index(size_profiles.active_mode.value),
    ))
    st.caption(i18n.text("atom.radius_mode.help"))
    covalent = draft_mode is RadiusMode.COVALENT
    profile = size_profiles.covalent if covalent else size_profiles.uniform
    prefix = "covalent" if covalent else "uniform"

    def display_radii(scale: float, uniform_base: float) -> dict[str, float]:
        """当前草稿模式下各元素的默认显示半径。"""
        draft = replace(size_profiles, active_mode=draft_mode)
        if covalent:
            draft = replace(draft, covalent=replace(draft.covalent, global_scale=scale))
        else:
            draft = replace(draft, uniform=replace(
                draft.uniform, global_scale=scale, reference_radius_angstrom=uniform_base))
        return dict(zip(elements, resolve_display_radii(draft, elements)))

    with _Form("meia_atom_cell_form", "atom.apply", i18n, error_key="atom.apply_failed",
               extra={"restore": "atom.restore_colors", "restore_3d": "atom.restore_3d"}) as form:
        global_scale = _slider(
            i18n.text("atom.global_radius_scale"), LIMITS.GLOBAL_SCALE, profile.global_scale,
            key=f"meia_atom_cell_{prefix}_global_scale",
        )
        uniform_reference = size_profiles.uniform.reference_radius_angstrom
        if not covalent:
            uniform_reference = _number_input(
                i18n.text("atom.uniform_base_radius"), LIMITS.UNIFORM_REFERENCE_RADIUS,
                float(uniform_reference), key="meia_atom_cell_uniform_reference_radius",
                i18n=i18n, format="%.2f",
            )
        defaults = display_radii(global_scale, uniform_reference)
        edited_radii: dict[str, float] = {}
        for symbol in elements:
            widget_key = f"meia_atom_cell_{prefix}_display_radius_{symbol}"
            baseline_key = f"{widget_key}_baseline"
            applied = float(defaults[symbol])
            # 草稿仍等于上一版默认值时视为未编辑，跟随新的默认值。
            draft = _finite(st.session_state.get(widget_key))
            previous = st.session_state.get(baseline_key)
            if (draft is not None and previous is not None
                    and math.isclose(draft, float(previous), rel_tol=0.0, abs_tol=1.0e-9)):
                st.session_state[widget_key] = applied
            selected = _number_input(
                i18n.text("atom.element_display_radius", symbol=symbol), LIMITS.DISPLAY_RADIUS,
                applied, key=widget_key, i18n=i18n, format="%.2f",
            )
            st.session_state[baseline_key] = applied
            if float(selected) <= 0 or abs(float(selected) - applied) > 1.0e-9:
                edited_radii[symbol] = selected
        outline_width = _slider(
            i18n.text("atom.outline_width"), LIMITS.OUTLINE_WIDTH, current.outline_width,
            key="meia_atom_cell_outline_width",
        )
        show_legend = _checkbox(i18n.text("atom.legend"), "meia_atom_cell_legend", current.show_legend)
        def percent(label, limits, value, key):
            return st.slider(i18n.text(label), limits.minimum, limits.maximum, round(value * 100),
                             limits.step, format="%d%%", key=key)

        brightness = percent("atom.brightness", LIMITS.BRIGHTNESS_3D_PERCENT,
                             current.brightness_3d, "meia_atom_cell_brightness")
        fade = percent("atom.fade", LIMITS.DEPTH_FADE_PERCENT, current.depth_fade, "meia_atom_cell_fade")
        st.caption(i18n.text("atom.fade_help"))
        selected_colors = {}
        colors_3d = dict(current.element_colors_3d)
        for symbol in elements:
            left, right = st.columns(2)
            with left:
                selected_colors[symbol] = _color(
                    i18n.text("atom.element_color", symbol=symbol),
                    f"meia_atom_cell_color_{symbol}", current.element_colors[symbol])
            with right:
                base = illustrated_color(symbol)
                color = _color(i18n.text("atom.element_color_3d", symbol=symbol),
                               f"meia_atom_cell_3d_color_{symbol}", colors_3d.get(symbol, base))
                if color.upper() == base:
                    colors_3d.pop(symbol, None)
                else:
                    colors_3d[symbol] = color

    if "restore_3d" in form.clicked:
        return AtomFormSubmission(replace(current, element_colors_3d={}, brightness_3d=.97), size_profiles)

    if "restore" in form.clicked:
        return AtomFormSubmission(
            atom_cell=replace(current, element_colors=dict(default_colors)),
            size_profiles=size_profiles,
        )

    def candidate() -> AtomFormSubmission:
        colors = dict(current.element_colors)
        colors.update(selected_colors)
        return AtomFormSubmission(
            atom_cell=replace(current, outline_width=outline_width, element_colors=colors,
                              element_colors_3d=colors_3d, brightness_3d=brightness / 100,
                              depth_fade=fade / 100, show_legend=show_legend),
            size_profiles=apply_size_profile_edits(
                size_profiles, mode=draft_mode, global_scale=global_scale,
                uniform_reference_radius_angstrom=uniform_reference,
                submitted_display_radii_angstrom=edited_radii,
            ),
        )

    return form.result(candidate)


def render_cell_periodic_form(
    current: CellPeriodicSettings,
    atoms: Atoms,
    i18n: I18n | None = None,
    *,
    initial: CellPeriodicSettings | None = None,
    live_motion: bool = False,
) -> CellPeriodicSettings | None:
    """缓冲晶胞图层、成键组展开和周期范围，提交时原子化应用。"""
    if not isinstance(current, CellPeriodicSettings):
        raise TypeError("cell periodic settings must be CellPeriodicSettings")
    if not isinstance(atoms, Atoms):
        raise TypeError("cell periodic settings must be bound to ASE Atoms")
    i18n = _resolved_i18n(i18n)
    initial = initial or current
    def image_options():
        unwrap_bonded_groups = _checkbox(
            i18n.text("periodic.unwrap_bonded"), "meia_cell_periodic_unwrap_bonded_groups",
            initial.unwrap_bonded_groups,
        )
        wrap_into_cell = _checkbox(
            i18n.text("periodic.wrap_into_cell"), "meia_cell_periodic_wrap_into_cell",
            initial.wrap_into_cell,
        )
        st.caption(i18n.text("periodic.wrap_help"))
        return wrap_into_cell, unwrap_bonded_groups

    if live_motion:
        wrap_into_cell, unwrap_bonded_groups = image_options()
        st.caption(i18n.text("md.live_images" if atoms.pbc.any() else "md.need_pbc"))

    with _Form("meia_cell_periodic_form", "periodic.apply", i18n,
               error_key="periodic.apply_failed") as form:
        layers = [2, 1, 0]
        show_unit_cell = _choice(
            i18n.text("periodic.cell_display"), layers, "meia_cell_periodic_show_unit_cell",
            lambda value: i18n.text(CELL_LABEL_KEYS[value]), index=layers.index(initial.show_unit_cell),
        )
        if not live_motion:
            wrap_into_cell, unwrap_bonded_groups = image_options()
        show_axes = _checkbox(i18n.text("periodic.show_axes"), "meia_cell_periodic_show_axes", initial.show_axes)
        st.caption(i18n.text("periodic.axes_key"))
        ranges: dict[str, tuple[int, int]] = {}
        axes = (("a", current.a), ("b", current.b), ("c", current.c))
        for axis_index, (axis, axis_range) in enumerate(axes):
            periodic = bool(atoms.pbc[axis_index])
            initial_range = getattr(initial, axis) if periodic else PeriodicRange()
            start = _number_input(
                i18n.text("periodic.axis_start", axis=axis), None,
                int(axis_range.start if periodic else 0), key=f"meia_cell_periodic_{axis}_start",
                initial=initial_range.start,
                i18n=i18n, integer=True, format="%d", disabled=not periodic,
            )
            end = _number_input(
                i18n.text("periodic.axis_end", axis=axis), None,
                int(axis_range.end if periodic else 1), key=f"meia_cell_periodic_{axis}_end",
                initial=initial_range.end,
                i18n=i18n, integer=True, format="%d", disabled=not periodic,
            )
            ranges[axis] = (start, end)
            if not periodic:
                st.caption(i18n.text("periodic.non_pbc", axis=axis))
        candidate, candidate_error, estimated = None, None, None
        try:
            raw = CellPeriodicSettings(
                show_unit_cell=int(show_unit_cell), unwrap_bonded_groups=unwrap_bonded_groups,
                a=PeriodicRange(*ranges["a"]), b=PeriodicRange(*ranges["b"]),
                c=PeriodicRange(*ranges["c"]), show_axes=show_axes, wrap_into_cell=wrap_into_cell,
            )
            estimate_periodic_atom_instances(atoms, raw)
            candidate = normalize_periodic_settings(atoms, raw)
            # 非周期轴与零长度晶胞轴都已被规范化为单副本，与实际显示一致。
            axes_now = (candidate.a, candidate.b, candidate.c)
            counts = tuple(axis_range.end - axis_range.start for axis_range in axes_now)
            estimated = estimate_periodic_atom_instances(atoms, candidate)
        except (TypeError, ValueError) as exc:
            candidate, candidate_error = None, exc
        if candidate is None:
            st.caption(i18n.text("periodic.estimate_unavailable"))
        else:
            st.caption(i18n.text("periodic.current_counts", a=counts[0], b=counts[1], c=counts[2]))
            st.caption(i18n.text("periodic.estimated_atoms", count=f"{estimated:,}"))

    def checked() -> CellPeriodicSettings:
        if candidate_error is not None:
            raise candidate_error
        return candidate

    submitted = form.result(checked)
    if live_motion and submitted is None and (wrap_into_cell != current.wrap_into_cell
                                              or unwrap_bonded_groups != current.unwrap_bonded_groups):
        return replace(current, wrap_into_cell=wrap_into_cell, unwrap_bonded_groups=unwrap_bonded_groups)
    return submitted


def render_export_form(
    current: ExportSettings,
    i18n: I18n | None = None,
    *,
    initial: ExportSettings | None = None,
) -> ExportSettings | None:
    """缓冲导出格式、DPI 和背景，仅在提交后返回。"""
    i18n = _resolved_i18n(i18n)
    initial = initial or current
    formats = ["SVG", "PNG", "PDF"]
    with _Form("meia_export_form", "export.apply", i18n, error_key="export.apply_failed") as form:
        export_format = _choice(
            i18n.text("export.format"), formats, "meia_export_form_format",
            index=formats.index(initial.format.upper()),
        )
        dpi = _number_input(
            i18n.text("export.png_dpi"), LIMITS.EXPORT_DPI, int(current.dpi),
            key="meia_export_form_dpi", i18n=i18n, integer=True, initial=initial.dpi,
        )
        transparent = _checkbox(
            i18n.text("export.transparent"), "meia_export_form_transparent", initial.transparent
        )
    return form.result(lambda: ExportSettings(export_format.lower(), int(dpi), transparent))


def _matched_bond_rule_counts(
    current: BondModuleSettings,
    atoms: Atoms,
) -> tuple[tuple[BondPairRule, ...], dict[tuple[str, str], int]]:
    """返回当前构型实际匹配到的持久规则及匹配数。"""
    try:
        counts = dict(resolve_bonds(atoms, BondSettings(
            draw_bonds=current.draw_bonds, pair_rules=current.pair_rules, style=current.style,
        )).match_counts)
    except (LocalizedError, ValueError):
        counts = {}
    rules = tuple(rule for rule in current.pair_rules if counts.get(rule.pair, 0) > 0)
    return rules, counts


def _bond_rule_summary(
    rules: tuple[BondPairRule, ...],
    counts: Mapping[tuple[str, str], int],
    i18n: I18n,
) -> go.Figure:
    t = i18n.text
    header = [t("bonds.table.pair"), t("bonds.table.visible"), t("bonds.table.periodic"),
              t("bonds.table.distance"), t("bonds.table.matches")]
    columns = (
        [f"{rule.pair[0]}–{rule.pair[1]}" for rule in rules],
        [t("common.show" if rule.enabled else "common.hide") for rule in rules],
        [t("bonds.table.participates" if rule.participates_in_periodic_unwrap
           else "bonds.table.excluded") for rule in rules],
        [f"{rule.min_distance:.3f} – {rule.max_distance:.3f}" for rule in rules],
        [counts.get(rule.pair, 0) for rule in rules],
    )
    return go.Figure(go.Table(
        header=dict(values=header, fill_color="#E8EEF5", align="left"),
        cells=dict(values=columns, align="left"),
    )).update_layout(margin=dict(l=0, r=0, t=0, b=0), height=max(95, 32 * len(rules) + 50))


def render_bond_form(
    current: BondModuleSettings,
    size_profiles: SizeProfileSettings,
    atoms: Atoms,
    i18n: I18n | None = None,
) -> BondFormSubmission | None:
    """提交全局样式与当前构型实际匹配到的元素对设置。"""
    i18n = _resolved_i18n(i18n)
    matched_rules, match_counts = _matched_bond_rule_counts(current, atoms)
    if matched_rules:
        st.plotly_chart(_bond_rule_summary(matched_rules, match_counts, i18n),
                        use_container_width=True, config={"displayModeBar": False})
    else:
        st.caption(i18n.text("bonds.no_matches"))
    elements = sorted(set(atoms.get_chemical_symbols()), key=lambda symbol: atomic_numbers[symbol])
    with _Form("meia_bond_form", "bonds.apply", i18n, error_key="bonds.apply_failed",
               disabled=len(atoms) == 0) as form:
        draw_bonds = _checkbox(i18n.text("bonds.show_detected"), "meia_bond_form_draw_bonds",
                               current.draw_bonds)
        width_ratio = _slider(
            i18n.text("bonds.width_ratio"), LIMITS.BOND_WIDTH_RATIO,
            resolve_active_bond_width(size_profiles), key="meia_bond_form_width_ratio",
        )
        stroke_width = _slider(
            i18n.text("bonds.stroke_width"), LIMITS.BOND_STROKE_WIDTH, current.style.stroke_width,
            key="meia_bond_form_stroke_width",
        )
        stroke_color = _color(i18n.text("bonds.stroke_color"), "meia_bond_form_stroke_color",
                              current.style.stroke_color)
        rule_values = {}
        for rule in matched_rules:
            pair = rule.pair
            label = f"{pair[0]}–{pair[1]}"
            key = f"meia_bond_form_{pair[0]}_{pair[1]}"
            st.markdown(f"**{label}**")
            enabled = _checkbox(i18n.text("bonds.show_pair", pair=label), f"{key}_enabled", rule.enabled)
            participates = _checkbox(i18n.text("bonds.pair_periodic", pair=label), f"{key}_periodic",
                                     rule.participates_in_periodic_unwrap)
            minimum = _number_input(i18n.text("bonds.pair_minimum", pair=label), LIMITS.PAIR_DISTANCE,
                                    rule.min_distance, key=f"{key}_minimum", i18n=i18n)
            maximum = _number_input(i18n.text("bonds.pair_maximum", pair=label), LIMITS.PAIR_DISTANCE,
                                    rule.max_distance, key=f"{key}_maximum", i18n=i18n)
            rule_values[pair] = (enabled, participates, minimum, maximum)
        st.markdown(i18n.text("hydrogen.heading"))
        hydrogen = current.hydrogen_bonds
        draw_hydrogen_bonds = _checkbox(i18n.text("hydrogen.show"), "meia_bond_form_hydrogen_draw",
                                        hydrogen.draw)
        hydrogen_maximum = _number_input(
            i18n.text("hydrogen.maximum"), LIMITS.HYDROGEN_BOND_DISTANCE,
            hydrogen.max_hydrogen_oxygen_distance, key="meia_bond_form_hydrogen_maximum", i18n=i18n,
        )
        hydrogen_angle = _number_input(
            i18n.text("hydrogen.minimum_angle"), LIMITS.HYDROGEN_BOND_ANGLE,
            hydrogen.min_angle_degrees, key="meia_bond_form_hydrogen_angle", i18n=i18n,
        )
        add_pair_enabled, element_a, element_b = False, None, None
        if elements:
            add_pair_enabled = _checkbox(i18n.text("bonds.add_pair"), "meia_bond_form_add_enabled")
            element_a = _choice(i18n.text("bonds.element_a"), elements, "meia_bond_form_element_a")
            element_b = _choice(i18n.text("bonds.element_b"), elements, "meia_bond_form_element_b")

    def candidate() -> BondFormSubmission:
        updated = {
            pair: BondPairRule(pair[0], pair[1], minimum, maximum, enabled=enabled,
                               participates_in_periodic_unwrap=participates)
            for pair, (enabled, participates, minimum, maximum) in rule_values.items()
        }
        rules = tuple(updated.get(rule.pair, rule) for rule in current.pair_rules)
        if add_pair_enabled:
            added = normalize_element_pair(element_a, element_b)
            if added in {rule.pair for rule in rules}:
                st.warning(i18n.text("bonds.pair_exists", pair=f"{added[0]}–{added[1]}"))
            else:
                rules += (BondPairRule(
                    added[0], added[1], 0.0,
                    default_pair_max_distance(
                        added[0], added[1], bond_cutoff=current.defaults.bond_cutoff,
                        pair_distance_multipliers=current.defaults.multiplier_mapping(),
                    ),
                    enabled=True, participates_in_periodic_unwrap=True,
                ),)
        bonds = BondModuleSettings(
            draw_bonds=draw_bonds, style=BondStrokeStyle(stroke_width, stroke_color),
            defaults=current.defaults, pair_rules=rules,
            hydrogen_bonds=HydrogenBondSettings(draw_hydrogen_bonds, hydrogen_maximum, hydrogen_angle),
        )
        validate_bond_settings(atoms, BondSettings(
            draw_bonds=bonds.draw_bonds, pair_rules=bonds.pair_rules,
            style=BondStyle(width_ratio, bonds.style.stroke_width, bonds.style.stroke_color),
        ))
        return BondFormSubmission(
            bonds=bonds, size_profiles=replace_active_bond_width(size_profiles, width_ratio))

    return form.result(candidate)


def _species_label(group: SpeciesGroup, i18n: I18n, *, typeset: bool) -> str:
    formula = group.formula
    if typeset:
        base, _, charge = formula.partition("^")
        formula = (base.translate(str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉⁺⁻"))
                   + charge.translate(str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")))
    if group.kind == "identified":
        return formula
    return i18n.text("selection.species." + group.kind, formula=formula)


def _species_picker(
    groups: tuple[SpeciesGroup, ...], atom_count: int, selected: tuple[int, ...],
    key: str, i18n: I18n,
) -> list[str]:
    """表格按源原子统计，选项保留 ASCII 化学式，方便直接键入搜索。"""
    t = i18n.text
    st.markdown(t("selection.species.heading"))
    network_atoms = atom_count - sum(group.atom_count for group in groups)
    if network_atoms:
        st.caption(t("selection.species.network", count=network_atoms))
    if not groups:
        return []
    chosen = set(selected)
    columns = [
        [_species_label(g, i18n, typeset=True) for g in groups],
        [len(g.members) for g in groups],
        [g.atom_count for g in groups],
        [sum(i in chosen for member in g.members for i in member) for g in groups],
    ]
    header = [t("selection.species." + field) for field in ("type", "count", "atoms", "selected")]
    table = go.Figure(go.Table(
        columnwidth=[1.8, 1, 1, 1.2],
        header=dict(values=header, fill_color="#E8EEF5", align="left"),
        cells=dict(values=columns, align="left", height=26),
    )).update_layout(margin=dict(l=0, r=0, t=0, b=0), height=min(300, 44 + 26 * len(groups)))
    st.plotly_chart(table, use_container_width=True, config={"displayModeBar": False})
    st.caption(t("selection.species.help"))
    labels = {g.key: f"{_species_label(g, i18n, typeset=False)} ({len(g.members)})" for g in groups}
    return st.multiselect(t("selection.by_species"), list(labels), key=key, format_func=labels.__getitem__)


def _replica_label(replica, i18n):
    if replica is None:
        return i18n.text("selection.all_replicas")
    kind = i18n.text("selection.mirror" if any(replica) else "selection.primary")
    return f"{kind} [{', '.join(map(str, replica))}]"


def render_hidden_atoms(current: AtomSelectionSettings, atoms, display, i18n: I18n, on_restore) -> None:
    """恢复操作独立于选区和原子操作表单，避免重复应用上一次隐藏。"""
    if not current.hidden_atoms:
        return
    t = i18n.text
    offsets = primary_cell_offsets(atoms, display)
    records = {}
    for h in current.hidden_atoms:
        offset = offsets[h.atom_index]
        cell = add_shifts(offset, h.replica) if h.replica is not None else None
        label = f"{h.atom_symbol} #{h.atom_index + 1} · {_replica_label(cell, i18n)}"
        if h.replica != cell:
            label += " · " + t("selection.copy_offset", shift=str(list(h.replica)))
        records[label] = h
    st.markdown(t("selection.hidden_heading", count=len(records)))
    st.caption("  ·  ".join(list(records)[:6]) + (" …" if len(records) > 6 else ""))
    key = "meia_atom_selection_restore_items"

    def restore(all_copies=False):
        chosen = set(st.session_state[key])
        remaining = () if all_copies else tuple(h for label, h in records.items() if label not in chosen)
        st.session_state[key] = []
        on_restore(replace(current, hidden_atoms=remaining))

    with st.form("meia_atom_selection_restore", clear_on_submit=True):
        st.multiselect(t("selection.hidden_picker"), list(records), key=key)
        left, right = st.columns(2)
        left.form_submit_button(t("selection.restore_picked"), on_click=restore)
        right.form_submit_button(t("selection.restore_all"), on_click=restore, args=(True,))


def render_atom_selection_form(
    current: AtomSelectionSettings,
    atoms: Atoms,
    available_pairs,
    i18n: I18n | None = None,
    *,
    species: tuple[SpeciesGroup, ...] | None = None,
) -> AtomSelectionSettings | None:
    """统一单选/多选入口，并一次性应用显式启用的原子操作。"""
    i18n = _resolved_i18n(i18n)
    symbols = atoms.get_chemical_symbols()
    atom_indices = list(range(len(atoms)))
    counts = Counter(symbols)
    elements = sorted(counts, key=atomic_numbers.__getitem__)
    pairs = tuple(sorted(set(available_pairs)))
    hidden = current.hidden_sources
    hidden_instances = current.hidden_instances
    picked = {}
    for index, replica in current.selected_replicas:
        picked.setdefault(index, []).append(replica)
    raw_revision = st.session_state.get(ATOM_SELECTION_DRAFT_REVISION_KEY, 0)
    revision = raw_revision if isinstance(raw_revision, int) and raw_revision >= 0 else 0
    dk = lambda base: atom_selection_draft_widget_key(base, revision)  # noqa: E731

    def atom_label(index: int) -> str:
        label = f"{symbols[index]} #{index + 1}"
        suffix = i18n.text("selection.hidden_suffix")
        if index in picked:
            return label + " · " + " / ".join(
                i18n.text("selection.copy_offset", shift=str(list(r)))
                + (suffix if index in hidden or (index, r) in hidden_instances else "")
                for r in picked[index]
            )
        return label + (suffix if index in hidden or (index, (0, 0, 0)) in hidden_instances else "")

    large_selection = len(atoms) >= LARGE_SELECTION_THRESHOLD
    page_selected, page_action, active_page = (), "add", None
    with _Form(dk("meia_atom_selection_form"), "selection.apply", i18n,
               error_key="selection.apply_failed", disabled=len(atoms) == 0) as form:
        selected_species = _species_picker(
            species, len(atoms), current.selected_atom_indices, dk("meia_atom_selection_species"), i18n,
        ) if species is not None else []
        selected_elements = st.multiselect(
            i18n.text("selection.by_element"), elements, key=dk("meia_atom_selection_elements"),
            format_func=lambda symbol: f"{symbol} ({counts[symbol]})",
            help=i18n.text("selection.elements_help"),
        )
        replace_selection = _checkbox(
            i18n.text("selection.only_elements"), dk("meia_atom_selection_only_elements"))
        index_expression = st.text_input(
            i18n.text("selection.by_index"), value="",
            placeholder=i18n.text("selection.by_index_placeholder"), key=dk("meia_atom_selection_range"),
        )
        invert_final = _checkbox(i18n.text("selection.invert"), dk("meia_atom_selection_invert"))
        clear_selection = _checkbox(i18n.text("selection.clear"), dk("meia_atom_selection_clear"))
        select_only = st.form_submit_button(i18n.text("selection.update_only"), disabled=len(atoms) == 0)
        if large_selection:
            st.caption(i18n.text("selection.summary_count", count=len(current.selected_atom_indices)))
            if current.selected_atom_indices:
                summary = ", ".join(atom_label(index) for index in current.selected_atom_indices[:20])
                st.caption(i18n.text("selection.summary_atoms", atoms=summary))
            page_count = (len(atoms) + ATOM_SELECTION_PAGE_SIZE - 1) // ATOM_SELECTION_PAGE_SIZE
            page_number = _number_input(
                i18n.text("selection.page_number", count=page_count), NumericLimit(1, page_count, 1), 1,
                key=dk("meia_atom_selection_page_number"), i18n=i18n, integer=True,
            )
            active_page = selection_page(len(atoms), page_number)
            page_selected = st.multiselect(
                i18n.text("selection.page_atoms", count=ATOM_SELECTION_PAGE_SIZE), active_page.indices,
                format_func=atom_label, key=dk(f"meia_atom_selection_page_indices_{page_number}"),
            )
            page_action = _choice(
                i18n.text("selection.page_action"), ("add", "remove"),
                dk("meia_atom_selection_page_action"), _option_text(i18n, "selection.page_action"),
            )
        else:
            key = dk("meia_atom_selection_indices")
            # 还原后换用新 key，隔离浏览器仍持有的旧草稿。
            default = {} if key in st.session_state else {"default": list(current.selected_atom_indices)}
            searchable = st.multiselect(
                i18n.text("selection.current"), atom_indices, format_func=atom_label, key=key, **default
            )

        st.markdown(i18n.text("selection.operations_heading"))
        change_color = _checkbox(
            i18n.text("selection.change_color"), dk("meia_atom_selection_change_color"))
        color_choice = _choice(
            i18n.text("selection.color_action"), COLOR_ACTIONS, dk("meia_atom_selection_color_action"),
            _option_text(i18n, "selection.color_action"),
        )
        color = _color(i18n.text("selection.atom_color"), dk("meia_atom_selection_color"), "#6699CC")
        change_strength = _checkbox(
            i18n.text("selection.change_strength"), dk("meia_atom_selection_change_strength"))
        # 色彩强度以百分比滑块编辑（即 LIMITS.COLOR_STRENGTH 的 100 倍）。
        strength_percent = st.slider(
            i18n.text("selection.target_strength"), 0, 100, 30, 5, format="%d%%",
            key=dk("meia_atom_selection_strength"),
        )
        fade_choice = _choice(
            i18n.text("selection.fade"), ("unchanged", "exempt", "restore"),
            dk("meia_atom_selection_fade"), _option_text(i18n, "selection.fade"),
        )
        st.caption(i18n.text("selection.fade.help"))
        if current.fade_exempt_indices:
            summary = ", ".join(atom_label(index) for index in current.fade_exempt_indices[:12])
            st.caption(i18n.text(
                "selection.fade.summary", count=len(current.fade_exempt_indices),
                atoms=summary + (" …" if len(current.fade_exempt_indices) > 12 else ""),
            ))
        st.caption(i18n.text("selection.replica_help"))
        change_visibility = _checkbox(
            i18n.text("selection.change_visibility"), dk("meia_atom_selection_change_visibility"))
        visibility_choice = _choice(
            i18n.text("selection.visibility_action"), ATOM_VISIBILITY_ACTIONS,
            dk("meia_atom_selection_visibility_action"), _option_text(i18n, "selection.visibility_action"),
        )
        pair_text = _option_text(i18n, "selection.pair_action")
        hydrogen_bond_choice = _choice(
            i18n.text("selection.hydrogen_rule"), PAIR_VISIBILITY_CODES,
            dk("meia_atom_selection_hydrogen_bond_visibility"), pair_text,
        )
        if pairs:
            st.caption(i18n.text("selection.force_help"))
        pair_choices = {
            pair: _choice(i18n.text("selection.bond_rule", pair=f"{pair[0]}–{pair[1]}"),
                          PAIR_VISIBILITY_CODES, dk(f"meia_atom_selection_pair_{pair[0]}_{pair[1]}"),
                          pair_text)
            for pair in pairs
        }

    def selected_indices() -> set[int]:
        if clear_selection:
            return set()
        chosen = set()
        if replace_selection:
            if not selected_elements and not selected_species:
                raise LocalizedError("No elements or species selected", message_key="selection.elements_required")
        else:
            if active_page is None:
                chosen.update(searchable)
            else:
                chosen.update(apply_page_selection(
                    current.selected_atom_indices, page_selected, page_action,
                    allowed_indices=active_page.indices,
                ))
            chosen.update(parse_atom_index_expression(index_expression, len(atoms)))
        if selected_elements:
            selected_symbols = set(selected_elements)
            chosen.update(i for i, symbol in enumerate(symbols) if symbol in selected_symbols)
        if selected_species and species:
            targets = set(selected_species)
            for group in species:
                if group.key in targets:
                    for member in group.members:
                        chosen.update(member)
        return set(atom_indices) - chosen if invert_final else chosen

    def candidate() -> AtomSelectionSettings:
        selected = replace_selected_indices(current, selected_indices(), len(atoms))
        if replace_selection:
            selected = replace(selected, selected_replicas=())
        if select_only:
            return selected
        operation = AtomSelectionOperation(
            color_action=color_choice if change_color else "unchanged",
            color=color if change_color and color_choice == "set" else None,
            strength=strength_percent / 100.0 if change_strength else None,
            fade_exempt={"unchanged": None, "exempt": True, "restore": False}[fade_choice],
            visibility_action=visibility_choice if change_visibility else "unchanged",
            hydrogen_bond_visibility=PAIR_VISIBILITY_VALUES[hydrogen_bond_choice],
            bond_visibility={pair: PAIR_VISIBILITY_VALUES[label] for pair, label in pair_choices.items()},
        )
        updated = apply_atom_selection_operation(atoms, selected, operation, pairs)
        validate_atom_selection_settings(atoms, updated, pairs)
        return updated

    return form.result(candidate, submitted=select_only)


_PREFIX = "meia_surface_"


def parse_indices(text, count):
    """Parse one-based file numbers, returning canonical zero-based indices."""
    result = set()
    for item in re.split(r"[\s,，;；、]+", text.strip()):
        match = re.fullmatch(r"(\d+)(?:[-–](\d+))?", item)
        if match is None:
            raise LocalizedError("Invalid atom list", message_key="surface.ids_invalid")
        start, end = int(match[1]), int(match[2] or match[1])
        if not 1 <= start <= end <= count:
            raise LocalizedError("Invalid atom range", message_key="surface.ids_invalid")
        result.update(range(start-1, end))
    return tuple(sorted(result))


def session_surface(active, settings):
    if not (settings.enabled or settings.mark):
        return None
    # 每个会话仅缓存当前结构和形状参数下已使用的精度。相机、透明度和标记共用网格。
    geometry = replace(settings, enabled=True, mark=False, opacity=1.0, svg_detail="editable")
    key = (active.structure_id, geometry)
    cached = st.session_state.get(SURFACE_CACHE_KEY)
    if cached is None or cached[0] != key:
        cached = (key, {})
        st.session_state[SURFACE_CACHE_KEY] = cached
    variants = cached[1]
    if settings.svg_detail not in variants:
        variants[settings.svg_detail] = build_surface(active.atoms, settings)
    return variants[settings.svg_detail]


def render_surface_controls(active, state, i18n):
    current = state.surface
    t = i18n.text
    with st.expander(t("surface.title")):
        st.caption(t("surface.scope"))
        enabled = st.checkbox(t("surface.show"), current.enabled, key=_PREFIX+"show")
        if active.trajectory and enabled:
            st.caption(t("surface.playback"))
        modes = ("density", "fit")
        mode = st.selectbox(t("surface.mode"), modes, index=modes.index(current.mode),
                            format_func=lambda v: t("surface."+v), key=_PREFIX+"mode")
        groups = ("water", "outer", "custom")
        default = current.group if current.mode == mode else ("outer" if mode == "fit" else "water")
        group = st.selectbox(t("surface.group"), groups, index=groups.index(default),
                             format_func=lambda v: t("surface."+v), key=_PREFIX+"group_"+mode)
        text = ""
        if group == "custom":
            selected = state.atom_selection.selected_atom_indices
            chosen = st.button(t("surface.copy", count=len(selected)), disabled=not selected,
                               key="meia_action_surface_copy")
            if chosen:
                st.session_state[_PREFIX+"ids"] = ", ".join(str(i+1) for i in selected)
        if group == "outer":
            st.caption(t("surface.outer_help"))
        if mode == "density" or group == "outer":
            left, right = st.columns(2)
            for column, label, width in ((left, "smooth", 3.0), (right, "reference", 2.4)):
                if column.button(t("surface."+label), key="meia_action_surface_"+label):
                    st.session_state[_PREFIX+"sigma"] = width
                    st.session_state[_PREFIX+"threshold"] = 0.016
                    st.session_state[_PREFIX+"offset"] = 0.0
        number = lambda label, limit, value, key, **kw: _number_input(  # noqa: E731
            t(label), limit, value, key=_PREFIX + key, i18n=i18n, **kw)
        with st.form(_PREFIX+"form"):
            if group == "custom":
                text = st.text_input(t("surface.ids"), value=", ".join(str(i+1) for i in current.indices),
                                     key=_PREFIX+"ids")
            sigma, threshold, offset, length = current.sigma, current.threshold, current.offset, current.length
            if mode == "density" or group == "outer":
                sigma = number("surface.sigma", LIMITS.SURFACE_SIGMA, sigma, "sigma")
                threshold = number("surface.threshold", LIMITS.SURFACE_THRESHOLD, threshold,
                                   "threshold", format="%.3f")
            if mode == "density":
                offset = number("surface.offset", LIMITS.SURFACE_OFFSET, offset, "offset")
            else:
                length = number("surface.length", LIMITS.SURFACE_LENGTH, length, "length")
            opacity = _slider(t("surface.opacity"), LIMITS.SURFACE_OPACITY, current.opacity,
                              key=_PREFIX+"opacity")
            details = ("editable", "fine", "original")
            detail = st.selectbox(t("surface.svg_detail"), details, index=details.index(current.svg_detail),
                                  format_func=lambda value: t("surface.svg_" + value),
                                  help=t("surface.svg_help"), key=_PREFIX+"svg_detail")
            mark = st.checkbox(t("surface.mark"), current.mark if mode == current.mode else mode == "fit",
                               key=_PREFIX+"mark_"+mode)
            submitted = st.form_submit_button(t("surface.apply"))
        if submitted:
            try:
                indices = parse_indices(text, len(active.atoms)) if group == "custom" and text.strip() else ()
                settings = SurfaceSettings(enabled=enabled, mode=mode, group=group, indices=indices,
                                           sigma=sigma, threshold=threshold, offset=offset,
                                           length=length, opacity=opacity, mark=mark, svg_detail=detail)
                session_surface(active, settings)
                return replace(state, surface=settings)
            except (TypeError, ValueError) as exc:
                st.error(i18n.error_text(exc, "surface.failed"))
    return state


def store_visual_state(session_state: Any, state: VisualizationState) -> None:
    if not isinstance(state, VisualizationState):
        raise TypeError("visual state must be VisualizationState")
    session_state[VISUAL_STATE_KEY] = state


def load_visual_state(session_state: Any) -> VisualizationState:
    state = session_state[VISUAL_STATE_KEY]
    if not isinstance(state, VisualizationState):
        raise TypeError("session visual state is invalid")
    return state
