"""Streamlit 侧边栏表单适配层：只构造类型化候选值，不直接写渲染状态。

除原子、化学键、晶胞、选择与导出表单外，也承载气液界面曲面的控件与
会话级曲面缓存。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
from typing import Any, Iterable, Mapping

import plotly.graph_objects as go
import streamlit as st
from ase import Atoms
from ase.data import atomic_numbers

from .state import (
    AtomSelectionOperation,
    VisualizationState,
    apply_atom_selection_operation,
    parse_atom_index_expression,
    replace_selected_indices,
)
from .bond_rules import (
    BondPairRule,
    BondRuleError,
    BondSettings,
    BondStrokeStyle,
    BondStyle,
    default_pair_max_distance,
    normalize_element_pair,
    resolve_bonds,
    validate_bond_settings,
    OverrideVisibility,
)
from .i18n import I18n, Locale, LocalizedError
from .interface_surface import SurfaceSettings, build_surface
from .periodic_display import (
    CellPeriodicSettings,
    PeriodicRange,
    estimate_periodic_atom_instances,
    normalize_periodic_settings,
)
from .style import (
    AtomCellSettings,
    AtomSelectionSettings,
    BondModuleSettings,
    ExportSettings,
    HydrogenBondSettings,
    LIMITS,
    NumericLimit,
    RadiusMode,
    SizeProfileSettings,
    apply_size_profile_edits,
    replace_active_bond_width,
    resolve_active_bond_width,
    resolve_display_radii,
    validate_atom_selection_settings,
)


VISUAL_STATE_KEY = "meia_visual_state"
ATOM_CELL_DRAFT_TOKEN_KEY = "meia_atom_cell_applied_state_token"
ATOM_SELECTION_DRAFT_REVISION_KEY = "meia_selection_draft_revision"


# 大体系原子选择的分页模型。
LARGE_SELECTION_THRESHOLD = 1_000
ATOM_SELECTION_PAGE_SIZE = 200


def _non_negative_indices(values: Iterable[int], label: str) -> tuple[int, ...]:
    indices = tuple(values)
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in indices
    ):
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
    if (
        isinstance(atom_count, bool)
        or not isinstance(atom_count, int)
        or atom_count < 0
    ):
        raise ValueError("atom_count must be a non-negative integer")
    if (
        isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or page_size <= 0
    ):
        raise ValueError("page_size must be a positive integer")
    if isinstance(page_number, bool) or not isinstance(page_number, int):
        raise ValueError("page_number must be an integer")
    page_count = (atom_count + page_size - 1) // page_size
    if not 1 <= page_number <= page_count:
        raise ValueError(
            f"page_number must be between 1 and {page_count}"
        )
    start = (page_number - 1) * page_size
    end = min(start + page_size, atom_count)
    return AtomSelectionPage(
        atom_count=atom_count,
        page_number=page_number,
        page_size=page_size,
        page_count=page_count,
        indices=tuple(range(start, end)),
    )


def apply_page_selection(
    current_indices: Iterable[int],
    page_selected_indices: Iterable[int],
    action: str,
    *,
    allowed_indices: Iterable[int] | None = None,
) -> tuple[int, ...]:
    current = set(_non_negative_indices(current_indices, "current_indices"))
    page_selected = set(
        _non_negative_indices(page_selected_indices, "page_selected_indices")
    )
    if action not in {"add", "remove"}:
        raise ValueError("page selection action must be 'add' or 'remove'")
    if allowed_indices is not None:
        allowed = set(_non_negative_indices(allowed_indices, "allowed_indices"))
        if not page_selected <= allowed:
            raise ValueError("page selection contains an index outside the active page")
    if action == "add":
        current.update(page_selected)
    else:
        current.difference_update(page_selected)
    return tuple(sorted(current))

CELL_LABEL_KEYS = {
    0: "periodic.cell.hidden",
    1: "periodic.cell.edges",
    2: "periodic.cell.layered",
}

PAIR_VISIBILITY_OPTIONS = (
    ("unchanged", None),
    ("inherit", OverrideVisibility.INHERIT),
    ("show", OverrideVisibility.SHOW),
    ("hide", OverrideVisibility.HIDE),
)
PAIR_VISIBILITY_VALUES = dict(PAIR_VISIBILITY_OPTIONS)
COLOR_ACTIONS = ("set", "inherit")
ATOM_VISIBILITY_ACTIONS = ("hide", "show")


def _resolved_i18n(i18n: I18n | None) -> I18n:
    return i18n if i18n is not None else I18n(Locale.ZH_CN)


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
    return (
        size_profiles.active_mode.value,
        size_profiles.covalent.global_scale,
        size_profiles.covalent.bond_width_ratio,
        tuple(sorted(size_profiles.covalent.reference_overrides_angstrom.items())),
        size_profiles.uniform.global_scale,
        size_profiles.uniform.reference_radius_angstrom,
        size_profiles.uniform.bond_width_ratio,
        tuple(sorted(size_profiles.uniform.reference_overrides_angstrom.items())),
        settings.outline_width,
        tuple(sorted(settings.element_colors.items())),
    )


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


def _number_input(
    label: str,
    limit: NumericLimit | None,
    applied: float | int,
    *,
    key: str,
    i18n: I18n,
    integer: bool = False,
    format: str | None = None,
    disabled: bool = False,
) -> float | int:
    """数值输入框：边界来自 LIMITS；清空或非有限时回退到已应用值并提示。"""
    minimum, maximum = _bounds_including_values(limit, applied, st.session_state.get(key))
    raw = st.number_input(
        label,
        min_value=minimum,
        max_value=maximum,
        value=applied,
        step=limit.step if limit is not None else 1,
        format=format,
        key=key,
        disabled=disabled,
    )
    if _finite(raw) is None:
        st.warning(i18n.text("common.number_fallback", value=applied))
        raw = applied
    return int(round(raw)) if integer else raw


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
    draft_mode = RadiusMode(st.selectbox(
        i18n.text("atom.radius_mode"),
        modes,
        index=modes.index(size_profiles.active_mode.value),
        format_func=lambda mode: i18n.text(f"atom.radius_mode.{mode}"),
        key="meia_atom_cell_radius_mode",
    ))
    st.caption(i18n.text("atom.radius_mode.help"))

    def radius_defaults(mode: RadiusMode, scale: float, uniform_base: float):
        draft_settings = replace(size_profiles, active_mode=mode)
        if mode is RadiusMode.COVALENT:
            draft_settings = replace(
                draft_settings,
                covalent=replace(draft_settings.covalent, global_scale=scale),
            )
        else:
            draft_settings = replace(
                draft_settings,
                uniform=replace(
                    draft_settings.uniform,
                    global_scale=scale,
                    reference_radius_angstrom=uniform_base,
                ),
            )
        return dict(
            zip(
                elements,
                resolve_display_radii(
                    draft_settings,
                    elements,
                ),
            )
        )

    with st.form("meia_atom_cell_form", clear_on_submit=False):
        active_key_prefix = (
            "covalent" if draft_mode is RadiusMode.COVALENT else "uniform"
        )
        draft_profile = (
            size_profiles.covalent
            if draft_mode is RadiusMode.COVALENT
            else size_profiles.uniform
        )
        applied_global_scale = float(draft_profile.global_scale)
        scale_widget_key = (
            f"meia_atom_cell_{active_key_prefix}_global_scale"
        )
        global_scale = _slider(
            i18n.text("atom.global_radius_scale"),
            LIMITS.GLOBAL_SCALE,
            applied_global_scale,
            key=scale_widget_key,
        )
        uniform_reference = size_profiles.uniform.reference_radius_angstrom
        if draft_mode is RadiusMode.UNIFORM:
            uniform_widget_key = "meia_atom_cell_uniform_reference_radius"
            uniform_reference = _number_input(
                i18n.text("atom.uniform_base_radius"),
                LIMITS.UNIFORM_REFERENCE_RADIUS,
                float(uniform_reference),
                key=uniform_widget_key,
                i18n=i18n,
                format="%.2f",
            )

        active_defaults = radius_defaults(
            draft_mode, global_scale, uniform_reference
        )
        edited_radii: dict[str, float] = {}
        for symbol in elements:
            widget_key = (
                f"meia_atom_cell_{active_key_prefix}"
                f"_display_radius_{symbol}"
            )
            baseline_key = f"{widget_key}_baseline"
            applied_display_radius = float(active_defaults[symbol])
            previous_baseline = st.session_state.get(baseline_key)
            draft_radius = _finite(st.session_state.get(widget_key))
            if (
                draft_radius is not None
                and previous_baseline is not None
                and math.isclose(
                    draft_radius,
                    float(previous_baseline),
                    rel_tol=0.0,
                    abs_tol=1.0e-9,
                )
            ):
                st.session_state[widget_key] = applied_display_radius
            selected = _number_input(
                i18n.text("atom.element_display_radius", symbol=symbol),
                LIMITS.DISPLAY_RADIUS,
                applied_display_radius,
                key=widget_key,
                i18n=i18n,
                format="%.2f",
            )
            selected_value = float(selected)
            st.session_state[baseline_key] = applied_display_radius
            if (
                not math.isfinite(selected_value)
                or selected_value <= 0
                or abs(selected_value - applied_display_radius) > 1.0e-9
            ):
                edited_radii[symbol] = selected

        outline_width = _slider(
            i18n.text("atom.outline_width"),
            LIMITS.OUTLINE_WIDTH,
            current.outline_width,
            key="meia_atom_cell_outline_width",
        )
        selected_colors = {
            symbol: st.color_picker(
                i18n.text("atom.element_color", symbol=symbol),
                current.element_colors[symbol],
                key=f"meia_atom_cell_color_{symbol}",
            )
            for symbol in elements
        }
        submitted = st.form_submit_button(
            i18n.text("atom.apply"), type="primary"
        )
        restore_colors = st.form_submit_button(i18n.text("atom.restore_colors"))

    if not submitted and not restore_colors:
        return None
    try:
        if restore_colors:
            return AtomFormSubmission(
                atom_cell=replace(current, element_colors=dict(default_colors)),
                size_profiles=size_profiles,
            )
        updated_profiles = apply_size_profile_edits(
            size_profiles,
            mode=draft_mode,
            global_scale=global_scale,
            uniform_reference_radius_angstrom=uniform_reference,
            submitted_display_radii_angstrom=edited_radii,
        )
        colors = dict(current.element_colors)
        colors.update(selected_colors)
        return AtomFormSubmission(
            atom_cell=replace(
                current,
                outline_width=outline_width,
                element_colors=colors,
            ),
            size_profiles=updated_profiles,
        )
    except (TypeError, ValueError) as exc:
        st.error(i18n.error_text(exc, "atom.apply_failed"))
        return None

def render_cell_periodic_form(
    current: CellPeriodicSettings,
    atoms: Atoms,
    i18n: I18n | None = None,
) -> CellPeriodicSettings | None:
    """缓冲晶胞图层、成键组展开和周期范围，提交时原子化应用。"""
    i18n = _resolved_i18n(i18n)
    if not isinstance(current, CellPeriodicSettings):
        raise TypeError("cell periodic settings must be CellPeriodicSettings")
    if not isinstance(atoms, Atoms):
        raise TypeError("cell periodic settings must be bound to ASE Atoms")

    axes = (("a", current.a), ("b", current.b), ("c", current.c))
    with st.form("meia_cell_periodic_form", clear_on_submit=False):
        show_unit_cell = st.selectbox(
            i18n.text("periodic.cell_display"),
            [2, 1, 0],
            index=[2, 1, 0].index(current.show_unit_cell),
            format_func=lambda value: i18n.text(CELL_LABEL_KEYS[value]),
            key="meia_cell_periodic_show_unit_cell",
        )
        unwrap_bonded_groups = st.checkbox(
            i18n.text("periodic.unwrap_bonded"),
            value=current.unwrap_bonded_groups,
            key="meia_cell_periodic_unwrap_bonded_groups",
        )
        range_values: dict[str, tuple[int, int]] = {}
        for axis_index, (axis, axis_range) in enumerate(axes):
            periodic = bool(atoms.pbc[axis_index])
            start = _number_input(
                i18n.text("periodic.axis_start", axis=axis),
                None,
                int(axis_range.start if periodic else 0),
                key=f"meia_cell_periodic_{axis}_start",
                i18n=i18n,
                integer=True,
                format="%d",
                disabled=not periodic,
            )
            end = _number_input(
                i18n.text("periodic.axis_end", axis=axis),
                None,
                int(axis_range.end if periodic else 1),
                key=f"meia_cell_periodic_{axis}_end",
                i18n=i18n,
                integer=True,
                format="%d",
                disabled=not periodic,
            )
            range_values[axis] = (start, end)
            if not periodic:
                st.caption(i18n.text("periodic.non_pbc", axis=axis))

        candidate = None
        candidate_error = None
        displayed_count = None
        displayed_period_counts = None
        try:
            raw_candidate = CellPeriodicSettings(
                show_unit_cell=int(show_unit_cell),
                unwrap_bonded_groups=unwrap_bonded_groups,
                a=PeriodicRange(*range_values["a"]),
                b=PeriodicRange(*range_values["b"]),
                c=PeriodicRange(*range_values["c"]),
            )
            displayed_count = estimate_periodic_atom_instances(
                atoms,
                raw_candidate,
            )
            candidate = normalize_periodic_settings(
                atoms,
                raw_candidate,
            )
            # 非周期轴与零长度晶胞轴都已被规范化为单副本，与实际显示一致。
            displayed_period_counts = tuple(
                axis_range.end - axis_range.start
                for axis_range in (candidate.a, candidate.b, candidate.c)
            )
            displayed_count = estimate_periodic_atom_instances(atoms, candidate)
        except (TypeError, ValueError) as exc:
            candidate_error = exc
        if displayed_period_counts is not None:
            a_count, b_count, c_count = displayed_period_counts
            st.caption(
                i18n.text(
                    "periodic.current_counts",
                    a=a_count,
                    b=b_count,
                    c=c_count,
                )
            )
        if displayed_count is not None:
            st.caption(i18n.text("periodic.estimated_atoms", count=f"{displayed_count:,}"))
        else:
            st.caption(i18n.text("periodic.estimate_unavailable"))
        submitted = st.form_submit_button(
            i18n.text("periodic.apply"),
            type="primary",
        )

    if not submitted:
        return None
    if candidate_error is not None:
        st.error(i18n.error_text(candidate_error, "periodic.apply_failed"))
        return None
    return candidate


def render_export_form(
    current: ExportSettings,
    i18n: I18n | None = None,
) -> ExportSettings | None:
    """缓冲导出格式、DPI 和背景，仅在提交后返回。"""
    i18n = _resolved_i18n(i18n)
    formats = ["SVG", "PNG", "PDF"]
    with st.form("meia_export_form", clear_on_submit=False):
        export_format = st.selectbox(
            i18n.text("export.format"),
            formats,
            index=formats.index(current.format.upper()),
            key="meia_export_form_format",
        )
        dpi = _number_input(
            i18n.text("export.png_dpi"),
            LIMITS.EXPORT_DPI,
            int(current.dpi),
            key="meia_export_form_dpi",
            i18n=i18n,
            integer=True,
        )
        transparent = st.checkbox(
            i18n.text("export.transparent"),
            value=current.transparent,
            key="meia_export_form_transparent",
        )
        submitted = st.form_submit_button(i18n.text("export.apply"), type="primary")
    if not submitted:
        return None
    try:
        return ExportSettings(export_format.lower(), int(dpi), transparent)
    except (TypeError, ValueError) as exc:
        st.error(i18n.error_text(exc, "export.apply_failed"))
        return None


def _matched_bond_rule_counts(
    current: BondModuleSettings,
    atoms: Atoms,
) -> tuple[tuple[BondPairRule, ...], dict[tuple[str, str], int]]:
    """返回当前构型实际匹配到的持久规则及匹配数。"""
    try:
        counts = dict(
            resolve_bonds(
                atoms,
                BondSettings(
                    draw_bonds=current.draw_bonds,
                    pair_rules=current.pair_rules,
                    style=current.style,
                ),
            ).match_counts
        )
    except (BondRuleError, ValueError):
        counts = {}
    rules = tuple(
        rule for rule in current.pair_rules if counts.get(rule.pair, 0) > 0
    )
    return rules, counts


def matched_bond_pairs(
    current: BondModuleSettings,
    atoms: Atoms,
) -> tuple[tuple[str, str], ...]:
    """供化学键表单和原子选择共用的构型匹配元素对。"""
    rules, _counts = _matched_bond_rule_counts(current, atoms)
    return tuple(rule.pair for rule in rules)


def _bond_rule_summary(
    rules: tuple[BondPairRule, ...],
    counts: Mapping[tuple[str, str], int],
    i18n: I18n,
) -> go.Figure:
    return go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[
                        i18n.text("bonds.table.pair"),
                        i18n.text("bonds.table.visible"),
                        i18n.text("bonds.table.periodic"),
                        i18n.text("bonds.table.distance"),
                        i18n.text("bonds.table.matches"),
                    ],
                    fill_color="#E8EEF5",
                    align="left",
                ),
                cells=dict(
                    values=[
                        [f"{rule.pair[0]}–{rule.pair[1]}" for rule in rules],
                        [
                            i18n.text(
                                "common.show" if rule.enabled else "common.hide"
                            )
                            for rule in rules
                        ],
                        [
                            i18n.text(
                                "bonds.table.participates"
                                if rule.participates_in_periodic_unwrap
                                else "bonds.table.excluded"
                            )
                            for rule in rules
                        ],
                        [
                            f"{rule.min_distance:.3f} – {rule.max_distance:.3f}"
                            for rule in rules
                        ],
                        [counts.get(rule.pair, 0) for rule in rules],
                    ],
                    align="left",
                ),
            )
        ]
    ).update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=max(95, 32 * len(rules) + 50),
    )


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
        st.plotly_chart(
            _bond_rule_summary(matched_rules, match_counts, i18n),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    else:
        st.caption(i18n.text("bonds.no_matches"))

    rules_by_pair = {rule.pair: rule for rule in matched_rules}
    with st.form("meia_bond_form", clear_on_submit=False):
        draw_bonds = st.checkbox(
            i18n.text("bonds.show_detected"),
            value=current.draw_bonds,
            key="meia_bond_form_draw_bonds",
        )
        width_ratio = _slider(
            i18n.text("bonds.width_ratio"),
            LIMITS.BOND_WIDTH_RATIO,
            resolve_active_bond_width(size_profiles),
            key="meia_bond_form_width_ratio",
        )
        stroke_width = _slider(
            i18n.text("bonds.stroke_width"),
            LIMITS.BOND_STROKE_WIDTH,
            current.style.stroke_width,
            key="meia_bond_form_stroke_width",
        )
        stroke_color = st.color_picker(
            i18n.text("bonds.stroke_color"),
            current.style.stroke_color,
            key="meia_bond_form_stroke_color",
        )

        rule_values = {}
        for pair, rule in rules_by_pair.items():
            label = f"{pair[0]}–{pair[1]}"
            st.markdown(f"**{label}**")
            pair_key = f"meia_bond_form_{pair[0]}_{pair[1]}"
            enabled = st.checkbox(
                i18n.text("bonds.show_pair", pair=label),
                value=rule.enabled,
                key=f"{pair_key}_enabled",
            )
            participates = st.checkbox(
                i18n.text("bonds.pair_periodic", pair=label),
                value=rule.participates_in_periodic_unwrap,
                key=f"{pair_key}_periodic",
            )
            minimum = _number_input(
                i18n.text("bonds.pair_minimum", pair=label),
                LIMITS.PAIR_DISTANCE,
                rule.min_distance,
                key=f"{pair_key}_minimum",
                i18n=i18n,
            )
            maximum = _number_input(
                i18n.text("bonds.pair_maximum", pair=label),
                LIMITS.PAIR_DISTANCE,
                rule.max_distance,
                key=f"{pair_key}_maximum",
                i18n=i18n,
            )
            rule_values[pair] = (enabled, participates, minimum, maximum)

        st.markdown(i18n.text("hydrogen.heading"))
        draw_hydrogen_bonds = st.checkbox(
            i18n.text("hydrogen.show"),
            value=current.hydrogen_bonds.draw,
            key="meia_bond_form_hydrogen_draw",
        )
        hydrogen_maximum = _number_input(
            i18n.text("hydrogen.maximum"),
            LIMITS.HYDROGEN_BOND_DISTANCE,
            current.hydrogen_bonds.max_hydrogen_oxygen_distance,
            key="meia_bond_form_hydrogen_maximum",
            i18n=i18n,
        )
        hydrogen_angle = _number_input(
            i18n.text("hydrogen.minimum_angle"),
            LIMITS.HYDROGEN_BOND_ANGLE,
            current.hydrogen_bonds.min_angle_degrees,
            key="meia_bond_form_hydrogen_angle",
            i18n=i18n,
        )

        elements = sorted(
            set(atoms.get_chemical_symbols()),
            key=lambda symbol: atomic_numbers[symbol],
        )
        if elements:
            add_pair_enabled = st.checkbox(
                i18n.text("bonds.add_pair"),
                value=False,
                key="meia_bond_form_add_enabled",
            )
            element_a = st.selectbox(
                i18n.text("bonds.element_a"),
                elements,
                key="meia_bond_form_element_a",
            )
            element_b = st.selectbox(
                i18n.text("bonds.element_b"),
                elements,
                key="meia_bond_form_element_b",
            )
        else:
            add_pair_enabled = False
            element_a = None
            element_b = None

        submitted = st.form_submit_button(
            i18n.text("bonds.apply"),
            type="primary",
            disabled=len(atoms) == 0,
        )

    if not submitted:
        return None
    try:
        updated_rules = {
            pair: BondPairRule(
                pair[0],
                pair[1],
                minimum,
                maximum,
                enabled=enabled,
                participates_in_periodic_unwrap=participates,
            )
            for pair, (
                enabled,
                participates,
                minimum,
                maximum,
            ) in rule_values.items()
        }
        rules = tuple(
            updated_rules.get(rule.pair, rule) for rule in current.pair_rules
        )
        if add_pair_enabled:
            added_pair = normalize_element_pair(element_a, element_b)
            if added_pair in {rule.pair for rule in rules}:
                st.warning(
                    i18n.text(
                        "bonds.pair_exists",
                        pair=f"{added_pair[0]}–{added_pair[1]}",
                    )
                )
            else:
                rules += (
                    BondPairRule(
                        added_pair[0],
                        added_pair[1],
                        0.0,
                        default_pair_max_distance(
                            added_pair[0],
                            added_pair[1],
                            bond_cutoff=current.defaults.bond_cutoff,
                            pair_distance_multipliers=(
                                current.defaults.multiplier_mapping()
                            ),
                        ),
                        enabled=True,
                        participates_in_periodic_unwrap=True,
                    ),
                )
        candidate = BondModuleSettings(
            draw_bonds=draw_bonds,
            style=BondStrokeStyle(stroke_width, stroke_color),
            defaults=current.defaults,
            pair_rules=rules,
            hydrogen_bonds=HydrogenBondSettings(
                draw_hydrogen_bonds,
                hydrogen_maximum,
                hydrogen_angle,
            ),
        )
        validate_bond_settings(
            atoms,
            BondSettings(
                draw_bonds=candidate.draw_bonds,
                pair_rules=candidate.pair_rules,
                style=BondStyle(
                    width_ratio,
                    candidate.style.stroke_width,
                    candidate.style.stroke_color,
                ),
            ),
        )
        return BondFormSubmission(
            bonds=candidate,
            size_profiles=replace_active_bond_width(size_profiles, width_ratio),
        )
    except (BondRuleError, TypeError, ValueError) as exc:
        st.error(i18n.error_text(exc, "bonds.apply_failed"))
        return None


def render_atom_selection_form(
    current: AtomSelectionSettings,
    atoms: Atoms,
    available_pairs,
    i18n: I18n | None = None,
) -> AtomSelectionSettings | None:
    """统一单选/多选入口，并一次性应用显式启用的原子操作。"""
    i18n = _resolved_i18n(i18n)
    symbols = atoms.get_chemical_symbols()
    atom_indices = list(range(len(atoms)))
    elements = sorted(set(symbols), key=lambda symbol: atomic_numbers[symbol])
    pairs = tuple(sorted(set(available_pairs)))
    hidden = {item.atom_index for item in current.hidden_atoms}
    raw_revision = st.session_state.get(ATOM_SELECTION_DRAFT_REVISION_KEY, 0)
    revision = (
        raw_revision
        if isinstance(raw_revision, int) and raw_revision >= 0
        else 0
    )

    def draft_key(base: str) -> str:
        return atom_selection_draft_widget_key(base, revision)

    large_selection = len(atoms) >= LARGE_SELECTION_THRESHOLD
    searchable: tuple[int, ...] | list[int] = ()
    page_selected: tuple[int, ...] | list[int] = ()
    page_action = "add"
    active_page = None

    with st.form(
        draft_key("meia_atom_selection_form"),
        clear_on_submit=False,
    ):
        if large_selection:
            st.caption(
                i18n.text(
                    "selection.summary_count",
                    count=len(current.selected_atom_indices),
                )
            )
            if current.selected_atom_indices:
                summary_labels = [
                    f"{symbols[index]} #{index + 1}"
                    + (
                        i18n.text("selection.hidden_suffix")
                        if index in hidden
                        else ""
                    )
                    for index in current.selected_atom_indices[:20]
                ]
                st.caption(
                    i18n.text(
                        "selection.summary_atoms",
                        atoms=", ".join(summary_labels),
                    )
                )
            page_count = (len(atoms) + ATOM_SELECTION_PAGE_SIZE - 1) // (
                ATOM_SELECTION_PAGE_SIZE
            )
            page_number = _number_input(
                i18n.text("selection.page_number", count=page_count),
                NumericLimit(1, page_count, 1),
                1,
                key=draft_key("meia_atom_selection_page_number"),
                i18n=i18n,
                integer=True,
            )
            active_page = selection_page(len(atoms), page_number)
            page_selected = st.multiselect(
                i18n.text(
                    "selection.page_atoms",
                    count=ATOM_SELECTION_PAGE_SIZE,
                ),
                active_page.indices,
                format_func=lambda index: (
                    f"{symbols[index]} #{index + 1}"
                    + (
                        i18n.text("selection.hidden_suffix")
                        if index in hidden
                        else ""
                    )
                ),
                key=draft_key(
                    f"meia_atom_selection_page_indices_{page_number}"
                ),
            )
            page_action = st.selectbox(
                i18n.text("selection.page_action"),
                ("add", "remove"),
                format_func=lambda action: i18n.text(
                    f"selection.page_action.{action}"
                ),
                key=draft_key("meia_atom_selection_page_action"),
            )
        else:
            selection_widget_key = draft_key("meia_atom_selection_indices")
            selection_default = (
                {"default": list(current.selected_atom_indices)}
                if selection_widget_key not in st.session_state
                else {}
            )
            searchable = st.multiselect(
                i18n.text("selection.current"),
                atom_indices,
                format_func=lambda index: (
                    f"{symbols[index]} #{index + 1}"
                    + (
                        i18n.text("selection.hidden_suffix")
                        if index in hidden
                        else ""
                    )
                ),
                key=selection_widget_key,
                **selection_default,
            )
        index_expression = st.text_input(
            i18n.text("selection.by_index"),
            value="",
            placeholder=i18n.text("selection.by_index_placeholder"),
            key=draft_key("meia_atom_selection_range"),
        )
        selected_elements = st.multiselect(
            i18n.text("selection.by_element"),
            elements,
            key=draft_key("meia_atom_selection_elements"),
        )
        invert_final = st.checkbox(
            i18n.text("selection.invert"),
            value=False,
            key=draft_key("meia_atom_selection_invert"),
        )
        clear_selection = st.checkbox(
            i18n.text("selection.clear"),
            value=False,
            key=draft_key("meia_atom_selection_clear"),
        )

        st.markdown(i18n.text("selection.operations_heading"))
        change_color = st.checkbox(
            i18n.text("selection.change_color"),
            value=False,
            key=draft_key("meia_atom_selection_change_color"),
        )
        color_choice = st.selectbox(
            i18n.text("selection.color_action"),
            COLOR_ACTIONS,
            format_func=lambda action: i18n.text(
                f"selection.color_action.{action}"
            ),
            key=draft_key("meia_atom_selection_color_action"),
        )
        color = st.color_picker(
            i18n.text("selection.atom_color"),
            "#6699CC",
            key=draft_key("meia_atom_selection_color"),
        )
        change_strength = st.checkbox(
            i18n.text("selection.change_strength"),
            value=False,
            key=draft_key("meia_atom_selection_change_strength"),
        )
        strength_percent = st.slider(
            i18n.text("selection.target_strength"),
            0,
            100,
            30,
            5,
            format="%d%%",
            key=draft_key("meia_atom_selection_strength"),
        )
        change_visibility = st.checkbox(
            i18n.text("selection.change_visibility"),
            value=False,
            key=draft_key("meia_atom_selection_change_visibility"),
        )
        visibility_choice = st.selectbox(
            i18n.text("selection.visibility_action"),
            ATOM_VISIBILITY_ACTIONS,
            format_func=lambda action: i18n.text(
                f"selection.visibility_action.{action}"
            ),
            key=draft_key("meia_atom_selection_visibility_action"),
        )
        hydrogen_bond_choice = st.selectbox(
            i18n.text("selection.hydrogen_rule"),
            tuple(code for code, _value in PAIR_VISIBILITY_OPTIONS),
            format_func=lambda code: i18n.text(f"selection.pair_action.{code}"),
            key=draft_key("meia_atom_selection_hydrogen_bond_visibility"),
        )
        pair_choices = {
            pair: st.selectbox(
                i18n.text(
                    "selection.bond_rule",
                    pair=f"{pair[0]}–{pair[1]}",
                ),
                tuple(code for code, _value in PAIR_VISIBILITY_OPTIONS),
                format_func=lambda code: i18n.text(
                    f"selection.pair_action.{code}"
                ),
                key=draft_key(
                    f"meia_atom_selection_pair_{pair[0]}_{pair[1]}"
                ),
            )
            for pair in pairs
        }
        submitted = st.form_submit_button(
            i18n.text("selection.apply"),
            type="primary",
            disabled=len(atoms) == 0,
        )

    if not submitted:
        return None
    try:
        if active_page is None:
            final = set(searchable)
        else:
            final = set(
                apply_page_selection(
                    current.selected_atom_indices,
                    page_selected,
                    page_action,
                    allowed_indices=active_page.indices,
                )
            )
        final.update(parse_atom_index_expression(index_expression, len(atoms)))
        final.update(
            index
            for index, symbol in enumerate(symbols)
            if symbol in set(selected_elements)
        )
        if invert_final:
            final = set(atom_indices) - final
        if clear_selection:
            final = set()

        candidate = replace_selected_indices(current, final, len(atoms))
        if change_color:
            color_action = color_choice
            operation_color = color if color_action == "set" else None
        else:
            color_action = "unchanged"
            operation_color = None
        operation = AtomSelectionOperation(
            color_action=color_action,
            color=operation_color,
            strength=strength_percent / 100.0 if change_strength else None,
            visibility_action=(
                visibility_choice if change_visibility else "unchanged"
            ),
            hydrogen_bond_visibility=PAIR_VISIBILITY_VALUES[
                hydrogen_bond_choice
            ],
            bond_visibility={
                pair: PAIR_VISIBILITY_VALUES[label]
                for pair, label in pair_choices.items()
            },
        )
        updated = apply_atom_selection_operation(
            atoms,
            candidate,
            operation,
            pairs,
        )
        validate_atom_selection_settings(atoms, updated, pairs)
        return updated
    except (TypeError, ValueError) as exc:
        st.error(i18n.error_text(exc, "selection.apply_failed"))
        return None


_PREFIX = "meia_surface_"


def parse_indices(text, count):
    """Parse one-based file numbers, returning canonical zero-based indices."""
    result = set()
    for item in re.split(r"[\s,，;；、]+", text.strip()):
        match = re.fullmatch(r"(\d+)(?:[-–](\d+))?", item)
        if match is None:
            raise LocalizedError("Invalid atom list", message_key="surface.ids_invalid")
        start = int(match[1])
        end = int(match[2] or start)
        if not 1 <= start <= end <= count:
            raise LocalizedError("Invalid atom range", message_key="surface.ids_invalid")
        result.update(range(start-1, end))
    return tuple(sorted(result))


def session_surface(active, settings):
    if not (settings.enabled or settings.mark):
        return None
    # A single entry per session. Camera, appearance and 3D selection do not alter geometry.
    key = (active.structure_id, replace(settings, enabled=True, mark=False, opacity=1.0))
    cached = st.session_state.get("meia_cached_surface")
    if cached is None or cached[0] != key:
        cached = (key, build_surface(active.atoms, settings))
        st.session_state["meia_cached_surface"] = cached
    return cached[1]


def render_surface_controls(active, state, i18n):
    current = state.surface
    t = i18n.text
    with st.expander(t("surface.title")):
        st.caption(t("surface.scope"))
        enabled = st.checkbox(t("surface.show"), current.enabled, key=_PREFIX+"show")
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
        with st.form(_PREFIX+"form"):
            if group == "custom":
                text = st.text_input(t("surface.ids"), value=", ".join(str(i+1) for i in current.indices),
                                     key=_PREFIX+"ids")
            sigma, threshold, offset, length = current.sigma, current.threshold, current.offset, current.length
            if mode == "density" or group == "outer":
                sigma = _number_input(t("surface.sigma"), LIMITS.SURFACE_SIGMA, sigma, key=_PREFIX+"sigma", i18n=i18n)
                threshold = _number_input(t("surface.threshold"), LIMITS.SURFACE_THRESHOLD, threshold, key=_PREFIX+"threshold",
                                          i18n=i18n, format="%.3f")
            if mode == "density":
                offset = _number_input(t("surface.offset"), LIMITS.SURFACE_OFFSET, offset, key=_PREFIX+"offset", i18n=i18n)
            else:
                length = _number_input(t("surface.length"), LIMITS.SURFACE_LENGTH, length, key=_PREFIX+"length", i18n=i18n)
            opacity = _slider(t("surface.opacity"), LIMITS.SURFACE_OPACITY, current.opacity, key=_PREFIX+"opacity")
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
