"""Streamlit 侧边栏表单、选择分页与界面曲面控件输入。"""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
from ase import Atoms

from meia.style import (
    AtomColorOverride,
    AtomColorStrength,
    AtomSelectionSettings,
    HydrogenBondSettings,
    RadiusMode as ProfileRadiusMode,
    SizeProfileSettings,
    UniformSizeProfile,
    AtomCellSettings,
    BondModuleSettings,
    ExportSettings,
)
from meia.bond_rules import AtomBondOverride, BondPairRule, BondStrokeStyle, OverrideVisibility
from meia.i18n import LocalizedError
from meia.interface_surface import SurfaceSettings
from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.sidebar import (
    ATOM_SELECTION_PAGE_SIZE,
    LARGE_SELECTION_THRESHOLD,
    apply_page_selection,
    selection_page,
    ATOM_SELECTION_DRAFT_REVISION_KEY,
    AtomFormSubmission,
    parse_indices,
    render_atom_cell_form,
    render_atom_selection_form,
    render_bond_form,
    render_cell_periodic_form,
    render_export_form,
    session_surface,
)


class FakeStreamlit:
    def __init__(self, *, submitted=(), values=None, keyed_session=False, session_state=None):
        self.submitted = set(submitted)
        self.values = dict(values or {})
        self.keyed_session = keyed_session
        self.session_state = dict(session_state or {})
        self.form_calls = []
        self.errors = []
        self.warnings = []
        self.widget_labels = []
        self.selectbox_options = {}
        self.plotly_figures = []
        self.captions = []
        self.widget_kwargs = {}
        self.formatted_options = {}

    def _widget_value(self, label, default, kwargs):
        """可选地模拟 Streamlit 的 keyed widget 首次默认值和重跑优先级。"""
        key = kwargs.get("key")
        if self.keyed_session and key is not None:
            if key not in self.session_state:
                self.session_state[key] = self.values.get(
                    key,
                    self.values.get(label, default),
                )
            return self.session_state[key]
        return self.values.get(label, default)

    def columns(self, count):
        return [nullcontext() for _ in range(count)]

    def form(self, key, clear_on_submit=False):
        self.form_calls.append((key, clear_on_submit))
        return nullcontext()

    def selectbox(self, label, options, index=0, **_kwargs):
        self.widget_labels.append(label)
        self.selectbox_options[label] = tuple(options)
        self.widget_kwargs[label] = dict(_kwargs)
        return self._widget_value(label, options[index], _kwargs)

    def text_input(self, label, value="", **_kwargs):
        self.widget_labels.append(label)
        self.widget_kwargs[label] = dict(_kwargs)
        return self._widget_value(label, value, _kwargs)

    def slider(self, label, minimum, maximum, value, step, **_kwargs):
        self.widget_labels.append(label)
        self.widget_kwargs[label] = {
            **dict(_kwargs),
            "min_value": minimum,
            "max_value": maximum,
            "step": step,
        }
        return self._widget_value(label, value, _kwargs)

    def number_input(self, label, *args, value=None, **_kwargs):
        self.widget_labels.append(label)
        if value is None:
            value = args[2]
        self.widget_kwargs[label] = {**_kwargs, "value": value}
        return self._widget_value(label, value, _kwargs)

    def checkbox(self, label, value=False, **_kwargs):
        self.widget_labels.append(label)
        return self._widget_value(label, value, _kwargs)

    def color_picker(self, label, value, **_kwargs):
        self.widget_labels.append(label)
        return self.values.get(label, value)

    def form_submit_button(self, label, **_kwargs):
        return label in self.submitted

    def multiselect(self, label, options, **_kwargs):
        self.widget_labels.append(label)
        self.widget_kwargs[label] = dict(_kwargs)
        format_func = _kwargs.get("format_func")
        if format_func is not None:
            self.formatted_options[label] = tuple(
                format_func(option) for option in options
            )
        key = _kwargs.get("key")
        if key in self.session_state:
            return self.session_state[key]
        return self.values.get(label, _kwargs.get("default", []))

    def markdown(self, _value, **_kwargs):
        return None

    def caption(self, value, **_kwargs):
        self.captions.append(value)
        return None

    def plotly_chart(self, figure, **_kwargs):
        self.plotly_figures.append(figure)
        return None

    def error(self, message):
        self.errors.append(message)

    def warning(self, message):
        self.warnings.append(message)


class StrictBoundsFakeStreamlit(FakeStreamlit):
    """模拟 Streamlit 对初始值越过控件边界时的拒绝行为。"""

    @staticmethod
    def _require_value_in_bounds(value, minimum, maximum):
        if not minimum <= value <= maximum:
            raise ValueError(f"widget value {value} outside [{minimum}, {maximum}]")

    @staticmethod
    def _require_consistent_types(*args):
        """Streamlit 要求 min/max/value/step 同为 int 或同为 float。"""
        given = [arg for arg in args if arg is not None]
        if any(isinstance(arg, float) for arg in given) and any(
            isinstance(arg, int) for arg in given
        ):
            raise ValueError(f"mixed numeric argument types: {given}")

    def slider(self, label, minimum, maximum, value, step, **kwargs):
        self._require_value_in_bounds(value, minimum, maximum)
        self._require_consistent_types(minimum, maximum, value, step)
        return super().slider(label, minimum, maximum, value, step, **kwargs)

    def number_input(self, label, *args, value=None, **kwargs):
        if value is None:
            value = args[2]
        minimum = kwargs.get("min_value", args[0] if args else None)
        maximum = kwargs.get("max_value", args[1] if len(args) > 1 else None)
        widget_value = value
        key = kwargs.get("key")
        if self.keyed_session and key in self.session_state:
            widget_value = self.session_state[key]
        self._require_value_in_bounds(widget_value, minimum, maximum)
        self._require_consistent_types(minimum, maximum, widget_value, kwargs.get("step"))
        return super().number_input(label, *args, value=value, **kwargs)


def _default_atom_cell():
    return AtomCellSettings()


def _default_profiles():
    return SizeProfileSettings()


def _bond_settings() -> BondModuleSettings:
    return BondModuleSettings(
        draw_bonds=True,
        style=BondStrokeStyle(0.25, "#231815"),
        pair_rules=(
            BondPairRule("H", "O", 0.0, 1.2, enabled=True),
            BondPairRule("Ca", "O", 2.1, 2.8, enabled=False),
            BondPairRule("Si", "O", 1.4, 1.9, enabled=True),
        ),
    )


def test_atom_form_applies_target_profile_and_atom_settings_together(monkeypatch):
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    current = _default_atom_cell()
    profiles = SizeProfileSettings(
        uniform=UniformSizeProfile(
            global_scale=1.0,
            reference_radius_angstrom=0.35,
            bond_width_ratio=0.61,
        )
    )
    fake = FakeStreamlit(
        submitted={"应用原子设置"},
        keyed_session=True,
        values={
            "meia_atom_cell_radius_mode": ProfileRadiusMode.UNIFORM.value,
            "meia_atom_cell_uniform_global_scale": 1.0,
            "meia_atom_cell_uniform_reference_radius": 0.30,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_atom_cell_form(
        current,
        profiles,
        atoms,
        current.element_colors,
    )

    assert isinstance(result, AtomFormSubmission)
    assert result.size_profiles.active_mode is ProfileRadiusMode.UNIFORM
    assert result.size_profiles.uniform.reference_radius_angstrom == 0.30
    assert result.size_profiles.uniform.bond_width_ratio == 0.61
    assert result.atom_cell.outline_width == current.outline_width


@pytest.mark.parametrize(
    ("scale", "uniform_reference", "override", "expected_scale_bound", "expected_uniform_bound", "expected_radius_bound"),
    [(2.0, 10.0, 12.0, (0.1, 2.0), (0.1, 10.0), (0.01, 24.0))],
)
def test_atom_form_safely_mounts_legal_imported_radii_outside_preferred_ui_range(
    monkeypatch,
    scale,
    uniform_reference,
    override,
    expected_scale_bound,
    expected_uniform_bound,
    expected_radius_bound,
):
    """严格 v7 允许正有限值，侧栏必须能承接超出常用编辑范围的已应用状态。"""
    atoms = Atoms("O", positions=[[0, 0, 0]])
    current = _default_atom_cell()
    profiles = SizeProfileSettings(
        active_mode=ProfileRadiusMode.UNIFORM,
        uniform=UniformSizeProfile(
            global_scale=scale,
            reference_radius_angstrom=uniform_reference,
            reference_overrides_angstrom={"O": override},
        ),
    )
    fake = StrictBoundsFakeStreamlit(keyed_session=True)
    monkeypatch.setattr("meia.sidebar.st", fake)

    assert render_atom_cell_form(
        current, profiles, atoms, current.element_colors
    ) is None
    scale_kwargs = fake.widget_kwargs["全局半径缩放"]
    uniform_kwargs = fake.widget_kwargs["统一基础半径 / Å"]
    radius_kwargs = fake.widget_kwargs["O 最终显示半径 / Å"]
    assert (
        scale_kwargs["min_value"],
        scale_kwargs["max_value"],
    ) == pytest.approx(expected_scale_bound)
    assert (
        uniform_kwargs["min_value"],
        uniform_kwargs["max_value"],
    ) == pytest.approx(expected_uniform_bound)
    assert (
        radius_kwargs["min_value"],
        radius_kwargs["max_value"],
    ) == pytest.approx(expected_radius_bound)


def _bonds(**changes):
    return replace(_bond_settings(), **changes)


@pytest.mark.parametrize(
    ("form", "applied", "label"),
    [
        ("export", ExportSettings(dpi=2400), "PNG 分辨率 (DPI)"),
        ("export", ExportSettings(dpi=50), "PNG 分辨率 (DPI)"),
        ("bond", _bonds(hydrogen_bonds=HydrogenBondSettings(True, 0.01, 120.0)), "H···O 最大距离 / Å"),
        ("bond", _bonds(pair_rules=(BondPairRule("H", "O", 0.0, 60.0),)), "H–O 最大距离 / Å"),
    ],
)
def test_forms_mount_applied_values_outside_preferred_limits(monkeypatch, form, applied, label):
    """严格 schema 放行的已应用值超出常用编辑范围时，控件扩界承接而不是崩溃。"""
    fake = StrictBoundsFakeStreamlit(keyed_session=True)
    monkeypatch.setattr("meia.sidebar.st", fake)
    if form == "export":
        assert render_export_form(applied) is None
    else:
        assert render_bond_form(
            applied, _default_profiles(), Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
        ) is None
    kwargs = fake.widget_kwargs[label]
    assert kwargs["min_value"] <= kwargs["value"] <= kwargs["max_value"]


def test_cleared_number_inputs_fall_back_to_applied_values(monkeypatch):
    """Streamlit 1.38 清空数值框时返回 None：回退到已应用值并提示，不抛异常。"""
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    bonds = _bonds(hydrogen_bonds=HydrogenBondSettings(True, 2.3, 135.0))
    fake = FakeStreamlit(
        submitted={"应用导出设置", "应用化学键设置", "应用晶胞与周期性设置"},
        keyed_session=True,
        session_state={
            "meia_export_form_dpi": None,
            "meia_bond_form_H_O_maximum": None,
            "meia_bond_form_hydrogen_maximum": None,
            "meia_cell_periodic_a_start": None,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    assert render_export_form(ExportSettings("png", 300, True)) == ExportSettings("png", 300, True)
    assert render_bond_form(bonds, _default_profiles(), atoms).bonds == bonds
    assert render_cell_periodic_form(CellPeriodicSettings(), atoms) == CellPeriodicSettings()
    assert len(fake.warnings) == 4


def test_radius_draft_keys_preserve_profiles_across_mode_reruns(monkeypatch):
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    current = _default_atom_cell()
    profiles = _default_profiles()
    fake = FakeStreamlit(
        keyed_session=True,
        values={
            "meia_atom_cell_radius_mode": ProfileRadiusMode.UNIFORM.value,
            "meia_atom_cell_uniform_global_scale": 1.0,
            "meia_atom_cell_uniform_display_radius_H": 0.8,
            "meia_atom_cell_uniform_display_radius_O": 1.2,
        },
        session_state={
            "meia_atom_cell_covalent_display_radius_H": 0.2,
            "meia_atom_cell_covalent_display_radius_O": 0.4,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    assert render_atom_cell_form(
        current, profiles, atoms, current.element_colors
    ) is None
    assert fake.session_state["meia_atom_cell_uniform_display_radius_H"] == 0.8
    assert fake.session_state["meia_atom_cell_uniform_display_radius_O"] == 1.2
    assert fake.session_state["meia_atom_cell_covalent_display_radius_H"] == pytest.approx(0.2)
    assert fake.session_state["meia_atom_cell_covalent_display_radius_O"] == pytest.approx(0.4)

    fake.session_state["meia_atom_cell_radius_mode"] = ProfileRadiusMode.COVALENT.value
    assert render_atom_cell_form(
        current, profiles, atoms, current.element_colors
    ) is None
    assert fake.session_state["meia_atom_cell_covalent_display_radius_H"] == 0.2
    assert profiles.active_mode is ProfileRadiusMode.COVALENT


def test_atom_form_element_edit_writes_only_active_profile(monkeypatch):
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    current = _default_atom_cell()
    fake = FakeStreamlit(
        submitted={"应用原子设置"},
        keyed_session=True,
        values={"meia_atom_cell_covalent_display_radius_O": 0.7},
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_atom_cell_form(
        current, _default_profiles(), atoms, current.element_colors
    )

    assert result is not None
    assert result.size_profiles.active_mode is ProfileRadiusMode.COVALENT
    assert result.size_profiles.covalent.reference_overrides_angstrom["O"] == (
        pytest.approx(0.7 / 0.6)
    )
    assert "H" not in result.size_profiles.covalent.reference_overrides_angstrom
    assert dict(result.size_profiles.uniform.reference_overrides_angstrom) == {}


def test_atom_form_scale_and_edited_element_use_absolute_precedence(monkeypatch):
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    current = _default_atom_cell()
    fake = FakeStreamlit(
        keyed_session=True,
    )
    monkeypatch.setattr("meia.sidebar.st", fake)
    profiles = _default_profiles()

    assert render_atom_cell_form(
        current, profiles, atoms, current.element_colors
    ) is None
    fake.session_state["meia_atom_cell_covalent_global_scale"] = 0.8
    fake.session_state["meia_atom_cell_covalent_display_radius_O"] = 0.7
    fake.submitted.add("应用原子设置")

    result = render_atom_cell_form(
        current, profiles, atoms, current.element_colors
    )

    assert result is not None
    assert result.size_profiles.covalent.global_scale == 0.8
    assert result.size_profiles.covalent.reference_overrides_angstrom["O"] == (
        pytest.approx(0.875)
    )
    assert "H" not in result.size_profiles.covalent.reference_overrides_angstrom


def test_atom_form_invalid_candidate_is_atomic(monkeypatch):
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    current = _default_atom_cell()
    fake = FakeStreamlit(
        submitted={"应用原子设置"},
        keyed_session=True,
        session_state={"meia_atom_cell_covalent_display_radius_O": -1},
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_atom_cell_form(
        current, _default_profiles(), atoms, current.element_colors
    )

    assert result is None
    assert len(fake.errors) == 1
    assert fake.errors == ["O 显示半径必须大于 0 Å；收到 -1。"]
    assert current == _default_atom_cell()


def test_cell_periodic_form_normalizes_non_pbc_and_reports_instance_count(
    monkeypatch,
):
    """非 PBC 轴即使有草稿输入，应仍以 [0,1) 原子化应用。"""
    atoms = Atoms(
        "H2",
        positions=[[0, 0, 0], [1, 0, 0]],
        cell=[5, 5, 5],
        pbc=[True, False, True],
    )
    fake = FakeStreamlit(
        submitted={"应用晶胞与周期性设置"},
        values={
            "a 起点": -1,
            "a 终点": 2,
            "b 起点": -2,
            "b 终点": 3,
            "c 起点": 0,
            "c 终点": 2,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_cell_periodic_form(CellPeriodicSettings(), atoms)

    assert result is not None
    assert result.a == PeriodicRange(-1, 2)
    assert result.b == PeriodicRange(0, 1)
    assert result.c == PeriodicRange(0, 2)
    assert fake.widget_kwargs["b 起点"]["disabled"] is True
    assert fake.widget_kwargs["b 终点"]["disabled"] is True
    assert any("非 PBC" in caption and "b" in caption for caption in fake.captions)
    assert "当前周期数：a=3，b=1，c=2" in fake.captions
    assert "预计显示 12 个原子实例" in fake.captions


def test_cell_periodic_form_counts_zero_length_axis_as_a_single_copy(monkeypatch):
    """零长度晶胞轴会被规范化为单副本，周期数提示应与实际显示的实例数一致。"""
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 0, 5], pbc=True)
    fake = FakeStreamlit(
        values={
            "a 起点": -1,
            "a 终点": 2,
            "b 起点": -2,
            "b 终点": 3,
            "c 起点": 0,
            "c 终点": 2,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    render_cell_periodic_form(
        CellPeriodicSettings(a=PeriodicRange(-1, 2), b=PeriodicRange(-2, 3), c=PeriodicRange(0, 2)),
        atoms,
    )

    assert "当前周期数：a=3，b=1，c=2" in fake.captions
    assert "预计显示 12 个原子实例" in fake.captions


def test_export_form_is_buffered_and_returns_complete_settings(monkeypatch):
    current = ExportSettings()
    fake = FakeStreamlit(
        submitted={"应用导出设置"},
        values={"导出格式": "PNG", "PNG 分辨率 (DPI)": 900, "透明背景": False},
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_export_form(current)

    assert result == ExportSettings("png", 900, False)
    assert fake.form_calls == [("meia_export_form", False)]
    assert fake.session_state == {}


def test_bond_form_adds_a_current_structure_element_pair(monkeypatch):
    """新增元素对应保留已有规则并追加规范化的默认规则。"""
    fake = FakeStreamlit(
        submitted={"应用化学键设置"},
        values={
            "新增该元素对": True,
            "元素 A": "Ca",
            "元素 B": "O",
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)
    current = BondModuleSettings(
        pair_rules=(BondPairRule("H", "O", 0.0, 1.2),),
    )

    result = render_bond_form(
        current,
        _default_profiles(),
        Atoms("HOCa", positions=[[0, 0, 0], [1, 0, 0], [5, 0, 0]]),
    )

    assert result is not None
    by_pair = {rule.pair: rule for rule in result.bonds.pair_rules}
    assert set(by_pair) == {("H", "O"), ("Ca", "O")}
    assert by_pair[("Ca", "O")].min_distance == 0.0
    assert by_pair[("Ca", "O")].enabled is True
    assert by_pair[("Ca", "O")].participates_in_periodic_unwrap is True


def test_bond_form_submit_returns_total_global_state_and_keeps_zero_match_rule(
    monkeypatch,
):
    fake = FakeStreamlit(
        submitted={"应用化学键设置"},
        values={
            "显示普通化学键": False,
            "统一键宽比例": 0.30,
            "统一描边粗细": 0.10,
            "显示氢键": False,
            "H···O 最大距离 / Å": 2.3,
            "O–H···O 最小夹角 / °": 135.0,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_bond_form(
        _bond_settings(),
        _default_profiles(),
        Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]]),
    )

    assert result is not None
    assert result.bonds.draw_bonds is False
    assert result.size_profiles.covalent.bond_width_ratio == 0.30
    assert result.bonds.style.stroke_width == 0.10
    by_pair = {rule.pair: rule for rule in result.bonds.pair_rules}
    assert set(by_pair) == {("H", "O"), ("Ca", "O"), ("O", "Si")}
    assert by_pair[("Ca", "O")] == _bond_settings().pair_rules[1]
    assert by_pair[("O", "Si")] == _bond_settings().pair_rules[2]
    assert result.bonds.hydrogen_bonds == HydrogenBondSettings(False, 2.3, 135.0)


def test_atom_selection_form_uses_deterministic_union_then_invert_algorithm(
    monkeypatch,
):
    atoms = Atoms(
        symbols=["H", "O", "Ca", "C"],
        positions=[[0, 0, 0], [1, 0, 0], [5, 0, 0], [8, 0, 0]],
    )
    fake = FakeStreamlit(
        submitted={"应用原子操作"},
        values={
            "当前选择（可搜索）": [0],
            "按序号加入选择": "2",
            "按元素加入选择": ["Ca"],
            "反选最终集合": True,
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_atom_selection_form(
        AtomSelectionSettings(),
        atoms,
        (("H", "O"), ("Ca", "O")),
    )

    assert result is not None
    assert result.selected_atom_indices == (3,)
    assert result.color_overrides == ()
    assert result.color_strengths == ()
    assert result.bond_overrides == ()


def test_large_atom_selection_combines_page_index_and_element_union(monkeypatch):
    symbols = ["H"] * 997 + ["O", "Ca", "C"]
    atoms = Atoms(symbols=symbols, positions=[[0, 0, 0]] * 1000)
    current = AtomSelectionSettings(selected_atom_indices=(900,))
    fake = FakeStreamlit(
        submitted={"应用原子操作"},
        values={
            "原子页码（共 5 页）": 1,
            "当前页原子（最多 200 个）": [5],
            "当前页操作": "add",
            "按序号加入选择": "250",
            "按元素加入选择": ["Ca"],
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_atom_selection_form(current, atoms, ())

    assert result is not None
    assert result.selected_atom_indices == (5, 249, 900, 998)


def test_atom_selection_reset_revision_uses_fresh_widget_identity(monkeypatch):
    """还原后选择表单应换用新 key，隔离浏览器仍持有的旧草稿。"""
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    fake = FakeStreamlit(
        keyed_session=True,
        session_state={
            ATOM_SELECTION_DRAFT_REVISION_KEY: 1,
            "meia_atom_selection_range": "1",
        },
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    assert (
        render_atom_selection_form(
            AtomSelectionSettings(), atoms, (("H", "O"),)
        )
        is None
    )

    assert fake.widget_kwargs["按序号加入选择"]["key"] == (
        "meia_atom_selection_range__reset_1"
    )
    assert fake.session_state["meia_atom_selection_range__reset_1"] == ""
    assert fake.session_state["meia_atom_selection_range"] == "1"


def test_atom_selection_unchecked_operations_preserve_existing_records(monkeypatch):
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    current = AtomSelectionSettings(
        selected_atom_indices=(0,),
        color_overrides=(AtomColorOverride(0, "H", "#336699"),),
        color_strengths=(AtomColorStrength(0, "H", 0.3),),
        bond_overrides=(
            AtomBondOverride(0, "H", "H", "O", OverrideVisibility.HIDE),
        ),
    )
    fake = FakeStreamlit(
        submitted={"应用原子操作"},
        values={"当前选择（可搜索）": [1]},
    )
    monkeypatch.setattr("meia.sidebar.st", fake)

    result = render_atom_selection_form(current, atoms, (("H", "O"),))

    assert result is not None
    assert result.selected_atom_indices == (1,)
    assert result.color_overrides == current.color_overrides
    assert result.color_strengths == current.color_strengths
    assert result.bond_overrides == current.bond_overrides


def test_selection_paging_adds_and_removes_within_the_active_page():
    page = selection_page(atom_count=2500, page_number=2, page_size=200)

    assert (page.indices[0], page.indices[-1], page.page_count) == (200, 399, 13)
    assert (ATOM_SELECTION_PAGE_SIZE, LARGE_SELECTION_THRESHOLD) == (200, 1000)
    assert apply_page_selection(
        (5, 205, 900), (210, 211), "add", allowed_indices=page.indices
    ) == (5, 205, 210, 211, 900)
    assert apply_page_selection((5, 205, 210, 900), (205, 210), "remove") == (5, 900)
    with pytest.raises(ValueError, match="active page"):
        apply_page_selection((5, 900), (199, 210), "add", allowed_indices=page.indices)


def test_surface_atom_list_parses_ranges_and_rejects_out_of_range_indices():
    assert parse_indices("3, 1–2 3", 4) == (0, 1, 2)
    with pytest.raises(LocalizedError, match="Invalid"):
        parse_indices("1-99999", 4)


def test_session_surface_reuses_geometry_across_svg_detail_changes(monkeypatch):
    """切换 SVG 细节只按级别补充抽稀网格，不重算同一几何的密度或拟合。"""
    calls = []
    monkeypatch.setattr("meia.sidebar.build_surface", lambda atoms, settings: calls.append(settings.svg_detail) or settings)
    monkeypatch.setattr("meia.sidebar.st", SimpleNamespace(session_state={}))
    active = SimpleNamespace(atoms=None, structure_id="slab")
    base = SurfaceSettings(enabled=True, svg_detail="editable")

    assert session_surface(active, base) is base
    assert session_surface(active, replace(base, opacity=0.3, mark=True)) is base
    session_surface(active, replace(base, svg_detail="fine"))
    session_surface(active, base)
    assert calls == ["editable", "fine"]

    session_surface(active, replace(base, sigma=3.5))
    assert calls == ["editable", "fine", "editable"]
