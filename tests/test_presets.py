"""严格 v7 风格/快照 JSON、工作区会话转换与内置默认风格。"""

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.data import chemical_symbols
from ase.data.colors import jmol_colors
from matplotlib.colors import to_hex

import meia
from meia.style import (
    AtomColorOverride,
    AtomColorStrength,
    AtomHydrogenBondOverride,
    AtomSelectionSettings,
    HiddenAtom,
    compact_color_strengths,
    resolved_color_strengths,
    CovalentSizeProfile,
    RadiusMode as ProfileRadiusMode,
    SizeProfileSettings,
    UniformSizeProfile,
    AtomCellSettings,
    BondModuleSettings,
    ExportSettings,
    PortableStyle,
    ViewSettings,
)
from meia.bond_rules import AtomBondOverride, BondPairRule, BondStrokeStyle, OverrideVisibility
from meia.i18n import APP_LOCALE_KEY, I18n, Locale
from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.presets import (
    SCHEMA_VERSION,
    PresetError,
    PresetKind,
    PresetMetadata,
    SnapshotStructure,
    StylePreset,
    WorkspaceSnapshot,
    apply_style_preset,
    load_default_style,
    parse_preset,
    style_preset_to_json,
    workspace_snapshot_to_json,
    visual_state_fingerprint,
)
from meia.view_state import CameraState
from meia.state import VisualizationState, resolve_render_context
from meia.workspace import (
    ActiveWorkspace,
    build_style_preset,
    build_workspace_snapshot,
    confirm_pending_snapshot,
    stage_snapshot,
    structure_identity,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STYLE_PATH = PROJECT_ROOT / "meia" / "defaults" / "default_style.meia.json"


def test_every_runtime_preset_error_declares_a_translation_key():
    project_root = Path(__file__).resolve().parents[1]
    missing_keys = []
    for path in (project_root / "app.py", *sorted((project_root / "meia").rglob("*.py"))):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "PresetError"
            ):
                continue
            if not any(keyword.arg == "message_key" for keyword in node.keywords):
                missing_keys.append(f"{path.relative_to(project_root)}:{node.lineno}")

    assert missing_keys == []


def test_v7_style_and_workspace_round_trip_periodic_and_atom_visibility():
    style = replace(
        load_default_style().style,
        cell_periodic=CellPeriodicSettings(
            show_unit_cell=1,
            unwrap_bonded_groups=False,
            wrap_into_cell=True,
            a=PeriodicRange(-1, 2),
        ),
    )
    selection = AtomSelectionSettings(
        hidden_atoms=(HiddenAtom(0, "H"),),
        hydrogen_bond_overrides=(
            AtomHydrogenBondOverride(1, "O", OverrideVisibility.SHOW),
        ),
    )
    state = VisualizationState(style=style, atom_selection=selection)
    assert parse_preset(
        style_preset_to_json(build_style_preset(state, "style", "0.11.0"))
    ).style == style
    snapshot = build_workspace_snapshot(
        Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]]),
        "fixture.xyz",
        state,
        "workspace",
        "0.11.0",
    )
    assert parse_preset(workspace_snapshot_to_json(snapshot)).state == state


@pytest.mark.parametrize("version", [6, 8])
def test_only_schema_v7_is_accepted(version):
    payload = json.loads(style_preset_to_json(load_default_style()))
    payload["schema_version"] = version
    with pytest.raises(PresetError, match="仅支持 v7"):
        parse_preset(json.dumps(payload))


@pytest.mark.parametrize(
    ("mutator", "message_key", "message_params"),
    [
        (
            lambda data: data["atoms"].update(outline_width=-1),
            "atom.outline_nonnegative",
            {"value": -1.0},
        ),
        (
            lambda data: data["atoms"]["element_colors"].pop("H"),
            "preset.incomplete_palette",
            {"missing": "H", "extra": "none"},
        ),
        (
            lambda data: data["export"].update(format="jpeg"),
            "preset.invalid_export_format",
            {"value": "'jpeg'"},
        ),
    ],
)
def test_preset_errors_carry_stable_translation_keys(mutator, message_key, message_params):
    data = json.loads(style_preset_to_json(load_default_style()))
    mutator(data)

    with pytest.raises(PresetError) as captured:
        parse_preset(json.dumps(data))

    assert captured.value.message_key == message_key
    assert captured.value.message_params == message_params
    for locale in Locale:
        assert I18n(locale).error_text(captured.value, "file.style_invalid")


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda profiles: profiles.pop("active_mode"), "缺少字段"),
        (lambda profiles: profiles.update(active_mode="vdw"), "半径模式"),
        (
            lambda profiles: profiles["uniform"].update(
                reference_overrides_angstrom={"O": -1.0}
            ),
            "大于 0",
        ),
    ],
)
def test_v7_size_profiles_strictly_reject_malformed_content(mutator, message):
    data = json.loads(style_preset_to_json(_style_preset()))
    mutator(data["size_profiles"])

    with pytest.raises(PresetError, match=message):
        parse_preset(json.dumps(data, allow_nan=True))


def test_v7_size_profiles_reject_duplicate_nested_keys():
    payload = style_preset_to_json(_style_preset())
    duplicate_scalar = payload.replace(
        '"global_scale": 0.65,',
        '"global_scale": 0.65,\n      "global_scale": 0.65,',
        1,
    )
    duplicate_override = payload.replace(
        '"H": 0.4,',
        '"H": 0.4,\n        "H": 0.4,',
        1,
    )

    with pytest.raises(PresetError, match="重复字段"):
        parse_preset(duplicate_scalar)
    with pytest.raises(PresetError, match="重复字段"):
        parse_preset(duplicate_override)


def _complete_test_palette() -> dict[str, str]:
    return {
        symbol: to_hex(
            jmol_colors[index if index < len(jmol_colors) else index - 32]
        ).upper()
        for index, symbol in enumerate(chemical_symbols[1:119], start=1)
    }


def _portable_style() -> PortableStyle:
    return PortableStyle(
        view=ViewSettings(
            rotation="-90x",
            camera=CameraState(eye=(0.0, 2.0, 0.0)),
        ),
        size_profiles=SizeProfileSettings(
            active_mode=ProfileRadiusMode.UNIFORM,
            covalent=CovalentSizeProfile(
                global_scale=0.65,
                reference_overrides_angstrom={"H": 0.4, "O": 0.8},
                bond_width_ratio=0.35,
            ),
            uniform=UniformSizeProfile(
                global_scale=0.65,
                reference_radius_angstrom=1.1,
                reference_overrides_angstrom={"O": 1.3, "Si": 1.6},
                bond_width_ratio=0.35,
            ),
        ),
        atom_cell=AtomCellSettings(
            outline_width=0.4,
            element_colors=_complete_test_palette(),
        ),
        bonds=BondModuleSettings(
            draw_bonds=True,
            pair_rules=(BondPairRule("C", "O", 1.0, 1.5),),
            style=BondStrokeStyle(0.15, "#231815"),
        ),
        cell_periodic=CellPeriodicSettings(
            show_unit_cell=2,
            unwrap_bonded_groups=False,
            a=PeriodicRange(-1, 2),
            b=PeriodicRange(0, 2),
        ),
        export=ExportSettings("svg", 600, True),
    )


def _metadata(kind: PresetKind) -> PresetMetadata:
    return PresetMetadata(
        schema_version=SCHEMA_VERSION,
        preset_kind=kind,
        name="paper-style",
        created_at="2026-08-21T18:00:00+08:00",
        meia_version="0.11.0",
    )


def _style_preset() -> StylePreset:
    return StylePreset(_metadata(PresetKind.STYLE), _portable_style())


def _workspace_snapshot() -> WorkspaceSnapshot:
    atoms = Atoms(
        "COO",
        positions=[[0, 0, 0], [1.2, 0, 0], [2.4, 0, 0]],
        cell=[[8, 0, 0], [0, 9, 0], [0, 0, 10]],
        pbc=[True, True, False],
    )
    selection = AtomSelectionSettings(
        selected_atom_indices=(1, 2),
        color_overrides=(AtomColorOverride(1, "O", "#336699"),),
        color_strengths=(AtomColorStrength(2, "O", 0.3),),
        bond_overrides=(
            AtomBondOverride(1, "O", "C", "O", OverrideVisibility.HIDE),
        ),
        hidden_atoms=(HiddenAtom(0, "C"),),
        hydrogen_bond_overrides=(
            AtomHydrogenBondOverride(2, "O", OverrideVisibility.SHOW),
        ),
    )
    return WorkspaceSnapshot(
        metadata=_metadata(PresetKind.WORKSPACE_SNAPSHOT),
        structure=SnapshotStructure.from_atoms(atoms, "CONTCAR"),
        state=VisualizationState(_portable_style(), selection),
    )


def test_style_import_normalizes_non_periodic_axes_before_returning_candidate():
    atoms = Atoms("CO", cell=[8, 9, 10], pbc=[True, False, False])
    current = VisualizationState(load_default_style().style)
    imported = replace(
        _style_preset(),
        style=replace(
            _style_preset().style,
            cell_periodic=CellPeriodicSettings(
                a=PeriodicRange(-1, 2),
                b=PeriodicRange(-50_000, 50_000),
                c=PeriodicRange(7, 9),
            ),
        ),
    )

    candidate = apply_style_preset(current, imported, atoms)

    assert candidate.style.cell_periodic.a == PeriodicRange(-1, 2)
    assert candidate.style.cell_periodic.b == PeriodicRange(0, 1)
    assert candidate.style.cell_periodic.c == PeriodicRange(0, 1)


def test_style_import_rejects_normalized_display_over_instance_limit():
    atoms = Atoms("CO", cell=[8, 9, 10], pbc=[True, False, False])
    current = VisualizationState(load_default_style().style)
    imported = replace(
        _style_preset(),
        style=replace(
            _style_preset().style,
            cell_periodic=CellPeriodicSettings(
                a=PeriodicRange(0, 25_001),
                b=PeriodicRange(-50_000, 50_000),
            ),
        ),
    )

    with pytest.raises(PresetError, match="50,000"):
        apply_style_preset(current, imported, atoms)


def test_snapshot_preserves_independent_hidden_copies_and_mirror_selection():
    snapshot = _workspace_snapshot()
    selection = replace(snapshot.state.atom_selection, selected_replicas=((1, (0, -1, 0)),),
                        hidden_atoms=(HiddenAtom(0, "C", (0, 0, 0)), HiddenAtom(0, "C", (1, 0, 0))))
    payload = workspace_snapshot_to_json(replace(snapshot, state=replace(snapshot.state, atom_selection=selection)))
    assert parse_preset(payload).state.atom_selection == selection
    for bad in ([0, 1], [0, True, 0], [0, 0, 0], None):
        data = json.loads(payload)
        data["atom_selection"]["hidden_atoms"][1]["replica"] = bad
        with pytest.raises(ValueError):
            parse_preset(json.dumps(data))


def test_workspace_snapshot_round_trip_restores_structure_and_all_atom_state():
    snapshot = _workspace_snapshot()

    payload = workspace_snapshot_to_json(snapshot)
    decoded = json.loads(payload)
    recovered = parse_preset(payload)

    assert decoded["atom_selection"]["hidden_atoms"] == [
        {"atom_index": 0, "atom_symbol": "C"}
    ]
    assert decoded["atom_selection"]["hydrogen_bond_overrides"] == [
        {"atom_index": 2, "atom_symbol": "O", "visibility": "show"}
    ]
    assert isinstance(recovered, WorkspaceSnapshot)
    atoms = recovered.structure.to_atoms()
    assert atoms.get_chemical_symbols() == ["C", "O", "O"]
    assert np.array_equal(atoms.positions, [[0, 0, 0], [1.2, 0, 0], [2.4, 0, 0]])
    assert np.array_equal(atoms.pbc, [True, True, False])
    assert recovered == snapshot


def test_v7_workspace_expands_compact_background_and_recompacts_on_import():
    atoms = Atoms(symbols=["H"] * 5000, positions=np.zeros((5000, 3)))
    selection = AtomSelectionSettings(
        selected_atom_indices=(3, 7),
        color_strengths=(
            AtomColorStrength(3, "H", 1.0),
            AtomColorStrength(7, "H", 1.0),
        ),
        default_color_strength=0.30,
    )
    snapshot = WorkspaceSnapshot(
        metadata=_metadata(PresetKind.WORKSPACE_SNAPSHOT),
        structure=SnapshotStructure.from_atoms(atoms, "large.xyz"),
        state=VisualizationState(load_default_style().style, selection),
    )

    payload = workspace_snapshot_to_json(snapshot)
    decoded = json.loads(payload)
    recovered = parse_preset(payload)

    assert set(decoded["atom_selection"]) == {
        "selected_indices",
        "color_overrides",
        "color_strengths",
        "bond_overrides",
        "hidden_atoms",
        "hydrogen_bond_overrides",
    }
    assert decoded["schema_version"] == 7
    assert len(decoded["atom_selection"]["color_strengths"]) == 4998
    assert isinstance(recovered, WorkspaceSnapshot)
    recovered_settings = recovered.state.atom_selection
    assert recovered_settings.default_color_strength == pytest.approx(0.30)
    assert [
        (item.atom_index, item.strength)
        for item in recovered_settings.color_strengths
    ] == [(3, 1.0), (7, 1.0)]
    assert np.array_equal(
        resolved_color_strengths(recovered_settings, len(atoms)),
        resolved_color_strengths(selection, len(atoms)),
    )


def test_normalized_equivalent_strength_profiles_share_state_fingerprint():
    symbols = ("H", "H", "H", "H")
    expanded = AtomSelectionSettings(
        color_strengths=(
            AtomColorStrength(0, "H", 0.30),
            AtomColorStrength(1, "H", 0.30),
            AtomColorStrength(2, "H", 0.30),
        )
    )
    default, exceptions = compact_color_strengths(
        symbols,
        resolved_color_strengths(expanded, len(symbols)),
    )
    normalized = AtomSelectionSettings(
        color_strengths=exceptions,
        default_color_strength=default,
    )
    compact = AtomSelectionSettings(
        color_strengths=(AtomColorStrength(3, "H", 1.0),),
        default_color_strength=0.30,
    )

    assert normalized == compact
    assert visual_state_fingerprint(
        VisualizationState(atom_selection=normalized)
    ) == visual_state_fingerprint(VisualizationState(atom_selection=compact))


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda data: data.update(unknown=True), "未知字段"),
        (
            lambda data: data["structure"]["positions_angstrom"][0].__setitem__(
                0, np.nan
            ),
            "有限",
        ),
        (
            lambda data: data["atom_selection"]["hidden_atoms"][0].update(
                atom_symbol="H"
            ),
            "元素",
        ),
    ],
)
def test_workspace_snapshot_strictly_rejects_malformed_content(mutator, message):
    data = json.loads(workspace_snapshot_to_json(_workspace_snapshot()))
    mutator(data)

    with pytest.raises(PresetError, match=message):
        parse_preset(json.dumps(data, allow_nan=True))


def test_invalid_and_duplicate_json_are_rejected():
    with pytest.raises(PresetError, match="JSON"):
        parse_preset("{not-json")

    payload = style_preset_to_json(_style_preset())
    duplicate = payload.replace(
        '"schema_version": 7,',
        '"schema_version": 7,\n  "schema_version": 7,',
        1,
    )
    with pytest.raises(PresetError, match="重复字段"):
        parse_preset(duplicate)


@pytest.mark.parametrize("created_at", ["2026-12-20T15:04:05Z", "2026-12-20"])
def test_created_at_accepts_utc_suffix_and_keeps_the_written_text(created_at):
    data = json.loads(style_preset_to_json(_style_preset()))
    data["created_at"] = created_at

    parsed = parse_preset(json.dumps(data))

    assert parsed.style == _style_preset().style
    assert json.loads(style_preset_to_json(parsed))["created_at"] == created_at


@pytest.mark.parametrize("created_at", ["2026-12-20T15:04:05+00:00Z", "yesterday"])
def test_created_at_still_requires_iso_8601(created_at):
    data = json.loads(style_preset_to_json(_style_preset()))
    data["created_at"] = created_at

    with pytest.raises(PresetError) as info:
        parse_preset(json.dumps(data))

    assert info.value.message_key == "preset.created_at_iso"


@pytest.mark.parametrize(
    "meia_version",
    ["7", "0.11", "0.11.0rc1", "v0.11.0", "0.11.0-beta", "0.11.0.1"],
)
def test_meia_version_must_be_three_numeric_components(meia_version):
    data = json.loads(style_preset_to_json(_style_preset()))
    data["meia_version"] = meia_version

    with pytest.raises(PresetError) as info:
        parse_preset(json.dumps(data))

    assert info.value.message_key == "preset.invalid_meia_version"


def test_meia_version_need_not_match_the_running_version():
    data = json.loads(style_preset_to_json(_style_preset()))
    data["meia_version"] = "99.0.0"

    assert parse_preset(json.dumps(data)).metadata.meia_version == "99.0.0"


@pytest.mark.parametrize(
    "source_name",
    ["dir/CONTCAR", "dir\\CONTCAR", "CON\nTCAR", "CON\x00TCAR", "CON\u007fTCAR", "x" * 256, "."],
)
def test_source_name_must_be_a_bare_file_name(source_name):
    data = json.loads(workspace_snapshot_to_json(_workspace_snapshot()))
    data["structure"]["source_name"] = source_name

    with pytest.raises(PresetError) as info:
        parse_preset(json.dumps(data))

    assert info.value.message_key == "preset.invalid_source_name"


def test_longest_source_name_round_trips():
    data = json.loads(workspace_snapshot_to_json(_workspace_snapshot()))
    data["structure"]["source_name"] = "x" * 255

    parsed = parse_preset(json.dumps(data))

    assert parsed.structure.source_name == "x" * 255
    assert json.loads(workspace_snapshot_to_json(parsed))["structure"]["source_name"] == "x" * 255


def test_duplicate_color_strength_atom_is_rejected():
    data = json.loads(workspace_snapshot_to_json(_workspace_snapshot()))
    data["atom_selection"]["color_strengths"].append(
        dict(data["atom_selection"]["color_strengths"][0], strength=0.7)
    )

    with pytest.raises(PresetError) as info:
        parse_preset(json.dumps(data))

    assert info.value.message_key == "preset.duplicate_color_strength_index"
    assert info.value.message_params == {"indices": "#3"}


def _key_order(node):
    if isinstance(node, dict):
        return {key: _key_order(value) for key, value in node.items()}
    return [_key_order(value) for value in node[:2]] if isinstance(node, list) else None


def test_serialized_key_order_matches_the_committed_files():
    example = PROJECT_ROOT / "examples" / "meia-visual-state.workspace.meia.json"

    style_text = style_preset_to_json(load_default_style())
    snapshot_text = workspace_snapshot_to_json(parse_preset(example.read_bytes()))

    assert _key_order(json.loads(style_text)) == _key_order(json.loads(DEFAULT_STYLE_PATH.read_text(encoding="utf-8")))
    assert _key_order(json.loads(snapshot_text)) == _key_order(json.loads(example.read_text(encoding="utf-8")))


@pytest.mark.parametrize(
    ("mutate", "message_key"),
    [
        # 单条成键规则内先校验 min/max，再校验 enabled 与 unwrap。
        (lambda d: d["bonds"]["pair_rules"][0].update(enabled="yes", min_distance_angstrom="x"), "preset.number_required"),
        # 元素对乘数与成键规则（阶段 0）先于视角（阶段 1）和导出格式（阶段 2）。
        (lambda d: (d["view"].update(rotation=5), d["bonds"]["pair_rule_defaults"]["pair_distance_multipliers"].append(
            {"elements": ["H", "O"], "multiplier": 1.5})), "preset.duplicate_pair_multiplier"),
        (lambda d: (d["export"].update(format="x"), d["view"].update(rotation=5)), "preset.string_required"),
        # ranges.a 的内部形状不在早期形状检查之列，晚于 atoms.outline_width。
        (lambda d: (d["atoms"].update(outline_width="x"), d["cell_periodic"]["ranges"]["a"].update(start="x")),
         "preset.number_required"),
    ],
)
def test_error_precedence_with_several_faults_stays_stable(mutate, message_key):
    data = json.loads(style_preset_to_json(_style_preset()))
    mutate(data)

    with pytest.raises(PresetError) as info:
        parse_preset(json.dumps(data))

    assert info.value.message_key == message_key


def test_default_style_is_a_complete_generic_v7_preset():
    preset = load_default_style()

    assert meia.__version__ == preset.metadata.meia_version
    assert preset.metadata.schema_version == SCHEMA_VERSION
    assert set(preset.style.atom_cell.element_colors) == set(chemical_symbols[1:119])
    colors = preset.style.atom_cell.element_colors
    assert {symbol: colors[symbol] for symbol in ("H", "C", "N", "O")} == {
        "H": "#E6E6E5", "C": "#3F4F6A", "N": "#6861B0", "O": "#E5A6A6",
    }
    config = resolve_render_context(Atoms("N"), VisualizationState(preset.style)).config
    assert config.element_legend(["N"], three_d=True)[0]["color"] == "#3050F8"
    assert preset.style.bonds.pair_rules == ()
    assert preset.style.bonds.defaults.multiplier_mapping()[("H", "O")] == 1.2
    assert (preset.style.view.rotation, preset.style.size_profiles) == (
        "-90x", SizeProfileSettings(),
    )
    assert preset.style.export == ExportSettings("svg", 600, True)
    assert preset.style.cell_periodic.wrap_into_cell is False
    assert "wrap_into_cell" not in style_preset_to_json(preset)
    assert parse_preset(DEFAULT_STYLE_PATH.read_bytes()) == preset
    assert parse_preset(style_preset_to_json(preset)) == preset
    assert "atom_index" not in style_preset_to_json(preset)
    assert "structure" not in json.loads(style_preset_to_json(preset))


def test_lattice_axis_switch_is_an_optional_key_that_is_omitted_at_its_default():
    """旧文件没有 cell_periodic.show_axes：读入为不显示，再序列化时不写出，字节不变。"""
    original = style_preset_to_json(_style_preset())

    assert "show_axes" not in original
    assert parse_preset(original).style.cell_periodic.show_axes is False
    assert style_preset_to_json(parse_preset(original)) == original
    assert load_default_style().style.cell_periodic.show_axes is True  # 内置默认风格打开


def test_lattice_axis_switch_round_trips_when_enabled():
    preset = _style_preset()
    cell_periodic = replace(preset.style.cell_periodic, show_axes=True)
    text = style_preset_to_json(replace(preset, style=replace(preset.style, cell_periodic=cell_periodic)))

    assert json.loads(text)["cell_periodic"]["show_axes"] is True
    assert text.index('"show_axes"') < text.index('"ranges"')  # 声明顺序：位于 ranges 之前
    assert parse_preset(text).style.cell_periodic == cell_periodic


@pytest.mark.parametrize("field", ["show_axes", "wrap_into_cell"])
def test_optional_cell_switch_must_be_boolean(field):
    document = json.loads(style_preset_to_json(_style_preset()))
    document["cell_periodic"][field] = "yes"

    with pytest.raises(PresetError) as caught:
        parse_preset(json.dumps(document))
    assert caught.value.message_key == "preset.boolean_required"
    assert caught.value.message_params["field"] == f"cell_periodic.{field}"


def test_committed_example_snapshot_stays_a_loadable_v7_workspace():
    parsed = parse_preset(
        (PROJECT_ROOT / "examples" / "meia-visual-state.workspace.meia.json").read_bytes()
    )

    assert isinstance(parsed, WorkspaceSnapshot)
    assert len(parsed.structure.symbols) == 225
    assert parsed.state.atom_selection.selected_atom_indices == (46, 47)
    context = resolve_render_context(parsed.structure.to_atoms(), parsed.state)
    assert not context.periodic_display.diagnostics
    assert dict(context.bond_resolution.match_counts) == {
        ("C", "O"): 2, ("Ca", "Ca"): 23, ("Ca", "O"): 275, ("H", "O"): 35, ("O", "Si"): 96,
    }


def _atoms(distance=1.2):
    return Atoms(
        "CO",
        positions=[[0, 0, 0], [distance, 0, 0]],
        cell=[8, 9, 10],
        pbc=[True, True, False],
    )


def test_structure_identity_is_canonical_and_sensitive_to_structure_fields():
    atoms = _atoms()

    assert structure_identity(atoms) == structure_identity(atoms.copy())
    assert structure_identity(atoms) != structure_identity(_atoms(1.3))
    assert structure_identity(atoms) != structure_identity(
        Atoms("CO", positions=atoms.positions, cell=[8, 9, 11], pbc=atoms.pbc)
    )
    assert structure_identity(atoms) != structure_identity(
        Atoms("CO", positions=atoms.positions, cell=atoms.cell, pbc=True)
    )


def test_upload_workspace_copies_atoms():
    source = _atoms(1.4)
    active = ActiveWorkspace.from_upload(source, "CONTCAR")
    source.positions[0, 0] = 99

    assert active.origin == "upload"
    assert active.source_name == "CONTCAR"
    assert active.atoms.positions[0, 0] == 0


def test_workspace_identity_is_derived_once_per_instance(monkeypatch):
    calls = []
    real_identity = structure_identity
    monkeypatch.setattr(
        meia.workspace,
        "structure_identity",
        lambda atoms: calls.append(1) or real_identity(atoms),
    )
    source = _atoms()
    snapshot = build_workspace_snapshot(
        _atoms(1.6), "CONTCAR", VisualizationState(load_default_style().style), "w", "0.11.0"
    )

    upload = ActiveWorkspace.from_upload(source, "POSCAR")
    restored = ActiveWorkspace.from_snapshot(snapshot)

    assert calls == [1, 1]
    assert upload.structure_id == structure_identity(source)
    assert restored.structure_id == structure_identity(_atoms(1.6))
    assert (restored.origin, restored.source_name) == ("snapshot", "CONTCAR")
    assert not hasattr(upload, "source_content")
    with pytest.raises(TypeError):
        ActiveWorkspace.from_upload(source, "POSCAR", b"payload")


def test_snapshot_is_staged_without_mutating_workspace_until_confirmed():
    state = VisualizationState(load_default_style().style)
    snapshot = build_workspace_snapshot(
        _atoms(1.6), "CONTCAR", state, "saved-work", "0.6.0"
    )
    pending = stage_snapshot(snapshot)

    assert pending.source_name == "CONTCAR"
    assert pending.atom_count == 2

    with pytest.raises(ValueError, match="确认"):
        confirm_pending_snapshot(pending, confirmed=False)

    active, restored_state = confirm_pending_snapshot(pending, confirmed=True)
    assert isinstance(active, ActiveWorkspace)
    assert np.allclose(active.atoms.positions[1], [1.6, 0, 0])
    assert restored_state == state


def test_snapshot_confirmation_normalizes_non_periodic_axes_atomically():
    atoms = _atoms(1.6)
    state = VisualizationState(
        replace(
            load_default_style().style,
            cell_periodic=CellPeriodicSettings(
                a=PeriodicRange(-1, 2),
                b=PeriodicRange(0, 3),
                c=PeriodicRange(-50_000, 50_000),
            ),
        )
    )
    snapshot = build_workspace_snapshot(
        atoms, "CONTCAR", state, "saved-work", "0.8.0"
    )

    active, restored_state = confirm_pending_snapshot(
        stage_snapshot(snapshot), confirmed=True
    )

    assert active.atoms == atoms
    assert restored_state.style.cell_periodic.a == PeriodicRange(-1, 2)
    assert restored_state.style.cell_periodic.b == PeriodicRange(0, 3)
    assert restored_state.style.cell_periodic.c == PeriodicRange(0, 1)
    assert snapshot.state.style.cell_periodic.c == PeriodicRange(-50_000, 50_000)


def test_interface_language_never_enters_serialized_state():
    atoms = _atoms()
    state = VisualizationState(load_default_style().style)

    for payload in (
        style_preset_to_json(build_style_preset(state, "language-invariant", "0.11.0")),
        workspace_snapshot_to_json(
            build_workspace_snapshot(atoms, "CONTCAR", state, "language-invariant", "0.11.0")
        ),
    ):
        decoded = json.loads(payload)
        assert (decoded["schema_version"], decoded["meia_version"]) == (7, "0.11.0")
        for forbidden in ("locale", "zh-CN", APP_LOCALE_KEY):
            assert forbidden not in payload
