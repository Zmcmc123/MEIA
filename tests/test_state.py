"""已应用可视化状态、成键规则合并与统一渲染上下文（含拓扑缓存键），以及具体原子选择操作。"""

from ase import Atoms
from dataclasses import replace
import numpy as np
import pytest

from meia.bond_rules import AtomBondOverride, BondPairRule, BondSettings, OverrideVisibility, resolve_bonds
from meia.periodic_display import (
    CellPeriodicSettings,
    PeriodicRange,
    estimate_periodic_atom_instances,
    normalize_periodic_settings,
)
from meia.render_topology import build_render_topology, compose_render_context, topology_key
from meia.state import (
    AtomSelectionOperation,
    RenderConfig,
    VisualizationState,
    apply_atom_selection_operation,
    apply_camera_only,
    apply_portable_style,
    merge_pair_rules_for_structure,
    merge_portable_style_for_structure,
    parse_atom_index_expression,
    replace_atom_cell,
    reset_visual_modules_from_style,
    resolve_render_context,
)
from meia.style import (
    AtomCellSettings,
    AtomColorOverride,
    AtomColorStrength,
    AtomHydrogenBondOverride,
    AtomSelectionSettings,
    BondModuleSettings,
    CovalentSizeProfile,
    ExportSettings,
    HiddenAtom,
    HydrogenBondSettings,
    PairRuleDefaults,
    PortableStyle,
    RadiusMode,
    SizeProfileSettings,
    UniformSizeProfile,
    ViewSettings,
)
from meia.view_state import CameraState


def _default_state() -> VisualizationState:
    style = PortableStyle(
        view=ViewSettings(),
        atom_cell=AtomCellSettings(
            element_colors={
                "H": "#E6E6E5",
                "O": "#E5A6A6",
                "Ca": "#9ECC91",
            }
        ),
        bonds=BondModuleSettings(
            pair_rules=(BondPairRule("H", "O", 0.0, 1.2),)
        ),
        export=ExportSettings(),
    )
    return VisualizationState(style=style)


def _default_state_with_ho_bond():
    return replace(
        _default_state(),
        style=replace(
            _default_state().style,
            bonds=BondModuleSettings(
                pair_rules=(BondPairRule("H", "O", 0.8, 1.2),)
            ),
            cell_periodic=CellPeriodicSettings(show_unit_cell=0),
        ),
    )


def test_reset_visual_modules_uses_baseline_but_preserves_view_and_export():
    atoms = Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]])
    current = replace(
        _default_state(),
        atom_selection=AtomSelectionSettings(
            selected_atom_indices=(1,),
            hidden_atoms=(HiddenAtom(0, "H"),),
            color_overrides=(AtomColorOverride(1, "O", "#336699"),),
            color_strengths=(AtomColorStrength(1, "O", 0.5),),
            bond_overrides=(AtomBondOverride(1, "O", "H", "O", OverrideVisibility.HIDE),),
            hydrogen_bond_overrides=(AtomHydrogenBondOverride(0, "O", OverrideVisibility.HIDE),),
        ),
    )
    baseline = replace(
        _default_state().style,
        size_profiles=SizeProfileSettings(
            covalent=CovalentSizeProfile(global_scale=0.8),
        ),
        export=ExportSettings("png", 300, False),
    )

    reset = reset_visual_modules_from_style(current, baseline, atoms)

    assert reset.style.view is current.style.view
    assert reset.style.export is current.style.export
    assert reset.style.atom_cell == baseline.atom_cell
    assert reset.style.size_profiles == baseline.size_profiles
    assert reset.style.bonds == merge_pair_rules_for_structure(atoms, baseline.bonds)
    assert reset.style.cell_periodic == normalize_periodic_settings(
        atoms, baseline.cell_periodic
    )
    assert reset.atom_selection == AtomSelectionSettings()


def test_periodic_ranges_normalize_non_pbc_axes_and_enforce_instance_limit():
    atoms = Atoms(
        "H2",
        positions=[[0, 0, 0], [0.7, 0, 0]],
        cell=[5, 6, 7],
        pbc=[True, False, True],
    )
    settings = CellPeriodicSettings(
        a=PeriodicRange(-1, 2),
        b=PeriodicRange(-4, 5),
        c=PeriodicRange(0, 2),
    )
    normalized = normalize_periodic_settings(atoms, settings)
    assert normalized.b == PeriodicRange(0, 1)
    assert estimate_periodic_atom_instances(atoms, normalized) == 12

    too_large = Atoms(
        "H" * 1001,
        positions=np.zeros((1001, 3)),
        cell=[5, 5, 5],
        pbc=True,
    )
    with pytest.raises(ValueError, match="50,000"):
        normalize_periodic_settings(
            too_large,
            CellPeriodicSettings(
                a=PeriodicRange(0, 5),
                b=PeriodicRange(0, 5),
                c=PeriodicRange(0, 2),
            ),
        )


def test_apply_camera_only_does_not_commit_other_modules():
    default_state = _default_state()

    changed = apply_camera_only(
        default_state,
        CameraState(eye=(0.0, 2.0, 0.0)),
    )

    assert changed.style.view.camera.eye == (0.0, 2.0, 0.0)
    assert changed.style.atom_cell is default_state.style.atom_cell
    assert changed.style.bonds is default_state.style.bonds
    assert changed.atom_selection is default_state.atom_selection
    assert changed.style.export is default_state.style.export


def test_replacing_atom_cell_does_not_change_the_other_four_modules():
    state = _default_state()
    replacement = replace(
        state.style.atom_cell,
        outline_width=0.75,
    )

    changed = replace_atom_cell(state, replacement)

    assert changed.style.atom_cell == replacement
    assert changed.style.view is state.style.view
    assert changed.style.bonds is state.style.bonds
    assert changed.atom_selection is state.atom_selection
    assert changed.style.export is state.style.export


def test_portable_style_replacement_preserves_specific_atom_state():
    atoms = Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]])
    current = replace(
        _default_state(),
        atom_selection=AtomSelectionSettings(
            selected_atom_indices=(1,),
            color_overrides=(AtomColorOverride(1, "O", "#336699"),),
        ),
    )
    imported_style = replace(
        current.style,
        size_profiles=SizeProfileSettings(
            covalent=CovalentSizeProfile(global_scale=0.8),
        ),
        bonds=BondModuleSettings(),
    )

    updated = apply_portable_style(current, imported_style, atoms)

    assert updated.atom_selection == current.atom_selection
    assert updated.style == merge_portable_style_for_structure(imported_style, atoms)


def test_explicit_pair_wins_missing_pairs_generate_and_zero_match_survives():
    atoms = Atoms(
        "NaClCaO",
        positions=[[0, 0, 0], [2.3, 0, 0], [10, 0, 0], [12.3, 0, 0]],
    )
    explicit_ca_o = BondPairRule("Ca", "O", 2.1, 2.8, enabled=False)
    explicit_si_o = BondPairRule("Si", "O", 1.4, 1.9, enabled=True)
    bonds = BondModuleSettings(pair_rules=(explicit_ca_o, explicit_si_o))

    merged = merge_pair_rules_for_structure(atoms, bonds)
    by_pair = {rule.pair: rule for rule in merged.pair_rules}

    assert by_pair[("Ca", "O")] is explicit_ca_o
    assert by_pair[("Ca", "O")].enabled is False
    assert ("Cl", "Na") in by_pair
    assert by_pair[("Cl", "Na")].min_distance == 0.0
    assert ("O", "Si") in by_pair


def test_generated_pair_defaults_use_actual_minimum_and_strict_two_angstrom():
    atoms = Atoms(
        "H2CaO",
        positions=[[0, 0, 0], [2.0, 0, 0], [10, 0, 0], [12.1, 0, 0]],
    )
    defaults = PairRuleDefaults(
        long_distance_threshold_angstrom=2.0,
        pair_distance_multipliers=(("H", "H", 4.0), ("Ca", "O", 1.2)),
    )
    merged = merge_pair_rules_for_structure(
        atoms,
        BondModuleSettings(defaults=defaults),
    )
    by_pair = {rule.pair: rule for rule in merged.pair_rules}
    assert by_pair[("H", "H")].enabled is True
    assert by_pair[("H", "H")].participates_in_periodic_unwrap is True
    assert by_pair[("Ca", "O")].enabled is False
    assert by_pair[("Ca", "O")].participates_in_periodic_unwrap is False


def test_explicit_pair_flags_are_never_reclassified_from_structure_distance():
    explicit = BondPairRule(
        "Ca", "O", 0.0, 2.8,
        enabled=True,
        participates_in_periodic_unwrap=False,
    )
    atoms = Atoms("CaO", positions=[[0, 0, 0], [2.3, 0, 0]])
    merged = merge_pair_rules_for_structure(
        atoms,
        BondModuleSettings(pair_rules=(explicit,)),
    )
    assert merged.pair_rules == (explicit,)


def test_render_context_resolves_specific_atom_style_and_bond_override_once():
    atoms = Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]])
    state = replace(
        _default_state(),
        atom_selection=AtomSelectionSettings(
            color_overrides=(AtomColorOverride(1, "O", "#336699"),),
            color_strengths=(AtomColorStrength(1, "O", 0.5),),
            bond_overrides=(
                AtomBondOverride(
                    1,
                    "O",
                    "H",
                    "O",
                    OverrideVisibility.HIDE,
                ),
            ),
        ),
    )

    context = resolve_render_context(atoms, state)

    assert context.config.atom_color_overrides == {1: "#336699"}
    assert context.config.atom_color_strengths == {1: 0.5}
    assert context.config.get_atom_colors(["H", "O"]) == [
        "#E6E6E5",
        "#99B2CC",
    ]
    assert context.bond_settings.atom_overrides == state.atom_selection.bond_overrides


def test_render_context_uses_topology_flag_not_display_visibility_for_unwrap():
    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.6, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )

    def context_for(rule):
        return resolve_render_context(
            atoms,
            VisualizationState(
                style=PortableStyle(
                    bonds=BondModuleSettings(pair_rules=(rule,)),
                    cell_periodic=CellPeriodicSettings(a=PeriodicRange(-1, 2)),
                )
            ),
        )

    base_rule = BondPairRule("H", "H", 0.0, 1.0)
    visible = context_for(base_rule)
    display_hidden = context_for(replace(base_rule, enabled=False))
    topology_excluded = context_for(
        replace(base_rule, enabled=False, participates_in_periodic_unwrap=False)
    )

    assert display_hidden.periodic_display.base_image_shifts == (
        visible.periodic_display.base_image_shifts
    )
    assert {
        bond.bond_id for bond in display_hidden.periodic_topology_bonds
    } == {bond.bond_id for bond in visible.periodic_topology_bonds}
    assert {
        item.source_bond.bond_id
        for item in display_hidden.periodic_display.bond_instances
    } == {item.source_bond.bond_id for item in visible.periodic_display.bond_instances}
    assert topology_excluded.periodic_topology_bonds == ()
    assert topology_excluded.periodic_display.base_image_shifts == ((0, 0, 0),) * 2
    assert topology_excluded.periodic_display.base_image_shifts != (
        visible.periodic_display.base_image_shifts
    )


def _fixture() -> tuple[Atoms, VisualizationState]:
    atoms = Atoms(
        "OHO",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [2.8, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    state = VisualizationState(
        style=PortableStyle(
            bonds=BondModuleSettings(
                pair_rules=(BondPairRule("H", "O", 0.7, 1.2),),
                hydrogen_bonds=HydrogenBondSettings(
                    draw=True,
                    max_hydrogen_oxygen_distance=2.5,
                    min_angle_degrees=120.0,
                ),
            ),
            cell_periodic=CellPeriodicSettings(
                show_unit_cell=2,
                a=PeriodicRange(0, 1),
                b=PeriodicRange(0, 1),
                c=PeriodicRange(0, 1),
            ),
        )
    )
    return atoms, state


def _replace_style(state: VisualizationState, **changes) -> VisualizationState:
    return replace(state, style=replace(state.style, **changes))


def test_topology_key_ignores_style_only_changes():
    atoms, state = _fixture()
    baseline = topology_key(atoms, state, structure_id="fixture")

    colors = _replace_style(
        state,
        atom_cell=AtomCellSettings(element_colors={"O": "#00FF00"}),
    )
    strengths = replace(
        state,
        atom_selection=AtomSelectionSettings(
            default_color_strength=0.3,
            color_strengths=(AtomColorStrength(0, "O", 1.0),),
        ),
    )
    current_profile = state.style.size_profiles.covalent
    sizes = _replace_style(
        state,
        size_profiles=replace(
            state.style.size_profiles,
            covalent=replace(
                current_profile,
                global_scale=0.8,
                bond_width_ratio=0.7,
            ),
        ),
    )
    exports = _replace_style(
        state,
        export=ExportSettings(format="png", dpi=300, transparent=False),
    )
    camera = _replace_style(
        state,
        view=ViewSettings(camera=CameraState(eye=(2.0, 1.0, 1.0))),
    )
    cell_layer = _replace_style(
        state,
        cell_periodic=replace(state.style.cell_periodic, show_unit_cell=0),
    )

    for changed in (colors, strengths, sizes, exports, camera, cell_layer):
        assert topology_key(atoms, changed, structure_id="fixture") == baseline


def test_topology_key_changes_for_structure_and_connectivity_inputs():
        atoms, state = _fixture()
        baseline = topology_key(atoms, state, structure_id="fixture")
        rule = state.style.bonds.pair_rules[0]

        moved = atoms.copy()
        moved.positions[1, 0] += 0.05
        pair_distance = _replace_style(
            state,
            bonds=replace(state.style.bonds, pair_rules=(replace(rule, max_distance=1.3),)),
        )
        periodic_range = _replace_style(
            state,
            cell_periodic=replace(state.style.cell_periodic, a=PeriodicRange(-1, 2)),
        )
        bond_override = replace(
            state,
            atom_selection=AtomSelectionSettings(
                bond_overrides=(
                    AtomBondOverride(0, "O", "H", "O", OverrideVisibility.HIDE),
                )
            ),
        )
        hydrogen_distance = _replace_style(
            state,
            bonds=replace(
                state.style.bonds,
                hydrogen_bonds=replace(
                    state.style.bonds.hydrogen_bonds, max_hydrogen_oxygen_distance=2.2
                ),
            ),
        )

        for changed_atoms, changed_state in (
            (moved, state),
            (atoms, pair_distance),
            (atoms, periodic_range),
            (atoms, bond_override),
            (atoms, hydrogen_distance),
        ):
            assert (
                topology_key(changed_atoms, changed_state, structure_id="fixture") != baseline
            )


def test_composition_reuses_topology_but_rejects_stale_connectivity():
    atoms, state = _fixture()
    topology = build_render_topology(atoms, state, structure_id="fixture")
    recolored = _replace_style(
        state,
        atom_cell=AtomCellSettings(element_colors={"O": "#00FF00"}),
    )

    context = compose_render_context(
        atoms,
        recolored,
        topology,
        structure_id="fixture",
    )
    assert context.periodic_display is topology.periodic_display
    assert context.config.get_atom_colors(["O"])[0] == "#00FF00"

    changed = _replace_style(
        state,
        cell_periodic=replace(
            state.style.cell_periodic,
            a=PeriodicRange(0, 2),
        ),
    )
    with pytest.raises(ValueError, match="topology"):
        compose_render_context(
            atoms,
            changed,
            topology,
            structure_id="fixture",
        )


def test_render_config_fills_from_default_strength_then_applies_exceptions():
    config = RenderConfig(
        atom_default_color_strength=0.30,
        atom_color_strengths={0: 1.0},
    )

    assert np.allclose(config.get_atom_color_strengths(3), [1.0, 0.30, 0.30])
    assert config.get_atom_outline_colors(3) == [
        "#231815",
        "#BDBAB9",
        "#BDBAB9",
    ]


def test_specific_atom_color_precedes_element_color_then_strength():
    """具体原子色必须先于元素色，且绝对强度只在最终基础色上应用一次。"""
    config = RenderConfig(
        custom_colors={"O": "#E5A6A6"},
        atom_color_strengths={0: 0.5},
        atom_color_overrides={0: "#336699"},
    )

    assert config.get_atom_colors(["O", "O"]) == ["#99B2CC", "#E5A6A6"]
    assert config.get_atom_outline_colors(2) == ["#918C8A", "#231815"]


def test_render_context_uses_active_profile_for_both_radii_and_bond_width():
    atoms = Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]])
    profiles = SizeProfileSettings(
        active_mode=RadiusMode.UNIFORM,
        uniform=UniformSizeProfile(
            global_scale=0.8,
            reference_radius_angstrom=0.30,
            reference_overrides_angstrom={"O": 0.25},
            bond_width_ratio=0.62,
        ),
    )
    state = VisualizationState(
        style=PortableStyle(
            size_profiles=profiles,
            bonds=BondModuleSettings(
                pair_rules=(BondPairRule("H", "O", 0.8, 1.2),)
            ),
        )
    )

    context = resolve_render_context(atoms, state)

    assert context.config.get_atom_radii(["H", "O"]) == pytest.approx(
        [0.24, 0.20]
    )
    assert context.config.bond_width_ratio == 0.62
    assert context.bond_settings.style.width_ratio == 0.62


def test_strength_operation_compacts_against_profile_default():
    atoms = Atoms("HH", positions=np.zeros((2, 3)))
    current = AtomSelectionSettings(
        selected_atom_indices=(0,),
        color_strengths=(AtomColorStrength(0, "H", 1.0),),
        default_color_strength=0.30,
    )

    restored_to_default = apply_atom_selection_operation(
        atoms,
        current,
        AtomSelectionOperation(strength=0.30),
        available_pairs=(),
    )
    assert restored_to_default.color_strengths == ()

    retained_full_strength = apply_atom_selection_operation(
        atoms,
        restored_to_default,
        AtomSelectionOperation(strength=1.0),
        available_pairs=(),
    )
    assert [
        (item.atom_index, item.strength)
        for item in retained_full_strength.color_strengths
    ] == [(0, 1.0)]


def test_selected_atoms_can_be_hidden_restored_and_given_hydrogen_bond_rules():
    atoms = Atoms("HO", positions=[[0, 0, 0], [1, 0, 0]])
    selected = AtomSelectionSettings(selected_atom_indices=(0, 1))
    hidden = apply_atom_selection_operation(
        atoms,
        selected,
        AtomSelectionOperation(
            visibility_action="hide",
            hydrogen_bond_visibility=OverrideVisibility.HIDE,
        ),
        available_pairs=(("H", "O"),),
    )
    assert {(item.atom_index, item.atom_symbol) for item in hidden.hidden_atoms} == {
        (0, "H"),
        (1, "O"),
    }
    assert {item.atom_index for item in hidden.hydrogen_bond_overrides} == {0, 1}
    restored = apply_atom_selection_operation(
        atoms,
        hidden,
        AtomSelectionOperation(
            visibility_action="show",
            hydrogen_bond_visibility=OverrideVisibility.INHERIT,
        ),
        available_pairs=(("H", "O"),),
    )
    assert restored.hidden_atoms == ()
    assert restored.hydrogen_bond_overrides == ()


def test_atom_selection_inherit_and_full_strength_remove_only_selected_overrides():
    atoms = Atoms("HO", positions=np.zeros((2, 3)))
    state = AtomSelectionSettings(
        selected_atom_indices=(0,),
        color_overrides=(
            AtomColorOverride(0, "H", "#112233"),
            AtomColorOverride(1, "O", "#445566"),
        ),
        color_strengths=(
            AtomColorStrength(0, "H", 0.2),
            AtomColorStrength(1, "O", 0.4),
        ),
        bond_overrides=(
            AtomBondOverride(0, "H", "H", "O", OverrideVisibility.HIDE),
            AtomBondOverride(1, "O", "H", "O", OverrideVisibility.SHOW),
        ),
    )
    operation = AtomSelectionOperation(
        color_action="inherit",
        strength=1.0,
        bond_visibility={("H", "O"): OverrideVisibility.INHERIT},
    )

    updated = apply_atom_selection_operation(
        atoms,
        state,
        operation,
        available_pairs=(("H", "O"),),
    )

    assert [(item.atom_index, item.color) for item in updated.color_overrides] == [
        (1, "#445566")
    ]
    assert [(item.atom_index, item.strength) for item in updated.color_strengths] == [
        (1, 0.4)
    ]
    assert [(item.atom_index, item.visibility) for item in updated.bond_overrides] == [
        (1, OverrideVisibility.SHOW)
    ]


def test_atom_selection_operation_rejects_invalid_color_without_partial_result():
    atoms = Atoms("HO", positions=np.zeros((2, 3)))
    original = AtomSelectionSettings(selected_atom_indices=(0, 1))

    with pytest.raises(ValueError, match="颜色"):
        operation = AtomSelectionOperation(
            color_action="set",
            color="not-a-color",
            strength=0.3,
        )
        apply_atom_selection_operation(
            atoms,
            original,
            operation,
            available_pairs=(("H", "O"),),
        )

    assert original.color_overrides == ()
    assert original.color_strengths == ()


def test_atom_selection_operation_rejects_stale_atom_identity():
    atoms = Atoms("HO", positions=np.zeros((2, 3)))
    stale = AtomSelectionSettings(
        selected_atom_indices=(0,),
        color_overrides=(AtomColorOverride(0, "O", "#112233"),),
    )

    with pytest.raises(ValueError, match="元素"):
        apply_atom_selection_operation(
            atoms,
            stale,
            AtomSelectionOperation(),
            available_pairs=(("H", "O"),),
        )


def test_atom_index_expression_parses_ranges_and_rejects_bad_input():

    assert parse_atom_index_expression("1-3, 5, 3", 5) == (0, 1, 2, 4)
    with pytest.raises(ValueError, match="原子序号"):
        parse_atom_index_expression("0, 2", 5)
    with pytest.raises(ValueError, match="原子序号"):
        parse_atom_index_expression("4-2", 5)


def test_default_pair_rules_only_keep_pairs_matched_in_the_structure():
    """默认策略只为当前结构中实际匹配的元素对补齐规则，并沿用 H–O 距离乘数。"""
    atoms = Atoms("COCa", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [8.0, 0.0, 0.0]])

    merged = merge_pair_rules_for_structure(atoms, BondModuleSettings())

    assert [(rule.pair, rule.min_distance, rule.enabled) for rule in merged.pair_rules] == [
        (("C", "O"), 0.0, True)
    ]
    settings = resolve_render_context(
        atoms, VisualizationState(style=PortableStyle(bonds=merged))
    ).bond_settings
    assert (settings.style.width_ratio, settings.style.stroke_width) == (0.45, 0.25)

    hydroxyl = Atoms("HO", positions=[[0.0, 0.0, 0.0], [1.08, 0.0, 0.0]])
    merged = merge_pair_rules_for_structure(hydroxyl, BondModuleSettings())
    assert [rule.max_distance for rule in merged.pair_rules] == [pytest.approx(1.164)]
    assert [bond.i for bond in resolve_bonds(hydroxyl, BondSettings(pair_rules=merged.pair_rules)).visible] == [0]
