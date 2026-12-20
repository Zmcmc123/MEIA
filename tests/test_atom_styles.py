"""具体原子的色彩强度、批量选择操作与双尺寸档案。"""

import numpy as np
import pytest
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from meia.atom_styles import (
    AtomColorOverride,
    AtomColorStrength,
    AtomSelectionOperation,
    AtomSelectionSettings,
    apply_atom_selection_operation,
    apply_color_strength,
    parse_atom_index_expression,
)
from meia.bond_rules import (
    AtomBondOverride,
    BondPairRule,
    OverrideVisibility,
)
from meia.config import RenderConfig
from meia.size_profiles import (
    CovalentSizeProfile,
    RadiusMode,
    SizeProfileSettings,
    UniformSizeProfile,
    apply_size_profile_edits,
    replace_active_bond_width,
    resolve_active_bond_width,
    resolve_display_radii,
)
from meia.visual_state import (
    BondModuleSettings,
    PortableStyle,
    VisualizationState,
    resolve_render_context,
)


def test_color_strength_blends_immutable_base_toward_white():
    """色彩强度必须从原色计算，并覆盖灰白填充和深色描边。"""

    assert apply_color_strength("#DFA3A3", 0.30) == "#F5E3E3"
    assert apply_color_strength("#E6E6E5", 0.30) == "#F7F7F7"
    assert apply_color_strength("#231815", 0.30) == "#BDBAB9"
    assert apply_color_strength("#DFA3A3", 0.0) == "#FFFFFF"
    assert apply_color_strength("#DFA3A3", 1.0) == "#DFA3A3"


@pytest.mark.parametrize("strength", [-0.01, "0.3"])
def test_color_strength_rejects_values_outside_absolute_unit_interval(strength):

    with pytest.raises(ValueError, match="色彩强度"):
        apply_color_strength("#DFA3A3", strength)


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


def test_default_profiles_preserve_covalent_visuals_and_use_uniform_option_c():
    settings = SizeProfileSettings()

    assert settings.active_mode is RadiusMode.COVALENT
    assert settings.covalent.global_scale == 0.6
    assert settings.covalent.bond_width_ratio == 0.45
    assert settings.uniform.global_scale == 1.0
    assert settings.uniform.reference_radius_angstrom == 0.35
    assert settings.uniform.bond_width_ratio == 0.45
    assert resolve_display_radii(settings, ["H", "O"]) == pytest.approx(
        [covalent_radii[atomic_numbers["H"]] * 0.6,
         covalent_radii[atomic_numbers["O"]] * 0.6]
    )


def test_profiles_resolve_independently_and_freeze_override_inputs():
    covalent_overrides = {"O": 0.8}
    uniform_overrides = {"O": 0.42}
    settings = SizeProfileSettings(
        covalent=CovalentSizeProfile(
            global_scale=0.5,
            reference_overrides_angstrom=covalent_overrides,
            bond_width_ratio=0.3,
        ),
        uniform=UniformSizeProfile(
            global_scale=2.0,
            reference_radius_angstrom=0.2,
            reference_overrides_angstrom=uniform_overrides,
            bond_width_ratio=0.7,
        ),
    )
    covalent_overrides["O"] = 99.0
    uniform_overrides["O"] = 99.0

    assert resolve_display_radii(
        settings, ["H", "O"], mode=RadiusMode.COVALENT
    ) == pytest.approx([covalent_radii[1] * 0.5, 0.4])
    assert resolve_display_radii(
        settings, ["H", "O"], mode=RadiusMode.UNIFORM
    ) == pytest.approx([0.4, 0.84])
    with pytest.raises(TypeError):
        settings.uniform.reference_overrides_angstrom["H"] = 0.3


def test_uniform_base_can_decrease_repeatedly_without_creating_false_overrides():
    settings = SizeProfileSettings()
    for reference_radius in (0.50, 0.40, 0.30):
        settings = apply_size_profile_edits(
            settings,
            mode=RadiusMode.UNIFORM,
            global_scale=1.0,
            uniform_reference_radius_angstrom=reference_radius,
            submitted_display_radii_angstrom={},
        )
        assert dict(settings.uniform.reference_overrides_angstrom) == {}
        assert resolve_display_radii(settings, ["H", "O"]) == pytest.approx(
            [reference_radius, reference_radius]
        )


def test_explicit_uniform_override_survives_base_change_and_scales_proportionally():
    settings = apply_size_profile_edits(
        SizeProfileSettings(),
        mode=RadiusMode.UNIFORM,
        global_scale=1.0,
        uniform_reference_radius_angstrom=0.35,
        submitted_display_radii_angstrom={"O": 0.28},
    )
    settings = apply_size_profile_edits(
        settings,
        mode=RadiusMode.UNIFORM,
        global_scale=1.0,
        uniform_reference_radius_angstrom=0.25,
        submitted_display_radii_angstrom={},
    )
    assert resolve_display_radii(settings, ["H", "O"]) == pytest.approx(
        [0.25, 0.28]
    )

    scaled = apply_size_profile_edits(
        settings,
        mode=RadiusMode.UNIFORM,
        global_scale=0.5,
        uniform_reference_radius_angstrom=0.25,
        submitted_display_radii_angstrom={},
    )
    assert resolve_display_radii(scaled, ["H", "O"]) == pytest.approx(
        [0.125, 0.14]
    )


def test_switch_and_bond_width_edit_preserve_the_inactive_profile():
    settings = SizeProfileSettings(
        covalent=CovalentSizeProfile(global_scale=0.7, bond_width_ratio=0.32),
        uniform=UniformSizeProfile(
            global_scale=1.1,
            reference_radius_angstrom=0.3,
            bond_width_ratio=0.58,
        ),
    )
    uniform = apply_size_profile_edits(
        settings,
        mode=RadiusMode.UNIFORM,
        global_scale=1.1,
        uniform_reference_radius_angstrom=0.3,
        submitted_display_radii_angstrom={},
    )
    assert uniform.covalent == settings.covalent
    assert resolve_active_bond_width(uniform) == 0.58

    narrowed = replace_active_bond_width(uniform, 0.41)
    assert narrowed.uniform.bond_width_ratio == 0.41
    assert narrowed.covalent.bond_width_ratio == 0.32
    assert settings.uniform.bond_width_ratio == 0.58


@pytest.mark.parametrize(
    "factory",
    [
        lambda: CovalentSizeProfile(global_scale=0),
        lambda: UniformSizeProfile(reference_overrides_angstrom={"O": float("inf")}),
        lambda: SizeProfileSettings(active_mode="ionic"),
    ],
)
def test_invalid_size_profile_values_are_rejected(factory):
    with pytest.raises((TypeError, ValueError)):
        factory()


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
