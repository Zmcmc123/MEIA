"""风格与设置：色彩强度、尺寸档案与数值界面边界。"""

from ase.data import atomic_numbers, covalent_radii
import numpy as np
import pytest

from meia.bond_rules import BondStrokeStyle
from meia.style import (
    AtomCellSettings,
    CovalentSizeProfile,
    ExportSettings,
    HydrogenBondSettings,
    LIMITS,
    NumericLimit,
    RadiusMode,
    SizeProfileSettings,
    UniformSizeProfile,
    apply_color_strength,
    apply_size_profile_edits,
    replace_active_bond_width,
    resolve_active_bond_width,
    resolve_display_radii,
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


def test_display_radii_expand_per_element_values_in_input_order():
    profile = SizeProfileSettings(
        covalent=CovalentSizeProfile(
            global_scale=0.5, reference_overrides_angstrom={"C": 0.9}
        )
    )
    symbols = ["H", "C", "O", "C", "H"]
    expected = [0.45 if symbol == "C" else covalent_radii[atomic_numbers[symbol]] * 0.5 for symbol in symbols]

    np.testing.assert_array_equal(resolve_display_radii(profile, symbols), expected)
    assert resolve_display_radii(profile, [], mode="uniform").shape == (0,)
    assert resolve_display_radii(profile, ["O"], mode="uniform")[0] == 0.35


def test_limits_are_ordered_and_contain_the_builtin_defaults():
    """界面边界必须自洽，且内置默认值落在边界内，控件无需为默认值扩界。"""
    limits = [value for value in vars(LIMITS).values() if isinstance(value, NumericLimit)]
    assert limits
    assert all(limit.minimum <= limit.maximum and limit.step > 0 for limit in limits)

    covalent, uniform = SizeProfileSettings().covalent, SizeProfileSettings().uniform
    hydrogen = HydrogenBondSettings()
    assert LIMITS.GLOBAL_SCALE.minimum <= covalent.global_scale <= LIMITS.GLOBAL_SCALE.maximum
    assert LIMITS.UNIFORM_REFERENCE_RADIUS.minimum <= uniform.reference_radius_angstrom
    assert LIMITS.BOND_WIDTH_RATIO.minimum <= covalent.bond_width_ratio <= LIMITS.BOND_WIDTH_RATIO.maximum
    assert LIMITS.OUTLINE_WIDTH.minimum <= AtomCellSettings().outline_width <= LIMITS.OUTLINE_WIDTH.maximum
    assert LIMITS.BOND_STROKE_WIDTH.minimum <= BondStrokeStyle().stroke_width <= LIMITS.BOND_STROKE_WIDTH.maximum
    assert LIMITS.HYDROGEN_BOND_DISTANCE.minimum <= hydrogen.max_hydrogen_oxygen_distance
    assert LIMITS.HYDROGEN_BOND_ANGLE.minimum <= hydrogen.min_angle_degrees <= LIMITS.HYDROGEN_BOND_ANGLE.maximum
    assert LIMITS.EXPORT_DPI.minimum <= ExportSettings().dpi <= LIMITS.EXPORT_DPI.maximum
