"""元素对成键规则、周期解析、球面裁剪与 2D 键几何。"""

import numpy as np
import pytest
from ase import Atoms

from meia.bond_rules import (
    AtomBondOverride,
    BondPairRule,
    BondRuleError,
    BondSettings,
    OverrideVisibility,
    initialize_bond_settings,
    normalize_element_pair,
    reapply_bond_visibility,
    resolve_bonds,
)
from meia.config import RenderConfig
from meia.geometry import clip_bond_to_spheres, compute_bond_geometries
from meia.i18n import I18n, Locale
from meia.periodic_display import BondDisplayInstance


def test_element_pairs_are_canonical_and_validated():
    assert normalize_element_pair("O", "Ca") == ("Ca", "O")
    rule = BondPairRule("O", "Ca", 2.1, 2.8)
    override = AtomBondOverride(0, "O", "O", "Ca", "show")

    assert (rule.element_a, rule.element_b) == ("Ca", "O")
    assert (override.element_a, override.element_b) == ("Ca", "O")
    with pytest.raises(BondRuleError, match="元素"):
        BondPairRule("O", "NotAnElement", 0.0, 2.0)


@pytest.mark.parametrize(
    ("minimum", "maximum", "message"),
    [(-0.1, 2.0, "最小距离"), (3.0, 2.0, "最大距离"), (False, 2.0, "数值")],
)
def test_pair_rule_validates_closed_distance_range(minimum, maximum, message):
    with pytest.raises(BondRuleError, match=message):
        BondPairRule("Ca", "O", minimum, maximum)


def test_duplicate_normalized_pairs_are_rejected():
    with pytest.raises(BondRuleError, match="重复"):
        BondSettings(
            pair_rules=(
                BondPairRule("Ca", "O", 0.0, 2.8),
                BondPairRule("O", "Ca", 0.0, 3.0),
            )
        )


def test_atom_override_shows_a_hidden_pair_only_within_its_distance_range():
    hidden = BondPairRule("Ca", "O", 2.1, 2.8, enabled=False)
    shown = AtomBondOverride(1, "O", "Ca", "O", OverrideVisibility.SHOW)

    resolution = resolve_bonds(
        Atoms("CaOCa", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0], [7.0, 0.0, 0.0]]),
        BondSettings(pair_rules=(hidden,), atom_overrides=(shown,)),
    )
    assert [(bond.i, bond.j) for bond in resolution.visible] == [(0, 1)]
    assert resolution.visible[0].visibility_source == "atom_show"

    too_far = Atoms("CaO", positions=[[0.0, 0.0, 0.0], [3.1, 0.0, 0.0]])
    assert resolve_bonds(
        too_far, BondSettings(pair_rules=(hidden,), atom_overrides=(shown,))
    ).matched == ()


def test_force_hide_wins_when_both_endpoints_conflict():
    atoms = Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]])
    settings = BondSettings(
        pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8),),
        atom_overrides=(
            AtomBondOverride(0, "Ca", "Ca", "O", OverrideVisibility.HIDE),
            AtomBondOverride(1, "O", "Ca", "O", OverrideVisibility.SHOW),
        ),
    )

    resolution = resolve_bonds(atoms, settings)

    assert len(resolution.matched) == 1
    assert resolution.visible == ()
    assert resolution.matched[0].visibility_source == "atom_hide"


def test_reapplying_visibility_keeps_matched_bond_identity_and_counts():
    atoms = Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]])
    resolution = resolve_bonds(
        atoms, BondSettings(pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8),))
    )

    reapplied = reapply_bond_visibility(
        resolution,
        BondSettings(pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8, enabled=False),)),
    )

    original, updated = resolution.matched[0], reapplied.matched[0]
    assert (updated.i, updated.j, updated.offset, updated.distance, updated.bond_id) == (
        original.i, original.j, original.offset, original.distance, original.bond_id
    )
    assert (original.visible, updated.visible) == (True, False)
    assert reapplied.match_counts is resolution.match_counts
    assert reapplied.visible == ()


def test_distance_limits_are_inclusive():
    atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    settings = BondSettings(pair_rules=(BondPairRule("C", "O", 1.2, 1.2),))

    resolution = resolve_bonds(atoms, settings)

    assert len(resolution.visible) == 1
    assert resolution.visible[0].distance == pytest.approx(1.2)


def test_periodic_resolution_keeps_minimum_image_and_self_image():
    h2 = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.6, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    resolution = resolve_bonds(
        h2, BondSettings(pair_rules=(BondPairRule("H", "H", 0.4, 0.6),))
    )
    assert [(bond.distance, bond.offset) for bond in resolution.visible] == [
        (pytest.approx(0.5), (-1, 0, 0))
    ]

    single = Atoms(
        "H", positions=[[0.0, 0.0, 0.0]], cell=[1.0, 8.0, 8.0], pbc=[True, False, False]
    )
    bond, = resolve_bonds(
        single, BondSettings(pair_rules=(BondPairRule("H", "H", 0.9, 1.1),))
    ).visible
    assert (bond.i, bond.j, bond.offset, bond.distance) == (
        0, 0, (-1, 0, 0), pytest.approx(1.0),
    )


def test_atom_override_symbol_must_match_structure():
    atoms = Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]])
    settings = BondSettings(
        pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8),),
        atom_overrides=(AtomBondOverride(1, "Ca", "Ca", "O", OverrideVisibility.HIDE),),
    )

    with pytest.raises(BondRuleError, match="元素不一致"):
        resolve_bonds(atoms, settings)


@pytest.mark.parametrize(
    ("action", "message_key", "message_params"),
    [
        (lambda: BondSettings(draw_bonds=1), "bonds.draw_boolean", {"value": "1"}),
        (
            lambda: BondSettings(pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8),) * 2),
            "bonds.duplicate_pair",
            {"pairs": "Ca–O"},
        ),
        (
            lambda: resolve_bonds(
                Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]]),
                BondSettings(
                    pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8),),
                    atom_overrides=(AtomBondOverride(2, "O", "Ca", "O", OverrideVisibility.HIDE),),
                ),
            ),
            "bonds.override_index_out_of_range",
            {"index": 3, "count": 2},
        ),
        (
            lambda: initialize_bond_settings(
                Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]]),
                RenderConfig(),
                long_distance_threshold_angstrom=0,
            ),
            "bonds.threshold_positive",
            {"value": 0.0},
        ),
    ],
)
def test_bond_rule_errors_carry_translation_keys_and_parameters(
    action, message_key, message_params
):
    """缺少翻译键和参数的校验在界面上只会显示“化学键设置无效。”。"""
    with pytest.raises(BondRuleError) as captured:
        action()
    assert captured.value.message_key == message_key
    assert captured.value.message_params == message_params
    assert "{" not in I18n(Locale.EN).error_text(captured.value, "bonds.invalid_setting")


def test_zero_length_periodic_axis_never_bonds_to_its_own_image():
    atoms = Atoms(
        "H2", positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]], cell=[5.0, 0.0, 5.0], pbc=True
    )

    resolution = resolve_bonds(
        atoms, BondSettings(pair_rules=(BondPairRule("H", "H", 0.0, 1.0),))
    )

    assert [(bond.i, bond.j, bond.offset) for bond in resolution.matched] == [(0, 1, (0, 0, 0))]
    assert atoms.pbc.all()


def test_default_settings_only_keep_pairs_matched_in_the_structure():
    """``render_2d`` 未提供渲染上下文时使用的默认阈值入口。"""
    atoms = Atoms("COCa", positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [8.0, 0.0, 0.0]])

    settings = initialize_bond_settings(atoms, RenderConfig(bond_cutoff=1.0))

    assert [(rule.pair, rule.min_distance, rule.enabled) for rule in settings.pair_rules] == [
        (("C", "O"), 0.0, True)
    ]
    assert (settings.style.width_ratio, settings.style.stroke_width) == (0.45, 0.25)

    hydroxyl = Atoms("HO", positions=[[0.0, 0.0, 0.0], [1.08, 0.0, 0.0]])
    settings = initialize_bond_settings(hydroxyl, RenderConfig())
    assert [rule.max_distance for rule in settings.pair_rules] == [pytest.approx(1.164)]
    assert [bond.i for bond in resolve_bonds(hydroxyl, settings).visible] == [0]


def test_clip_bond_to_spheres_uses_surface_intersections():
    segment = clip_bond_to_spheres(
        np.array([0.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0]),
        radius_a=2.0, radius_b=1.0,
    )
    assert np.allclose(segment.start, [2.0, 0.0, 0.0])
    assert np.allclose(segment.midpoint, [5.5, 0.0, 0.0])
    assert np.allclose(segment.end, [9.0, 0.0, 0.0])

    oblique = clip_bond_to_spheres(
        np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 0.0]),
        radius_a=1.0, radius_b=2.0,
    )
    assert np.allclose(oblique.start, [0.6, 0.8, 0.0])
    assert np.allclose(oblique.end, [1.8, 2.4, 0.0])

    overlapping = clip_bond_to_spheres(
        np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]),
        radius_a=0.6, radius_b=0.5,
    )
    assert overlapping is None


def test_bond_geometry_uses_3d_surface_endpoints_and_fixed_caps(make_projection, bond_instance):
    projection = make_projection(depths=[0.0, 3.0], radii_2d=[1.0, 0.5])
    config = RenderConfig(bond_width_ratio=0.6, ellipse_ry_ratio=0.30, show_unit_cell=0)

    geometry, = compute_bond_geometries([bond_instance()], projection, config)

    assert np.allclose(geometry.pos_a, [0.8, 1.0])
    assert np.allclose(geometry.pos_b, [3.6, 1.0])
    assert (geometry.depth_a, geometry.depth_b) == (0.6, 2.7)
    assert geometry.ellipse_a_width == geometry.ellipse_b_width == pytest.approx(0.45)
    assert geometry.ellipse_a_height == geometry.ellipse_b_height == pytest.approx(0.27)
    assert (geometry.bond_id, geometry.atom_i, geometry.atom_j) == ("bond_instance", 0, 1)
    assert geometry.atom_j_image_shift == (0, 0, 0)


def test_bond_geometry_skips_invisible_or_incomplete_instances(make_projection, bond_instance):
    projection = make_projection(depths=[0.0, 0.0], radii_2d=[0.5, 0.5])
    config = RenderConfig(show_unit_cell=0)
    missing_endpoint = BondDisplayInstance(
        source_bond=bond_instance().source_bond,
        atom_i_key=(0, (0, 0, 0)),
        atom_j_key=(1, (1, 0, 0)),
        bond_instance_id="bond_instance",
    )

    assert compute_bond_geometries([bond_instance(visible=False)], projection, config) == []
    assert compute_bond_geometries([missing_endpoint], projection, config) == []
