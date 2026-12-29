"""按源拓扑识别分子，跨界键、可见性和显示副本分别处理。"""

from dataclasses import replace

from ase import Atoms

from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.presets import load_default_style
from meia.render_topology import build_render_topology
from meia.state import initial_state, replace_bonds, replace_cell_periodic


def test_acid_nitrate_hydronium_and_water_are_distinct_across_boundaries():
    atoms = Atoms(
        "NO3HNO3H3OOH2",
        positions=[
            [0.35, 0, 0], [9.03, 0, 0], [1, 1.1, 0], [1, -1.1, 0], [8.06, 0, 0],
            [0.35, 0, 5], [9.03, 0, 5], [1, 1.1, 5], [1, -1.1, 5],
            [9.28, 0, 10], [0.75, 0.84, 10], [0.75, -0.84, 10], [0.25, 0, 10],
            [10.2, 0, 15], [9.23, 0, 15], [0.45, 0.93, 15],
        ],
        cell=[10, 10, 20], pbc=True,
    )
    state = initial_state(atoms, load_default_style())
    expected = {
        "HNO3": ((0, 1, 2, 3, 4),), "NO3-": ((5, 6, 7, 8),),
        "H3O+": ((9, 10, 11, 12),), "H2O": ((13, 14, 15),),
    }
    topology = build_render_topology(atoms, state)
    assert {g.key: g.members for g in topology.species} == expected

    hidden = replace_bonds(state, replace(state.style.bonds, draw_bonds=False))
    repeated = replace_cell_periodic(hidden, CellPeriodicSettings(
        wrap_into_cell=True, unwrap_bonded_groups=False, a=PeriodicRange(-1, 2),
    ))
    assert build_render_topology(atoms, repeated).species == topology.species

    # 关闭 O–H 拓扑后，即使仍显示 O–H 键，也不能据此认定存在 HNO3。
    rules = tuple(replace(r, participates_in_periodic_unwrap=r.pair != ("H", "O"))
                  for r in state.style.bonds.pair_rules)
    excluded = replace_bonds(state, replace(state.style.bonds, pair_rules=rules))
    groups = {g.key: g.members for g in build_render_topology(atoms, excluded).species}
    assert groups["NO3-"] == ((0, 1, 2, 3), (5, 6, 7, 8))
    assert "HNO3" not in groups


def test_unknown_connectivity_and_periodic_backbone_are_not_counted_as_molecules():
    # H–H–O 与 H–O–H 的组成相同。沿 a 周期延伸的碳链不能识别为孤立碳。
    atoms = Atoms(
        "H2OOH2CHe",
        positions=[[0, 0, 0], [0, 0.6, 0], [0, 1.55, 0],
                   [0, 5, 0], [0, 5.96, 0], [0, 4.75, 0.94],
                   [0, 10, 0], [0, 14, 0]],
        cell=[1.5, 20, 20], pbc=[True, False, False],
    )
    state = initial_state(atoms, load_default_style())
    groups = build_render_topology(atoms, state).species
    assert {g.key: g.members for g in groups} == {
        "composition:H2O": ((0, 1, 2),), "H2O": ((3, 4, 5),), "atom:He": ((7,),),
    }
