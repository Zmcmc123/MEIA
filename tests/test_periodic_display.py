"""元素无关的周期成键图引擎：周期展开、桥接判定与歧义诊断。"""

import time
from dataclasses import replace

import numpy as np
import pytest
from ase import Atoms

from meia.bond_rules import ResolvedBond
from meia.i18n import I18n, Locale, LocalizedError
import meia.periodic_display as periodic_display_module
from meia.periodic_display import (
    LARGE_COMPONENT_ATOM_COUNT,
    CellPeriodicSettings,
    PeriodicRange,
    build_periodic_display,
    periodic_diagnostic_notice,
)


def resolved(i, j, offset, symbol_i, symbol_j):
    offset_text = "_".join(str(value) for value in offset)
    return ResolvedBond(
        i=i,
        j=j,
        offset=offset,
        distance=1.0,
        pair=tuple(sorted((symbol_i, symbol_j))),
        bond_id=f"bond_{i}_{j}_{offset_text}",
        visible=True,
        visibility_source="pair_enabled",
    )


def test_finite_component_uses_graph_center_and_keeps_split_molecule_whole():
    atoms = Atoms(
        "HHO",
        scaled_positions=[[0.01, 0.5, 0.5], [0.92, 0.5, 0.5], [0.95, 0.5, 0.5]],
        cell=[10, 10, 10],
        pbc=True,
    )
    bonds = (
        resolved(0, 2, (-1, 0, 0), "H", "O"),
        resolved(1, 2, (0, 0, 0), "H", "O"),
    )

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())

    assert display.base_image_shifts == ((1, 0, 0), (0, 0, 0), (0, 0, 0))
    assert (
        np.linalg.norm(
            display.atom_by_key[(0, (0, 0, 0))].position
            - display.atom_by_key[(2, (0, 0, 0))].position
        )
        < 1.2
    )


def test_in_cell_reassembles_water_around_oxygen_without_changing_source_images():
    # 一个 H 与 O 的源坐标直接相邻，另一个 H 需要跨两个周期才能与 O 相连。
    atoms = Atoms(
        "HHO", positions=[[20.6, 4, 3], [-0.6, 4.9, 3], [19.7, 4, 3]],
        cell=[10, 10, 10], pbc=True,
    )
    original = atoms.copy()
    bonds = (
        resolved(0, 2, (0, 0, 0), "H", "O"),
        resolved(1, 2, (-2, 0, 0), "H", "O"),
    )
    settings = CellPeriodicSettings(wrap_into_cell=True)
    whole = build_periodic_display(atoms, bonds, settings)
    assert whole.base_image_shifts == ((-1, 0, 0), (1, 0, 0), (-1, 0, 0))
    assert len(whole.bond_instances) == 2
    assert np.allclose([v.position for v in whole.atom_instances],
                       [[10.6, 4, 3], [9.4, 4.9, 3], [9.7, 4, 3]])

    strict = build_periodic_display(atoms, bonds, replace(settings, unwrap_bonded_groups=False))
    assert strict.base_image_shifts == ((-2, 0, 0), (1, 0, 0), (-1, 0, 0))
    assert [b.source_bond for b in strict.bond_instances] == [bonds[1]]
    assert atoms == original


def test_in_cell_wraps_only_periodic_axes_before_replicating_a_skew_cell():
    cell = np.array([[4, 0, 0], [1, 5, 0], [0.5, 0.3, 6]])
    atoms = Atoms("He", scaled_positions=[[-2.3, 1.7, 1.0]], cell=cell, pbc=[True, False, True])
    settings = CellPeriodicSettings(wrap_into_cell=True, a=PeriodicRange(-1, 1))
    display = build_periodic_display(atoms, (), settings)
    assert display.base_image_shifts == ((3, 0, -1),)
    assert np.allclose([v.position for v in display.atom_instances],
                       np.array([[-0.3, 1.7, 0], [0.7, 1.7, 0]]) @ cell)


def test_instance_positions_use_full_triclinic_cell_matrix():
    cell = np.array([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, 0.3, 6.0]])
    atoms = Atoms("He", positions=[[0.2, 0.3, 0.4]], cell=cell, pbc=True)
    settings = CellPeriodicSettings(
        a=PeriodicRange(-1, 1),
        b=PeriodicRange(0, 2),
    )

    display = build_periodic_display(atoms, (), settings)

    instance = display.atom_by_key[(0, (-1, 1, 0))]
    assert np.allclose(
        instance.position,
        atoms.positions[0] + np.dot((-1, 1, 0), cell),
    )


def test_periodic_core_stays_primary_while_bridge_branch_unwraps():
    atoms = Atoms(
        "C4",
        scaled_positions=[
            [0.20, 0.20, 0.20],
            [0.40, 0.20, 0.20],
            [0.30, 0.40, 0.20],
            [0.20, 0.20, 0.95],
        ],
        cell=[10, 10, 10],
        pbc=True,
    )
    bonds = (
        resolved(0, 1, (0, 0, 0), "C", "C"),
        resolved(1, 2, (0, 0, 0), "C", "C"),
        resolved(0, 2, (0, 0, 1), "C", "C"),
        resolved(0, 3, (0, 0, -1), "C", "C"),
    )

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())

    assert display.base_image_shifts[:3] == ((0, 0, 0),) * 3
    assert display.base_image_shifts[3] == (0, 0, -1)
    assert not display.diagnostics


def test_two_conflicting_nonbridge_attachments_stay_primary_with_diagnostic():
    atoms = Atoms(
        "C4",
        scaled_positions=[
            [0.20, 0.20, 0.20],
            [0.40, 0.20, 0.20],
            [0.30, 0.40, 0.20],
            [0.30, 0.20, 0.95],
        ],
        cell=[10, 10, 10],
        pbc=True,
    )
    bonds = (
        resolved(0, 1, (0, 0, 0), "C", "C"),
        resolved(1, 2, (0, 0, 0), "C", "C"),
        resolved(0, 2, (0, 0, 1), "C", "C"),
        resolved(0, 3, (0, 0, -1), "C", "C"),
        resolved(1, 3, (0, 0, 0), "C", "C"),
    )

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())

    assert display.base_image_shifts[3] == (0, 0, 0)
    diagnostic = next(
        item
        for item in display.diagnostics
        if item.code == "ambiguous_periodic_attachment"
    )
    assert 3 in diagnostic.atom_indices


def test_parallel_edges_form_periodic_block_instead_of_false_bridges():
    atoms = Atoms(
        "C2",
        scaled_positions=[[0.2, 0.2, 0.2], [0.4, 0.2, 0.2]],
        cell=[10, 10, 10],
        pbc=True,
    )
    bonds = (
        resolved(0, 1, (0, 0, 0), "C", "C"),
        resolved(0, 1, (0, 0, 1), "C", "C"),
    )

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())

    assert display.base_image_shifts == ((0, 0, 0), (0, 0, 0))
    assert not display.diagnostics


def test_periodic_self_edge_connects_two_requested_images():
    atoms = Atoms(
        "C",
        scaled_positions=[[0.2, 0.2, 0.2]],
        cell=[10, 10, 10],
        pbc=True,
    )
    bond = resolved(0, 0, (1, 0, 0), "C", "C")
    settings = CellPeriodicSettings(a=PeriodicRange(0, 2))

    display = build_periodic_display(atoms, (bond,), settings)

    assert display.base_image_shifts == ((0, 0, 0),)
    assert len(display.bond_instances) == 1
    instance = display.bond_instances[0]
    assert instance.atom_i_key == (0, (0, 0, 0))
    assert instance.atom_j_key == (0, (1, 0, 0))


def test_disabled_unwrapping_keeps_zero_shifts_and_uses_matched_hidden_bond():
    atoms = Atoms(
        "H2",
        positions=[[0.1, 0.0, 0.0], [9.6, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    hidden = resolved(0, 1, (-1, 0, 0), "H", "H")
    hidden = ResolvedBond(
        **{
            **hidden.__dict__,
            "visible": False,
            "visibility_source": "pair_disabled",
        }
    )
    positions = atoms.positions.copy()
    cell = atoms.cell.array.copy()
    pbc = atoms.pbc.copy()
    symbols = atoms.get_chemical_symbols()
    settings = CellPeriodicSettings(
        unwrap_bonded_groups=False,
        a=PeriodicRange(0, 2),
    )

    display = build_periodic_display(atoms, (hidden,), settings)

    assert display.base_image_shifts == ((0, 0, 0), (0, 0, 0))
    assert not display.diagnostics
    assert len(display.bond_instances) == 1
    instance = display.bond_instances[0]
    assert instance.atom_i_key == (0, (1, 0, 0))
    assert instance.atom_j_key == (1, (0, 0, 0))
    assert np.array_equal(atoms.positions, positions)
    assert np.array_equal(atoms.cell.array, cell)
    assert np.array_equal(atoms.pbc, pbc)
    assert atoms.get_chemical_symbols() == symbols


def test_replica_and_instance_order_is_deterministic_for_reordered_bonds():
    atoms = Atoms(
        "C3",
        scaled_positions=[[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.3, 0.1, 0.1]],
        cell=[10, 10, 10],
        pbc=True,
    )
    bonds = (
        resolved(1, 2, (0, 0, 0), "C", "C"),
        resolved(0, 1, (0, 0, 0), "C", "C"),
    )
    settings = CellPeriodicSettings(
        a=PeriodicRange(-1, 1),
        b=PeriodicRange(0, 2),
    )

    first = build_periodic_display(atoms, bonds, settings)
    second = build_periodic_display(atoms, tuple(reversed(bonds)), settings)

    assert first.replica_translations == (
        (-1, 0, 0),
        (-1, 1, 0),
        (0, 0, 0),
        (0, 1, 0),
    )
    assert [item.instance_id for item in first.atom_instances] == [
        item.instance_id for item in second.atom_instances
    ]
    assert [item.bond_instance_id for item in first.bond_instances] == [
        item.bond_instance_id for item in second.bond_instances
    ]


def test_bridge_detection_handles_chain_beyond_python_recursion_limit():
    atom_count = 1_200
    atoms = Atoms("C" * atom_count, positions=np.zeros((atom_count, 3)))
    bonds = tuple(
        resolved(index, index + 1, (0, 0, 0), "C", "C")
        for index in range(atom_count - 1)
    )

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())

    assert display.base_image_shifts == ((0, 0, 0),) * atom_count


def test_duplicate_source_bond_ids_still_produce_unique_display_ids():
    atoms = Atoms(
        "C4",
        positions=[[0, 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]],
    )
    first = replace(
        resolved(0, 1, (0, 0, 0), "C", "C"),
        bond_id="duplicate",
    )
    second = replace(
        resolved(2, 3, (0, 0, 0), "C", "C"),
        bond_id="duplicate",
    )

    display = build_periodic_display(
        atoms,
        (first, first, second),
        CellPeriodicSettings(),
    )

    assert len(display.bond_instances) == 2
    instance_ids = [item.bond_instance_id for item in display.bond_instances]
    assert len(set(instance_ids)) == 2
    assert any("__source_0_1_offset_0_0_0__" in value for value in instance_ids)
    assert any("__source_2_3_offset_0_0_0__" in value for value in instance_ids)


def mixed_theta_bonds(path_offsets):
    bonds = []
    for oxygen_index, offset in enumerate(path_offsets, start=1):
        bonds.extend(
            (
                resolved(0, oxygen_index, offset, "Si", "O"),
                resolved(oxygen_index, 4, (0, 0, 0), "O", "Ca"),
            )
        )
    return tuple(bonds)


def test_display_edges_do_not_change_base_shifts_when_excluded_from_topology():
    atoms = Atoms("SiO3Ca", positions=np.zeros((5, 3)), cell=[10, 10, 10], pbc=True)
    all_bonds = mixed_theta_bonds(((0, 0, 0), (0, 0, 0), (0, 0, 1)))
    si_o = tuple(bond for bond in all_bonds if bond.pair == ("O", "Si"))
    display = build_periodic_display(
        atoms,
        all_bonds,
        CellPeriodicSettings(c=PeriodicRange(0, 2)),
        topology_bonds=si_o,
    )
    assert not display.diagnostics
    assert display.base_image_shifts[3] == (0, 0, 1)
    assert {item.source_bond.pair for item in display.bond_instances} >= {
        ("Ca", "O"),
        ("O", "Si"),
    }


def test_mixed_pair_ambiguity_reports_actionable_element_pairs():
    atoms = Atoms("SiO3Ca", positions=np.zeros((5, 3)), cell=[10, 10, 10], pbc=True)
    bonds = mixed_theta_bonds(((0, 0, 0), (0, 0, 0), (0, 0, 1)))
    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())
    assert display.diagnostics[0].conflicting_element_pairs == (
        ("Ca", "O"),
        ("O", "Si"),
    )


def _theta_bonds(path_offsets):
    bonds = []
    for middle_index, offset in enumerate(path_offsets, start=1):
        bonds.extend(
            (
                resolved(0, middle_index, (0, 0, 0), "C", "C"),
                resolved(middle_index, 4, offset, "C", "C"),
            )
        )
    return tuple(bonds)


def test_full_rank_theta_periodic_cycles_are_not_ambiguous():
    atoms = Atoms("C5", positions=np.zeros((5, 3)))
    display = build_periodic_display(
        atoms,
        _theta_bonds(((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        CellPeriodicSettings(),
    )

    assert display.base_image_shifts == ((0, 0, 0),) * 5
    assert not display.diagnostics


@pytest.mark.parametrize(
    "bond",
    [
        resolved(0, 2, (0, 0, 0), "H", "H"),
        resolved(0, 1, (0, True, 0), "H", "H"),
    ],
)
def test_invalid_bond_indices_and_offsets_are_rejected(bond):
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])

    with pytest.raises((TypeError, ValueError)):
        build_periodic_display(atoms, (bond,), CellPeriodicSettings())


def test_components_without_periodic_edges_unwrap_in_linear_time():
    """无周期边的分量直接给零位移，不再对每个原子做全图 BFS。"""
    chain = Atoms("C" * 5000, positions=np.arange(15000.0).reshape(-1, 3) * 0.5)
    bonds = tuple(
        resolved(index, index + 1, (0, 0, 0), "C", "C") for index in range(4999)
    )
    isolated = Atoms("H" * 20000, positions=np.arange(60000.0).reshape(-1, 3) * 0.5)
    started = time.perf_counter()

    display = build_periodic_display(chain, bonds, CellPeriodicSettings())
    lone = build_periodic_display(isolated, (), CellPeriodicSettings())

    assert display.base_image_shifts == ((0, 0, 0),) * 5000
    assert set(display.base_shift_reasons) == {"finite_component"}
    assert len(lone.atom_instances) == 20000 and not lone.diagnostics
    # 修复前两者合计约 14 s；留出充分余量只防止平方增长回归。
    assert time.perf_counter() - started < 5


def test_huge_component_with_periodic_edge_uses_deterministic_double_sweep():
    """超过阈值的分量改用双扫 BFS：结果确定，且沿链所有键仍保持连通。"""
    count = LARGE_COMPONENT_ATOM_COUNT + 500
    cut = count // 2
    atoms = Atoms(
        "C" * count,
        positions=[[index * 1.3, 0.0, 0.0] for index in range(count)],
        cell=[count * 1.3, 10.0, 10.0],
        pbc=True,
    )
    bonds = tuple(
        resolved(index, index + 1, (0, 0, 0), "C", "C")
        for index in range(count - 1)
        if index != cut
    ) + (resolved(count - 1, 0, (1, 0, 0), "C", "C"),)

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())
    repeated = build_periodic_display(atoms, tuple(reversed(bonds)), CellPeriodicSettings())

    assert display.base_image_shifts == repeated.base_image_shifts
    assert set(display.base_shift_reasons) == {"finite_component"}
    positions = np.array(
        [display.atom_by_key[(index, (0, 0, 0))].position for index in range(count)]
    )
    distances = [np.linalg.norm(positions[bond.i] - positions[bond.j]) for bond in bonds]
    assert set(np.round(distances, 9)) == {1.3}


def test_multiple_periodic_blocks_unfold_from_one_anchor_with_diagnostic():
    """两个周期块由带偏移的桥键相连时，只有编号最小的块保持原位，桥键不再被切断。"""
    atoms = Atoms(
        "C6",
        scaled_positions=[
            [0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.15, 0.2, 0.1],
            [0.6, 0.1, 0.1], [0.7, 0.1, 0.1], [0.65, 0.2, 0.1],
        ],
        cell=[10, 10, 10],
        pbc=True,
    )
    bonds = (
        resolved(0, 1, (0, 0, 0), "C", "C"),
        resolved(1, 2, (0, 0, 0), "C", "C"),
        resolved(0, 2, (0, 0, 1), "C", "C"),
        resolved(2, 3, (0, 1, 0), "C", "C"),
        resolved(3, 4, (0, 0, 0), "C", "C"),
        resolved(4, 5, (0, 0, 0), "C", "C"),
        resolved(3, 5, (1, 0, 0), "C", "C"),
    )

    display = build_periodic_display(atoms, bonds, CellPeriodicSettings())

    assert display.base_image_shifts == (
        (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 0), (0, 1, 0), (1, 1, 0)
    )
    assert display.base_shift_reasons == ("periodic_backbone",) * 3 + (
        "bridge_unwrap",
    ) * 3
    diagnostic, = display.diagnostics
    assert (diagnostic.code, diagnostic.atom_indices) == ("multiple_periodic_blocks", (3, 4, 5))
    assert "separate periodic blocks" in periodic_diagnostic_notice(
        display.diagnostics, I18n(Locale.EN)
    )
    bridge = next(
        item for item in display.bond_instances if item.source_bond.bond_id == "bond_2_3_0_1_0"
    )
    assert (bridge.atom_i_key, bridge.atom_j_key) == ((2, (0, 0, 0)), (3, (0, 0, 0)))


@pytest.mark.parametrize("wrap", [False, True])
def test_zero_length_periodic_axis_is_treated_as_non_periodic(wrap):
    """零长度晶胞矢量没有可用周期像：按非周期处理并给出可本地化诊断。"""
    atoms = Atoms(
        "H2", positions=[[5.0, 7.0, 0.0], [5.9, 7.0, 0.0]],
        cell=[5.0, 0.0, 5.0], pbc=True,
    )

    display = build_periodic_display(
        atoms, (), CellPeriodicSettings(b=PeriodicRange(0, 3), wrap_into_cell=wrap)
    )

    assert display.replica_translations == ((0, 0, 0),)
    assert display.base_image_shifts == ((-1 if wrap else 0, 0, 0),) * 2
    diagnostic, = display.diagnostics
    assert (diagnostic.code, diagnostic.details) == ("degenerate_cell_axis", ("b",))
    notice = periodic_diagnostic_notice(display.diagnostics, I18n(Locale.EN))
    assert "b" in notice and "non-periodic" in notice


def test_internal_consistency_failures_are_localized(monkeypatch):
    atoms = Atoms("C3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    monkeypatch.setattr(
        periodic_display_module,
        "_two_edge_connected_blocks",
        lambda component, adjacency, bridges: tuple((atom,) for atom in component),
    )

    with pytest.raises(LocalizedError) as captured:
        build_periodic_display(
            atoms,
            (
                resolved(0, 1, (0, 0, 0), "C", "C"),
                resolved(1, 2, (0, 0, 0), "C", "C"),
                resolved(0, 2, (0, 0, 1), "C", "C"),
            ),
            CellPeriodicSettings(),
        )

    assert captured.value.message_key == "periodic.internal_error"
    assert captured.value.message_params == {"check": "non_bridge_edge_crosses_blocks"}
