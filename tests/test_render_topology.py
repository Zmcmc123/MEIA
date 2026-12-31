"""拓扑缓存键只包含会改变连接性的输入。"""

from dataclasses import replace

import pytest
from ase import Atoms

from meia.style import AtomHydrogenBondOverride, AtomSelectionSettings, BondModuleSettings, HiddenAtom, PortableStyle
from meia.bond_rules import AtomBondOverride, BondPairRule, OverrideVisibility
from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.i18n import LocalizedError
from meia.render_topology import build_render_topology, compose_render_context, topology_key
from meia.state import (AtomSelectionOperation, VisualizationState, apply_atom_selection_operation,
                        replace_selected_indices, resolve_render_context)


def _periodic_adsorbate(unwrap=True):
    # Both oxygens contact the same Ca in the current and adjacent cell.
    atoms = Atoms("CaOO", positions=[[4.8, 2, 0], [2.3, 1, 0], [2.3, 3, 0]],
                  cell=[5, 10, 10], pbc=[True, False, False])
    rule = BondPairRule("Ca", "O", 0, 3, enabled=False, participates_in_periodic_unwrap=unwrap)
    state = VisualizationState(
        style=PortableStyle(bonds=BondModuleSettings(pair_rules=(rule,))),
        atom_selection=AtomSelectionSettings(bond_overrides=tuple(
            AtomBondOverride(i, "O", "Ca", "O", OverrideVisibility.SHOW) for i in (1, 2)
        )),
    )
    return atoms, state


@pytest.mark.parametrize("unwrap", [True, False])
def test_force_show_completes_missing_contacts_with_one_shared_image(unwrap):
    atoms, state = _periodic_adsorbate(unwrap)
    topology = build_render_topology(atoms, state)
    context = compose_render_context(atoms, state, topology)
    display = context.periodic_display
    assert bool(display.diagnostics) == unwrap
    assert len(context.bond_resolution.visible) == 4
    assert len(display.bond_instances) == 4
    assert len(display.atom_instances) == 4
    image = display.atom_by_key[(0, (-1, 0, 0))]
    assert image.position == pytest.approx([-0.2, 2, 0])
    assert display.base_image_shifts == ((0, 0, 0),) * 3
    assert len(topology.periodic_display.atom_instances) == 3
    assert len({b.bond_instance_id for b in display.bond_instances}) == 4
    hidden = replace(state, atom_selection=replace(
        state.atom_selection, hidden_atoms=(HiddenAtom(0, "Ca"),)))
    assert compose_render_context(atoms, hidden, topology).periodic_display is topology.periodic_display


@pytest.mark.parametrize("target,remaining", [((0, 0, 0), (-1, 0, 0)), ((-1, 0, 0), (0, 0, 0))])
def test_hide_only_one_ca_copy_and_its_bonds_after_clearing_selection(target, remaining):
    atoms, state = _periodic_adsorbate()
    topology = build_render_topology(atoms, state)
    picked = replace(state.atom_selection, selected_atom_indices=(0,),
                     selected_replicas=((0, target),) if any(target) else ())
    hidden = apply_atom_selection_operation(
        atoms, picked, AtomSelectionOperation(visibility_action="hide"), [("Ca", "O")])
    cleared = replace_selected_indices(hidden, (), len(atoms))
    assert not cleared.selected_replicas
    assert cleared.hidden_atoms == (HiddenAtom(0, "Ca", target),)
    ctx = compose_render_context(atoms, replace(state, atom_selection=cleared), topology)
    display = ctx.periodic_display
    assert (0, remaining) in display.atom_by_key and (0, target) not in display.atom_by_key
    assert len(display.bond_instances) == 2
    assert all((0, remaining) in (b.atom_i_key, b.atom_j_key) for b in display.bond_instances)
    assert display.extra_image_count == int(any(remaining))
    assert not ctx.hidden_atom_indices
    assert len(compose_render_context(atoms, state, topology).periodic_display.bond_instances) == 4


def test_force_show_reuses_requested_images_and_respects_hidden_bonds():
    atoms, state = _periodic_adsorbate()
    expanded = replace(state, style=replace(
        state.style, cell_periodic=CellPeriodicSettings(a=PeriodicRange(-1, 1))))
    display = resolve_render_context(atoms, expanded).periodic_display
    assert len(display.atom_instances) == 6
    assert len(display.bond_instances) == 6
    hide = AtomBondOverride(0, "Ca", "Ca", "O", OverrideVisibility.HIDE)
    blocked = replace(state, atom_selection=AtomSelectionSettings(
        bond_overrides=(*state.atom_selection.bond_overrides, hide)))
    assert len(resolve_render_context(atoms, blocked).periodic_display.atom_instances) == 3


def test_force_show_keeps_oxygen_at_its_wrapped_image_and_preserves_playback_rows():
    atoms = Atoms("OCa", positions=[[0, 10.5, 0], [0, 8, 0]],
                  cell=[10, 10, 10], pbc=[False, True, False])
    rule = BondPairRule("Ca", "O", 0, 3, enabled=False, participates_in_periodic_unwrap=False)
    state = VisualizationState(
        style=PortableStyle(
            bonds=BondModuleSettings(pair_rules=(rule,)),
            cell_periodic=CellPeriodicSettings(wrap_into_cell=True),
        ),
        atom_selection=AtomSelectionSettings(bond_overrides=(
            AtomBondOverride(0, "O", "Ca", "O", OverrideVisibility.SHOW),
        )),
    )
    topology = build_render_topology(atoms, state)
    display = compose_render_context(atoms, state, topology).periodic_display
    assert display.extra_image_count == 1
    bond, = display.bond_instances
    assert display.atom_by_key[bond.atom_i_key].position == pytest.approx([0, 0.5, 0])
    assert display.atom_by_key[bond.atom_j_key].position == pytest.approx([0, -2, 0])
    fixed = compose_render_context(atoms, state, topology, fixed_instances=True)
    assert fixed.periodic_display is topology.periodic_display
    assert len(fixed.periodic_display.atom_instances) == 2


def test_force_show_reports_missing_contacts_at_instance_limit(monkeypatch):
    atoms, state = _periodic_adsorbate()
    monkeypatch.setattr("meia.periodic_display.MAX_PERIODIC_ATOM_INSTANCES", len(atoms))
    display = resolve_render_context(atoms, state).periodic_display
    assert len(display.atom_instances) == len(atoms)
    assert display.omitted_forced_bonds == 2
    assert display.extra_image_count == 0


def test_hidden_atoms_and_hydrogen_overrides_reuse_the_cached_topology():
    """隐藏原子与氢键例外只在组合阶段生效，不应触发昂贵的全量重建。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]], cell=[8.0] * 3, pbc=True)
    baseline = topology_key(atoms, VisualizationState())
    changed = VisualizationState(
        atom_selection=AtomSelectionSettings(
            hidden_atoms=(HiddenAtom(0, "H"),),
            hydrogen_bond_overrides=(
                AtomHydrogenBondOverride(1, "O", OverrideVisibility.HIDE),
            ),
        )
    )
    assert topology_key(atoms, changed) == baseline

    topology = build_render_topology(atoms, VisualizationState())
    context = compose_render_context(atoms, changed, topology)

    assert context.hidden_atom_indices == frozenset({0})
    stale = replace(
        changed,
        atom_selection=replace(
            changed.atom_selection, hidden_atoms=(HiddenAtom(9, "H"),)
        ),
    )
    with pytest.raises(LocalizedError):
        compose_render_context(atoms, stale, topology)
