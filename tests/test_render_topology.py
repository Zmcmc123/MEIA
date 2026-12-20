"""拓扑缓存键只包含会改变连接性的输入。"""

from dataclasses import replace

import pytest
from ase import Atoms

from meia.atom_styles import (
    AtomHydrogenBondOverride,
    AtomSelectionSettings,
    HiddenAtom,
    OverrideVisibility,
)
from meia.i18n import LocalizedError
from meia.render_topology import build_render_topology, compose_render_context, topology_key
from meia.visual_state import VisualizationState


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
