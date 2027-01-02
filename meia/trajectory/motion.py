"""Pack ordinary bond endpoints and periodic image shifts for the WebGL instances."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from ase.data import atomic_numbers, chemical_symbols

from ..bond_rules import distance_neighbors
from ..periodic_display import PeriodicLink, _graph_center, _in_cell_shifts, _propagate_shifts
from ..render_topology import build_render_topology
from ..species import identify_species
from ..state import _generated_pair_rule


@dataclass(frozen=True)
class Tracking:
    species: tuple[str, ...] = ()
    trails: tuple[int, ...] = ()
    length: int = 50
    follow: int | None = None


def selected_members(atoms, links, species):
    if not species:
        return []
    groups = identify_species(atoms.get_chemical_symbols(), links)
    return sorted(int(i) for group in groups if group.key in species for member in group.members for i in member)


class MotionGeometry:
    """Resolve the single-cell case in arrays and defer complex cases to the full graph."""

    def __init__(self, atoms, state, species=()):
        self.species = species
        self.selected = []
        self.state = state
        self.settings = state.style.cell_periodic
        self.hidden = state.atom_selection.hidden_sources
        self.hidden_instances = state.atom_selection.hidden_instances
        self.rows = np.full(len(atoms), -1, dtype=int)
        visible = [i for i in range(len(atoms))
                   if i not in self.hidden and (i, (0, 0, 0)) not in self.hidden_instances]
        self.rows[visible] = np.arange(len(visible))
        self.simple = not state.atom_selection.bond_overrides and all(
            axis.start == 0 and axis.end == 1 for axis in (self.settings.a, self.settings.b, self.settings.c)
        )
        # Include the default cutoffs for pairs that may first appear later.
        # New matches can change the classification of an entire element pair.
        bonds = state.style.bonds
        explicit = {rule.pair: rule for rule in bonds.pair_rules}
        shape = (len(chemical_symbols),) * 2
        self.minimum = np.zeros(shape)
        self.maximum = np.zeros(shape)
        self.draw = np.zeros(shape, bool)
        self.group = np.zeros(shape, bool)
        self.generated = np.zeros(shape, bool)
        for pair in combinations_with_replacement(sorted(set(atoms.get_chemical_symbols())), 2):
            rule = explicit.get(pair) or _generated_pair_rule(pair, bonds.defaults)
            a, b = (atomic_numbers[x] for x in pair)
            self.minimum[a, b] = self.minimum[b, a] = rule.min_distance
            self.maximum[a, b] = self.maximum[b, a] = rule.max_distance
            self.draw[a, b] = self.draw[b, a] = bonds.draw_bonds and rule.enabled
            self.group[a, b] = self.group[b, a] = rule.participates_in_periodic_unwrap
            self.generated[a, b] = self.generated[b, a] = pair not in explicit
        self.cutoff = np.nextafter(self.maximum.max(), np.inf)

    def resolve(self, atoms):
        if not self.simple:
            return self._full(atoms)
        i, j, d, offsets = distance_neighbors(atoms, self.cutoff)
        z = atoms.numbers
        a, b = z[i], z[j]
        match = (d >= self.minimum[a, b]) & (d <= self.maximum[a, b])
        generated = match & self.generated[a, b]
        threshold = self.state.style.bonds.defaults.long_distance_threshold_angstrom
        if np.any(match & (i == j)) or np.any(generated & (d <= threshold)):
            return self._full(atoms)
        # As in _classify_generated_pair_rules, when even the shortest match
        # is long, the pair is neither drawn nor used for unwrapping/species.
        match &= (i < j) & ~generated
        i, j, offsets = i[match], j[match], offsets[match]
        shifts = (np.asarray(_in_cell_shifts(atoms)) if self.settings.wrap_into_cell
                  else np.zeros((len(atoms), 3), dtype=int))
        unwrap = self.settings.unwrap_bonded_groups and atoms.pbc.any()
        if unwrap or self.species:
            topology = self.group[z[i], z[j]]
            links = i[topology], j[topology], offsets[topology]
            if unwrap and not _place_finite_groups(z, shifts, *links):
                return self._full(atoms)
            if self.species:
                # Use all matched topology edges, even if a bond or its endpoints are hidden.
                rows = zip(*(col.tolist() for col in links))
                edges = [PeriodicLink(a, b, tuple(offset)) for a, b, offset in rows]
                self.selected = selected_members(atoms, edges, self.species)
        visible = self.draw[z[i], z[j]] & (self.rows[i] >= 0) & (self.rows[j] >= 0)
        # Never draw a long line between opposite sides of a wrapped box.
        visible &= np.all(shifts[i] + offsets == shifts[j], axis=1)
        edges = np.column_stack((self.rows[i[visible]], self.rows[j[visible]]))
        if generated.any():
            # Preserve the full topology's endpoint order for these frames.
            edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
        return shifts, edges

    def _full(self, atoms):
        topology = build_render_topology(atoms, self.state, playback=True)
        self.selected = selected_members(atoms, topology.periodic_topology_bonds, self.species)
        display = topology.periodic_display
        keys = ((a.source_atom_index, a.replica_translation) for a in display.atom_instances
                if a.source_atom_index not in self.hidden
                and (a.source_atom_index, a.replica_translation) not in self.hidden_instances)
        rows = {key: row for row, key in enumerate(keys)}
        edges = [(rows[b.atom_i_key], rows[b.atom_j_key]) for b in display.bond_instances
                 if b.source_bond.visible and b.atom_i_key in rows and b.atom_j_key in rows]
        return np.asarray(display.base_image_shifts), np.asarray(edges, dtype=int).reshape(-1, 2)


def _place_finite_groups(numbers, shifts, i, j, offsets):
    """A star's unique center is its hub. Dimers use the graph-center tie break.

    Use the shared graph center for longer chains. A cycle with conflicting
    shifts must instead be handled by the periodic block algorithm.
    """
    cross = np.any(shifts[i] + offsets != shifts[j], axis=1)
    if not cross.any():
        return True
    degree = np.bincount(np.concatenate((i, j)), minlength=len(numbers))
    complex_edge = (degree[i] > 1) & (degree[j] > 1)
    if complex_edge.any():
        complex_node = np.zeros(len(numbers), bool)
        complex_node[i[complex_edge]] = complex_node[j[complex_edge]] = True
        affected = cross & (complex_node[i] | complex_node[j])
        if affected.any():
            # Restrict the graph to connected hubs and their leaves. Offsets
            # are relative to the chosen (possibly wrapped) source images.
            keep = complex_node[i] | complex_node[j]
            delta = offsets[keep] + shifts[i[keep]] - shifts[j[keep]]
            adjacent = [[] for _ in numbers]
            for index, (a, b, offset) in enumerate(zip(i[keep], j[keep], delta.tolist())):
                adjacent[a].append((index, int(b), tuple(offset)))
                adjacent[b].append((index, int(a), tuple(-v for v in offset)))
            graph = tuple(tuple(sorted(row, key=lambda edge: edge[1])) for row in adjacent)
            visited = set()
            for start in i[affected].tolist():
                if start in visited:
                    continue
                component, conflict = _propagate_shifts(start, graph)
                if conflict:
                    return False
                visited.update(component)
                root = _graph_center(tuple(sorted(component)), numbers, graph)
                for atom, shift in component.items():
                    shifts[atom] += np.subtract(shift, component[root])
            cross &= ~affected
    i, j, offsets = i[cross], j[cross], offsets[cross]
    root_i = (degree[i] > 1) | ((degree[j] == 1) & (numbers[i] >= numbers[j]))
    shifts[j[root_i]] = shifts[i[root_i]] + offsets[root_i]
    shifts[i[~root_i]] = shifts[j[~root_i]] - offsets[~root_i]
    return True
