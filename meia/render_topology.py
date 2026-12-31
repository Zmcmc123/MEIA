"""Reusable structure topology for style-only MEIA reruns."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from .interface_surface import build_surface, slab_water_indices
from .species import SpeciesGroup, identify_species

from .style import (
    BondModuleSettings,
    HydrogenBondSettings,
    PairRuleDefaults,
    RadiusMode,
    atom_color_override_mapping,
    color_strength_mapping,
    resolve_active_bond_width,
    resolve_display_radii as resolve_profile_display_radii,
    validate_atom_selection_settings,
)
from .bond_rules import (
    AtomBondOverride,
    BondPairRule,
    BondResolution,
    BondSettings,
    BondStyle,
    ResolvedBond,
)
from .hydrogen_bonds import (
    DisplayHydrogenBond,
    HydrogenBondCandidate,
    instantiate_periodic_hydrogen_bonds,
    resolve_hydrogen_bond_candidates,
)
from .periodic_display import (
    CellPeriodicSettings,
    PeriodicDisplay,
    PeriodicRange,
    build_periodic_display,
    complete_forced_bonds,
    exclude_hidden_instances,
    normalize_periodic_settings,
)
from .view_state import camera_to_rotation_matrix
from .state import (
    RenderConfig,
    RenderContext,
    VisualizationState,
    _resolve_context_bonds,
    lattice_axes_for,
)


def _structure_digest(atoms: Atoms) -> str:
    if not isinstance(atoms, Atoms):
        raise TypeError("render topology must be bound to ASE Atoms")
    digest = sha256()
    for values, dtype in (
        (atoms.get_atomic_numbers(), "<i4"),
        (atoms.get_positions(), "<f8"),
        (atoms.cell.array, "<f8"),
        (atoms.pbc, "u1"),
    ):
        array = np.ascontiguousarray(values, dtype=dtype)
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class TopologyKey:
    """Stable identity of every input that can alter rendered connectivity.

    Hidden atoms and hydrogen-bond overrides only filter instances when the
    context is composed, so changing them reuses the cached topology.
    """

    structure_id: str
    structure_digest: str
    bond_defaults: PairRuleDefaults
    draw_bonds: bool
    pair_rules: tuple[BondPairRule, ...]
    bond_overrides: tuple[AtomBondOverride, ...]
    periodic_ranges: tuple[PeriodicRange, PeriodicRange, PeriodicRange]
    unwrap_bonded_groups: bool
    wrap_into_cell: bool
    hydrogen_bond_settings: HydrogenBondSettings


@dataclass(frozen=True)
class RenderTopology:
    """Expensive bond, periodic-display, and hydrogen-candidate results."""

    key: TopologyKey
    bonds: BondModuleSettings
    cell_periodic: CellPeriodicSettings
    bond_resolution: BondResolution
    periodic_topology_bonds: tuple[ResolvedBond, ...]
    periodic_display: PeriodicDisplay
    hydrogen_bond_candidates: tuple[HydrogenBondCandidate, ...]
    species: tuple[SpeciesGroup, ...]
    water_oxygens: tuple[int, ...] = ()


@dataclass(frozen=True)
class TopologyCacheEntry:
    """One session-local topology cache entry."""

    key: TopologyKey
    topology: RenderTopology

    def __post_init__(self) -> None:
        if not isinstance(self.key, TopologyKey):
            raise TypeError("topology cache key must be TopologyKey")
        if not isinstance(self.topology, RenderTopology):
            raise TypeError("topology cache value must be RenderTopology")
        if self.topology.key != self.key:
            raise ValueError("topology cache entry key does not match its value")


def topology_key(
    atoms: Atoms,
    state: VisualizationState,
    *,
    structure_id: str | None = None,
) -> TopologyKey:
    """Build a deterministic key while excluding colors, sizes, and camera state."""
    if not isinstance(state, VisualizationState):
        raise TypeError("visual state must be VisualizationState")
    digest = _structure_digest(atoms)
    identity = digest if structure_id is None else structure_id
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("structure_id must be a non-empty string")
    normalized = normalize_periodic_settings(atoms, state.style.cell_periodic)
    bonds = state.style.bonds
    return TopologyKey(
        structure_id=identity,
        structure_digest=digest,
        bond_defaults=bonds.defaults,
        draw_bonds=bonds.draw_bonds,
        pair_rules=tuple(bonds.pair_rules),
        bond_overrides=tuple(state.atom_selection.bond_overrides),
        periodic_ranges=(normalized.a, normalized.b, normalized.c),
        unwrap_bonded_groups=normalized.unwrap_bonded_groups,
        wrap_into_cell=normalized.wrap_into_cell,
        hydrogen_bond_settings=bonds.hydrogen_bonds,
    )


def build_render_topology(
    atoms: Atoms,
    state: VisualizationState,
    *,
    structure_id: str | None = None,
    playback: bool = False,
) -> RenderTopology:
    """Resolve expensive connectivity once without mutating the input structure.

    Atom selection (hidden atoms, hydrogen-bond overrides, colors) is validated
    and applied when the context is composed. Playback needs ordinary bonds
    and periodic images only. Static frames also resolve hydrogen bonds and species.
    """
    key = topology_key(atoms, state, structure_id=structure_id)
    cell_periodic = normalize_periodic_settings(atoms, state.style.cell_periodic)
    bonds, _unused_settings, bond_resolution = _resolve_context_bonds(
        atoms,
        state.style.bonds,
        state.atom_selection.bond_overrides,
        resolve_active_bond_width(state.style.size_profiles),
    )
    rules_by_pair = {rule.pair: rule for rule in bonds.pair_rules}
    periodic_topology_bonds = tuple(
        bond
        for bond in bond_resolution.matched
        if rules_by_pair[bond.pair].participates_in_periodic_unwrap
    )
    if len(periodic_topology_bonds) == len(bond_resolution.matched):
        periodic_topology_bonds = bond_resolution.matched
    periodic_display = build_periodic_display(
        atoms,
        bond_resolution.matched,
        cell_periodic,
        topology_bonds=periodic_topology_bonds,
    )
    hydrogen_settings = bonds.hydrogen_bonds
    hydrogen_bond_candidates = (
        resolve_hydrogen_bond_candidates(
            atoms,
            max_hydrogen_oxygen_distance=(
                hydrogen_settings.max_hydrogen_oxygen_distance
            ),
            min_angle_degrees=hydrogen_settings.min_angle_degrees,
        )
        if not playback and hydrogen_settings.draw
        else ()
    )
    return RenderTopology(
        key=key,
        bonds=bonds,
        cell_periodic=cell_periodic,
        bond_resolution=bond_resolution,
        periodic_topology_bonds=periodic_topology_bonds,
        periodic_display=periodic_display,
        hydrogen_bond_candidates=hydrogen_bond_candidates,
        species=() if playback else identify_species(atoms.get_chemical_symbols(), periodic_topology_bonds),
        water_oxygens=() if playback else slab_water_indices(atoms),
    )


def _render_config(
    atoms: Atoms,
    state: VisualizationState,
    bonds: BondModuleSettings,
    cell_periodic: CellPeriodicSettings,
) -> RenderConfig:
    available_pairs = tuple(rule.pair for rule in bonds.pair_rules)
    validate_atom_selection_settings(atoms, state.atom_selection, available_pairs)
    color_strengths = color_strength_mapping(
        state.atom_selection.color_strengths,
        state.atom_selection.default_color_strength,
    )
    # Display radii are resolved once per element and shared by all atoms.
    unique_numbers, first_use = np.unique(atoms.numbers, return_index=True)
    unique_symbols = [
        chemical_symbols[number] for number in unique_numbers[np.argsort(first_use)]
    ]
    element_radii = dict(
        zip(
            unique_symbols,
            resolve_profile_display_radii(
                state.style.size_profiles, unique_symbols
            ).tolist(),
        )
    )
    active_profile = (
        state.style.size_profiles.covalent
        if state.style.size_profiles.active_mode is RadiusMode.COVALENT
        else state.style.size_profiles.uniform
    )
    return RenderConfig(
        radius_scale=active_profile.global_scale,
        resolved_element_radii_angstrom=element_radii,
        outline_width=state.style.atom_cell.outline_width,
        bond_width_ratio=resolve_active_bond_width(state.style.size_profiles),
        bond_stroke_color=bonds.style.stroke_color,
        bond_stroke_width=bonds.style.stroke_width,
        transparent=state.style.export.transparent,
        dpi=state.style.export.dpi,
        rotation=state.style.view.rotation,
        rotation_matrix=camera_to_rotation_matrix(state.style.view.camera),
        viewport=state.viewport,
        show_unit_cell=cell_periodic.show_unit_cell,
        custom_colors=dict(state.style.atom_cell.element_colors),
        element_colors_3d=state.style.atom_cell.element_colors_3d,
        brightness_3d=state.style.atom_cell.brightness_3d,
        depth_fade=state.style.atom_cell.depth_fade,
        fade_exempt_indices=frozenset(state.atom_selection.fade_exempt_indices),
        selected_atom_indices=frozenset(state.atom_selection.selected_atom_indices),
        selected_replicas=state.atom_selection.selected_replicas,
        show_legend=state.style.atom_cell.show_legend,
        atom_color_strengths=color_strengths,
        atom_default_color_strength=state.atom_selection.default_color_strength,
        atom_color_overrides=atom_color_override_mapping(
            state.atom_selection.color_overrides
        ),
    )


def compose_render_context(
    atoms: Atoms,
    state: VisualizationState,
    topology: RenderTopology,
    *,
    structure_id: str | None = None,
    surface_builder=build_surface,
    fixed_instances: bool = False,
) -> RenderContext:
    """Apply cheap visual state to a validated topology result."""
    if not isinstance(topology, RenderTopology):
        raise TypeError("topology must be RenderTopology")
    current_key = topology_key(atoms, state, structure_id=structure_id)
    if current_key != topology.key:
        raise ValueError("render topology does not match current topology inputs")
    cell_periodic = normalize_periodic_settings(atoms, state.style.cell_periodic)
    bonds = replace(
        state.style.bonds,
        pair_rules=topology.bonds.pair_rules,
    )
    bond_width_ratio = resolve_active_bond_width(state.style.size_profiles)
    bond_settings = BondSettings(
        draw_bonds=bonds.draw_bonds,
        pair_rules=bonds.pair_rules,
        atom_overrides=state.atom_selection.bond_overrides,
        style=BondStyle(
            width_ratio=bond_width_ratio,
            stroke_width=bonds.style.stroke_width,
            stroke_color=bonds.style.stroke_color,
        ),
    )
    color_strengths = color_strength_mapping(
        state.atom_selection.color_strengths,
        state.atom_selection.default_color_strength,
    )
    hydrogen_bonds: tuple[DisplayHydrogenBond, ...] = (
        instantiate_periodic_hydrogen_bonds(
            atoms,
            topology.periodic_display,
            topology.hydrogen_bond_candidates,
            state.atom_selection,
            color_strengths,
            default_color_strength=state.atom_selection.default_color_strength,
        )
        if bonds.hydrogen_bonds.draw
        else ()
    )
    hidden = state.atom_selection.hidden_sources
    hidden_instances = state.atom_selection.hidden_instances
    # Trajectory buffers have a fixed row per requested replica. Static images
    # can add endpoint images after hydrogen bonding and species analysis.
    display = topology.periodic_display
    if not fixed_instances:
        display = complete_forced_bonds(
            atoms, display, topology.bond_resolution.visible, bond_settings.atom_overrides,
            hidden, hidden_instances,
        )
    if hidden_instances:
        display = exclude_hidden_instances(display, hidden_instances)
        # Source-level consumers (e.g. camera targets) only skip fully hidden atoms.
        remaining = {a.source_atom_index for a in display.atom_instances}
        hidden = hidden.union(i for i, _ in hidden_instances if i not in remaining)
    return RenderContext(
        surface_settings=state.surface,
        water_oxygens=topology.water_oxygens,
        surface=surface_builder(atoms, state.surface),
        config=_render_config(atoms, state, bonds, cell_periodic),
        bond_settings=bond_settings,
        bond_resolution=topology.bond_resolution,
        periodic_topology_bonds=topology.periodic_topology_bonds,
        periodic_display=display,
        hydrogen_bonds=hydrogen_bonds,
        hidden_atom_indices=hidden,
        lattice_axes=lattice_axes_for(atoms, state.style.cell_periodic),
    )
