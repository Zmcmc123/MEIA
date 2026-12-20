"""投影坐标、周期实例身份、隐藏过滤与旋转矩阵。"""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms
from ase.data import covalent_radii
from ase.visualize.plot import plot_atoms
from matplotlib.patches import Circle as MplCircle

import meia.projection as projection_module
from meia.atom_styles import AtomSelectionSettings, HiddenAtom
from meia.bond_rules import BondPairRule
from meia.config import RenderConfig
from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.projection import project_atoms
from meia.visual_state import (
    BondModuleSettings,
    PortableStyle,
    VisualizationState,
    resolve_render_context,
)


def _periodic_context(atoms, *, hidden_atoms=(), show_unit_cell=0):
    state = VisualizationState(
        style=PortableStyle(
            bonds=BondModuleSettings(
                pair_rules=(BondPairRule("H", "O", 0.0, 1.2),),
            ),
            cell_periodic=CellPeriodicSettings(
                show_unit_cell=show_unit_cell,
                a=PeriodicRange(-1, 2),
            ),
        ),
        atom_selection=AtomSelectionSettings(hidden_atoms=hidden_atoms),
    )
    return resolve_render_context(atoms, state)


def test_periodic_projection_preserves_source_replica_and_image_identity():
    """把副本压回源索引会产生重复 SVG id 与错误选择身份。"""
    atoms = Atoms(
        "HHO",
        scaled_positions=[[0.01, 0.5, 0.5], [0.92, 0.5, 0.5], [0.95, 0.5, 0.5]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    context = _periodic_context(atoms)

    projection = projection_module.project_periodic_display(
        atoms,
        context.periodic_display,
        context.config,
        context.hidden_atom_indices,
    )

    assert projection.source_atom_indices.tolist() == [0, 1, 2] * 3
    assert len(set(projection.instance_keys)) == 9
    assert projection.instance_index_by_key == {
        key: index for index, key in enumerate(projection.instance_keys)
    }
    assert projection.image_shifts.shape == (9, 3)


def test_periodic_projection_filters_hidden_sources_after_display_is_built():
    """隐藏源原子只能过滤其全部副本，不能重建并移动其余拓扑。"""
    atoms = Atoms(
        "HHO",
        scaled_positions=[[0.01, 0.5, 0.5], [0.92, 0.5, 0.5], [0.95, 0.5, 0.5]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    hidden = (HiddenAtom(1, "H"),)
    context = _periodic_context(atoms, hidden_atoms=hidden)

    projection = projection_module.project_periodic_display(
        atoms,
        context.periodic_display,
        context.config,
        context.hidden_atom_indices,
    )

    assert projection.source_atom_indices.tolist() == [0, 2] * 3
    assert all(key[0] != 1 for key in projection.instance_keys)
    assert len(context.periodic_display.atom_instances) == 9


def test_all_hidden_atoms_keep_a_finite_primary_cell_canvas():
    """空原子层不得因 min/max 空数组崩溃，晶胞仍只使用主晶胞定界。"""
    atoms = Atoms(
        "HO",
        scaled_positions=[[0.02, 0.5, 0.5], [0.98, 0.5, 0.5]],
        cell=[10.0, 8.0, 6.0],
        pbc=True,
    )
    context = _periodic_context(
        atoms,
        hidden_atoms=(HiddenAtom(0, "H"), HiddenAtom(1, "O")),
        show_unit_cell=2,
    )

    projection = projection_module.project_periodic_display(
        atoms,
        context.periodic_display,
        context.config,
        context.hidden_atom_indices,
    )

    assert projection.natoms == 0
    assert projection.positions_2d.shape == (0, 2)
    assert projection.image_shifts.shape == (0, 3)
    assert projection.cell_lines_2d is not None
    assert np.isfinite([projection.width, projection.height, projection.scale]).all()
    assert projection.width > 0
    assert projection.height > 0


def test_default_projection_keeps_positive_z_toward_screen_top():
    """默认 2D 视角应与 Plotly 水平观察时的 z 轴向上一致。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])

    projection = project_atoms(atoms, RenderConfig(show_unit_cell=0))

    assert projection.positions_2d[1, 1] > projection.positions_2d[0, 1]


def test_render_config_atom_radii_use_resolved_mapping_or_legacy_default():
    assert RenderConfig().get_atom_radii(["H", "O"]) == pytest.approx(
        covalent_radii[[1, 8]] * 0.6
    )

    configured = RenderConfig(
        resolved_element_radii_angstrom={"H": 0.4, "O": 0.9}
    )

    assert configured.get_atom_radii(["O", "H", "O"]) == pytest.approx(
        [0.9, 0.4, 0.9]
    )
    assert configured.get_atom_radii([]).shape == (0,)
    source = {"H": 0.4}
    frozen = RenderConfig(resolved_element_radii_angstrom=source)
    source["H"] = 9.0
    assert frozen.get_atom_radii(["H"]) == pytest.approx([0.4])
    with pytest.raises(ValueError, match="resolved.*missing.*Si"):
        frozen.get_atom_radii(["Si"])
    with pytest.raises(ValueError, match="resolved.*invalid.*X"):
        RenderConfig(resolved_element_radii_angstrom={"X": 0.4})
    with pytest.raises(ValueError, match="resolved.*H.*0"):
        RenderConfig(resolved_element_radii_angstrom={"H": 0})


def test_projection_matches_ase(sample_atoms):
    """验证投影坐标与 ASE plot_atoms 完全一致。"""
    atoms = sample_atoms
    config = RenderConfig(rotation="0x,0y,0z", show_unit_cell=2)

    fig_ase, ax_ase = plt.subplots(figsize=(8, 6), dpi=150)
    custom_radii = [covalent_radii[a.number] * 0.6 for a in atoms]
    plot_atoms(atoms, ax_ase, radii=custom_radii, rotation="0x,0y,0z")

    ase_circles = [
        (p.get_center()[0], p.get_center()[1], p.get_radius())
        for p in ax_ase.patches if isinstance(p, MplCircle)
    ]
    ase_sorted = sorted(ase_circles)

    proj = project_atoms(atoms, config)
    our_sorted = sorted([
        (proj.positions_2d[i][0], proj.positions_2d[i][1], proj.radii_2d[i])
        for i in range(proj.natoms)
    ])

    assert len(ase_sorted) == len(our_sorted)

    max_err = 0
    for i in range(len(ase_sorted)):
        for d in range(3):
            err = abs(ase_sorted[i][d] - our_sorted[i][d])
            max_err = max(max_err, err)

    assert max_err < 1e-6
    plt.close(fig_ase)


def test_rotation_matrix_input_matches_the_equivalent_rotation_string(sample_atoms):
    reference = project_atoms(sample_atoms, RenderConfig(rotation="90x"))

    projected = project_atoms(sample_atoms, RenderConfig(rotation_matrix=reference.rotation_matrix))

    assert np.abs(reference.positions_2d - projected.positions_2d).max() < 1e-10
    assert projected.width == reference.width and projected.height == reference.height


def test_zero_cell_draws_no_cell_lines_and_ignores_the_origin():
    """无晶胞构型不生成零长度线段，包围盒也不再把原点算进去。"""
    atoms = Atoms("O2", positions=[[5.0, 5.0, 0.0], [6.0, 5.0, 0.0]])

    projection = project_atoms(atoms, RenderConfig(show_unit_cell=2))

    assert projection.cell_lines_2d is None
    np.testing.assert_allclose(
        projection.positions_2d.mean(axis=0),
        [projection.width / 2, projection.height / 2],
        atol=1e-9,
    )


def test_cell_lines_follow_celldisp_like_cell_vertices():
    atoms = Atoms("H", positions=[[0.5, 0.5, 0.5]], cell=[2.0] * 3, pbc=True)
    atoms.set_celldisp([5.0, 0.0, 0.0])
    projection = project_atoms(atoms, RenderConfig(show_unit_cell=2))
    lines = projection.cell_lines_2d["positions"]

    corners = (
        np.array([[i, j, k] for i in (0, 2) for j in (0, 2) for k in (0, 2)])
        + [5.0, 0.0, 0.0]
    )
    corners_2d = (
        (corners @ projection.rotation_matrix)[:, :2] * projection.scale
        - projection.offset[:2]
    )
    np.testing.assert_allclose(
        [lines[:, 0].min(), lines[:, 0].max(), lines[:, 1].min(), lines[:, 1].max()],
        [corners_2d[:, 0].min(), corners_2d[:, 0].max(),
         corners_2d[:, 1].min(), corners_2d[:, 1].max()],
    )
