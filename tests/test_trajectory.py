"""Regression cases for real text conventions, stable identity and bounded playback."""
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list

from meia.bond_rules import distance_neighbors
from meia.components.atom_viewer import _viewer_payload
from meia.i18n import I18n
from meia import __version__
from meia.presets import PresetError, load_default_style, parse_preset
from meia.trajectory.controls import export_frame
from meia.render_topology import build_render_topology
from meia.trajectory.playback import coordinate_window, window_size
from meia.trajectory.readers import CellOptions, Trajectory, read_cells
from meia.state import initial_state, resolve_render_context
from meia.viewer import create_3d_figure
from meia.trajectory.snapshot import PlaybackSettings
from meia.workspace import ActiveWorkspace, WorkspaceError, cached_download_bytes, confirm_pending_snapshot, stage_snapshot


def xyz(i, distance):
    return f"2\n i = {i}, time = {i/2}, E = -1.23E+02\nO 0 0 0\nH {distance} 0 0\n".encode()


def workspace(source):
    return ActiveWorkspace(source.raw(0), source.name, "upload", source)


def test_cp2k_index_cell_alignment_and_export(tmp_path):
    path = tmp_path / "md-pos-1.xyz"
    path.write_bytes(xyz(20, 1.) + xyz(40, 1.1) + b"2\n i = 50\nO 0 0 0\nH 1")
    source = Trajectory(path.name, path)
    assert len(source.frames) == 2 and source.truncated and not source._cache
    assert source.frames[1].time == 20 and source.frames[1].energy == -123
    active = workspace(source)
    cell = b"# Step Time Ax ...\n40 20 11 0 0 1 12 0 0 0 18 2376\n20 10 10 0 0 1 12 0 0 0 18 2160\n"
    with pytest.raises(ValueError, match="No matching"):
        read_cells(cell.splitlines(keepends=True)[1], source.frames)
    with pytest.raises(ValueError, match="Duplicate"):
        read_cells(cell + cell, source.frames)
    options = CellOptions(cells=read_cells(cell, source.frames), pbc=(True, True, False))
    second = active.at_frame(1, options)
    assert active.view_id == second.view_id and active.structure_id != second.structure_id
    assert not active.atoms.pbc.any()
    assert second.atoms.cell[0, 0] == 11. and second.at_frame(0).atoms.cell[0, 0] == 10.
    assert second.frame_name.endswith("frame00002_step40.extxyz")
    for fmt in ("extxyz", "xyz", "vasp"):
        parsed = read(StringIO(export_frame(second, fmt).decode()), format=fmt)
        assert np.isclose(parsed.get_distance(0, 1), 1.1)
        if fmt == "extxyz":
            assert parsed.pbc.tolist() == [True, True, False]
            assert parsed.info["step"] == 40
    path.write_bytes(xyz(99, 3.))
    with pytest.raises(ValueError, match="changed"):
        source.raw(0)


def test_extxyz_identity_and_cell():
    data = (b'2\nLattice="12 0 0 0 13 0 0 0 14" Properties=species:S:1:pos:R:3:id:I:1 pbc="T T F"\n'
            b'O 0 1 0 5\nH 1 0 0 2\n')
    tr = Trajectory("sample.extxyz", data + data)
    assert tr.raw(1).get_chemical_symbols() == ["H", "O"]
    assert tr.raw(0).cell[1, 1] == 13
    assert tr.raw(1).pbc.tolist() == [True, True, False]


@pytest.mark.parametrize("model", [True, False])
def test_pdb_frames(model):
    cell = "CRYST1   10.000   11.000   12.000  90.00  90.00  90.00\n"
    pdb = cell if model else ""
    for i in (1, 2):
        pdb += f"MODEL     {i}\n" if model else f"REMARK    Step {i}, time = .500, E = -22.3\n" + cell
        pdb += f"ATOM      1 O            1       {i}.000   0.000   0.000  0.00  0.00           O\n"
        pdb += "ENDMDL\n" if model else "END\n"
    tr = Trajectory("md.pdb", (pdb + ("END\n" if model else "")).encode())
    assert len(tr.frames) == 2
    assert tr.raw(1).positions[0, 0] == 2
    assert tr.raw(1).cell[2, 2] == 12 and tr.raw(1).pbc.all()
    if not model:
        assert tr.frames[1].step == 2 and tr.frames[1].time == .5


def dump(i, rows, columns="id type xs ys zs"):
    return (f"ITEM: TIMESTEP\n{i}\nITEM: NUMBER OF ATOMS\n2\n"
            "ITEM: BOX BOUNDS xy xz yz pp pp ff\n-3 10 2\n1 12 -1\n0 20 1\n"
            f"ITEM: ATOMS {columns}\n{rows}\n").encode()


def test_lammps_ids_uneven_types_tilt_origin_and_export():
    first = dump(10, "81 7 .5 .5 .5\n4 2 .1 .2 .3")
    second = dump(30, "4 2 .2 .2 .3\n81 7 .5 .5 .5")
    tr = Trajectory("all.lammpstrj", first + second)
    assert tr.types == {2: 1, 7: 1}
    with pytest.raises(ValueError):
        tr.set_elements(["Ca"])
    tr.set_elements(["Ca", "O"])
    atoms = tr.raw(1)
    assert tr.ids.tolist() == [4, 81] and atoms.get_chemical_symbols() == ["Ca", "O"]
    np.testing.assert_allclose(atoms.cell, [[10, 0, 0], [2, 10, 0], [-1, 1, 20]])
    np.testing.assert_allclose(atoms.positions[0], [2.1, 2.3, 6])
    assert atoms.pbc.tolist() == [True, True, False]
    assert atoms.info["box_origin"] == [-2., 1., 0.]
    extracted = export_frame(workspace(tr).at_frame(1), "extxyz", 0.5)
    assert b"step=30" in extracted and b"time=15.0" in extracted
    tr = Trajectory("bad.dump", first + second.replace(b"81 7", b"4 7"))
    tr.set_elements(["Ca", "O"])
    with pytest.raises(ValueError, match="duplicate"):
        tr.raw(1)


@pytest.mark.parametrize("fields,point", [
    ("x y z", "0.1 3.3 6"), ("xu yu zu", "0.1 3.3 6"),
    ("xs ys zs", ".2 .2 .3"), ("xsu ysu zsu", ".2 .2 .3"),
])
def test_coordinate_representations(fields, point):
    data = dump(10, f"2 Ca {point} 0 0 1\n4 O 0 0 0 0 0 0", "id element " + fields + " ix iy iz")
    atoms = Trajectory("md.dump", data).raw(0)
    np.testing.assert_allclose(atoms.positions[0], [2.1, 2.3, 6])
    assert atoms.arrays["image"][0].tolist() == [0, 0, 1]


def test_bound_cache_and_dynamic_render_matches_paused_scene():
    tr = Trajectory("md.xyz", b"".join(xyz(i, 0.96 if i % 2 else 4.) for i in range(45)))
    for i in range(45):
        tr.raw(i)
    assert len(tr._cache) == tr.limit < 45
    active = workspace(tr)
    state = initial_state(active.atoms, load_default_style())
    msg = I18n("en").bundle("figure3d")
    meta, data = coordinate_window(active, [1, 2], 0., state=state)
    assert [record["pairs"] for record in meta["records"]] == [1, 0]
    stride = 12 if meta["shifts"] else 6
    for row, record in enumerate(meta["records"]):
        atoms = tr.raw(record["index"])
        context = resolve_render_context(atoms, state)
        full = _viewer_payload(create_3d_figure(atoms, context, figure_messages=msg))
        points = np.frombuffer(data, "<f4", count=6, offset=row*stride*4).reshape(-1, 3)
        np.testing.assert_allclose(points, full["points"])
        assert record["pairs"] == len(full["bonds"])
    with pytest.raises(ValueError):
        coordinate_window(active, [0] * (window_size(active, state) + 1), 0., state=state)


@pytest.mark.parametrize("pbc", [(False,)*3, (True,)*3, (True, True, False)])
def test_tree_matches_ase_directed_image_offsets(pbc):
    atoms = Atoms("O100", positions=np.random.default_rng(43).uniform(-12, 22, (100, 3)),
                  cell=[9, 10, 11], pbc=pbc)
    atoms.positions[0] = [-1e-19, 1., 0.]
    atoms.positions[1] = [0, 1., 2.]
    def keyed(data):
        first, second, distances, shifts = data
        return {(int(i), int(j), *s): round(float(d), 12)
                for i, j, d, s in zip(first, second, distances, shifts)}
    assert keyed(distance_neighbors(atoms, 2.5)) == keyed(neighbor_list("ijdS", atoms, cutoff=2.5))


def test_dump_time_units():
    sample = b"ITEM: UNITS\nmetal\nITEM: TIME\n0.045\n" + dump(10, "1 1 .1 .1 .1\n2 1 .2 .2 .2")
    assert Trajectory("all.dump", sample).frames[0].time == 45


@pytest.mark.parametrize("enabled", [True, False])
def test_playback_skips_hydrogen_search_and_pause_uses_current_frame(monkeypatch, enabled):
    data = "".join(f"3\n\nO 0 0 0\nH .96 0 0\nO {x} 0 0\n" for x in (2.8, 6))
    active = workspace(Trajectory("md.xyz", data.encode()))
    state = initial_state(active.atoms, load_default_style())
    bonds = state.style.bonds
    bonds = replace(bonds, hydrogen_bonds=replace(bonds.hydrogen_bonds, draw=enabled))
    state = replace(state, style=replace(state.style, bonds=bonds))

    def unexpected_search(*args, **kwargs):
        pytest.fail("Hydrogen bond search during playback")

    with monkeypatch.context() as patch:
        patch.setattr("meia.render_topology.resolve_hydrogen_bond_candidates", unexpected_search)
        meta, _ = coordinate_window(active, [0, 1], 0., state=state)
        assert [record["pairs"] for record in meta["records"]] == [1, 1]
        assert not any(cell["lines"] for cell in meta["cells"])
        # Multiple replicas and atom overrides use the full topology fallback.
        topology = build_render_topology(active.atoms, state, playback=True)
        assert topology.bond_resolution.matched and not topology.hydrogen_bond_candidates

    assert state.style.bonds.hydrogen_bonds.draw is enabled
    assert bool(resolve_render_context(active.at_frame(0).atoms, state).hydrogen_bonds) is enabled
    assert not resolve_render_context(active.at_frame(1).atoms, state).hydrogen_bonds


def test_demo_snapshot_restores_cell_series_or_standalone_frame():
    demo = Path(__file__).resolve().parents[1] / "examples" / "meia-water-pair.xyz"
    tr = Trajectory(demo.name, demo)
    options = CellOptions(cells=read_cells(demo.with_suffix(".cell").read_bytes(), tr.frames),
                          pbc=(True, True, True))
    first = workspace(tr).at_frame(0, options)
    ninth = first.at_frame(8)
    assert len(tr.frames) == 32 and first.view_id == ninth.view_id
    assert first.atoms.get_distance(0, 3) == pytest.approx(2.9)
    state = initial_state(first.atoms, load_default_style())
    session = {}
    for active in (first, ninth):
        _, data = cached_download_bytes(session, active, state, "test", __version__)
        assert tr.token.encode() not in data
        snapshot = parse_preset(data)
        linked, _ = confirm_pending_snapshot(stage_snapshot(snapshot), confirmed=True, source=tr)
        assert linked.frame == active.frame and linked.structure_id == active.structure_id
        assert linked.view_id != active.view_id
        assert linked.at_frame(14).structure_id == first.at_frame(14).structure_id
        restored = ActiveWorkspace.from_snapshot(snapshot)
        assert restored.trajectory is None and restored.structure_id == active.structure_id
        assert restored.source_name == active.frame_name
    assert restored.atoms.get_distance(0, 3) == pytest.approx(3.35)


def test_fixed_cell_shortcut_and_cp2k_input():
    from meia.trajectory.readers import manual_cell, cp2k_input_cell
    from ase.units import Bohr
    np.testing.assert_allclose(manual_cell("10, 11 12"), np.diag([10, 11, 12]))
    np.testing.assert_allclose(manual_cell("10 0 0\n2 11 0\n0 0 12")[1], [2, 11, 0])
    inp = b"&CELL\n A 10 0 0\n B 2 11 0 ! skew\n C 0 0 12\n PERIODIC XY\n &END CELL"
    np.testing.assert_allclose(cp2k_input_cell(inp)[1], [2, 11, 0])
    np.testing.assert_allclose(cp2k_input_cell(b"&cell\n ABC [bohr] 10 11 12\n&end"), np.diag([10,11,12])*Bohr)
    for bad in (inp+b"\n"+inp, inp.replace(b"A 10", b"A [nm] 10"),
                b"&CELL\n ABC 1 2 3\n ALPHA_BETA_GAMMA 90 90 120\n &END CELL"):
        with pytest.raises(ValueError):
            cp2k_input_cell(bad)
    with pytest.raises(ValueError):
        manual_cell("1 -2 3")


def test_scrub_buffer_only_contains_source_atoms_once_and_tracks_cell():
    active = workspace(Trajectory("pos.xyz", xyz(1, 10.5) + xyz(2, 11.25)))
    active = active.at_frame(0, CellOptions(cells={1: np.eye(3)*10, 2: np.eye(3)*11}, pbc=(True,)*3))
    state = initial_state(active.atoms, load_default_style())
    settings = replace(state.style.cell_periodic, wrap_into_cell=True, unwrap_bonded_groups=False)
    state = replace(state, style=replace(state.style, cell_periodic=settings))
    meta, data = coordinate_window(active, [0, 1], 0., state=state)
    values = np.frombuffer(data, dtype="<f4", count=24).reshape(2, 2, 2, 3)
    assert values[:, 0, 1, 0].tolist() == [.5, .25]
    assert values[:, 1, 1, 0].tolist() == [-1, -1]
    assert len(meta["cells"]) == 2 and len(meta["cells"][1]["lines"]) == 12
    assert meta["records"][1]["step"] == 2
    with pytest.raises(ValueError):
        coordinate_window(active, [-1], 0., state=state)


@pytest.mark.parametrize("wrap,group", [(True, True), (True, False), (False, True), (False, False)])
def test_motion_matches_static_periodic_positions_and_bonds(wrap, group):
    data = b"".join(f"3\n i = {i}\nO 10.2 1 1\nH {x} 1 1\nH 10.2 1.96 1\n".encode()
                    for i, x in enumerate([9.24, 1.16, 6.1]))
    active = workspace(Trajectory("pos.xyz", data)).at_frame(
        0, CellOptions(fixed=tuple((np.eye(3)*10).ravel()), pbc=(True,)*3))
    state = initial_state(active.atoms, load_default_style())
    settings = replace(state.style.cell_periodic, wrap_into_cell=wrap, unwrap_bonded_groups=group)
    state = replace(state, style=replace(state.style, cell_periodic=settings))
    meta, data = coordinate_window(active, [0, 1, 2], 0, state=state)
    stride = 18 if meta["shifts"] else 9
    edges = np.frombuffer(data, "<i4", offset=stride*3*4).reshape(-1, 2)
    for index, record in enumerate(meta["records"]):
        atoms = active.at_frame(index).atoms
        ctx = resolve_render_context(atoms, state)
        xyz = np.frombuffer(data, "<f4", count=9, offset=index*stride*4).reshape(-1, 3)
        expected = create_3d_figure(atoms, ctx, webgl_only=True, figure_messages=I18n("en").bundle("figure3d"))
        np.testing.assert_allclose(xyz, expected["points"], atol=1e-6)
        assert sorted(map(tuple, edges[:record["pairs"]])) == sorted((i,j) for i,j,_ in expected["bonds"])
        edges = edges[record["pairs"]:]
    assert not len(edges)


def test_motion_skips_only_new_pairs_classified_as_long(monkeypatch):
    from meia.trajectory import motion as playback_motion

    atoms = Atoms("CaSi2OH2", cell=[12]*3, pbc=True, positions=[
        [0, 1, 1], [5, 1, 1], [5, 6, 1], [6, 6, 6], [6.96, 6, 6], [5.76, 6.93, 6],
    ])
    state = initial_state(atoms, load_default_style())
    motion = playback_motion.MotionGeometry(atoms, state)
    full = motion._full
    calls = []

    def unordered_neighbors(frame, cutoff):
        i, j, d, offsets = distance_neighbors(frame, cutoff)
        order = np.lexsort((-j, -i))
        return i[order], j[order], d[order], offsets[order]

    def record_full(frame):
        calls.append(frame.positions[1, 0])
        return full(frame)

    monkeypatch.setattr(playback_motion, "distance_neighbors", unordered_neighbors)
    monkeypatch.setattr(motion, "_full", record_full)
    # Both distances belong to the same new pair. Its shortest match decides
    # whether all matches participate in drawing and unwrapping in this frame.
    atoms.positions[2] = [2.7, 1, 1]
    for x in (9.4, 10., 9.4):
        atoms.positions[1, 0] = x
        shifts, edges = motion.resolve(atoms)
        expected_shifts, expected_edges = full(atoms)
        np.testing.assert_array_equal(shifts, expected_shifts)
        np.testing.assert_array_equal(edges, expected_edges)
    assert calls == [10.]


@pytest.mark.parametrize("repeat", [1, 2])
@pytest.mark.parametrize("hide_primary", [False, True])
def test_motion_tracks_boundary_chains_and_visible_replicas(repeat, hide_primary):
    from meia.style import HiddenAtom
    from meia.periodic_display import PeriodicRange
    from meia.trajectory.motion import MotionGeometry
    atoms = Atoms("C4", positions=[[8.0, 0, 0], [9.4, 0, 0], [.8, 0, 0], [2.2, 0, 0]],
                  cell=[10, 12, 14], pbc=[True, False, False])
    state = initial_state(atoms, load_default_style())
    settings = replace(state.style.cell_periodic, a=PeriodicRange(0, repeat),
                       wrap_into_cell=True, unwrap_bonded_groups=True)
    state = replace(state, style=replace(state.style, cell_periodic=settings))
    if hide_primary:
        state = replace(state, atom_selection=replace(
            state.atom_selection, hidden_atoms=(HiddenAtom(1, "C", (0, 0, 0)),)))
    shifts, edges = MotionGeometry(atoms, state).resolve(atoms)
    ctx = resolve_render_context(atoms, state)
    np.testing.assert_array_equal(shifts, ctx.periodic_display.base_image_shifts)
    assert shifts[:, 0].tolist() == [0, 0, 1, 1]
    scene = create_3d_figure(atoms, ctx, webgl_only=True, figure_messages=I18n("en").bundle("figure3d"))
    assert sorted(map(tuple, edges)) == sorted((i, j) for i, j, _ in scene["bonds"])


def test_relink_disk_dump_by_content_restores_mapping_and_playback(tmp_path):
    rows = "81 7 .5 .5 .5\n4 2 .1 .2 .3"
    raw = dump(10, rows) + dump(35, rows)
    path = tmp_path / "all.lammpstrj"
    path.write_bytes(raw)
    tr = Trajectory(path.name, path)
    tr.set_elements(["Ca", "O"])
    options = CellOptions(fixed=tuple(np.diag([10., 20., 30.]).ravel()), pbc=(True, True, False))
    active = workspace(tr).at_frame(1, options)
    state = initial_state(active.atoms, load_default_style())
    session = {"meia_dt_" + tr.token: .5}
    _, old = cached_download_bytes(session, active, state, "test", __version__)
    controls = PlaybackSettings(0, 1, 2, True, False, 15, "ps", True)
    session["meia_playback_" + tr.token] = controls
    _, data = cached_download_bytes(session, active, state, "test", __version__)
    assert data != old and str(tmp_path).encode() not in data and b"ITEM: ATOMS" not in data
    snapshot = parse_preset(data)
    assert snapshot.trajectory.sha256 == sha256(raw).hexdigest()
    assert snapshot.trajectory.timestep_fs == .5 and snapshot.trajectory.playback == controls
    pending = stage_snapshot(snapshot)
    assert snapshot.trajectory.matches(tr)
    changed = Trajectory(path.name, raw.replace(b"10\n", b"11\n", 1))
    with pytest.raises(WorkspaceError):
        confirm_pending_snapshot(pending, confirmed=True, source=changed)
    alternative = Trajectory("renamed.dump", raw)
    with pytest.raises(WorkspaceError):
        confirm_pending_snapshot(pending, confirmed=False, source=alternative)
    linked, _ = confirm_pending_snapshot(pending, confirmed=True, source=alternative)
    assert not alternative.mapping
    assert linked.trajectory.mapping == {2:"Ca", 7:"O"}
    assert linked.frame == 1 and linked.cell_options == options
    assert linked.at_frame(0).structure_id == active.at_frame(0).structure_id
    path.rename(tmp_path / "moved.dump")
    assert not snapshot.trajectory.matches(tr)
    edited = json.loads(data)
    edited["structure"]["positions_angstrom"][0][0] += .1
    with pytest.raises(WorkspaceError):
        confirm_pending_snapshot(stage_snapshot(parse_preset(json.dumps(edited))), confirmed=True, source=alternative)
    for key, value in (("source_name", "../test.dump"), ("path", "/tmp/secret"), ("frame", 2),
                       ("sha256", "abc"), ("timestep_fs", -1), ("playback", {}), ("cells", [[0, []]])):
        corrupt = json.loads(data)
        corrupt["trajectory"][key] = value
        with pytest.raises(PresetError):
            parse_preset(json.dumps(corrupt))


def test_picker_only_accepts_a_direct_local_session(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from meia.trajectory import picker

    request = SimpleNamespace(host="localhost:8501", remote_ip="::1", headers={})
    assert picker._direct_request(request)
    request.remote_ip = "192.0.2.1"
    assert not picker._direct_request(request)
    request.remote_ip = "127.0.0.1"
    request.headers = {"X-Forwarded-For": "192.0.2.1"}
    assert not picker._direct_request(request)
    assert not picker._direct_request(None)
    path = tmp_path / "a file.xyz"
    path.write_bytes(xyz(0, 1.) + xyz(10, 2.))
    result = SimpleNamespace(stdout=str(path) + "\n")
    monkeypatch.setattr(picker.subprocess, "run", lambda *a, **k: result)
    monkeypatch.setattr(picker, "local_desktop", lambda: True)
    assert picker.choose_file("Choose") == path
    result.stdout = "\n"
    assert picker.choose_file("Choose") is None
    result.stdout = str(tmp_path / "bad.txt")
    with pytest.raises(ValueError):
        picker.choose_file("Choose")
    monkeypatch.setattr(picker, "local_desktop", lambda: False)
    with pytest.raises(PermissionError):
        picker.choose_file("Choose")


def test_input_mapping_uses_real_type_ids_and_refuses_conflicting_hints(tmp_path):
    from meia.trajectory.mapping import local_mappings

    path = tmp_path / "all.lammpstrj"
    path.write_bytes(dump(10, "81 3 .5 .5 .5\n4 1 .1 .2 .3"))
    source = Trajectory(path.name, path)
    script = tmp_path / "input.lammps"
    script.write_text("# pair_coeff * * O H H\npair_coeff * * H C &\n  O Si Ca # explicit order\n")
    assert local_mappings(source) == {("H", "O"): "input.lammps"}
    assert local_mappings(Trajectory(path.name, path.read_bytes())) == {}
    (tmp_path / "in.run").write_text("dump_modify dump1 element H C O Si Ca\n")
    assert len(local_mappings(source)) == 1
    (tmp_path / "in.run").write_text("dump_modify dump1 element H C Ca Si O\n")
    assert set(local_mappings(source)) == {("H", "O"), ("H", "Ca")}
    (tmp_path / "in.run").write_text("pair_coeff * * model.tersoff Si C H\n")
    script.write_text("pair_coeff * * H C NULL\npair_coeff * * ${symbols}\n")
    assert local_mappings(source) == {("Si", "H"): "in.run"}
    (tmp_path / "in.run").write_text("pair_coeff * * H O\n")
    (tmp_path / "in.fake").symlink_to(tmp_path / "other")
    (tmp_path / "other").write_text("pair_coeff * * H C O\n")
    assert local_mappings(source) == {}
