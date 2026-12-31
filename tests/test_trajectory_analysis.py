"""Independent checks on source identities, geometric conventions and normalization."""
from io import BytesIO, StringIO
from zipfile import ZipFile

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from meia.presets import load_default_style
from meia.state import initial_state
from meia.trajectory.analysis import atom_groups, density, geometry_series, radial_limit, rdf
from meia.trajectory.panels import keyframe_archive
from meia.trajectory.motion import Tracking
from meia.trajectory.playback import coordinate_window
from meia.trajectory.readers import CellOptions, Trajectory
from meia.workspace import ActiveWorkspace


def changing_water():
    data = b"3\ni = 0\nO 0 0 0\nH 9 0 0\nH 0 1 0\n3\ni = 20\nO 0 0 0\nH 8 0 0\nH 0 1 0\n"
    source = Trajectory("frames.xyz", data)
    active = ActiveWorkspace(source.raw(0), source.name, "upload", source)
    return active.at_frame(0, CellOptions(tuple((10*np.eye(3)).ravel()), pbc=(True,)*3))


def test_ordered_geometry_mic_time_and_frames():
    active = changing_water()
    pairs = atom_groups("2 1；1,3", 2, 3)
    assert pairs == [(1, 0), (0, 2)]
    a, b = geometry_series(active, [0, 1], pairs, True, dt=.5)
    assert a.x_label == "time" and a.name == "2–1"
    np.testing.assert_allclose(a.x, [0, .01])
    np.testing.assert_allclose(a.y, [1, 2])
    np.testing.assert_allclose(b.y, [1, 1])
    raw = geometry_series(active, [1], pairs, False)[0]
    assert raw.x_label == "frame" and raw.x[0] == 2 and raw.y[0] == 8
    angle, = geometry_series(active, [0, 1], atom_groups("2 1 3", 3, 3), True)
    np.testing.assert_allclose(angle.y, [90, 90])
    for text in ("", "2 2", "1 0", "1 4", "1 2 3"):
        with pytest.raises(ValueError):
            atom_groups(text, 2, 3)


def test_rdf_static_and_dynamic_exclude_self_use_shell_volume_and_check_cell():
    active = changing_water()
    still = ActiveWorkspace.from_upload(active.atoms, "water.xyz")
    shell = 4*np.pi/3 * (2**3-1)
    same, = rdf(still, [0], "H", "H", 3, 3)
    np.testing.assert_allclose(same.y, [0, 1000/shell, 0])
    mixed, = rdf(active, [0, 1], "O", "H", 3, 3)
    np.testing.assert_allclose(mixed.y, [0, 750/shell, 250/(4*np.pi/3*(3**3-2**3))])
    with pytest.raises(ValueError, match="radius"):
        rdf(active, [0], "H", "H", 5.1, 10)
    with pytest.raises(ValueError, match="few"):
        rdf(still, [0], "O", "O", 2, 2)
    cluster = ActiveWorkspace.from_upload(Atoms("He2", positions=[[0,0,0],[0,0,1.1]]), "pair.xyz")
    with pytest.raises(ValueError, match="volume_required"):
        rdf(cluster, [0], "He", "He", 2, 2)
    assert rdf(cluster, [0], "He", "He", 2, 2, volume=10.)[0].y[1] == pytest.approx(10/shell)


def test_skew_cell_uses_shortest_translation_and_perpendicular_slab_height():
    atoms = Atoms("HH", scaled_positions=[[.95,.5,.5],[.05,.5,.5]],
                  cell=[[10,0,0],[9,6,0],[0,0,12]], pbc=True)
    active = ActiveWorkspace.from_upload(atoms, "pair.cif")
    assert radial_limit(atoms) == pytest.approx(np.sqrt(37)/2)
    curve, = rdf(active, [0], "H", "H", 3, 2)
    assert curve.y[0] == pytest.approx(720/(4*np.pi/3*1.5**3))
    profile, = density(active, [0], [], 0, 2)
    assert profile.x[0] == pytest.approx(.25*60/np.hypot(9, 6))
    assert profile.y.mean()*atoms.get_volume() == pytest.approx(2)


def test_density_variable_cell_and_cartesian_fallback():
    active = changing_water()
    variable = active.at_frame(0, CellOptions(cells={0: np.eye(3)*10, 20: np.eye(3)*20}, pbc=(True,)*3))
    hydrogen, oxygen = density(variable, [0, 1], ["H", "O"], 0, 2)
    np.testing.assert_allclose(hydrogen.x, [3.75, 11.25])
    np.testing.assert_allclose(hydrogen.y, [.00125, .001])
    np.testing.assert_allclose(oxygen.y, [.001125, 0.])
    raw = active.at_frame(0, CellOptions())
    linear, = density(raw, [0, 1], [], 0, 3)
    assert linear.y_label == "linear"
    assert linear.y.sum()*3 == pytest.approx(3)


def test_dynamic_selection_uses_source_members_and_does_not_change_bonds_or_source():
    active = changing_water()
    state = initial_state(active.atoms, load_default_style())
    original, positions = coordinate_window(active, [0,1], 0., state=state)
    tracked, data = coordinate_window(active, [0,1], 0., state=state, tracking=Tracking(("H2O",)))
    assert [r["selected"] for r in tracked["records"]] == [[0,1,2], []]
    assert all("selected" not in r for r in original["records"])
    assert data == positions
    with ZipFile(BytesIO(keyframe_archive(active, [1,0], .5))) as archive:
        assert archive.namelist() == ["meia_000002.extxyz", "meia_000001.extxyz"]
        atoms = read(StringIO(archive.read(archive.namelist()[0]).decode()), format="extxyz")
        assert atoms.pbc.all() and atoms.positions[1,0] == 8 and atoms.info["time"] == 10
    assert active.frame == 0 and active.atoms.positions[1,0] == 9
