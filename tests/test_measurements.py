"""可见测量实例验证和导出几何。"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms

from meia.measurements import (Measurement, measurement_cell, measurement_geometry, parse_measurements,
                               visible_measurements)
from meia.renderer import render_2d


def test_marked_output_measures_3d_before_projection():
    atoms = Atoms("HOH", positions=[[9.5, 0, 0], [.5, 0, 0], [11.5, 0, 1]],
                  cell=[10, 10, 10], pbc=[True, False, False])
    record = Measurement(3, tuple((i, 0, 0, 0) for i in range(3)), True)
    cell = measurement_cell(atoms)
    picks, points, arc, label = measurement_geometry(atoms, record, cell)
    assert label == "135.00°"
    assert np.allclose(picks, atoms.positions) and np.allclose(points[:,0], [-.5,.5,1.5])
    assert np.allclose(np.linalg.norm(arc - points[1], axis=1), .38)
    length = replace(record, number=2, keys=record.keys[:2])
    assert measurement_geometry(atoms, length, cell)[-1] == "1.000 Å"
    assert measurement_geometry(atoms, replace(length, mic=False), cell)[-1] == "9.000 Å"


@pytest.mark.parametrize("numbered", [False, True])
def test_distance_labels_and_dashed_midpoint_leaders(context_for, numbered):
    atoms = Atoms("OHH", positions=[[0,0,0],[1,0,0],[0,0,1]])
    context = context_for(atoms)
    records = parse_measurements([
        {"id":k, "mic":False, "atomNumbers":numbered, "keys":[[0,0,0,0],[k,0,0,0]]}
        for k in (1,2)], context)
    figure = render_2d(atoms, context, measurements=records)
    try:
        ax = figure.axes[0]
        lines = {line.get_gid(): line for line in ax.lines}
        labels = [item.get_text() for item in ax.texts]
        assert labels.count("1.000 Å") == 2
        assert sorted(t for t in labels if t.startswith(("O ", "H "))) == (
            ["H 2", "H 3", "O 1"] if numbered else [])
        for k in (1,2):
            prefix = f"meia-measurement-{k}"
            line = lines[prefix+"-lines-ink"]
            leader = lines[prefix+"-leader-ink"]
            assert leader.is_dashed()
            assert np.allclose(leader.get_xydata()[0], line.get_xydata().mean(axis=0))
    finally:
        plt.close(figure)


@pytest.mark.parametrize("dist,angle,expected", [
    (False, False, []), (True, False, ["H 2", "O 1"]),
    (False, True, ["H 2", "H 3", "O 1"]), (True, True, ["H 2", "H 3", "O 1"]),
])
def test_angle_arc_leader_and_shared_atom_labels(context_for, dist, angle, expected):
    atoms = Atoms("OHH", positions=[[0, 0, 0], [1, 0, 0], [0, 0, 1]])
    context = context_for(atoms)
    records = parse_measurements([
        {"id": k, "mic": False, "atomNumbers": enabled, "keys": [[i, 0, 0, 0] for i in rows]}
        for k, enabled, rows in [(1, dist, [0, 1]), (2, angle, [1, 0, 2])]
    ], context)
    figure = render_2d(atoms, context, measurements=records)
    try:
        ax = figure.axes[0]
        labels = [item.get_text() for item in ax.texts]
        assert "90.00°" in labels
        assert all(item.get_bbox_patch() is None and item.get_color() != "white" for item in ax.texts)
        assert sorted(t for t in labels if t.startswith(("O ", "H "))) == expected
        lines = {line.get_gid(): line for line in ax.lines}
        leader = lines["meia-measurement-2-leader-ink"]
        arc = lines["meia-measurement-2-arc-ink"]
        assert leader.is_dashed()
        assert np.allclose(leader.get_xydata()[0], arc.get_xydata()[len(arc.get_xydata()) // 2])
    finally:
        plt.close(figure)


def test_reject_hidden_or_unknown_images_and_duplicate_ids(context_for):
    context = context_for(Atoms("HH", positions=[[0,0,0],[1,0,0]]))
    keys = [[0,0,0,0],[1,0,0,0]]
    record = {"id":2, "keys":keys, "mic":False}
    assert parse_measurements([record], context)[0].number == 2
    applied = parse_measurements([record], context)
    assert visible_measurements(applied, replace(context, hidden_atom_indices=frozenset([1]))) == ()
    assert visible_measurements(applied, context) == applied
    for invalid in ([record,record], [dict(record, mic=1)], [dict(record, atomNumbers=1)],
                    [dict(record, keys=[keys[0],keys[0]])],
                    [dict(record, keys=[keys[0],[1,1,0,0]])], [dict(record, label="wrong")]):
        with pytest.raises(ValueError):
            parse_measurements(invalid, context)
    with pytest.raises(ValueError):
        parse_measurements([record], replace(context, hidden_atom_indices=frozenset([1])))
