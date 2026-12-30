"""Bounded prefetch for the existing Streamlit/WebGL component."""
from __future__ import annotations

import json
from time import monotonic
from uuid import uuid4
import zlib

import numpy as np
import streamlit as st

from ..components.atom_viewer import send_trajectory_chunk
from ..measurements import measurement_cell
from ..periodic_display import lattice_axis_vectors
from ..render_topology import build_render_topology, compose_render_context
from ..viewer import atom_viewer, create_3d_figure, unit_cell_lines
from .motion import MotionGeometry

VIEWER = "meia_3d_viewer"
FORWARDED = "meia_md_forwarded_event"


def frame_info(active, index, timestep):
    record = active.trajectory.frames[index]
    time = record.time
    if time is None and record.step is not None and timestep:
        time = record.step * timestep
    return dict(index=index, step=record.step, time=time, energy=record.energy)


def make_chunk(active, state, messages, indices, limit, timestep, base_sources, atoms_only=False):
    """Serialize changing fields only. A slow frame must not queue seconds of work."""
    if (not isinstance(indices, list) or not 0 < len(indices) <= limit
            or any(type(i) is not int or not 0 <= i < len(active.trajectory.frames) for i in indices)):
        raise ValueError("Invalid frame request")
    deadline = monotonic() + .24
    frames = []
    for index in indices:
        atoms = active.cell_options.apply(active.trajectory.raw(index), active.trajectory.frames[index].step)
        topology = build_render_topology(atoms, state, playback=True, atoms_only=atoms_only)
        context = compose_render_context(atoms, state, topology, surface_builder=lambda *_: None)
        scene = create_3d_figure(atoms, context, figure_messages=messages, webgl_only=True)
        # Source order and replica ranges are invariant in a playback window.
        if scene["source"] != base_sources:
            raise ValueError(f"Frame {index + 1}: periodic copies changed")
        frame = frame_info(active, index, timestep)
        frame["axes"] = None if context.lattice_axes is None else context.lattice_axes.tolist()
        frame["scene"] = {key: scene[key] for key in
                          ("points", "bonds", "lines", "measurementCell", "imageShifts", "bounds")}
        frames.append(frame)
        if monotonic() >= deadline:
            break
    return zlib.compress(json.dumps(frames, separators=(",", ":"), allow_nan=False).encode(), 1)


def window_size(active, state):
    # Positions are shared, but visible bonds scale with periodic replicas.
    settings = state.style.cell_periodic
    copies = int(np.prod([axis.end - axis.start for axis in (settings.a, settings.b, settings.c)]))
    limit = 512 if copies == 1 and not state.atom_selection.bond_overrides else 16
    return min(limit, max(1, 256_000 // (len(active.atoms) * copies)))


def coordinate_window(active, indices, timestep, *, state):
    """Pack a bounded set of source positions for the existing RenderContext instances."""
    source = active.trajectory
    if (not isinstance(indices, list) or not 0 < len(indices) <= window_size(active, state)
            or any(type(i) is not int or not 0 <= i < len(source.frames) for i in indices)):
        raise ValueError("Invalid coordinate window")
    records, cells, bases, pairs = [], [], {}, []
    motion = MotionGeometry(active.atoms, state)
    show_cell = motion.settings.show_unit_cell
    # The source positions and signed image translations precede packed row pairs.
    shifted = motion.settings.wrap_into_cell or motion.settings.unwrap_bonded_groups
    data = np.empty((len(indices), 2 if shifted else 1, len(active.atoms), 3), dtype="<f4")
    for row, index in enumerate(indices):
        info = frame_info(active, index, timestep)
        atoms = active.cell_options.apply(source.raw(index), info["step"])
        lattice = atoms.cell.array
        key = (lattice.tobytes(), atoms.pbc.tobytes())
        if key not in bases:
            bases[key] = len(cells)
            axes = lattice_axis_vectors(atoms)
            cells.append(dict(axes=axes.tolist() if axes is not None else None,
                              measurementCell=measurement_cell(atoms),
                              lines=unit_cell_lines(lattice) if show_cell and lattice.any() else []))
        info["cell"] = bases[key]
        records.append(info)
        shifts, edges = motion.resolve(atoms)
        pairs.append(edges.astype("<i4", copy=False).tobytes())
        info["pairs"] = len(edges)
        if shifted:
            data[row, 0] = atoms.positions + shifts @ lattice
            data[row, 1] = shifts
        else:
            data[row, 0] = atoms.positions
    return dict(records=records, cells=cells, shifts=shifted), b"".join([data.tobytes(), *pairs])


def trajectory_viewer(active, state, i18n, change_frame, render_frame):
    """Keep the keyed viewer in slot zero and refresh only frame-dependent outputs."""
    source = active.trajectory
    token = uuid4().hex
    timestep = st.session_state.get("meia_dt_" + source.token, 0.)
    limit = min(16, max(1, 16000 // len(active.atoms)))
    settings = state.style.cell_periodic
    # H-bond candidates require H and O. Otherwise the local coordinate
    # window already contains all geometry needed for either lighting mode.
    hydrogen_bonds = state.style.bonds.hydrogen_bonds.draw and {1, 8}.issubset(active.atoms.numbers)
    fit = repr((active.cell_options.token, settings.a, settings.b, settings.c, settings.show_unit_cell,
                settings.wrap_into_cell, settings.unwrap_bonded_groups))
    size = window_size(active, state)
    first = True
    consumed = None
    last_seek = None
    buffering = False
    sources = []

    def window(indices):
        return coordinate_window(active, indices, timestep, state=state)

    def mount(context, **kwargs):
        nonlocal sources, limit
        sources = kwargs["figure"]["source"]
        limit = min(limit, max(1, 16000 // max(1, len(sources))))
        instances = context.periodic_display.atom_instances
        options = dict(frame_info(active, active.frame, timestep), total=len(source.frames),
                       messages=i18n.bundle("player"), limit=limit, token=token, fit=fit,
                       hydrogenBonds=hydrogen_bonds,
                       wrap=settings.wrap_into_cell, unwrap=settings.unwrap_bonded_groups,
                       pbc=active.atoms.pbc.tolist(), windowSize=size, ids=source.ids.tolist(), ack=last_seek,
                       replicas=[list(a.replica_translation) for a in instances
                                 if a.source_atom_index not in context.hidden_atom_indices])
        data = None
        if first:
            # Only warm a short window for costly ASE readers or long files.
            count = min(len(source.frames), size)
            if len(source.frames) > size or source.kind != "xyz" or source.name.lower().endswith(".extxyz"):
                count = min(count, 24)
            start = min(active.frame, len(source.frames) - count)
            try:
                options["window"], data = window(list(range(start, start + count)))
            except ValueError:
                # A malformed future frame must not block loading a valid frame.
                options["window"], data = window([active.frame])
        with slot:
            return atom_viewer(**kwargs, trajectory=options, coordinates=data)

    @st.fragment
    def display():
        nonlocal first, active, consumed, slot, last_seek, buffering
        event = st.session_state.get(VIEWER) if not first else None
        kind = None
        if isinstance(event, dict) and event.get("event_id") != consumed:
            consumed = event.get("event_id")
            if event.get("event_type") in ("apply_camera", "select_atoms", "measurement_export"):
                st.session_state[FORWARDED] = event
                st.rerun()
            if event.get("token") == token:
                kind = event.get("event_type")

        slot = st.container()
        # Keep this slot until the entire replacement panel has been emitted.
        # Clearing it before rendering the first expander scrolls the viewer.
        reserve = st.empty()
        fetching = kind in ("md_chunk", "md_window")
        if buffering or fetching:
            with reserve.container(height=460, border=False):
                st.caption(i18n.text("md.wait_pause"))
        buffering = fetching
        if fetching:
            payload = meta = error = None
            try:
                if kind == "md_window":
                    meta, payload = window(event.get("indices"))
                else:
                    payload = make_chunk(active, state, i18n.bundle("figure3d"), event.get("indices"),
                                         limit, timestep, sources)
            except Exception as exc:
                error = str(exc)
            with slot:
                send_trajectory_chunk(VIEWER, token, event.get("event_id"), data=payload,
                                      error=error, window=meta)
            return
        if kind == "md_seek":
            last_seek = consumed
            try:
                index = event.get("index")
                if event.get("time") is not None:
                    time = float(event["time"])
                    available = ((i, frame_info(active, i, timestep)["time"]) for i in range(len(source.frames)))
                    index = min((abs(t-time), i) for i, t in available if t is not None)[1]
                if type(index) is not int or not 0 <= index < len(source.frames):
                    raise ValueError("Invalid frame index")
                candidate = active.at_frame(index)
                change_frame(candidate)
                active = candidate
            except Exception as exc:
                st.error(i18n.text("md.error", detail=str(exc)))
        render_frame(active, mount, first)
        reserve.empty()
        first = False

    slot = None
    display()
