"""Bounded prefetch for the existing Streamlit/WebGL component."""
from __future__ import annotations

from dataclasses import asdict, replace
from functools import partial
from uuid import uuid4

import numpy as np
import streamlit as st

from ..components.atom_viewer import send_trajectory_chunk
from ..i18n import LocalizedError
from ..interface_surface import build_surface
from ..measurements import measurement_cell
from ..periodic_display import lattice_axis_vectors
from ..viewer import atom_viewer, unit_cell_lines
from .channel import local_channel
from .motion import MotionGeometry, Tracking, selected_members
from .movie import MovieWriter
from .snapshot import PlaybackSettings

VIEWER = "meia_3d_viewer"
FORWARDED = "meia_md_forwarded_event"


def frame_info(active, index, timestep):
    record = active.trajectory.frames[index]
    time = record.time
    if time is None and record.step is not None and timestep:
        time = record.step * timestep
    return dict(index=index, step=record.step, time=time, energy=record.energy)


def _animated_surface(state, smooth):
    return state.surface.enabled and not smooth


def window_size(active, state, *, smooth=False):
    # Positions are shared, but visible bonds scale with periodic replicas.
    settings = state.style.cell_periodic
    copies = int(np.prod([axis.end - axis.start for axis in (settings.a, settings.b, settings.c)]))
    limit = 512 if copies == 1 and not state.atom_selection.bond_overrides else 16
    if _animated_surface(state, smooth):
        limit = min(limit, 48)
    return min(limit, max(1, 256_000 // (len(active.atoms) * copies)))


def coordinate_window(active, indices, timestep, *, state, smooth=False, tracking=Tracking()):
    """Pack a bounded set of source positions for the existing RenderContext instances."""
    source = active.trajectory
    if (not isinstance(indices, list) or not 0 < len(indices) <= window_size(active, state, smooth=smooth)
            or any(type(i) is not int or not 0 <= i < len(source.frames) for i in indices)):
        raise ValueError("Invalid coordinate window")
    records, cells, bases, geometry = [], [], {}, []
    animated = _animated_surface(state, smooth)
    motion = MotionGeometry(active.atoms, state, tracking.species)
    show_cell = motion.settings.show_unit_cell
    # All position rows come first, then each frame’s bond pairs and optional mesh.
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
        if tracking.species:
            info["selected"] = motion.selected
        geometry.append(edges.astype("<i4", copy=False).tobytes())
        info["pairs"] = len(edges)
        if animated:
            try:
                mesh = build_surface(atoms, state.surface, preview=True)
            except LocalizedError:
                # A frame with no liquid layer must not reuse a different frame's mesh.
                mesh = None
            if mesh is not None and len(mesh.faces):
                info["mesh"] = [len(mesh.vertices), len(mesh.faces)]
                geometry.append(mesh.vertices.astype("<f4", copy=False).tobytes())
                geometry.append(mesh.faces.astype("<i4", copy=False).tobytes())
            else:
                info["mesh"] = [0, 0]
        if shifted:
            data[row, 0] = atoms.positions + shifts @ lattice
            data[row, 1] = shifts
        else:
            data[row, 0] = atoms.positions
    window = dict(records=records, cells=cells, shifts=shifted)
    if animated:
        window["opacity"] = state.surface.opacity
    return window, b"".join([data.tobytes(), *geometry])


def trajectory_viewer(active, state, i18n, change_frame, render_frame):
    """Keep the keyed viewer in slot zero and refresh only frame-dependent outputs."""
    source = active.trajectory
    token = uuid4().hex
    timestep = st.session_state.get("meia_dt_" + source.token, 0.)
    tracking = st.session_state.get("meia_track_" + source.token, Tracking())
    controls_key = "meia_playback_" + source.token
    settings = state.style.cell_periodic
    fit = repr((active.cell_options.token, settings.a, settings.b, settings.c, settings.show_unit_cell,
                settings.wrap_into_cell, settings.unwrap_bonded_groups))
    animated = None
    channel = None
    first = True
    consumed = None
    last_seek = None
    buffering = False

    def smooth_playback():
        controls = st.session_state.get(controls_key)
        return bool(controls and controls.smooth)

    def window(indices):
        return coordinate_window(active, indices, timestep, state=state, smooth=smooth_playback(), tracking=tracking)

    def mount(context, **kwargs):
        nonlocal animated, channel
        smooth = smooth_playback()
        size = window_size(active, state, smooth=smooth)
        previous = animated
        animated = _animated_surface(state, smooth)
        instances = context.periodic_display.atom_instances
        options = dict(frame_info(active, active.frame, timestep), total=len(source.frames),
                       tracking=asdict(tracking),
                       selected=selected_members(active.atoms, context.periodic_topology_bonds, tracking.species),
                       messages=i18n.bundle("player"), token=token, fit=fit,
                       wrap=settings.wrap_into_cell, unwrap=settings.unwrap_bonded_groups, animatedSurface=animated,
                       pbc=active.atoms.pbc.tolist(), windowSize=size, ids=source.ids.tolist(), ack=last_seek,
                       replicas=[list(a.replica_translation) for a in instances
                                 if a.source_atom_index not in context.hidden_atom_indices])
        if controls_key in st.session_state:
            options["playback"] = asdict(st.session_state[controls_key])
        data = None
        if first or animated != previous:
            # Only warm a short window for costly ASE readers or long files.
            count = min(len(source.frames), size)
            if tracking.species or len(source.frames) > size or source.kind != "xyz" or source.name.lower().endswith(".extxyz"):
                count = min(count, 32)
            start = min(active.frame, len(source.frames) - count)
            try:
                options["window"], data = window(list(range(start, start + count)))
            except ValueError:
                # A malformed future frame must not block loading a valid frame.
                options["window"], data = window([active.frame])
            # Keep the channel for movie export even when all frames fit in the first window.
            reader = replace(active, trajectory=source.fork())
            channel = local_channel(partial(coordinate_window, reader, timestep=timestep,
                                            state=state, smooth=smooth, tracking=tracking),
                                    movie=partial(MovieWriter, reader, state, tracking, smooth))
        if channel is not None:
            options["channel"] = channel.options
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
        fetching = kind == "md_window"
        if buffering or fetching:
            with reserve.container(height=460, border=False):
                st.caption(i18n.text("md.wait_pause"))
        buffering = fetching
        if fetching:
            payload = meta = error = None
            try:
                meta, payload = window(event.get("indices"))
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
                controls = PlaybackSettings.parse(event["playback"], len(source.frames))
                if index != active.frame:
                    candidate = active.at_frame(index)
                    change_frame(candidate)
                    active = candidate
                st.session_state[controls_key] = controls
            except Exception as exc:
                st.error(i18n.text("md.error", detail=str(exc)))
        render_frame(active, mount, first)
        reserve.empty()
        first = False

    slot = None
    display()
