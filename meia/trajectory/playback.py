"""Bounded prefetch for the existing Streamlit/WebGL component."""
from __future__ import annotations

import json
from time import monotonic
from uuid import uuid4
import zlib

import streamlit as st

from ..components.atom_viewer import send_trajectory_chunk
from ..render_topology import build_render_topology, compose_render_context
from ..viewer import atom_viewer, create_3d_figure

PLAYING = "meia_playing"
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


def trajectory_viewer(active, state, context, i18n, change_frame, **kwargs):
    """Full run mounts the viewer. Subsequent chunk requests rerun only this fragment."""
    source = active.trajectory
    token = uuid4().hex
    timestep = st.session_state.get("meia_dt_" + source.token, 0.)
    instances = [a for a in context.periodic_display.atom_instances
                 if a.source_atom_index not in context.hidden_atom_indices]
    sources = [a.source_atom_index for a in instances]
    limit = min(16, max(1, 16000 // max(len(sources), len(active.atoms))))
    playing = st.session_state.get(PLAYING) == source.token
    # Keep a stable camera while stepping, but refit after changing cell settings.
    settings = state.style.cell_periodic
    fast = st.session_state.get("meia_fast_" + source.token, False)
    fit = repr((active.cell_options.token,
                settings.a, settings.b, settings.c, settings.show_unit_cell))
    options = dict(frame_info(active, active.frame, timestep), total=len(source.frames),
                   messages=i18n.bundle("player"), limit=limit, token=token, playing=playing,
                   fit=fit,
                   ids=source.ids.tolist(), replicas=[list(a.replica_translation) for a in instances])
    first = True

    @st.fragment
    def display():
        nonlocal first
        if first:
            first = False
            return atom_viewer(**kwargs, trajectory=options)
        event = st.session_state.get(VIEWER)
        if not isinstance(event, dict):
            st.rerun()
        kind = event.get("event_type")
        if kind in ("md_chunk", "md_seek", "md_start"):
            if event.get("token") != token:
                st.rerun()
            if kind == "md_chunk" and playing:
                try:
                    payload = make_chunk(active, state, i18n.bundle("figure3d"), event.get("indices"),
                                         limit, timestep, sources, fast)
                except Exception as exc:
                    send_trajectory_chunk(VIEWER, token, event.get("event_id"), error=str(exc))
                else:
                    send_trajectory_chunk(VIEWER, token, event.get("event_id"), data=payload)
                return
            st.session_state.pop(PLAYING, None)
            if kind == "md_start":
                st.session_state[PLAYING] = source.token
            elif kind == "md_seek":
                try:
                    index = event.get("index")
                    if event.get("time") is not None:
                        time = float(event["time"])
                        available = ((i, frame_info(active, i, timestep)["time"]) for i in range(len(source.frames)))
                        index = min((abs(t-time), i) for i, t in available if t is not None)[1]
                    if type(index) is not int or not 0 <= index < len(source.frames):
                        raise ValueError("Invalid frame index")
                    change_frame(active.at_frame(index))
                except Exception as exc:
                    st.session_state["meia_md_error"] = str(exc)
        elif kind in ("apply_camera", "select_atoms", "measurement_export"):
            # Recreating the fragment may clear its widget value. Forward once,
            # then apply the usual view revision and request ID checks in app.py.
            st.session_state[FORWARDED] = event
        st.rerun()

    return display()
