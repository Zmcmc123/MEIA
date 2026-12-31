"""Session-local trajectory controls and source-atom analysis."""
from __future__ import annotations

from io import BytesIO
import math
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..species import SPECIES_TEMPLATES
from ..state import parse_atom_index_expression
from .analysis import atom_groups, density, geometry_series, radial_limit, rdf
from .controls import export_frame
from .motion import Tracking


def tracking_controls(active, state, topology, i18n):
    t = i18n.text
    key = "meia_track_" + active.view_id
    old = st.session_state.get(key, Tracking())
    size = len(active.atoms)
    choices = sorted(set(SPECIES_TEMPLATES).union((g.key for g in topology.species), old.species))
    hidden = state.atom_selection.hidden_sources
    instances = state.atom_selection.hidden_instances
    with st.expander(t("motion.title")):
        st.caption(t("motion.help"))
        with st.form(key + "_form"):
            species = st.multiselect(t("motion.species"), choices, default=list(old.species))
            text = st.text_input(t("motion.trails"), ", ".join(str(i+1) for i in old.trails),
                                 placeholder="1, 3-5")
            length = st.number_input(t("motion.length"), 2, 1000, old.length)
            follow = st.number_input(t("motion.follow"), 0, size, 0 if old.follow is None else old.follow+1)
            submit = st.form_submit_button(t("motion.apply"))
        if submit:
            try:
                trails = parse_atom_index_expression(text.replace("，", ","), size)
            except ValueError as exc:
                st.error(i18n.error_text(exc, "md.error"))
                return
            if len(trails) > 12:
                st.error(t("motion.limit"))
                return
            st.session_state[key] = Tracking(tuple(species), trails, length, follow-1 if follow else None)
        current = st.session_state.get(key, old)
        tracked = set(current.trails)
        if current.follow is not None:
            tracked.add(current.follow)
        if any(i in hidden or all((i, shift) in instances for shift in topology.periodic_display.replica_translations)
               for i in tracked):
            st.warning(t("motion.hidden"))


def keyframe_archive(active, indices, dt):
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for index in indices:
            frame = active.at_frame(index)
            archive.writestr(f"meia_{index+1:06}.extxyz", export_frame(frame, "extxyz", dt))
    return stream.getvalue()


def _keyframes(active, dt, i18n):
    t = i18n.text
    with st.expander(t("analysis.batch")):
        st.caption(t("analysis.batch_help"))
        expr = st.text_input(t("analysis.list"), placeholder="1, 5-10, 12", key="batch_" + active.view_id)
        if st.button(t("analysis.pack")):
            try:
                indices = parse_atom_index_expression(expr.replace("，", ","), len(active.trajectory.frames))
            except ValueError:
                st.error(t("analysis.frame_error"))
                return
            try:
                if not indices or len(indices)*len(active.atoms) > 2_000_000:
                    st.warning(t("analysis.batch_size"))
                    return
                data = keyframe_archive(active, indices, dt)
            except Exception as exc:
                st.error(t("md.error", detail=str(exc)))
                return
            st.download_button(t("analysis.zip"), data, "meia_frames.zip", "application/zip")


def _curves(curves, mode, t):
    x_label, y_label = (t("analysis."+key) for key in (curves[0].x_label, curves[0].y_label))
    chart = go.Figure()
    data = {x_label: curves[0].x}
    for curve in curves:
        name = curve.name if curve.name != "*" else t("analysis.all")
        chart.add_scatter(x=curve.x, y=curve.y, name=name,
                          mode="lines+markers" if len(curve.x) < 80 else "lines")
        data[f"{name} · {y_label}"] = curve.y
    chart.update_layout(xaxis_title=x_label, yaxis_title=y_label, height=360, hovermode="x unified",
                        margin=dict(t=20, b=40), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(chart, use_container_width=True)
    st.download_button(t("analysis.csv"), pd.DataFrame(data).to_csv(index=False).encode("utf-8-sig"),
                       f"meia_{mode}.csv", "text/csv")


@st.fragment
def analysis_panel(active, i18n):
    t = i18n.text
    source = active.trajectory
    dt = st.session_state.get("meia_dt_" + active.view_id, 0.)
    if source:
        _keyframes(active, dt, i18n)
    with st.expander(t("analysis.title")):
        options = (["distance", "angle"] if source else []) + ["rdf", "density"]
        mode = st.selectbox(t("analysis.mode"), options, format_func=lambda s: t("analysis."+s))
        atoms = active.atoms
        elements = sorted(set(atoms.get_chemical_symbols()))
        st.caption(t("analysis.help"))
        key = (active.view_id, active.cell_options.token, dt, mode)
        with st.form("meia_analysis_" + active.view_id + mode):
            start = end = stride = 1
            if source:
                n = len(source.frames)
                c1, c2, c3 = st.columns(3)
                start = c1.number_input(t("analysis.start"), 1, n, 1)
                end = c2.number_input(t("analysis.end"), 1, n, min(100, n))
                stride = c3.number_input(t("analysis.stride"), 1, n, 1)
            if mode in ("distance", "angle"):
                groups = st.text_input(t("analysis."+mode+"_ids"), "1 2 3" if mode == "angle" else "1 2")
                mic = st.checkbox(t("analysis.mic"), value=bool(atoms.pbc.any()), disabled=not atoms.pbc.any())
            else:
                if mode == "rdf":
                    c1, c2 = st.columns(2)
                    left = c1.selectbox(t("analysis.left"), elements)
                    right = c2.selectbox(t("analysis.right"), elements, index=min(1, len(elements)-1))
                    try:
                        limit = radial_limit(atoms)
                    except ValueError:
                        # The calculation reports invalid periodic vectors on submission.
                        limit = None
                    default = max(.001, min(5., math.floor((limit or 5.)*1000)/1000))
                    radius = st.number_input(t("analysis.rmax"), min_value=.001, value=default, format="%.3f")
                    volume = None
                    if atoms.cell.rank < 3:
                        volume = st.number_input(t("analysis.volume"), min_value=0., value=0.)
                    if not atoms.pbc.all():
                        st.caption(t("analysis.boundaries"))
                else:
                    selected = st.multiselect(t("analysis.elements"), elements)
                    labels = "abc" if atoms.cell.rank == 3 else "xyz"
                    axis = st.selectbox(t("analysis.axis"), range(3), index=2, format_func=labels.__getitem__)
                    st.caption(t("analysis.slab" if atoms.cell.rank == 3 else "analysis.line"))
                bins = st.number_input(t("analysis.bins"), 1, 4096, 100)
            submit = st.form_submit_button(t("analysis.compute"))
        if submit:
            st.session_state.pop("meia_curve", None)
            if end < start:
                st.error(t("analysis.range"))
                return
            indices = range(start-1, end, stride)
            bar = st.progress(0.)
            try:
                if mode == "rdf":
                    result = rdf(active, indices, left, right, radius, bins, volume, bar.progress)
                elif mode == "density":
                    result = density(active, indices, selected, axis, bins, bar.progress)
                else:
                    ids = atom_groups(groups, 3 if mode == "angle" else 2, len(atoms))
                    result = geometry_series(active, indices, ids, mic, dt, bar.progress)
                st.session_state.meia_curve = key, result, (start, end, stride)
            except Exception as exc:
                st.error(i18n.error_text(exc, "md.error"))
            finally:
                bar.empty()
        latest = st.session_state.get("meia_curve")
        if latest and latest[0] == key:
            _, curves, (first, last, step) = latest
            st.caption(t("analysis.result", count=curves[0].frames, start=first, end=last, stride=step))
            _curves(curves, mode, t)
