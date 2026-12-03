"""Streamlit controls for structure-specific surface selection and validation."""

import re
from dataclasses import replace

import streamlit as st

from .i18n import LocalizedError
from .interface_surface import SurfaceSettings, build_surface

_PREFIX = "meia_surface_"


def parse_indices(text, count):
    """Parse one-based file numbers, returning canonical zero-based indices."""
    result = set()
    for item in re.split(r"[\s,，;；、]+", text.strip()):
        match = re.fullmatch(r"(\d+)(?:[-–](\d+))?", item)
        if match is None:
            raise LocalizedError("Invalid atom list", message_key="surface.ids_invalid")
        start = int(match[1])
        end = int(match[2] or start)
        if not 1 <= start <= end <= count:
            raise LocalizedError("Invalid atom range", message_key="surface.ids_invalid")
        result.update(range(start-1, end))
    return tuple(sorted(result))


def session_surface(active, settings):
    if not (settings.enabled or settings.mark):
        return None
    # A single entry per session. Camera, appearance and 3D selection do not alter geometry.
    key = (active.structure_id, replace(settings, enabled=True, mark=False, opacity=1.0))
    cached = st.session_state.get("meia_cached_surface")
    if cached is None or cached[0] != key:
        cached = (key, build_surface(active.atoms, settings))
        st.session_state["meia_cached_surface"] = cached
    return cached[1]


def render_surface_controls(active, state, i18n):
    current = state.surface
    t = i18n.text
    with st.expander(t("surface.title")):
        st.caption(t("surface.scope"))
        enabled = st.checkbox(t("surface.show"), current.enabled, key=_PREFIX+"show")
        modes = ("density", "fit")
        mode = st.selectbox(t("surface.mode"), modes, index=modes.index(current.mode),
                            format_func=lambda v: t("surface."+v), key=_PREFIX+"mode")
        groups = ("water", "outer", "custom")
        default = current.group if current.mode == mode else ("outer" if mode == "fit" else "water")
        group = st.selectbox(t("surface.group"), groups, index=groups.index(default),
                             format_func=lambda v: t("surface."+v), key=_PREFIX+"group_"+mode)
        text = ""
        if group == "custom":
            selected = state.atom_selection.selected_atom_indices
            chosen = st.button(t("surface.copy", count=len(selected)), disabled=not selected,
                               key="meia_action_surface_copy")
            if chosen:
                st.session_state[_PREFIX+"ids"] = ", ".join(str(i+1) for i in selected)
        if group == "outer":
            st.caption(t("surface.outer_help"))
        if mode == "density" or group == "outer":
            left, right = st.columns(2)
            for column, label, width in ((left, "smooth", 3.0), (right, "reference", 2.4)):
                if column.button(t("surface."+label), key="meia_action_surface_"+label):
                    st.session_state[_PREFIX+"sigma"] = width
                    st.session_state[_PREFIX+"threshold"] = 0.016
                    st.session_state[_PREFIX+"offset"] = 0.0
        with st.form(_PREFIX+"form"):
            if group == "custom":
                text = st.text_input(t("surface.ids"), value=", ".join(str(i+1) for i in current.indices),
                                     key=_PREFIX+"ids")
            sigma, threshold, offset, length = current.sigma, current.threshold, current.offset, current.length
            if mode == "density" or group == "outer":
                sigma = st.number_input(t("surface.sigma"), 1., 5., sigma, .1, key=_PREFIX+"sigma")
                threshold = st.number_input(t("surface.threshold"), .001, .08, threshold, .001,
                                            format="%.3f", key=_PREFIX+"threshold")
            if mode == "density":
                offset = st.number_input(t("surface.offset"), -6., 6., offset, .1, key=_PREFIX+"offset")
            else:
                length = st.number_input(t("surface.length"), .5, 8., length, .1, key=_PREFIX+"length")
            opacity = st.slider(t("surface.opacity"), .05, 1., current.opacity, .01, key=_PREFIX+"opacity")
            details = ("editable", "fine", "original")
            detail = st.selectbox(t("surface.svg_detail"), details, index=details.index(current.svg_detail),
                                  format_func=lambda value: t("surface.svg_" + value),
                                  help=t("surface.svg_help"), key=_PREFIX+"svg_detail")
            mark = st.checkbox(t("surface.mark"), current.mark if mode == current.mode else mode == "fit",
                               key=_PREFIX+"mark_"+mode)
            submitted = st.form_submit_button(t("surface.apply"))
        if submitted:
            try:
                indices = parse_indices(text, len(active.atoms)) if group == "custom" and text.strip() else ()
                settings = SurfaceSettings(enabled=enabled, mode=mode, group=group, indices=indices,
                                           sigma=sigma, threshold=threshold, offset=offset,
                                           length=length, opacity=opacity, mark=mark, svg_detail=detail)
                session_surface(active, settings)
                return replace(state, surface=settings)
            except (TypeError, ValueError) as exc:
                st.error(i18n.error_text(exc, "surface.failed"))
    return state
