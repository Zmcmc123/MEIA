"""Import helpers, shared cell settings, and single-frame extraction."""
from __future__ import annotations

from io import StringIO
import os
from pathlib import Path
import tempfile

import streamlit as st
from ase.data import chemical_symbols
from ase.io import write

from ..io import _lammps_reader_options, read_structure
from ..workspace import ActiveWorkspace
from . import picker
from .mapping import local_mappings
from .readers import CellOptions, FORMATS, Trajectory, cp2k_input_cell, manual_cell, read_cells, valid_cell


def local_source(i18n):
    # Only expose explicitly configured files. A browser never supplies a server path.
    root = os.getenv("MEIA_TRAJECTORY_DIR")
    if not root:
        return None
    root = Path(root).resolve()
    paths = {p.name: p for p in root.iterdir() if p.suffix.lower() in FORMATS
             and p.is_file() and not p.is_symlink() and not p.name.startswith(".")}
    choice = st.selectbox(i18n.text("md.local"), ["", *sorted(paths)], key="meia_md_local")
    return paths.get(choice)


def _read_auxiliary(file, reader):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / Path(file.name).name
        path.write_bytes(file.getvalue())
        return reader(path)


def _map_elements(source, t):
    st.info(t("md.map_help"))
    st.caption(" · ".join(f"{key} × {count}" for key, count in source.types.items()))
    data = st.file_uploader(t("md.data"), type=["data", "lmp"], key="md_data_" + source.token)
    default = ""
    types = tuple(source.types)
    saved = st.session_state.setdefault("meia_md_defaults", {})
    if data:
        try:
            numbers = _read_auxiliary(data, _lammps_reader_options)["Z_of_type"]
            default = " ".join(chemical_symbols[numbers[i]] for i in source.types)
        except (KeyError, IndexError, ValueError):
            st.warning(t("md.no_mapping"))
    else:
        suggestions = local_mappings(source) if isinstance(source.source, Path) and picker.local_desktop() else {}
        if len(suggestions) == 1:
            elements, name = next(iter(suggestions.items()))
            default = " ".join(elements)
            st.caption(t("md.map_input", file=name))
        elif suggestions:
            st.warning(t("md.map_conflict"))
        elif types in saved:
            default = " ".join(saved[types])
            st.caption(t("md.map_default"))
    with st.form("md_map_" + source.token):
        label = t("md.elements", types=", ".join(str(i) for i in source.types))
        symbols = st.text_input(label, value=default, placeholder="Ca Si O H C")
        remember = st.checkbox(t("md.map_remember"), value=types in saved)
        if st.form_submit_button(t("md.map")):
            source.set_elements(symbols.replace(",", " ").split())
            if remember:
                saved[types] = tuple(source.mapping.values())
            else:
                saved.pop(types, None)
    return bool(source.mapping)


def indexed_upload(file, digest, i18n):
    """Return (ready, workspace). None workspace delegates to the static ASE reader."""
    if file is None or Path(file.name).suffix.lower() not in FORMATS:
        st.session_state.pop("meia_md_index", None)
        return True, None
    key = file.name, digest
    stored = st.session_state.get("meia_md_index")
    if stored is None or stored[0] != key or not isinstance(stored[1], Trajectory):
        source = Trajectory(file.name, file if isinstance(file, Path) else file.getvalue())
        if stored is not None and stored[0] == key and source.sha256 == stored[1].sha256:
            # A code reload invalidated the reader class, not the indexed file.
            if stored[1].mapping:
                source.set_elements([stored[1].mapping[t] for t in source.types])
            source.token = stored[1].token
        stored = st.session_state["meia_md_index"] = key, source
    else:
        source = stored[1]
    # A single XYZ/PDB structure should also reopen from its embedded coordinates
    # when it was chosen in the desktop dialog.
    if (len(source.frames) == 1 and not source.truncated and source.kind != "dump"
            and Path(file.name).suffix.lower() != ".extxyz"):
        return True, None
    if source.types and not source.mapping and not _map_elements(source, i18n.text):
        return False, None
    if source.kind == "dump":
        st.caption(i18n.text("md.units"))
        if source.mapping:
            st.caption(" · ".join(f"{k} → {v}" for k, v in source.mapping.items()))
    # Streamlit retains the tuple across module reloads. An old workspace
    # would otherwise be rejected as a new import on every form submission.
    if len(stored) < 3 or not isinstance(stored[2], ActiveWorkspace):
        workspace = ActiveWorkspace(source.raw(0), source.name, "upload", trajectory=source)
        st.session_state["meia_md_index"] = key, source, workspace
    else:
        workspace = stored[2]
    return True, workspace


def cell_controls(active, i18n, change_frame):
    t = i18n.text
    opts = active.cell_options
    md = active.trajectory
    prefix = "meia_basis_" + (md.token if md else active.view_id)
    modes = ["original", "manual", "file"]
    if md and md.kind == "xyz":
        modes.append("series")
    lengths = active.atoms.cell.lengths()
    st.caption(t("md.lengths", lengths=" / ".join(f"{v:.4g}" for v in lengths))
               if lengths.any() else t("md.no_cell"))
    if opts.cells is not None:
        st.caption(t("md.series_active"))
    elif opts.fixed is not None:
        st.caption(t("md.fixed_active"))
    missing = md and active.atoms.cell.rank == 0
    selector = st.radio if md else st.selectbox
    mode = selector(t("md.cell_source"), modes, format_func=lambda m: t("md." + m),
                    index=modes.index("series" if "series" in modes else "manual") if missing else 0,
                    key=prefix + "_mode")
    file = None
    if mode in ("file", "series"):
        file = st.file_uploader(t("md." + mode), type=["cell"] if mode == "series" else None,
                                key=prefix + "_" + mode)
    with st.form(prefix + "_form"):
        if mode == "manual":
            default = "\n".join(" ".join(f"{x:.12g}" for x in row) for row in active.atoms.cell)
            matrix = st.text_area(t("md.matrix"), default if lengths.any() else "",
                                  placeholder="10 12 15", key=prefix + "_manual")
        st.caption(t("md.pbc"))
        pbc = tuple(c.checkbox(axis, value=bool(active.atoms.pbc[i]) if mode == "original" else True,
                               key=prefix + mode + axis)
                    for i, (c, axis) in enumerate(zip(st.columns(3), "abc")))
        submit = st.form_submit_button(t("md.use_cell"))
        restore = st.form_submit_button(t("md.restore_cell"))
    if not (submit or restore):
        return
    try:
        fixed = cells = None
        if not restore:
            if mode == "manual":
                fixed = tuple(manual_cell(matrix).ravel())
            if mode in ("file", "series") and not file:
                raise ValueError(t("md.missing"))
            if mode == "file":
                basis = (cp2k_input_cell(file.getvalue()) if file.name.lower().endswith(".inp")
                         else valid_cell(_read_auxiliary(file, read_structure).cell))
                fixed = tuple(basis.ravel())
            if mode == "series":
                cells = read_cells(file.getvalue(), md.frames)
        candidate = active.at_frame(active.frame, CellOptions() if restore else CellOptions(fixed, cells, pbc))
        change_frame(candidate)
    except Exception as exc:
        st.error(t("md.error", detail=str(exc)))
        return
    st.rerun()


def export_frame(active, fmt, timestep=0.):
    atoms = active.atoms.copy()
    record = active.trajectory.frames[active.frame]
    atoms.info["frame"] = active.frame + 1
    if record.step is not None:
        atoms.info["step"] = record.step
    if record.time is not None:
        atoms.info["time"] = record.time
    elif timestep and record.step is not None:
        atoms.info["time"] = timestep * record.step
    if record.energy is not None:
        atoms.info["E"] = record.energy
    stream = StringIO()
    if fmt == "vasp":
        write(stream, atoms, format="vasp", direct=True, vasp5=True, sort=True)
    elif fmt == "xyz":
        write(stream, atoms, format="xyz", comment=active.frame_name)
    else:
        write(stream, atoms, format="extxyz", write_results=False)
    return stream.getvalue().encode()


def extraction_controls(active, i18n):
    t = i18n.text
    with st.expander(t("md.extract", frame=active.frame + 1)):
        st.caption(t("md.export_hint"))
        choices = ["extxyz", "xyz"]
        if active.atoms.cell.rank == 3:
            choices.append("vasp")
        fmt = st.selectbox(t("md.format"), choices, format_func=lambda v: "POSCAR" if v == "vasp" else v.upper(),
                           key="meia_md_format")
        if fmt != "extxyz":
            st.caption(t("md.lossy"))
        try:
            data = export_frame(active, fmt, st.session_state.get("meia_dt_" + active.view_id, 0.))
        except Exception as exc:
            st.error(t("md.error", detail=str(exc)))
            return
        st.download_button(t("md.download"), data=data, mime="text/plain",
                           file_name=active.frame_name.rsplit(".", 1)[0] + "." + fmt)
