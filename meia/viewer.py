"""Build the shared atom and bond scene for the WebGL viewer."""

from __future__ import annotations

import numbers
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import to_rgb

from .depth_fade import ATOM_RANGE, FULL_DEPTH_ANGSTROM, SURFACE_RANGE, scene_bounds
from .interface_surface import interface_views
from .style import apply_color_strength
from .measurements import measurement_cell
from .geometry import clip_bond_to_spheres
from .components.atom_viewer import render_atom_viewer as atom_viewer
from .hydrogen_bonds import HYDROGEN_BOND_3D_WIDTH, HYDROGEN_BOND_COLOR
from .view_state import CameraState

if TYPE_CHECKING:
    from .state import RenderContext


ATOM_3D_OPACITY = 0.95
ATOM_3D_OUTLINE_WIDTH = 1.0
ATOM_3D_OUTLINE_COLOR = "#000000"
BOND_3D_OUTLINE_WIDTH = 0.5
BOND_3D_OUTLINE_DARKEN = 0.55
BOND_3D_OUTLINE_OPACITY = 0.72

_FIGURE_MESSAGE_KEYS = frozenset(
    {
        "atoms",
        "atom_hover",
        "current_selection",
        "batch_selection",
        "bond_outline",
        "bonds",
        "hydrogen_bonds",
        "unit_cell",
        "surface",
        "surface_atoms",
    }
)


def _validate_figure_messages(messages: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(messages, Mapping):
        raise TypeError("figure_messages must be a string mapping")
    missing = sorted(_FIGURE_MESSAGE_KEYS - set(messages))
    if missing:
        raise ValueError(f"missing 3D figure messages: {missing}")
    invalid = sorted(
        key
        for key in _FIGURE_MESSAGE_KEYS
        if not isinstance(messages[key], str) or not messages[key]
    )
    if invalid:
        raise ValueError(f"invalid 3D figure messages: {invalid}")
    return {key: messages[key] for key in _FIGURE_MESSAGE_KEYS}


def _soft_bond_outline_color(color: str) -> str:
    """为 3D 半键生成同元素深色半透明轮廓，降低共线覆盖的突兀感。"""
    red, green, blue = (
        round(channel * 255 * BOND_3D_OUTLINE_DARKEN)
        for channel in to_rgb(color)
    )
    return (
        f"rgba({red},{green},{blue},{BOND_3D_OUTLINE_OPACITY:.2f})"
    )


def _empty_segments() -> dict[str, list]:
    return {"x": [], "y": [], "z": [], "customdata": []}


def _append_segment(coordinates, start, end, identity) -> None:
    """向同一颜色的折线追加一段键；``None`` 把它与前一段隔开。"""
    coordinates["x"].extend((float(start[0]), float(end[0]), None))
    coordinates["y"].extend((float(start[1]), float(end[1]), None))
    coordinates["z"].extend((float(start[2]), float(end[2]), None))
    coordinates["customdata"].extend((identity, identity, None))


def _normalized_selection(atoms, selected_atom_indices) -> tuple[int, ...]:
    """校验并规范化要高亮的源原子下标；接受 numpy 整数，拒绝布尔与其他类型。"""
    if selected_atom_indices is None:
        return ()
    indices = tuple(sorted(set(selected_atom_indices)))
    if any(
        isinstance(index, bool) or not isinstance(index, numbers.Integral)
        for index in indices
    ):
        raise ValueError("selected_atom_indices must contain integers")
    indices = tuple(int(index) for index in indices)
    if any(not 0 <= index < len(atoms) for index in indices):
        raise ValueError("selected_atom_indices contains an out-of-range index")
    return indices


def unit_cell_lines(cell):
    """Shared unit-cell edges for still and moving WebGL scenes."""
    vertices = np.array([
        [0, 0, 0],
        cell[0],
        cell[1],
        cell[0] + cell[1],
        cell[2],
        cell[0] + cell[2],
        cell[1] + cell[2],
        cell[0] + cell[1] + cell[2],
    ])
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    return [[vertices[i].tolist(), vertices[j].tolist(), "#848990", None] for i, j in edges]


def create_3d_figure(
    atoms: Any,
    render_context: RenderContext,
    *,
    camera: CameraState | None = None,
    uirevision: str | None = None,
    selected_atom_indices: Sequence[int] | None = None,
    figure_messages: Mapping[str, str],
    webgl_only: bool = False,
) -> go.Figure | dict:
    """创建带稳定已应用相机的 Plotly 3D 原子构型图。

    webgl_only 供轨迹模式使用，共用实例和裁剪，略过 Plotly 图对象。

    原子副本、键实例、氢键、隐藏原子与渲染参数全部来自 ``render_context``。
    """
    figure_text = _validate_figure_messages(figure_messages)
    bond_settings = render_context.bond_settings
    draw_bonds = bond_settings.draw_bonds
    config = replace(
        render_context.config,
        bond_width_ratio=bond_settings.style.width_ratio,
    )
    source_symbols = atoms.get_chemical_symbols()
    # 2D/3D、普通键和氢键裁剪共用同一组最终显示半径。
    source_radii = config.get_atom_radii(source_symbols)
    if not webgl_only:
        source_colors = config.get_atom_colors(source_symbols)
    source_strengths = config.get_atom_color_strengths(len(atoms))
    periodic_display = render_context.periodic_display
    hydrogen_bonds = render_context.hydrogen_bonds
    hidden_atom_indices = frozenset(render_context.hidden_atom_indices)

    visible_instances = tuple(
        instance
        for instance in periodic_display.atom_instances
        if instance.source_atom_index not in hidden_atom_indices
    )
    source_atom_indices = [
        int(instance.source_atom_index) for instance in visible_instances
    ]
    positions = (
        np.vstack([instance.position for instance in visible_instances])
        if visible_instances
        else np.empty((0, 3), dtype=float)
    )
    symbols = [source_symbols[index] for index in source_atom_indices]
    radii = source_radii[source_atom_indices]
    if not webgl_only:
        source_outline_colors = [
            apply_color_strength(ATOM_3D_OUTLINE_COLOR, strength)
            for strength in source_strengths
        ]
        outline_colors = [
            source_outline_colors[index] for index in source_atom_indices
        ]
        customdata = [
            [
                int(instance.source_atom_index),
                source_symbols[instance.source_atom_index],
                [int(value) for value in instance.replica_translation],
                [int(value) for value in instance.image_shift],
            ]
            for instance in visible_instances
        ]

        highlighted = _normalized_selection(atoms, selected_atom_indices)

    # Keep the trace API for Python clients. The browser consumes a compact,
    # unshaded instance description, never the pre-whitened 2D trace colors.
    row = {(a.source_atom_index, a.replica_translation): i for i, a in enumerate(visible_instances)}
    legend = config.element_legend(symbols, three_d=True)
    palette = {e["symbol"]: e["color"] for e in legend}
    overrides = config.get_atom_color_overrides(len(atoms))
    surface = render_context.surface
    bounds_origin, bounds_span = scene_bounds(
        positions, radii, atoms.cell.array, config.show_unit_cell,
        surface.vertices if surface is not None and render_context.surface_settings.enabled else None,
    )
    view_reasons = {}
    targets = interface_views(atoms, render_context, reasons=view_reasons)
    webgl = dict(
        symbols=symbols, measurementCell=measurement_cell(atoms),
        imageShifts=[list(i.image_shift) for i in visible_instances]
                    if any(any(i.image_shift) for i in visible_instances) else None,
        bounds=dict(origin=bounds_origin.tolist(), span=bounds_span.tolist()),
        atomRange=ATOM_RANGE, surfaceRange=SURFACE_RANGE, fullDepth=FULL_DEPTH_ANGSTROM,
        radii=radii.tolist(), strengths=source_strengths[source_atom_indices].tolist(),
        colors=[overrides.get(i, palette[source_symbols[i]]) for i in source_atom_indices],
        protected=[config.protects_color(i, source_strengths[i]) for i in source_atom_indices],
        bonds=[], lines=[], marks=[], legend=legend if config.show_legend else [],
        bondRadius=float(radii.mean() * config.bond_width_ratio / 2) if len(radii) else 0.,
        brightness=config.brightness_3d, fade=config.depth_fade, transparent=config.transparent,
        views=targets, viewReasons=view_reasons,
        viewport=asdict(config.viewport) if config.viewport else None,
    )
    if config.selected_replicas:
        webgl["selectedReplicas"] = [[i, *shift] for i, shift in config.selected_replicas]
    if not webgl_only and any(any(a.replica_translation) for a in visible_instances):
        webgl["selectionReplicas"] = [list(a.replica_translation) for a in visible_instances]
    if webgl_only:
        webgl.update(points=positions.tolist(), source=source_atom_indices)
    else:
        colors = [source_colors[index] for index in source_atom_indices]
        fig = go.Figure()
        atom_marker_sizes = radii * 15
        fig.add_trace(go.Scatter3d(
            x=positions[:, 0],
            y=positions[:, 1],
            z=positions[:, 2],
            mode="markers",
            marker=dict(
                size=atom_marker_sizes,
                color=colors,
                opacity=ATOM_3D_OPACITY,
                line=dict(
                    color=outline_colors,
                    width=ATOM_3D_OUTLINE_WIDTH,
                ),
            ),
            text=[
                figure_text["atom_hover"].format(
                    symbol=symbol,
                    index=source_index + 1,
                    image_shift=",".join(
                        str(value) for value in instance.image_shift
                    ),
                )
                for symbol, source_index, instance in zip(
                    symbols,
                    source_atom_indices,
                    visible_instances,
                )
            ],
            customdata=customdata,
            meta={
                "meia_role": "atoms",
                "meia_base_marker_sizes": atom_marker_sizes.tolist(),
                "meia_source_atom_indices": source_atom_indices,
            },
            hoverinfo="text",
            name=figure_text["atoms"],
        ))

        if selected_atom_indices is not None:
            selected_set = config.selection_keys(highlighted)
            selected_instance_rows = [r for key, r in row.items() if key in selected_set]
            selection_positions = (
                positions[selected_instance_rows]
                if selected_instance_rows
                else np.empty((0, 3), dtype=float)
            )
            selection_sizes = [
                float(atom_marker_sizes[index]) for index in selected_instance_rows
            ]
            selection_source_indices = [
                source_atom_indices[index] for index in selected_instance_rows
            ]
            fig.add_trace(go.Scatter3d(
                x=selection_positions[:, 0],
                y=selection_positions[:, 1],
                z=selection_positions[:, 2],
                mode="markers",
                marker=dict(
                    size=selection_sizes,
                    color=["rgba(255,213,79,0.55)"] * len(selection_sizes),
                    line=dict(color="#F9A825", width=2),
                ),
                customdata=[customdata[index] for index in selected_instance_rows],
                meta={
                    "meia_role": "selection",
                    "meia_base_marker_sizes": selection_sizes,
                    "meia_source_atom_indices": selection_source_indices,
                },
                hoverinfo="skip",
                name=(
                    figure_text["batch_selection"]
                    if len(highlighted) > 1
                    else figure_text["current_selection"]
                ),
                showlegend=False,
            ))

    bond_instances = (
        tuple(
            instance
            for instance in periodic_display.bond_instances
            if instance.source_bond.visible
            and instance.source_bond.i not in hidden_atom_indices
            and instance.source_bond.j not in hidden_atom_indices
        )
        if draw_bonds
        else ()
    )
    if bond_instances:
        segments_by_color: dict[str, dict[str, list]] = {}

        for bond_instance in bond_instances:
            bond = bond_instance.source_bond
            atom_i = periodic_display.atom_by_key[bond_instance.atom_i_key]
            atom_j = periodic_display.atom_by_key[bond_instance.atom_j_key]
            segment = clip_bond_to_spheres(
                atom_i.position,
                atom_j.position,
                source_radii[bond.i],
                source_radii[bond.j],
            )
            if segment is None:
                continue
            webgl["bonds"].append([row[bond_instance.atom_i_key], row[bond_instance.atom_j_key],
                                   segment.midpoint.tolist()])
            if webgl_only:
                continue
            identity = [
                bond_instance.bond_instance_id,
                int(bond.i),
                int(bond.j),
                [int(value) for value in atom_i.image_shift],
                [int(value) for value in atom_j.image_shift],
            ]
            # 每根键拆成两段同元素颜色的半键，在球面裁剪后的中点相接。
            for color, start, end in (
                (source_colors[bond.i], segment.start, segment.midpoint),
                (source_colors[bond.j], segment.midpoint, segment.end),
            ):
                _append_segment(
                    segments_by_color.setdefault(color, _empty_segments()),
                    start,
                    end,
                    identity,
                )

        fill_width = max(1.0, config.bond_width_ratio * 8.0)
        outline_width = fill_width + 2.0 * BOND_3D_OUTLINE_WIDTH
        for color, coordinates in segments_by_color.items():
            fig.add_trace(go.Scatter3d(
                x=coordinates["x"],
                y=coordinates["y"],
                z=coordinates["z"],
                mode="lines",
                line=dict(
                    color=_soft_bond_outline_color(color),
                    width=outline_width,
                ),
                name=figure_text["bond_outline"],
                legendgroup="bond-outlines",
                showlegend=False,
                customdata=coordinates["customdata"],
                hoverinfo="skip",
                meta={
                    "meia_role": "bond_outlines",
                    "meia_base_line_width": outline_width,
                },
            ))
        for index, (color, coordinates) in enumerate(segments_by_color.items()):
            fig.add_trace(go.Scatter3d(
                x=coordinates["x"],
                y=coordinates["y"],
                z=coordinates["z"],
                mode="lines",
                line=dict(color=color, width=fill_width),
                name=figure_text["bonds"],
                legendgroup="bonds",
                showlegend=index == 0,
                customdata=coordinates["customdata"],
                hoverinfo="skip",
                meta={
                    "meia_role": "bonds",
                    "meia_base_line_width": fill_width,
                },
            ))

    if hydrogen_bonds:
        hydrogen_by_color: dict[str, dict[str, list]] = {}
        for hydrogen_bond in hydrogen_bonds:
            candidate = hydrogen_bond.candidate
            participants = (
                candidate.donor_oxygen,
                candidate.hydrogen,
                candidate.acceptor_oxygen,
            )
            if not hydrogen_bond.visible or any(
                index in hidden_atom_indices for index in participants
            ):
                continue
            donor_instance = periodic_display.atom_by_key[
                hydrogen_bond.donor_oxygen_key
            ]
            hydrogen_instance = periodic_display.atom_by_key[
                hydrogen_bond.hydrogen_key
            ]
            acceptor_instance = periodic_display.atom_by_key[
                hydrogen_bond.acceptor_oxygen_key
            ]
            segment = clip_bond_to_spheres(
                hydrogen_instance.position,
                acceptor_instance.position,
                source_radii[candidate.hydrogen],
                source_radii[candidate.acceptor_oxygen],
            )
            if segment is None:
                continue
            webgl["lines"].append([
                segment.start.tolist(), segment.end.tolist(), HYDROGEN_BOND_COLOR,
                hydrogen_bond.color_strength,
            ])
            if webgl_only:
                continue
            identity = [
                int(candidate.donor_oxygen),
                int(candidate.hydrogen),
                int(candidate.acceptor_oxygen),
                hydrogen_bond.instance_id,
                [int(value) for value in donor_instance.image_shift],
                [int(value) for value in hydrogen_instance.image_shift],
                [int(value) for value in acceptor_instance.image_shift],
            ]
            _append_segment(
                hydrogen_by_color.setdefault(
                    hydrogen_bond.color, _empty_segments(),
                ),
                segment.start,
                segment.end,
                identity,
            )
        for index, (color, coordinates) in enumerate(hydrogen_by_color.items()):
            fig.add_trace(go.Scatter3d(
                x=coordinates["x"],
                y=coordinates["y"],
                z=coordinates["z"],
                mode="lines",
                line=dict(
                    color=color,
                    width=HYDROGEN_BOND_3D_WIDTH,
                    dash="dash",
                ),
                customdata=coordinates["customdata"],
                meta={
                    "meia_role": "hydrogen_bonds",
                    "meia_base_line_width": HYDROGEN_BOND_3D_WIDTH,
                },
                name=figure_text["hydrogen_bonds"],
                legendgroup="hydrogen-bonds",
                showlegend=index == 0,
                hoverinfo="skip",
            ))

    cell = atoms.get_cell()
    if config.show_unit_cell > 0 and cell is not None and (cell != 0).any():
        lines = unit_cell_lines(cell)
        webgl["lines"].extend(lines)
        if not webgl_only:
            cell_x, cell_y, cell_z = [], [], []
            for start, end, _, _ in lines:
                for axis, values in enumerate((cell_x, cell_y, cell_z)):
                    values.extend([start[axis], end[axis], None])
            fig.add_trace(go.Scatter3d(
                x=cell_x,
                y=cell_y,
                z=cell_z,
                mode="lines",
                line=dict(color="gray", width=2, dash="dash"),
                name=figure_text["unit_cell"],
                hoverinfo="skip",
            ))

    if surface is not None:
        settings = render_context.surface_settings
        if settings.enabled and len(surface.faces) and webgl_only:
            webgl["surface"] = dict(vertices=surface.vertices.tolist(), faces=surface.faces.tolist(),
                                    opacity=settings.opacity)
        elif settings.enabled and len(surface.faces):
            fig.add_trace(go.Mesh3d(
                x=surface.vertices[:, 0], y=surface.vertices[:, 1], z=surface.vertices[:, 2],
                i=surface.faces[:, 0], j=surface.faces[:, 1], k=surface.faces[:, 2],
                facecolor=np.round(surface.colors * 255).astype(int),
                opacity=settings.opacity, lighting=dict(ambient=1, diffuse=0, specular=0),
                name=figure_text["surface"], hoverinfo="skip", showlegend=False,
            ))
        if settings.mark:
            members = set(surface.indices)
            mask = np.asarray([i in members for i in source_atom_indices], dtype=bool)
            webgl["marks"] = np.flatnonzero(mask).tolist()
            if webgl_only:
                return webgl
            centers = positions[mask]
            fig.add_trace(go.Scatter3d(
                x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="markers",
                marker=dict(symbol="circle-open", size=atom_marker_sizes[mask]*1.2,
                            color="#B26917", line=dict(width=2)),
                hoverinfo="skip", showlegend=False, name=figure_text["surface_atoms"],
            ))
    if webgl_only:
        return webgl
    active_camera = camera or CameraState()
    background = "rgba(0,0,0,0)" if config.transparent else "#FFFFFF"
    fig.update_layout(
        meta={"meia_webgl": webgl},
        scene=dict(
            aspectmode="data",
            camera=active_camera.to_plotly_dict(),
            uirevision=uirevision,
            bgcolor=background,
        ),
        paper_bgcolor=background,
        plot_bgcolor=background,
        margin=dict(l=0, r=0, t=0, b=0),
        height=450,
        showlegend=True,
        legend=dict(x=0, y=1),
    )
    return fig
