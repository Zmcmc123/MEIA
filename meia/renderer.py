"""
渲染管线模块。

Z-order 策略（v8）：

  原子 zorder = depth × 100000 + 4
  整键 zorder = midpoint_depth × 100000

  乘数 100000 确保 depth 差异（0~10）产生的 zorder 差距（0~1000000）
  远大于 sub_order 范围（1~4），保证不同 depth 的元素严格按深度排序。
  整键的六个对象使用相同 zorder，并按插入顺序决定组内绘制次序。

  每根键先在三维空间裁剪到两个显示球的球面交点，并以裁剪后键段
  中点深度作为整根键的全局深度。键的六个可见对象共享该深度，
  再由组内插入顺序保证椭圆帽始终位于矩形下方。

  键内部：椭圆(有描边) → 矩形(无描边) → 平行线(纯描边路径)
  椭圆在矩形下层 → 内侧被遮挡 → 只露外侧弧线
  平行线为纯描边线条，无填充，线宽略细于原子轮廓。

``render_2d`` 是 2D 渲染的唯一入口，只消费已解析的 ``render_context``；
化学键、周期显示与氢键一律由 ``meia.state.resolve_render_context`` 解析。
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, List, Optional, Sequence
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Polygon, Ellipse
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, Bbox

from ase import Atoms

from .depth_fade import SURFACE_RANGE

from .projection import ProjectionResult, project_periodic_display
from .geometry import BondGeometry, compute_bond_geometries
from .state import RenderConfig
from .hydrogen_bonds import HYDROGEN_BOND_2D_WIDTH, HydrogenBondGeometry, compute_hydrogen_bond_geometries

if TYPE_CHECKING:
    from .state import RenderContext

_DEPTH_SCALE = 100000

# ── 晶轴方向指示（与 3D 叠加层共用同一套定义）──────────────────────
# 方向：d = v @ R（与原子坐标同一旋转），屏幕方向取 (d_x, d_y) 归一化，
# x 向右、y 向上；三个箭头等长，共用原点；某轴几乎沿视线方向时改画
# “指向观察者”的圆圈点标记。全部尺寸以 pt 计，与 |v| 和缩放无关。
LATTICE_AXES_GID = "meia-lattice-axes"
LATTICE_AXIS_LABELS = ("a", "b", "c")
AXIS_END_ON_RATIO = 0.12
"""投影长度低于旋转后三维长度的该比例时，视为沿视线方向。"""
LATTICE_ARROW_LENGTH_PT = 16.0
LATTICE_RESERVE_PT = 54.0
"""导出时围绕指示原点预留的方形边长；窄带高度 = 边长 + 间隙。"""
LATTICE_EXPORT_GAP_PT = 2.0
"""预留方形与结构内容之间的最小间隙。"""
LATTICE_PREVIEW_MARGIN_PT = 8.0
"""预览画布中指示方形与画布左下角的边距。"""
_LATTICE_LABEL_PT = 8.0
_LATTICE_LABEL_GAP_PT = 2.0
_LATTICE_SHAFT_HALF_WIDTH_PT = 0.45
_LATTICE_HEAD_LENGTH_PT = 4.0
_LATTICE_HEAD_HALF_WIDTH_PT = 1.5
_LATTICE_ORIGIN_RADIUS_PT = 0.9
_LATTICE_END_ON_RADII_PT = (2.6, 1.9, 0.6)  # 圆圈外径、内径、圆点半径
_LATTICE_END_ON_LABEL_DEGREES = (45.0, 135.0, -45.0)  # 退化轴标签的斜向位置


@dataclass(frozen=True)
class LatticeAxesOverlay:
    """挂在 figure 上的晶轴指示记录；坐标单位为英寸，原点在画布左下角。"""

    artist: PathCollection
    content_bbox: Bbox
    """不含指示的结构内容范围（紧凑裁剪的基准）。"""
    export_origin: tuple[float, float]
    """导出布局下的指示原点：结构左下角下方的预留方形中心。"""


def lattice_axis_directions(
    lattice_axes: np.ndarray, rotation_matrix: np.ndarray
) -> list[tuple[float, float] | None]:
    """晶格矢量 a、b、c 在屏幕上的单位方向；几乎沿视线方向的轴返回 ``None``。"""
    rotated = np.asarray(lattice_axes, dtype=float) @ np.asarray(
        rotation_matrix, dtype=float
    )
    directions: list[tuple[float, float] | None] = []
    for dx, dy, dz in rotated:
        length_3d = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        length_2d = float(np.hypot(dx, dy))
        if length_3d > 0 and length_2d >= AXIS_END_ON_RATIO * length_3d:
            directions.append((dx / length_2d, dy / length_2d))
        else:
            directions.append(None)
    return directions


def _glyph_path(label: str) -> Path:
    """斜体字母轮廓，以墨迹包围盒中心为原点（pt）。"""
    path = TextPath(
        (0, 0), label, size=_LATTICE_LABEL_PT, prop=FontProperties(style="italic")
    )
    center = path.get_extents().get_points().mean(axis=0)
    return Path(path.vertices - center, path.codes)


def _label_center(
    unit: tuple[float, float], reach: float, glyph: Path
) -> tuple[float, float]:
    """箭头尖端（或标记外缘）之外、沿方向留出间隙的标签中心。"""
    ux, uy = unit
    width, height = glyph.get_extents().size
    support = abs(ux) * width / 2 + abs(uy) * height / 2
    distance = reach + _LATTICE_LABEL_GAP_PT + support
    return ux * distance, uy * distance


def _arrow_path(unit: tuple[float, float]) -> Path:
    """从原点指向 ``unit`` 的等长箭头：细长矩形箭杆 + 三角箭头。"""
    ux, uy = unit
    nx, ny = -uy, ux
    base = (LATTICE_ARROW_LENGTH_PT - _LATTICE_HEAD_LENGTH_PT) * np.array([ux, uy])
    tip = LATTICE_ARROW_LENGTH_PT * np.array([ux, uy])
    normal = np.array([nx, ny])
    shaft = _LATTICE_SHAFT_HALF_WIDTH_PT * normal
    head = _LATTICE_HEAD_HALF_WIDTH_PT * normal
    vertices = np.array(
        [shaft, base + shaft, base - shaft, -shaft, base + head, tip, base - head]
    )
    codes = np.array(
        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY,
         Path.MOVETO, Path.LINETO, Path.CLOSEPOLY]
    )
    return Path(vertices, codes)


def _ring_path(outer: float, inner: float, segments: int = 36) -> Path:
    """nonzero 填充的圆环：外圈逆时针、内圈顺时针。"""
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    unit = np.column_stack([np.cos(angles), np.sin(angles)])
    vertices = np.vstack(
        [outer * unit, [0.0, 0.0], inner * unit[::-1], [0.0, 0.0]]
    )
    codes = np.array(
        [Path.MOVETO]
        + [Path.LINETO] * (segments - 1)
        + [Path.CLOSEPOLY]
        + [Path.MOVETO]
        + [Path.LINETO] * (segments - 1)
        + [Path.CLOSEPOLY]
    )
    return Path(vertices, codes)


def _append_label(
    paths: list[Path], index: int, unit: tuple[float, float], reach: float
) -> None:
    glyph = _glyph_path(LATTICE_AXIS_LABELS[index])
    center = _label_center(unit, reach, glyph)
    paths.append(Path(glyph.vertices + center, glyph.codes))


def lattice_axes_paths(directions: Sequence[tuple[float, float] | None]) -> list[Path]:
    """按屏幕方向生成指示的全部图元（相对原点，pt）：箭头、标记与斜体标签。"""
    paths: list[Path] = []
    end_on = [index for index, unit in enumerate(directions) if unit is None]
    if end_on:
        paths.append(_ring_path(*_LATTICE_END_ON_RADII_PT[:2]))
        paths.append(Path.circle((0, 0), _LATTICE_END_ON_RADII_PT[2]))
    else:
        paths.append(Path.circle((0, 0), _LATTICE_ORIGIN_RADIUS_PT))
    for slot, index in enumerate(end_on):
        angle = np.deg2rad(_LATTICE_END_ON_LABEL_DEGREES[slot % 3])
        _append_label(paths, index, (float(np.cos(angle)), float(np.sin(angle))), _LATTICE_END_ON_RADII_PT[0])
    for index, unit in enumerate(directions):
        if unit is not None:
            paths.append(_arrow_path(unit))
            _append_label(paths, index, unit, LATTICE_ARROW_LENGTH_PT)
    return paths


class _LatticeAxesArtist(PathCollection):
    """Figure 级集合：图元以 pt 相对原点定义，范围供紧凑裁剪纳入预留带。"""

    def get_window_extent(self, renderer=None):
        transform = self.get_transform()
        return Bbox.union([path.get_extents(transform) for path in self.get_paths()])


def _draw_element_legend(fig, entries, has_axes):
    """A single editable legend group next to the lattice triad, outside the plot."""
    if not entries:
        return
    ax = fig.axes[0]
    ax.apply_aspect()
    content = ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted())
    largest = max(item["radius"] for item in entries)
    columns = min(11, len(entries))
    rows = (len(entries) + columns - 1) // columns
    handles = [
        Line2D([], [], linestyle="none", marker="o", markeredgewidth=.45,
               markerfacecolor=e["color"], markeredgecolor="#333942",
               markersize=13 * e["radius"] / largest, label=e["symbol"])
        for e in entries
    ]
    legend = fig.legend(handles=handles, loc="center left", frameon=False, ncol=columns,
                        fontsize=9, columnspacing=1, handletextpad=.4, handlelength=1.5,
                        borderpad=0, borderaxespad=0, labelspacing=.85)
    legend.set_gid("meia-element-legend")
    reserve = LATTICE_RESERVE_PT + 5 if has_axes else 0
    legend_width = legend.get_window_extent().width * 72 / fig.dpi
    # A tall slab can be narrower than the legend. Center the expanded footer.
    extra = max(0, reserve + legend_width - content.width * 72) / 2
    fig._meia_legend = (legend, content, has_axes, rows, extra, ax.get_position(original=True).frozen())
    place_lattice_axes(fig, "export")


def place_lattice_axes(fig: plt.Figure, layout: str) -> None:
    """全景预览沿用左下角布局，特写预览和导出的图例行紧随实际取景框。"""
    overlay: LatticeAxesOverlay | None = getattr(fig, "_meia_lattice_axes", None)
    legend_info = getattr(fig, "_meia_legend", None)
    if not legend_info and overlay is None:
        return
    w, h = fig.get_size_inches() * 72
    margin = LATTICE_PREVIEW_MARGIN_PT
    extra = rows = 0
    viewport_rect = getattr(fig, "_meia_viewport_rect", None)
    if legend_info:
        legend, content, has_axes, rows, extra, original = legend_info
    band = max(18 * rows, LATTICE_RESERVE_PT if overlay is not None else 0)
    if layout == "preview":
        x, y = margin, margin + band / 2
        if viewport_rect is not None:
            # Equal aspect can leave a wide band below a landscape viewport.
            # Center the viewport and its key together, using the actual axes
            # after Matplotlib has fitted the data into the available space.
            ax = fig.axes[0]
            bottom = (margin + band + LATTICE_EXPORT_GAP_PT) / h
            ax.set_position(Bbox.from_extents(
                viewport_rect.x0, bottom, viewport_rect.x1, 1 - margin / h))
            y = ax.get_position().y0 * h - LATTICE_EXPORT_GAP_PT - band / 2
        elif legend_info:
            bottom = max(original.y0, (margin + band + 4) / h)
            if bottom < original.y1:
                fig.axes[0].set_position(Bbox.from_extents(original.x0, bottom, original.x1, original.y1))
        origin = ((margin + LATTICE_RESERVE_PT / 2) / 72, y / 72)
    elif layout == "export":
        if viewport_rect is not None:
            fig.axes[0].set_position(viewport_rect)
        elif legend_info:
            fig.axes[0].set_position(original)
        if legend_info:
            x, y = 72 * content.x0 - extra, 72 * content.y0 - LATTICE_EXPORT_GAP_PT - band / 2
        if overlay is not None:
            origin = (overlay.export_origin[0] - extra / 72, overlay.export_origin[1])
    else:
        raise ValueError(f"unknown lattice-axes layout: {layout!r}")
    if legend_info:
        if has_axes:
            x += LATTICE_RESERVE_PT + 5
        legend.set_bbox_to_anchor((x / w, y / h), transform=fig.transFigure)
    if overlay is None:
        return
    width, height = fig.get_size_inches()
    # 经 fig.transFigure 定位：紧凑裁剪只平移 transFigure，指示因此与结构同步移动。
    overlay.artist.set_transform(
        Affine2D()
        .scale(1.0 / 72.0)
        .translate(*origin)
        .scale(1.0 / width, 1.0 / height)
        + fig.transFigure
    )


def _draw_lattice_axes(
    fig: plt.Figure,
    ax: Axes,
    lattice_axes: np.ndarray,
    rotation_matrix: np.ndarray,
    stroke_color: str,
) -> None:
    """在结构内容左下方预留方形中绘制晶轴指示；一个集合对应 SVG 的一个可编辑分组。"""
    ax.apply_aspect()
    content = ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted())
    half = LATTICE_RESERVE_PT / 72.0 / 2
    gap = LATTICE_EXPORT_GAP_PT / 72.0
    artist = _LatticeAxesArtist(
        lattice_axes_paths(lattice_axis_directions(lattice_axes, rotation_matrix)),
        facecolors=stroke_color,
        edgecolors="none",
        linewidths=0,
    )
    artist.set_gid(LATTICE_AXES_GID)
    artist.set_clip_on(False)
    fig.add_artist(artist)
    fig._meia_lattice_axes = LatticeAxesOverlay(
        artist,
        content,
        export_origin=(content.x0 + half, content.y0 - gap - half),
    )
    place_lattice_axes(fig, "export")


class _ProjectionAxes(Axes):
    def get_default_bbox_extra_artists(self):
        artists = super().get_default_bbox_extra_artists()
        if not self.transData.is_affine or self.get_adjustable() != "box":
            return artists

        # The axes already contribute their rectangle to the tight export crop.
        # A Bézier path lies inside the convex hull of its control points.
        extras = []
        bounds = self.viewLim
        for artist in artists:
            if (
                type(artist) in (Circle, Ellipse, Polygon, PathPatch)
                and artist.get_data_transform() is self.transData
            ):
                points = artist.get_patch_transform().transform(artist.get_path().vertices)
                if bounds.count_contains(points) == len(points):
                    continue
            extras.append(artist)
        return extras


def _add_projected_patch(ax, patch):
    if not isinstance(ax, _ProjectionAxes):
        ax.add_patch(patch)
        return
    # Projection patches use either straight segments or the shared unit-circle
    # path. Its eight cubic segments reach their local x/y extrema at endpoints.
    ax.add_artist(patch)
    path = patch.get_path()
    vertices = path.vertices[:-1:3] if path is Path.unit_circle() else path.vertices
    ax.update_datalim(patch.get_patch_transform().transform(vertices))


def render(
    proj: ProjectionResult,
    bond_geoms: List[BondGeometry],
    config: RenderConfig,
    fig: Optional[plt.Figure] = None,
    ax: Optional[plt.Axes] = None,
    hydrogen_bond_geoms: Sequence[HydrogenBondGeometry] = (),
    surface=None,
    surface_settings=None,
) -> plt.Figure:
    if fig is None or ax is None:
        fig, ax = plt.subplots(
            figsize=(8, 6), dpi=config.dpi, subplot_kw={"axes_class": _ProjectionAxes}
        )

    ax.set_aspect("equal")
    ax.set_axis_off()

    rows = range(proj.natoms)
    if config.viewport is not None:
        # Keep complete editable groups for intersecting objects. Clip only at
        # the viewport edge, without removing an offscreen endpoint needed by a bond.
        def intersects(a, b, pad=0.):
            return (max(a[0], b[0]) >= -pad and min(a[0], b[0]) <= proj.width + pad
                    and max(a[1], b[1]) >= -pad and min(a[1], b[1]) <= proj.height + pad)

        rows = [i for i, p in enumerate(proj.positions_2d) if intersects(p, p, 1.12 * proj.radii_2d[i])]
        bond_geoms = [g for g in bond_geoms if intersects(
            g.pos_a, g.pos_b, max(g.ellipse_a_width, g.ellipse_b_width) / 2)]
        hydrogen_bond_geoms = [g for g in hydrogen_bond_geoms if intersects(g.start, g.end)]
        ax.set_position([.05, .10, .9, .86])
        fig._meia_viewport_rect = ax.get_position(original=True).frozen()

    items = []
    for i in rows:
        z = proj.depths[i] * _DEPTH_SCALE + 4
        items.append((z, "atom", i))
    for k, geom in enumerate(bond_geoms):
        items.append((geom.group_depth * _DEPTH_SCALE, "bond", k))
    for k, geom in enumerate(hydrogen_bond_geoms):
        items.append((geom.group_depth * _DEPTH_SCALE, "hydrogen_bond", k))

    items.sort(key=lambda x: x[0])
    if surface is not None:
        if surface_settings.enabled and len(surface.faces):
            depths = [z for z, _, _ in items]
            layers = _draw_surface(ax, proj, surface, surface_settings.opacity, depths)
            if surface.svg_mesh is not None:
                svg_layers = _draw_surface(ax, proj, surface.svg_mesh, surface_settings.opacity, depths)
                for layer in svg_layers:
                    layer.set_visible(False)
                fig._meia_svg_surface_layers = (layers, svg_layers)
        if surface_settings.mark:
            members = set(surface.indices)
            for i in rows:
                if proj.source_atom_indices[i] in members:
                    ring = Circle(proj.positions_2d[i], 1.12 * proj.radii_2d[i], fill=False,
                                  edgecolor="#B26917", linewidth=1.2,
                                  zorder=proj.depths[i] * _DEPTH_SCALE + 5)
                    ring.set_gid("surface_marker_" + _atom_instance_id(proj, i))
                    ax.add_patch(ring)

    for z, item_type, idx in items:
        if item_type == "atom":
            _draw_atom(ax, proj, idx, config, z)
        elif item_type == "bond":
            _draw_bond(ax, bond_geoms[idx], config, z)
        elif item_type == "hydrogen_bond":
            _draw_hydrogen_bond(ax, hydrogen_bond_geoms[idx], z)

    if proj.cell_lines_2d is not None:
        _draw_cell_lines(ax, proj)

    fig._meia_bond_manifest = {
        geom.bond_id: _bond_metadata(geom)
        for geom in bond_geoms
    }
    fig._meia_atom_manifest = {
        _atom_instance_id(proj, index): _atom_metadata(proj, index)
        for index in rows
    }
    fig._meia_hydrogen_bond_manifest = {
        geom.hydrogen_bond.instance_id: _hydrogen_bond_metadata(geom)
        for geom in hydrogen_bond_geoms
    }
    ax.set_xlim(0, proj.width)
    ax.set_ylim(0, proj.height)
    if config.viewport is not None:
        # All structure layers share one clipping rectangle. Figure-level
        # annotations are added later, outside the clipped data area.
        for artist in (*ax.patches, *ax.lines, *ax.collections):
            artist.set_clip_path(ax.patch)
            artist.set_clip_on(True)
    return fig


def _draw_surface(ax, proj, surface, opacity, layer_depths):
    vertices = surface.vertices @ proj.rotation_matrix * proj.scale - proj.offset
    triangles = vertices[surface.faces]
    xy = triangles[:, :, :2]
    visible = ((xy.max(axis=1) >= 0) & (xy.min(axis=1) <= [proj.width, proj.height])).all(axis=1)
    if not visible.any():
        return []
    triangles = triangles[visible]
    colors = surface.colors[visible]
    z = triangles[:, :, 2].mean(axis=1)
    if proj.depth_fade is not None and proj.depth_fade.amount:
        # One color per editable triangle, sampled at its centroid.
        fog = proj.depth_fade.fog(z / proj.scale, SURFACE_RANGE)
        colors = colors + (np.array([.99, .99, 1.]) - colors) * (.49 * fog[:, None])
        colors = np.column_stack((colors, opacity * (1 - .32 * fog)))
        opacity = None
    depth = z * _DEPTH_SCALE
    order = np.argsort(depth, kind="stable")
    # Keep faces with no intervening atom or bond in one editable SVG group.
    layers = np.searchsorted(layer_depths, depth[order])
    cuts = np.flatnonzero(np.diff(layers)) + 1
    collections = []
    for group, indices in enumerate(np.split(order, cuts)):
        collection = PolyCollection(
            triangles[indices, :, :2], facecolors=colors[indices], edgecolors="none",
            alpha=opacity, antialiaseds=False, zorder=float(depth[indices[0]]),
        )
        collection.set_gid(f"meia-interface-surface-{group}")
        ax.add_collection(collection)
        collections.append(collection)
    return collections


def _draw_atom(ax, proj, i, config, zorder):
    xy = proj.positions_2d[i]
    r = proj.radii_2d[i]
    circle = Circle(
        (xy[0], xy[1]), r,
        facecolor=proj.colors[i],
        edgecolor=(
            proj.outline_colors[i]
            if proj.outline_colors is not None
            else config.stroke_color
        ),
        linewidth=config.outline_width,
        clip_on=False,
    )
    circle.set_gid(_atom_instance_id(proj, i))
    circle.set_zorder(zorder)
    _add_projected_patch(ax, circle)


def _atom_instance_id(proj: ProjectionResult, index: int) -> str:
    source_atom_index, replica_translation = proj.instance_keys[index]
    return "atom_{}_{}_{}_{}".format(source_atom_index, *replica_translation)


def _atom_metadata(proj: ProjectionResult, index: int) -> dict:
    source_atom_index, replica_translation = proj.instance_keys[index]
    return {
        "source_atom_index": int(source_atom_index),
        "replica_translation": tuple(int(value) for value in replica_translation),
        "image_shift": tuple(int(value) for value in proj.image_shifts[index]),
    }


def _bond_metadata(geom: BondGeometry) -> dict:
    return {
        "bond_id": geom.bond_id,
        "atom_i": geom.atom_i,
        "atom_j": geom.atom_j,
        "atom_i_image_shift": geom.atom_i_image_shift,
        "atom_j_image_shift": geom.atom_j_image_shift,
        "elements": geom.element_pair,
        "periodic_offset": geom.periodic_offset,
    }


def _hydrogen_bond_metadata(geom: HydrogenBondGeometry) -> dict:
    candidate = geom.hydrogen_bond.candidate
    return {
        "donor_oxygen": candidate.donor_oxygen,
        "hydrogen": candidate.hydrogen,
        "acceptor_oxygen": candidate.acceptor_oxygen,
        "donor_oxygen_image_shift": geom.donor_oxygen_image_shift,
        "hydrogen_image_shift": geom.hydrogen_image_shift,
        "acceptor_oxygen_image_shift": geom.acceptor_oxygen_image_shift,
        "donor_oxygen_offset_from_hydrogen": (
            candidate.donor_oxygen_offset_from_hydrogen
        ),
        "acceptor_offset_from_hydrogen": candidate.acceptor_offset_from_hydrogen,
        "hydrogen_acceptor_distance": candidate.hydrogen_acceptor_distance,
        "angle_degrees": candidate.angle_degrees,
        "color_strength": geom.hydrogen_bond.color_strength,
        "visibility_source": geom.hydrogen_bond.visibility_source,
    }


def _tag_bond_artist(artist, geom: BondGeometry, role: str):
    artist.set_gid(f"{geom.bond_id}__{role}")
    artist._meia_bond_id = geom.bond_id
    artist._meia_bond_role = role
    artist._meia_bond_metadata = _bond_metadata(geom)
    return artist


def _draw_bond(ax, geom: BondGeometry, config: RenderConfig, zorder: float):
    """按固定内部顺序绘制一根整键的六个可见对象。"""
    cap_z = rect_z = line_z = zorder
    _tag_bond_artist(
        _draw_ellipse(
            ax,
            geom.ellipse_a_center,
            geom.ellipse_a_width,
            geom.ellipse_a_height,
            geom.ellipse_a_angle,
            geom.ellipse_a_color,
            geom.stroke_color,
            config,
            cap_z,
        ),
        geom,
        "cap-a",
    )
    _tag_bond_artist(
        _draw_ellipse(
            ax,
            geom.ellipse_b_center,
            geom.ellipse_b_width,
            geom.ellipse_b_height,
            geom.ellipse_b_angle,
            geom.ellipse_b_color,
            geom.stroke_color,
            config,
            cap_z,
        ),
        geom,
        "cap-b",
    )
    _tag_bond_artist(
        _draw_rect(ax, geom.rect_a_corners, geom.rect_a_color, rect_z),
        geom,
        "rect-a",
    )
    _tag_bond_artist(
        _draw_rect(ax, geom.rect_b_corners, geom.rect_b_color, rect_z),
        geom,
        "rect-b",
    )
    for role, line in zip(
        ("outline-1", "outline-2"),
        _draw_bond_lines(ax, geom, config, line_z),
    ):
        _tag_bond_artist(line, geom, role)


def _draw_ellipse(
    ax,
    center,
    width,
    height,
    angle,
    color,
    stroke_color,
    config,
    zorder,
):
    """绘制一端带描边的椭圆帽。"""
    ell = Ellipse(
        xy=center, width=width, height=height, angle=angle,
        facecolor=color, edgecolor=stroke_color,
        linewidth=config.bond_stroke_width,
        clip_on=False,
    )
    ell.set_zorder(zorder)
    _add_projected_patch(ax, ell)
    return ell


def _draw_rect(ax, corners, color, zorder):
    """绘制一段无描边的纯填充键矩形。"""
    rect = Polygon(
        corners, closed=True,
        facecolor=color, edgecolor="none", linewidth=0,
        clip_on=False,
    )
    rect.set_zorder(zorder)
    _add_projected_patch(ax, rect)
    return rect


def _draw_bond_lines(ax, geom, config, zorder):
    """绘制整根键的两条完整平行描边线。"""
    stroke = geom.stroke_color
    lw = config.bond_stroke_width

    lines = []
    for start, end in [
        (geom.line_1_start, geom.line_1_end),
        (geom.line_2_start, geom.line_2_end),
    ]:
        line = Line2D(
            [start[0], end[0]],
            [start[1], end[1]],
            color=stroke,
            linewidth=lw,
            solid_capstyle="butt",
            fillstyle="none",
            markeredgewidth=0,
            clip_on=False,
        )
        line.set_zorder(zorder)
        ax.add_line(line)
        lines.append(line)
    return lines


def _draw_hydrogen_bond(
    ax,
    geometry: HydrogenBondGeometry,
    zorder: float,
) -> Line2D:
    """绘制从 H 表面到受体 O 表面的可追溯虚线。"""
    line = Line2D(
        [geometry.start[0], geometry.end[0]],
        [geometry.start[1], geometry.end[1]],
        color=geometry.color,
        linewidth=HYDROGEN_BOND_2D_WIDTH,
        linestyle="--",
        dash_capstyle="round",
        clip_on=False,
    )
    line.set_gid(geometry.hydrogen_bond.instance_id)
    line.set_zorder(zorder)
    ax.add_line(line)
    return line


def _draw_cell_lines(ax, proj):
    cell_data = proj.cell_lines_2d
    if cell_data is None:
        return
    positions = cell_data["positions"]
    T = cell_data["T"]
    D = cell_data["D"]
    if D is None:
        return
    for a in range(len(positions)):
        c = T[a]
        if c == -1:
            continue
        xy = positions[a]
        hxy = D[c]
        patch = PathPatch(
            Path((xy + hxy, xy - hxy)),
            facecolor="none", edgecolor="gray",
            linewidth=0.5, linestyle="--",
            clip_on=False,
        )
        _add_projected_patch(ax, patch)


def render_2d(
    atoms: Atoms,
    render_context: "RenderContext",
    *,
    fig=None,
    ax=None,
) -> plt.Figure:
    """用渲染引擎生成 2D 扁平化图；原子副本、键、氢键与隐藏原子全部来自渲染上下文。"""
    config = render_context.config
    bond_settings = render_context.bond_settings
    periodic_display = render_context.periodic_display
    hydrogen_bonds = render_context.hydrogen_bonds
    hidden_atom_indices = render_context.hidden_atom_indices

    effective_config = replace(
        config,
        bond_width_ratio=bond_settings.style.width_ratio,
        bond_stroke_width=bond_settings.style.stroke_width,
        bond_stroke_color=bond_settings.style.stroke_color,
    )
    surface = render_context.surface
    settings = render_context.surface_settings
    bounds = surface.vertices if surface is not None and settings.enabled else None
    proj = project_periodic_display(
        atoms,
        periodic_display,
        effective_config,
        hidden_atom_indices,
        surface_bounds=bounds,
    )
    bond_geoms = compute_bond_geometries(
        periodic_display.bond_instances,
        proj,
        effective_config,
    )
    hydrogen_bond_geoms = compute_hydrogen_bond_geometries(
        hydrogen_bonds,
        proj,
    )
    fig = render(
        proj,
        bond_geoms,
        effective_config,
        fig=fig,
        ax=ax,
        hydrogen_bond_geoms=hydrogen_bond_geoms,
        surface=surface,
        surface_settings=settings,
    )
    if render_context.lattice_axes is not None:
        _draw_lattice_axes(
            fig,
            fig.axes[0],
            render_context.lattice_axes,
            proj.rotation_matrix,
            effective_config.stroke_color,
        )
    if effective_config.show_legend:
        symbols = atoms.get_chemical_symbols()
        entries = effective_config.element_legend(symbols[i] for i in proj.source_atom_indices)
        _draw_element_legend(fig, entries, render_context.lattice_axes is not None)
    return fig
