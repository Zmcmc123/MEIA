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
from typing import TYPE_CHECKING, List, Literal, Optional, Sequence
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Circle, Polygon, Ellipse
from matplotlib.lines import Line2D
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D, Bbox

from ase import Atoms

from .depth_fade import SURFACE_RANGE
from .measurements import measurement_cell, measurement_geometry

from .projection import ProjectionResult, project_periodic_display
from .geometry import BondGeometry, compute_bond_geometries
from .state import RenderConfig
from .hydrogen_bonds import HYDROGEN_BOND_2D_WIDTH, HydrogenBondGeometry, compute_hydrogen_bond_geometries

if TYPE_CHECKING:
    from .state import RenderContext

_DEPTH_SCALE = 100000

# 图中晶轴与元素标签共用正体 Arial Bold。仅在运行环境缺字库时按顺序回退。
_FIGURE_FONT = FontProperties(
    family=next((name for name in ("Arial", "Liberation Sans") if name in fontManager.get_font_names()),
                "DejaVu Sans"),
    style="normal", weight="bold", size=9,
)

# ── 晶轴方向指示（与 3D 叠加层共用同一套定义）──────────────────────
LATTICE_AXES_GID = "meia-lattice-axes"
LATTICE_AXIS_LABELS = ("a", "b", "c")
AXIS_END_ON_RATIO = 0.12
"""投影长度低于旋转后三维长度的该比例时，视为沿视线方向。"""
LATTICE_ARROW_LENGTH_PT = 15.0
LATTICE_RESERVE_PT = 54.0
"""导出时围绕指示原点预留的方形边长；窄带高度 = 边长 + 间隙。"""
LATTICE_EXPORT_GAP_PT = 2.0
"""预留方形与结构内容之间的最小间隙。"""
LATTICE_PREVIEW_MARGIN_PT = 8.0
"""预览画布中指示方形与画布左下角的边距。"""
# 与前端 annotations.mjs 的 a、b、c 对应，依次为填色和深色描边／标签。
_AXIS_COLORS = (("#E88678", "#A63D39"), ("#60B79E", "#186D5C"), ("#75A6E3", "#305E9E"))


@dataclass(frozen=True)
class LatticeAxesOverlay:
    """挂在 figure 上的晶轴指示记录；坐标单位为英寸，原点在画布左下角。"""

    artist: PathCollection
    content_bbox: Bbox
    """不含指示的结构内容范围（紧凑裁剪的基准）。"""
    export_origin: tuple[float, float]
    """导出布局下的指示原点：结构左下角下方的预留方形中心。"""


AxisDirection = tuple[float, float] | Literal["toward", "away"] | None


def lattice_axis_directions(
    lattice_axes: np.ndarray, rotation_matrix: np.ndarray
) -> list[AxisDirection]:
    """和原子共用行向量投影。沿视线的正轴保留朝向，深度为正时指向观察者。"""
    rotated = np.asarray(lattice_axes, dtype=float) @ np.asarray(rotation_matrix, dtype=float)
    directions: list[AxisDirection] = []
    for dx, dy, dz in rotated:
        length = np.hypot(dx, dy)
        if length == 0 and dz == 0:
            directions.append(None)  # 部分晶胞没有定义的晶轴无朝向
        elif length < AXIS_END_ON_RATIO * np.hypot(length, dz):
            directions.append("toward" if dz > 0 else "away")
        else:
            directions.append((dx / length, dy / length))
    return directions


def _glyph_path(label: str, center: np.ndarray) -> Path:
    glyph = TextPath((0, 0), label, prop=_FIGURE_FONT)
    return Path(glyph.vertices - glyph.get_extents().get_points().mean(axis=0) + center, glyph.codes)


def _arrow_path(unit: np.ndarray, inset: float) -> Path:
    """实色箭杆和箭头连成单一路径，内外两层形成与球棍一致的细描边。"""
    tip = LATTICE_ARROW_LENGTH_PT - 2 * inset
    base = LATTICE_ARROW_LENGTH_PT - 5 + inset
    shaft, wing = 1.25 - inset, 3.05 - 1.7 * inset
    points = [(0, shaft), (base, shaft), (base, wing), (tip, 0),
              (base, -wing), (base, -shaft), (0, -shaft), (0, shaft)]
    ux, uy = unit
    return Path(np.asarray(points) @ [[ux, uy], [-uy, ux]], closed=True)


def _cross_path(center: np.ndarray) -> Path:
    # 两条对角线合成实心叉，SVG 中只占一个可编辑路径。
    arm = np.array([[-2.75, -.65], [2.75, -.65], [2.75, .65], [-2.75, .65], [-2.75, -.65]])
    return Path.make_compound_path(*(
        Path(Affine2D().rotate_deg(angle).transform(arm) + center, closed=True) for angle in (45, -45)
    ))


def _normal_label_units(arrows: dict[int, np.ndarray], count: int):
    """标签放在两个可见箭头之间更宽的空隙中。斜晶胞的多个端视标记分开绘制。"""
    if not count:
        return
    ux, uy = next(iter(arrows.values()), (1, 0))
    bisector = -sum(arrows.values(), start=np.zeros(2))
    if count == 1 and np.linalg.norm(bisector) > 1e-8:
        yield bisector / np.linalg.norm(bisector)
        return
    for slot in range(count):
        angle = np.arctan2(uy, ux) + np.pi / 2 + slot * 2 * np.pi / count
        yield np.array([np.cos(angle), np.sin(angle)])


def _arrow_label_center(index, arrows):
    unit = arrows[index]
    tangent = np.array([-unit[1], unit[0]])
    center = 20.5 * unit
    # 两个轴几乎投影到同一方向时，只错开字母，保留箭头的真实方向。
    for other_index, other in arrows.items():
        if other_index == index or unit @ other <= 0:
            continue
        separation = other @ tangent
        side = np.sign(separation) if abs(separation) > 1e-8 else np.sign(other_index - index)
        center -= tangent * side * max(0, 4.5 - 10.25 * abs(separation))
    return center


def lattice_axes_paths(directions: Sequence[AxisDirection]) -> list[tuple[Path, str]]:
    """按绘制顺序给出相对原点的矢量图元和填色。全部尺寸以 pt 计。"""
    paths = []
    arrows = {i: np.asarray(d) for i, d in enumerate(directions) if isinstance(d, tuple)}
    end_on = [i for i, d in enumerate(directions) if isinstance(d, str)]
    labels = {}
    for i, unit in arrows.items():
        fill, ink = _AXIS_COLORS[i]
        paths.extend([(_arrow_path(unit, 0), ink), (_arrow_path(unit, .46), fill)])
        labels[i] = _arrow_label_center(i, arrows)

    if not end_on:
        paths.extend([(Path.circle((0, 0), 2.9), "#344154"),
                      (Path.circle((0, 0), 2.35), "#A7B8CB"),
                      (Path.circle((-.8, .85), .8), "#FFFFFF")])
    for i, unit in zip(end_on, _normal_label_units(arrows, len(end_on))):
        ink = _AXIS_COLORS[i][1]
        center = (6.2 if len(end_on) > 1 else 0) * unit
        mark = Path.circle(center, 1.78) if directions[i] == "toward" else _cross_path(center)
        paths.extend([(Path.circle(center, 5), ink), (Path.circle(center, 3.85), "#FFFFFF"), (mark, ink)])
        labels[i] = center + 10.5 * unit
    for i, center in labels.items():
        paths.append((_glyph_path(LATTICE_AXIS_LABELS[i], center), _AXIS_COLORS[i][1]))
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
                        prop=_FIGURE_FONT, columnspacing=1, handletextpad=.4, handlelength=1.5,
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
) -> None:
    """在结构内容左下方预留方形中绘制晶轴指示；一个集合对应 SVG 的一个可编辑分组。"""
    ax.apply_aspect()
    content = ax.get_tightbbox().transformed(fig.dpi_scale_trans.inverted())
    half = LATTICE_RESERVE_PT / 72.0 / 2
    gap = LATTICE_EXPORT_GAP_PT / 72.0
    paths, colors = zip(*lattice_axes_paths(lattice_axis_directions(lattice_axes, rotation_matrix)))
    artist = _LatticeAxesArtist(
        paths,
        facecolors=colors,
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
            _draw_surface(ax, proj, surface, surface_settings.opacity, depths)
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
        return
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
    for group, indices in enumerate(np.split(order, cuts)):
        collection = PolyCollection(
            triangles[indices, :, :2], facecolors=colors[indices], edgecolors="none",
            alpha=opacity, antialiaseds=False, zorder=float(depth[indices[0]]),
        )
        collection.set_gid(f"meia-interface-surface-{group}")
        ax.add_collection(collection)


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


def _measurement_tag_position(proj, anchor, gap, size, normal, occupied, centers, segments, *, radial=False):
    """距离标签沿线段法向、角度标签优先沿角弧向外放置。"""
    x, y = anchor
    w, h = size
    choices = []
    for step in (0, 2.2*h, 4.4*h, 6.6*h):
        d = gap + step
        diagonal = d if normal is not None else d / np.sqrt(2)
        offsets = [(0, -d), (0, d), (w+d, 0), (-w-d, 0)]
        offsets.extend((sx*(w+diagonal), sy*diagonal) for sx in (-1, 1) for sy in (-1, 1))
        if normal is not None:
            nx, ny = normal
            extent = w*abs(nx) + h*abs(ny)
            dist = extent + 1.4*h + step
            offsets[:0] = [(nx*dist, ny*dist), (-nx*dist, -ny*dist)]
        for dx, dy in offsets:
            a = np.clip(x+dx, w, proj.width-w)
            b = np.clip(y+dy, h, proj.height-h)
            clear = all(abs(a-u) > w+rx or abs(b-v) > h+ry for u,v,rx,ry in occupied)
            clear = clear and all(max(abs(a-u)-w, 0)**2 + max(abs(b-v)-h, 0)**2 > r*r
                                  for u, v, r in centers.values())
            projection = 0 if normal is None else (a-x)*nx + (b-y)*ny
            separated = normal is None or abs(projection) >= extent + .8*h
            # 放大单个分子时，键在图中很宽，标签也应避开两原子间的区域。
            if clear and separated and (not radial or projection > 0) and not any(
                path.intersects_bbox(Bbox.from_extents(a-w-pad, b-h-pad, a+w+pad, b+h+pad), filled=False)
                for path, pad in segments
            ):
                return a, b
            choices.append((separated, clear, (a,b)))
    return max(choices, key=lambda c: c[:2])[2]


def _draw_measurements(ax, atoms, proj, records):
    """按 2D 视角标出三维读数，测距与测角共用的原子只标一次。"""
    cell = measurement_cell(atoms)
    symbols = atoms.get_chemical_symbols()
    ax.apply_aspect()
    units = proj.width * ax.figure.dpi / (72 * ax.bbox.width)
    top = max((child.get_zorder() for child in ax.get_children()), default=0) + 1
    radii = {(int(i), *shift): radius for i, shift, radius in
             zip(proj.source_atom_indices, proj.image_shifts, proj.radii_2d)}
    labels, occupied, atom_labels, centers, segments = [], [], {}, {}, []

    def project(points):
        return (points @ proj.rotation_matrix * proj.scale - proj.offset)[:, :2]

    for record in records:
        picks, points, arc, label = measurement_geometry(atoms, record, cell)
        xy = project(points)
        is_angle = len(points) == 3
        color = "#614D87" if is_angle else "#176962"
        prefix = f"meia-measurement-{record.number}"
        arc_xy = project(arc)
        segments.append((Path(xy), .35 * min(radii[key] for key in record.keys)))
        for role, path in (("lines", xy), ("arc", arc_xy)):
            if not len(path):
                continue
            for layer, stroke, width in (("halo", "white", 1.8), ("ink", color, .85)):
                # 角的两边若与测距线重合，优先显示测距线，角弧保留紫色。
                order = top if is_angle and role == "lines" else top + .5
                ax.add_line(Line2D(*path.T, color=stroke, linewidth=width, zorder=order,
                                   solid_capstyle="round", gid=f"{prefix}-{role}-{layer}", clip_on=True))
        for i, (p, key) in enumerate(zip(project(picks), record.keys)):
            radius = radii[key] + 1.6 * units
            # 保留原子本身的轮廓，同一实例只画一个细小的中心点。
            if key not in centers:
                centers[key] = (*p, radius)
                ax.add_line(Line2D([p[0]], [p[1]], marker="o", markersize=2.6, linestyle="none",
                                   markerfacecolor="#303943", markeredgecolor="white", markeredgewidth=.45,
                                   zorder=top+1, gid=f"{prefix}-atom-{i}"))
            if record.atom_numbers and 0 <= p[0] <= proj.width and 0 <= p[1] <= proj.height:
                number = key[0] + 1
                label_text = f"{symbols[key[0]]} {number}"
                atom_labels.setdefault(number, (p, radius + 7*units, label_text, "#303943",
                                                f"meia-atom-number-{number}", None, False))
            if np.linalg.norm(points[i] - picks[i]) > 1e-7:
                ax.add_patch(Circle(xy[i], radius, fill=False, edgecolor=color, linestyle="--",
                                    linewidth=.7, zorder=top, gid=f"{prefix}-image-{i}"))
        if is_angle:
            # 角弧的中间采样点对应三维角平分线。共线时没有唯一角弧，指向顶点。
            anchor = arc_xy[len(arc_xy)//2] if len(arc_xy) else xy[1]
            dx, dy = anchor - xy[1]
        else:
            anchor = xy.mean(axis=0)
            dx, dy = xy[1] - xy[0]
            dx, dy = dy, -dx
        length = np.hypot(dx, dy)
        normal = (dx/length, dy/length) if length > 1e-10 else (0, 1)
        labels.append((anchor, 14*units, label, color, prefix, normal, bool(len(arc_xy))))

    for (x, y), gap, label, color, prefix, normal, radial in (*atom_labels.values(), *labels):
        if not (0 <= x <= proj.width and 0 <= y <= proj.height):
            continue
        # 与晶轴、元素图例共用字形。按实际字宽避让，透明底图仅留细白描边。
        size = 9 if normal is not None else 8
        glyphs = TextPath((0, 0), label, size=size, prop=_FIGURE_FONT)
        w, h = (glyphs.get_extents().width / 2 + 2) * units, (size/2 + 1.8) * units
        a, b = _measurement_tag_position(proj, (x, y), gap, (w, h), normal, occupied, centers,
                                          segments, radial=radial)
        occupied.append((a, b, w, h))
        if normal is not None:
            # 引线止于文字边缘，字间空隙和留白保持透明。
            reach = max(abs(a-x)/w, abs(b-y)/h, 1.)
            end = (a + (x-a)/reach, b + (y-b)/reach)
            segments.append((Path([(x, y), end]), units))
            for layer, stroke, width in (("halo", "white", 1.5), ("ink", color, .65)):
                ax.add_line(Line2D([x, end[0]], [y, end[1]], color=stroke, linewidth=width,
                                   linestyle=(0, (2.6/width, 2/width)), zorder=top+1,
                                   gid=f"{prefix}-leader-{layer}", clip_on=True))
        ax.text(a, b, label, color=color, ha="center", va="center", fontproperties=_FIGURE_FONT,
                fontsize=size, gid=prefix+"-label", zorder=top+2, clip_on=True,
                path_effects=[path_effects.withStroke(linewidth=1.8, foreground="white")])


def render_2d(
    atoms: Atoms,
    render_context: "RenderContext",
    *,
    fig=None,
    ax=None,
    measurements=(),
    motion_selection=(),
    motion_paths=(),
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
        )
    if effective_config.show_legend:
        symbols = atoms.get_chemical_symbols()
        entries = effective_config.element_legend(symbols[i] for i in proj.source_atom_indices)
        _draw_element_legend(fig, entries, render_context.lattice_axes is not None)
    if motion_selection or motion_paths:
        axes = fig.axes[0]
        marked = set(motion_selection)
        for i, atom in enumerate(proj.source_atom_indices):
            if atom in marked:
                axes.add_patch(Circle(proj.positions_2d[i], 1.12*proj.radii_2d[i], fill=False,
                                      edgecolor="#eb9604", linewidth=1.5, zorder=1e8))
        colors = ("#087f85", "#c05224", "#7459bf", "#2473ba")
        for n, path in enumerate(motion_paths):
            points = []
            for point, jump in path:
                if jump:
                    points.append([np.nan, np.nan])
                points.append((point @ proj.rotation_matrix * proj.scale - proj.offset)[:2])
            if points:
                axes.plot(*np.asarray(points).T, color=colors[n % len(colors)], linewidth=1.5, zorder=1e8)
    if measurements:
        _draw_measurements(fig.axes[0], atoms, proj, measurements)
    return fig
