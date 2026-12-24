"""批量处理入口（独立运行，不依赖 Streamlit）。

用法与示例见 ``python -m meia.batch --help``；帮助和提示信息按 ``--lang``、
``MEIA_LANG``、系统语言的顺序选择中文或英文。渲染依赖只在参数解析之后导入，
因此 ``--help`` 与参数错误可以即时返回。
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import locale
import os
import sys
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence

from .i18n import I18n, LocalizedError

if TYPE_CHECKING:
    from .presets import StylePreset

# 与 ``--preset`` 互斥的渲染选项（argparse 目标名）。
_RENDER_OPTIONS = (
    "format rotation no_bonds no_axes cutoff radius_scale bond_width dpi no_transparent"
).split()


def default_output_dir(input_dir: str) -> str:
    """未给出 ``-o`` 时的输出目录：单个构型文件取其所在目录，目录则取自身。"""
    source = Path(input_dir).resolve()
    return str(source.parent if source.is_file() else source)


class OutputCollisionError(LocalizedError):
    """多个输入会映射到同一个输出路径。"""


def plan_output_paths(
    filepaths: Sequence[str],
    output_dir: str,
    output_format: str,
    *,
    overwrite: bool = False,
) -> List[str]:
    """在渲染前一次性验证批处理输出，避免同名或旧文件被覆盖。"""
    suffix = output_format.lower().lstrip(".")
    targets = [Path(output_dir) / f"{Path(path).stem}.{suffix}" for path in filepaths]
    owners: dict[str, tuple[Path, list[str]]] = {}
    for source, target in zip(filepaths, targets):
        # macOS 常见卷不区分大小写并可能归一化 Unicode 文件名；预检使用
        # 保守的 NFC + casefold 键，保证批处理在任何目标卷上都不静默覆盖。
        key = unicodedata.normalize("NFC", str(target.resolve(strict=False))).casefold()
        owners.setdefault(key, (target, []))[1].append(str(source))
    collisions = [
        (target, sources) for target, sources in owners.values() if len(sources) > 1
    ]
    if collisions:
        details = "; ".join(
            f"{target.name} <- {', '.join(Path(item).name for item in sources)}"
            for target, sources in sorted(collisions, key=lambda item: str(item[0]))
        )
        raise OutputCollisionError(
            f"批处理输出同名冲突：{details}",
            message_key="export.output_collision",
            message_params={"details": details},
        )
    existing = [target for target in targets if target.exists()]
    if existing and not overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"输出文件已存在：{names}")
    return [str(path) for path in targets]


def _style_preset_with_overrides(
    preset: StylePreset,
    *,
    output_format: str | None = None,
    rotation: str | None = None,
    draw_bonds: bool | None = None,
    show_axes: bool | None = None,
    bond_cutoff: float | None = None,
    radius_scale: float | None = None,
    bond_width_ratio: float | None = None,
    dpi: int | None = None,
    transparent: bool | None = None,
) -> StylePreset:
    """只覆盖显式给出的命令行参数，其余继承内置 v7 风格。"""
    import numpy as np
    from ase.utils import rotate

    from .style import RadiusMode, replace_active_bond_width
    from .view_state import rotation_matrix_to_camera

    style = preset.style
    view, size_profiles, bonds, export, cell_periodic = (
        style.view, style.size_profiles, style.bonds, style.export, style.cell_periodic
    )
    if rotation is not None:
        try:
            matrix = np.asarray(rotate(rotation), dtype=float)
        except (TypeError, ValueError) as exc:
            raise LocalizedError(
                f"invalid rotation: {rotation!r}",
                message_key="batch.rotation_invalid",
                message_params={"value": rotation},
            ) from exc
        view = replace(
            view, rotation=rotation, camera=rotation_matrix_to_camera(matrix)
        )
    if radius_scale is not None:
        active = "covalent" if size_profiles.active_mode is RadiusMode.COVALENT else "uniform"
        size_profiles = replace(
            size_profiles,
            **{active: replace(getattr(size_profiles, active), global_scale=radius_scale)},
        )
    if draw_bonds is not None:
        bonds = replace(bonds, draw_bonds=draw_bonds)
    if show_axes is not None:
        cell_periodic = replace(cell_periodic, show_axes=show_axes)
    if bond_cutoff is not None:
        bonds = replace(bonds, defaults=replace(bonds.defaults, bond_cutoff=bond_cutoff))
    if bond_width_ratio is not None:
        size_profiles = replace_active_bond_width(size_profiles, bond_width_ratio)
    for name, value in (("format", output_format), ("dpi", dpi), ("transparent", transparent)):
        if value is not None:
            export = replace(export, **{name: value})
    return replace(
        preset,
        style=replace(
            style,
            view=view,
            size_profiles=size_profiles,
            bonds=bonds,
            export=export,
            cell_periodic=cell_periodic,
        ),
    )


def find_structure_files(input_dir: str) -> List[str]:
    """扫描目录返回所有支持的构型文件路径；单个受支持的文件原样返回。"""
    from .io import is_supported_structure_filename

    input_path = Path(input_dir)
    if input_path.is_file():
        return [str(input_path)] if is_supported_structure_filename(input_path.name) else []
    if not input_path.is_dir():
        raise ValueError(f"输入路径不是目录：{input_dir}")
    return [
        str(path)
        for path in sorted(input_path.iterdir())
        if path.is_file() and is_supported_structure_filename(path.name)
    ]


def batch_process(
    input_dir: str,
    output_dir: str | None = None,
    draw_bonds: bool = True,
    output_format: str = "svg",
    visualization_preset: Optional[StylePreset] = None,
    *,
    overwrite: bool = False,
    lang: str = "zh-CN",
    show_axes: bool = True,
) -> List[Optional[str]]:
    """批量处理目录（或单个文件）中的构型，与网页走同一条“风格 → 状态 → 渲染上下文”路径。

    ``draw_bonds``、``show_axes`` 与 ``output_format`` 仅在未提供预设时生效；返回每个输入
    对应的导出路径，失败项为 None；没有可处理的构型文件时打印原因并返回空列表。
    ``output_dir`` 缺省为结构文件所在目录（输入为目录时即该目录本身），不会覆盖输入。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .export import export_figure
    from .io import SUPPORTED_STRUCTURE_EXTENSIONS, read_structure
    from .presets import PresetError, StylePreset, apply_style_preset, load_default_style
    from .renderer import render_2d
    from .state import VisualizationState, resolve_render_context

    t = I18n(lang).text
    if visualization_preset is None:
        visualization_preset = _style_preset_with_overrides(
            load_default_style(),
            output_format=output_format,
            draw_bonds=draw_bonds,
            show_axes=show_axes,
        )
    elif not isinstance(visualization_preset, StylePreset):
        # 工作状态快照绑定单一具体结构，不能应用到输入目录。
        raise PresetError(
            "批处理只接受通用风格预设，不接受工作状态快照。",
            message_key="preset.batch_style_only",
        )
    style = visualization_preset.style
    files = find_structure_files(input_dir)
    if not files:
        print(t("batch.no_files", input_dir=input_dir))
        formats = ", ".join(sorted(SUPPORTED_STRUCTURE_EXTENSIONS))
        print(t("batch.supported_formats", formats=formats))
        return []
    # 输出目录缺省跟随输入：单个文件写到它所在的目录，目录则写到自身。
    output_dir = default_output_dir(input_dir) if output_dir is None else output_dir
    output_paths = plan_output_paths(files, output_dir, style.export.format, overwrite=overwrite)
    os.makedirs(output_dir, exist_ok=True)
    yes_no = (t("common.no"), t("common.yes"))
    print(t("batch.input_dir", value=input_dir))
    print(t("batch.output_dir", value=output_dir))
    print(t("batch.file_count", count=len(files)))
    print(t("batch.style", format=style.export.format, bonds=yes_no[style.bonds.draw_bonds]))
    print(t("batch.rotation", value=style.view.rotation))
    print("-" * 50)

    results: List[Optional[str]] = []
    for index, (filepath, out_path) in enumerate(zip(files, output_paths), 1):
        basename = os.path.basename(filepath)
        try:
            atoms = read_structure(filepath)
            state = apply_style_preset(VisualizationState(style=style), visualization_preset, atoms)
            context = resolve_render_context(atoms, state)
            fig = render_2d(atoms, context)
            export_figure(fig, style.export.format, context.config, out_path, overwrite=overwrite)
            plt.close(fig)
            results.append(out_path)
            print(t("batch.file_done", index=index, total=len(files), source=basename,
                    target=os.path.basename(out_path)))
        except Exception as exc:  # 单个文件失败不中断整批
            results.append(None)
            print(t("batch.file_failed", index=index, total=len(files), source=basename, error=exc))
    print("-" * 50)
    failed = results.count(None)
    print(t("batch.summary", success=len(results) - failed, failed=failed))
    return results


def _language(argv: Sequence[str]) -> str:
    """返回原始语言标记：``--lang`` > ``MEIA_LANG`` > 系统语言。"""
    for index, arg in enumerate(argv):
        if arg.startswith("--lang="):
            return arg.partition("=")[2]
        if arg == "--lang" and index + 1 < len(argv):
            return argv[index + 1]
    try:
        system = locale.getlocale()[0] or ""
    except ValueError:
        system = ""
    return os.environ.get("MEIA_LANG") or system


def _build_parser(t) -> argparse.ArgumentParser:
    """``t`` 是当前语言的词条函数，帮助文案因此与 ``--lang`` 一致。"""
    parser = argparse.ArgumentParser(
        prog="python -m meia.batch",
        description=t("batch.description"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=t("batch.epilog"),
    )
    add = parser.add_argument
    add("input_dir", help=t("batch.opt.input_dir"))
    add("-o", "--output", default=None, help=t("batch.opt.output"))
    add("-f", "--format", default=None, choices=["svg", "png", "pdf"], help=t("batch.opt.format"))
    add("--rotation", default=None, help=t("batch.opt.rotation"))
    add("--no-bonds", action="store_true", help=t("batch.opt.no_bonds"))
    add("--no-axes", action="store_true", help=t("batch.opt.no_axes"))
    add("--cutoff", type=float, default=None, help=t("batch.opt.cutoff"))
    add("--radius-scale", type=float, default=None, help=t("batch.opt.radius_scale"))
    add("--bond-width", type=float, default=None, help=t("batch.opt.bond_width"))
    add("--dpi", type=int, default=None, help=t("batch.opt.dpi"))
    add("--no-transparent", action="store_true", help=t("batch.opt.no_transparent"))
    add("--overwrite", action="store_true", help=t("batch.opt.overwrite"))
    add("--preset", help=t("batch.opt.preset"))
    add("--lang", default=None, choices=["zh-CN", "en"], help=t("batch.opt.lang"))
    return parser


def main():
    """命令行入口：全部成功退出 0，有文件失败退出 1，参数错误或未找到构型文件退出 2。"""
    zh = _language(sys.argv[1:]).lower().startswith("zh")
    i18n = I18n("zh-CN" if zh else "en")
    parser = _build_parser(i18n.text)
    args = parser.parse_args()

    from .presets import PresetError, StylePreset, load_default_style, parse_preset

    if args.preset:
        conflicting = [
            f"--{name.replace('_', '-')}"
            for name in _RENDER_OPTIONS
            if (value := vars(args)[name]) is not None and value is not False
        ]
        if conflicting:
            parser.error(i18n.text("batch.preset_conflict", options=", ".join(conflicting)))
        try:
            visualization_preset = parse_preset(Path(args.preset).read_bytes())
        except (OSError, PresetError) as exc:
            parser.error(i18n.error_text(exc, "batch.preset_unreadable"))
        if not isinstance(visualization_preset, StylePreset):
            parser.error(i18n.text("preset.batch_style_only"))
    else:
        try:
            visualization_preset = _style_preset_with_overrides(
                load_default_style(),
                output_format=args.format,
                rotation=args.rotation,
                draw_bonds=False if args.no_bonds else None,
                show_axes=False if args.no_axes else None,
                bond_cutoff=args.cutoff,
                radius_scale=args.radius_scale,
                bond_width_ratio=args.bond_width,
                dpi=args.dpi,
                transparent=False if args.no_transparent else None,
            )
        except (PresetError, TypeError, ValueError) as exc:
            parser.error(i18n.error_text(exc, "batch.invalid_args"))
    try:
        results = batch_process(
            input_dir=args.input_dir,
            output_dir=args.output,
            visualization_preset=visualization_preset,
            overwrite=args.overwrite,
            lang=i18n.locale,
        )
    except LocalizedError as exc:
        parser.error(i18n.error_text(exc, "batch.invalid_args"))
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))
    if not results:
        sys.exit(2)
    if any(result is None for result in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
