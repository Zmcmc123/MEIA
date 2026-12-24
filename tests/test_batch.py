"""批量处理：目录扫描、预设优先、输出冲突保护与 CLI。"""

from dataclasses import replace
import locale
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import write
from ase.utils import rotate

import meia.batch as batch_module
from meia.batch import (
    _language,
    _style_preset_with_overrides,
    batch_process,
    find_structure_files,
    main as batch_main,
)
from meia.bond_rules import BondPairRule, BondStrokeStyle
from meia.state import VisualizationState
from meia.presets import PresetError, load_default_style
from meia.style import (
    CovalentSizeProfile,
    RadiusMode as ProfileRadiusMode,
    SizeProfileSettings,
    UniformSizeProfile,
    AtomCellSettings,
    BondModuleSettings,
    ExportSettings as AppliedExportSettings,
    PortableStyle,
)
from meia.view_state import camera_to_rotation_matrix
from meia.workspace import build_style_preset, build_workspace_snapshot

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _portable_style_with_complete_palette(**changes):
    """为严格预设边界构造与默认 JSON 无关的完整调色板。"""
    atom_cell = AtomCellSettings(
        element_colors={symbol: "#808080" for symbol in chemical_symbols[1:119]}
    )
    return replace(PortableStyle(atom_cell=atom_cell), **changes)


def test_batch_process_with_explicit_style_overrides_exports_each_structure(tmp_path, sample_atoms):
    """命令行式覆盖落在默认风格上；每个结构都经“风格 → 状态 → 渲染上下文”导出。"""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    write(input_dir / "POSCAR", sample_atoms, format="vasp")
    write(input_dir / "test2.xyz", sample_atoms)
    style = _style_preset_with_overrides(load_default_style(), rotation="90x", dpi=150)
    no_bond_style = _style_preset_with_overrides(
        load_default_style(), rotation="90x", dpi=150, output_format="png", draw_bonds=False
    )

    files = find_structure_files(str(input_dir))
    results = batch_process(str(input_dir), str(tmp_path / "svg"), visualization_preset=style)
    no_bonds = batch_process(str(input_dir), str(tmp_path / "png"), visualization_preset=no_bond_style)

    assert len(files) == 2
    assert results == [str(tmp_path / "svg" / "POSCAR.svg"), str(tmp_path / "svg" / "test2.svg")]
    assert len(no_bonds) == 2
    assert all(result and os.path.getsize(result) > 0 for result in results + no_bonds)
    assert all(result.endswith(".png") for result in no_bonds)


def test_batch_without_explicit_config_uses_complete_builtin_palette(tmp_path):
    """未传入配置或预设时，批处理应与网页读取同一份内置风格。"""
    from ase.io import write

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    write(input_dir / "ne.xyz", Atoms("Ne", positions=[[0, 0, 0]]))

    result = batch_process(
        str(input_dir),
        str(output_dir),
        draw_bonds=False,
        output_format="svg",
    )

    assert result == [str(output_dir / "ne.svg")]
    svg = (output_dir / "ne.svg").read_text(encoding="utf-8").lower()
    expected = load_default_style().style.atom_cell.element_colors["Ne"].lower()
    assert f"fill: {expected}" in svg


def test_batch_size_overrides_change_only_the_active_profile():
    profiles = SizeProfileSettings(
        active_mode=ProfileRadiusMode.UNIFORM,
        covalent=CovalentSizeProfile(
            global_scale=0.75,
            reference_overrides_angstrom={"H": 0.4, "O": 0.8},
            bond_width_ratio=0.31,
        ),
        uniform=UniformSizeProfile(
            global_scale=0.75,
            reference_radius_angstrom=1.2,
            reference_overrides_angstrom={"O": 1.3, "Si": 1.6},
            bond_width_ratio=0.57,
        ),
    )
    style = replace(
        _portable_style_with_complete_palette(),
        size_profiles=profiles,
    )
    preset = build_style_preset(VisualizationState(style), "batch", "0.11.0")

    updated = _style_preset_with_overrides(
        preset,
        radius_scale=1.1,
        bond_width_ratio=0.42,
    )

    assert updated.style.size_profiles.covalent == profiles.covalent
    assert updated.style.size_profiles.uniform == replace(
        profiles.uniform,
        global_scale=1.1,
        bond_width_ratio=0.42,
    )


def test_batch_cli_without_preset_only_overrides_explicit_style_flags(
    monkeypatch,
    tmp_path,
):
    """CLI 未给出的选项应继承内置 v3 风格，不应回落硬编码旧默认。"""
    import meia.batch as batch_module

    captured = {}

    def fake_batch_process(**kwargs):
        captured.update(kwargs)
        return ["exported.svg"]

    monkeypatch.setattr(batch_module, "batch_process", fake_batch_process)
    _run_cli(monkeypatch, None, str(tmp_path / "input"), "-o", str(tmp_path / "output"), "--rotation", "90x", "--format", "png")

    preset = captured["visualization_preset"]
    builtin = load_default_style()
    assert preset.style.view.rotation == "90x"
    assert np.allclose(
        camera_to_rotation_matrix(preset.style.view.camera),
        rotate("90x"),
    )
    assert preset.style.export.format == "png"
    assert preset.style.atom_cell == builtin.style.atom_cell
    assert preset.style.bonds == builtin.style.bonds
    assert preset.style.export.dpi == builtin.style.export.dpi
    assert preset.style.export.transparent == builtin.style.export.transparent
    assert "config" not in captured


def test_batch_rejects_same_stem_output_collision_before_rendering(tmp_path):
    """两种输入格式同名时不得静默覆盖同一个导出文件。"""
    from ase.io import write

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    atoms = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[5, 5, 5])
    write(input_dir / "same.xyz", atoms)
    write(input_dir / "same.cif", atoms)

    with pytest.raises(ValueError, match="same\\.svg"):
        batch_process(str(input_dir), str(output_dir), output_format="svg")

    assert not output_dir.exists()


@pytest.mark.parametrize("overwrite", [True])
def test_batch_rejects_case_only_output_collision_even_with_overwrite(
    tmp_path,
    overwrite,
):
    """macOS 常见文件系统上仅大小写不同的目标仍是冲突。"""
    from ase.io import write

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    atoms = Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]], cell=[5, 5, 5])
    write(input_dir / "same.xyz", atoms)
    write(input_dir / "SAME.cif", atoms)

    with pytest.raises(ValueError, match="同名冲突"):
        batch_process(
            str(input_dir),
            str(output_dir),
            output_format="svg",
            overwrite=overwrite,
        )

    assert not output_dir.exists()


def test_batch_refuses_existing_output_unless_overwrite_is_explicit(tmp_path):
    """默认保护已有结果，仅显式 overwrite 才允许更新。"""
    from ase.io import write

    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    write(
        input_dir / "structure.xyz",
        Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]]),
    )
    target = output_dir / "structure.svg"
    target.write_text("keep-me", encoding="utf-8")

    with pytest.raises(FileExistsError, match="structure\\.svg"):
        batch_process(str(input_dir), str(output_dir), output_format="svg")
    assert target.read_text(encoding="utf-8") == "keep-me"

    results = batch_process(
        str(input_dir),
        str(output_dir),
        output_format="svg",
        overwrite=True,
    )
    assert results == [str(target)]
    assert target.read_bytes().startswith(b"<?xml")


def _batch_visualization_preset():
    preset = load_default_style()
    return replace(
        preset,
        style=replace(
            preset.style,
            cell_periodic=replace(
                preset.style.cell_periodic,
                show_unit_cell=0,
            ),
            bonds=BondModuleSettings(
                draw_bonds=True,
                defaults=preset.style.bonds.defaults,
                pair_rules=(
                    BondPairRule("H", "O", 0.5, 1.2, enabled=False),
                    BondPairRule("C", "O", 0.8, 1.6, enabled=True),
                ),
                style=BondStrokeStyle(0.25, "#231815"),
            ),
            export=AppliedExportSettings("svg", 200, True),
        ),
    )


def _svg_bond_groups(path):
    root = ET.parse(path).getroot()
    return [
        node
        for node in root.iter("{http://www.w3.org/2000/svg}g")
        if node.attrib.get("id", "").startswith("bond_")
    ]


def test_batch_preset_is_authoritative_and_preserves_grouped_svg_contract(tmp_path):
    """批处理应逐构型应用同一预设规则，并仍输出单键六对象分组。"""
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    input_dir.mkdir()
    write(input_dir / "disabled_ho.xyz", Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]))
    write(input_dir / "enabled_co.xyz", Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]]))

    results = batch_process(
        str(input_dir),
        str(output_dir),
        output_format="png",
        visualization_preset=_batch_visualization_preset(),
    )

    assert [Path(path).name for path in results] == [
        "disabled_ho.svg",
        "enabled_co.svg",
    ]
    assert len(_svg_bond_groups(results[0])) == 0
    groups = _svg_bond_groups(results[1])
    assert len(groups) == 1
    assert [child.attrib["data-role"] for child in groups[0]] == [
        "cap-a",
        "cap-b",
        "rect-a",
        "rect-b",
        "outline-1",
        "outline-2",
    ]


def test_batch_cli_rejects_malformed_preset_before_processing(monkeypatch, capsys, tmp_path):
    """损坏的完整预设应在扫描和渲染文件前以非零状态退出。"""
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    preset_path = tmp_path / "broken.json"
    preset_path.write_text("{not-json", encoding="utf-8")

    code, _ = _run_cli(
        monkeypatch, capsys, str(input_dir), "-o", str(output_dir), "--preset", str(preset_path)
    )

    assert code != 0
    assert not output_dir.exists()


def test_batch_rejects_workspace_snapshot_before_creating_output(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    state = VisualizationState(load_default_style().style)
    snapshot = build_workspace_snapshot(
        Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]]),
        "CONTCAR",
        state,
        "saved-work",
        "0.6.0",
    )

    with pytest.raises(PresetError, match="工作状态快照"):
        batch_process(
            str(input_dir),
            str(output_dir),
            visualization_preset=snapshot,
        )

    assert not output_dir.exists()


def _help(*arguments):
    result = subprocess.run(
        [sys.executable, "-W", "error", "-m", "meia.batch", "--help", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_batch_cli_help_runs_without_rendering_imports_or_warnings():
    result = _help()

    assert "usage:" in result.stdout.lower()
    assert "ScriptRunContext" not in result.stderr
    assert "RuntimeWarning" not in result.stderr


def _run_cli(monkeypatch, capsys, *arguments):
    """运行命令行入口并返回 (退出码, 合并输出)；``capsys=None`` 时只关心副作用。"""
    monkeypatch.setattr(sys, "argv", ["meia.batch", *arguments])
    if capsys is None:
        batch_main()
        return None, ""
    with pytest.raises(SystemExit) as exc_info:
        batch_main()
    captured = capsys.readouterr()
    return exc_info.value.code, captured.out + captured.err


def test_batch_cli_empty_input_dir_exits_with_code_2(monkeypatch, capsys, tmp_path):
    """目录里没有构型文件是输入错误：打印原因并以 2 退出，而不是静默成功。"""
    output_dir = tmp_path / "out"

    code, output = _run_cli(
        monkeypatch, capsys, str(tmp_path), "-o", str(output_dir), "--lang", "zh-CN"
    )

    assert code == 2
    assert "未找到支持的构型文件" in output
    assert not output_dir.exists()


def test_batch_cli_preset_conflicts_with_rendering_options(monkeypatch, capsys, tmp_path):
    """--preset 会覆盖渲染选项，显式给出的冲突项必须列出而不是被静默忽略。"""
    # 冲突检查先于读取预设文件，因此预设路径可以不存在。
    code, output = _run_cli(
        monkeypatch, capsys, str(tmp_path), "-o", "out", "--preset", "style.json",
        "--no-bonds", "--rotation", "90x", "-f", "png",
    )

    assert code == 2
    error_line = output.splitlines()[-1]  # usage 行会列出全部选项，只看错误行
    for flag in ("--no-bonds", "--rotation", "--format"):
        assert flag in error_line
    assert "--dpi" not in error_line


def test_batch_cli_reports_invalid_rotation_with_original_value(monkeypatch, capsys, tmp_path):
    code, output = _run_cli(
        monkeypatch, capsys, str(tmp_path), "-o", "out", "--rotation", "abc"
    )

    assert code == 2
    assert "abc" in output
    assert "substring not found" not in output


def test_batch_help_language_follows_flag_environment_and_system(monkeypatch):
    monkeypatch.setenv("MEIA_LANG", "zh_CN.UTF-8")
    assert _language(["--lang=en"]) == _language(["--lang", "en"]) == "en"
    assert _language([]) == "zh_CN.UTF-8"
    monkeypatch.delenv("MEIA_LANG")
    assert _language([]) == (locale.getlocale()[0] or "")


def test_batch_cli_help_is_english_on_request():
    stdout = _help("--lang", "en").stdout

    assert "Batch atomic-structure visualization" in stdout
    assert "批量" not in stdout


def test_batch_defaults_output_next_to_each_structure_and_honors_explicit_output(tmp_path, sample_atoms):
    """未给输出目录：单文件输出到其所在目录，目录输出到自身；显式输出目录仍然有效。"""
    write(tmp_path / "POSCAR", sample_atoms, format="vasp")

    single = batch_process(str(tmp_path / "POSCAR"))

    assert Path(single[0]) == (tmp_path / "POSCAR.svg").resolve()
    assert batch_process(str(tmp_path), overwrite=True) == single
    assert batch_process(str(tmp_path / "POSCAR"), output_dir=str(tmp_path / "out"), overwrite=True) == [
        str(tmp_path / "out" / "POSCAR.svg")
    ]
    assert (tmp_path / "out" / "POSCAR.svg").exists()


def test_batch_cli_output_is_optional_and_no_axes_switches_the_indicator_off(monkeypatch, capsys, tmp_path):
    """省略 -o 时由 batch_process 解析缺省目录；--no-axes 关闭晶轴指示并与 --preset 互斥。"""
    captured = {}
    monkeypatch.setattr(batch_module, "batch_process", lambda **kwargs: captured.update(kwargs) or ["x.svg"])
    builtin = load_default_style().style.cell_periodic.show_axes

    _run_cli(monkeypatch, None, str(tmp_path / "POSCAR"))

    assert captured["output_dir"] is None
    assert captured["visualization_preset"].style.cell_periodic.show_axes is builtin
    _run_cli(monkeypatch, None, str(tmp_path / "POSCAR"), "--no-axes", "-o", str(tmp_path / "out"))
    assert captured["output_dir"] == str(tmp_path / "out")
    assert captured["visualization_preset"].style.cell_periodic.show_axes is False
    code, output = _run_cli(monkeypatch, capsys, str(tmp_path), "--preset", "style.json", "--no-axes")
    assert code == 2 and "--no-axes" in output.splitlines()[-1]
