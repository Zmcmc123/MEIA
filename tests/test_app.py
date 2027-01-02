"""Streamlit 页面：AppTest 冒烟流程与关键会话边界。"""

from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import streamlit as st
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import write
from streamlit.testing.v1 import AppTest

import app as app_module
from meia import __version__ as meia_version
from app import (
    ACTIVE_WORKSPACE_KEY,
    ATOM_SELECTION_DRAFT_REVISION_KEY,
    PENDING_UPLOAD_KEY,
    RESET_STYLE_BASELINE_KEY,
    SNAPSHOT_IMPORT_KEY,
    UPLOADED_WORKSPACE_KEY,
    RESET_WIDGET_REINITIALIZE_KEY,
    VISUAL_STRUCTURE_ID_KEY,
    _active_workspace_from_upload,
    _apply_pending_snapshot,
    _consume_reset_widget_reinitialize,
    _offer_upload_restore,
    _periodic_diagnostic_notice,
    _render_json_imports,
    _render_pending_upload,
    atom_selection_draft_widget_key,
)
from meia.style import AtomSelectionSettings, AtomCellSettings, PortableStyle
from meia.i18n import APP_LOCALE_KEY, APP_LOCALE_SOURCE_KEY, I18n, Locale, LocalizedError
from meia.io import StructureReadError
from meia.periodic_display import CellPeriodicSettings, PeriodicDisplayDiagnostic, PeriodicRange
from meia.presets import load_default_style, style_preset_to_json, workspace_snapshot_to_json
import meia.preview as meia_preview
import meia.render_topology as meia_render_topology
from meia.preview import EXPORT_RECORD_KEY, PREVIEW_ARTIFACT_KEY, render_export_downloads
from meia.sidebar import VISUAL_STATE_KEY
from meia.view_state import CameraState
from meia.state import VisualizationState, replace_atom_selection, reset_visual_modules_from_style
from meia.workspace import (
    ActiveWorkspace,
    SnapshotImport,
    SnapshotImportStatus,
    build_style_preset,
    build_workspace_snapshot,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_reuses_topology_for_color_only_state_and_invalidates_for_pbc(
    monkeypatch,
):
    atoms = Atoms(
        "HO",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )
    active = ActiveWorkspace.from_upload(atoms, "cache.xyz")
    state = VisualizationState()
    calls = []
    real_builder = app_module.build_render_topology

    def counting_builder(*args, **kwargs):
        calls.append(1)
        return real_builder(*args, **kwargs)

    monkeypatch.setattr(
        app_module,
        "st",
        SimpleNamespace(session_state={}),
    )
    monkeypatch.setattr(app_module, "build_render_topology", counting_builder)

    baseline = app_module._resolve_cached_render_context(active, state)
    recolored = replace(
        state,
        style=replace(
            state.style,
            atom_cell=AtomCellSettings(element_colors={"O": "#00FF00"}),
        ),
    )
    recolored_context = app_module._resolve_cached_render_context(
        active,
        recolored,
    )
    repeated = replace(
        recolored,
        style=replace(
            recolored.style,
            cell_periodic=replace(
                recolored.style.cell_periodic,
                a=PeriodicRange(0, 2),
            ),
        ),
    )
    app_module._resolve_cached_render_context(active, repeated)

    assert len(calls) == 2
    assert baseline.periodic_display is recolored_context.periodic_display
    assert baseline.config.get_atom_colors(["O"])[0] != "#00FF00"
    assert recolored_context.config.get_atom_colors(["O"])[0] == "#00FF00"


def _app_test(app_path: str, *, locale: Locale = Locale.ZH_CN) -> AppTest:
    app = AppTest.from_file(app_path)
    app.session_state[APP_LOCALE_KEY] = locale.value
    app.session_state[APP_LOCALE_SOURCE_KEY] = "manual"
    return app


def test_first_run_uses_chinese_fallback_without_waiting_for_browser_component():
    app_path = str(APP_PATH)
    app = AppTest.from_file(app_path).run(timeout=30)

    assert not app.exception
    assert "⚛ 原子构型可视化" in [title.value for title in app.title]
    assert len(app.radio) == 1
    assert app.radio[0].value == Locale.ZH_CN
    assert app.expander
    assert not app.get("component_instance")


def test_language_switch_preserves_visual_workspace_and_drafts():
    app_path = str(APP_PATH)
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]),
        "locale-fixture.xyz",
    )
    visual_state = VisualizationState(
        load_default_style().style,
        atom_selection=AtomSelectionSettings(selected_atom_indices=(0,)),
    )
    app = _app_test(app_path)
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.session_state[VISUAL_STRUCTURE_ID_KEY] = active.structure_id
    app.session_state[VISUAL_STATE_KEY] = visual_state
    app.session_state["meia_export_form_format"] = "PNG"
    app.session_state["meia_preset_name"] = "draft-name"
    app.session_state["meia_cell_periodic_a_start"] = -2
    app.session_state["meia_atom_selection_range"] = "2"
    app.run(timeout=30)

    assert not app.exception
    assert len(app.radio) == 1
    next(
        item for item in app.number_input if item.label == "O 最终显示半径 / Å"
    ).set_value(0.8).run(timeout=30)
    assert next(
        item for item in app.number_input if item.label == "O 最终显示半径 / Å"
    ).value == pytest.approx(0.8)
    app.radio[0].set_value(Locale.EN).run(timeout=30)

    assert not app.exception
    assert app.session_state[APP_LOCALE_KEY] == "en"
    assert app.session_state[APP_LOCALE_SOURCE_KEY] == "manual"
    assert app.session_state[ACTIVE_WORKSPACE_KEY] is active
    assert app.session_state[VISUAL_STATE_KEY] is visual_state
    assert app.session_state[VISUAL_STATE_KEY].atom_selection.selected_atom_indices == (0,)
    assert app.session_state["meia_export_form_format"] == "PNG"
    assert app.session_state["meia_preset_name"] == "draft-name"
    assert app.session_state["meia_cell_periodic_a_start"] == -2
    assert app.session_state["meia_atom_selection_range"] == "2"
    assert next(
        item
        for item in app.number_input
        if item.label == "O Final Display Radius / Å"
    ).value == pytest.approx(0.8)


def _loaded_app(atoms=None, name="fixture.xyz", *, locale=Locale.ZH_CN):
    """返回已载入一个小构型并完成首轮运行的 AppTest 及其工作区。"""
    active = ActiveWorkspace.from_upload(atoms or Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]), name)
    app = _app_test(str(APP_PATH), locale=locale)
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.run(timeout=30)
    assert not app.exception
    return app, active


def _portable_style_with_complete_palette(**changes):
    """为严格预设边界构造与默认 JSON 无关的完整调色板。"""
    atom_cell = AtomCellSettings(
        element_colors={symbol: "#808080" for symbol in chemical_symbols[1:119]}
    )
    return replace(PortableStyle(atom_cell=atom_cell), **changes)


def test_snapshot_commit_preserves_old_session_values_when_validation_rejects(monkeypatch):
    old_atoms = Atoms("H", positions=[[0, 0, 0]])
    old_active = ActiveWorkspace.from_upload(old_atoms, "old.xyz")
    old_state = VisualizationState(load_default_style().style)
    session_state = {
        ACTIVE_WORKSPACE_KEY: old_active,
        "meia_visual_state": old_state,
        VISUAL_STRUCTURE_ID_KEY: old_active.structure_id,
    }
    snapshot_atoms = Atoms(
        "CO",
        positions=[[0, 0, 0], [1.2, 0, 0]],
        cell=[8, 9, 10],
        pbc=[True, False, False],
    )
    invalid_state = VisualizationState(
        replace(
            load_default_style().style,
            cell_periodic=CellPeriodicSettings(a=PeriodicRange(0, 25_001)),
        )
    )
    flow = SnapshotImport()
    flow.sync(
        build_workspace_snapshot(snapshot_atoms, "too-large.legacy", invalid_state, "too-large", "0.8.0"),
        "payload",
    )
    fake = _ImportBoundaryStreamlit(session_state, set())
    monkeypatch.setattr(app_module, "st", fake)

    _apply_pending_snapshot(session_state, flow, confirmed=True, i18n=I18n(Locale.EN))

    assert len(fake.errors) == 1 and "50,000" in fake.errors[0]
    assert flow.payload_sha256 == "payload"  # 未成功：流程保持待确认
    assert session_state[ACTIVE_WORKSPACE_KEY] is old_active
    assert session_state["meia_visual_state"] is old_state
    assert session_state[VISUAL_STRUCTURE_ID_KEY] == old_active.structure_id


class _ImportBoundaryStreamlit:
    """只模拟文件导入边界需要的 Streamlit 表单交互。"""

    def __init__(self, session_state, submitted_labels):
        self.session_state = session_state
        self.submitted_labels = set(submitted_labels)
        self.errors = []
        self.captions = []
        self.clicked = set()
        self.rerun_count = 0

    def form(self, *_args, **_kwargs):
        return nullcontext()

    def container(self):
        return nullcontext()

    def empty(self):
        return self

    def form_submit_button(self, label, *, disabled=False, **_kwargs):
        return not disabled and label in self.submitted_labels

    def checkbox(self, _label, *, disabled=False, key=None, **_kwargs):
        if disabled:
            return bool(self.session_state.get(key, False))
        self.session_state[key] = True
        return True

    def error(self, message):
        self.errors.append(message)

    def info(self, _message):
        return None

    def warning(self, _message):
        return None

    def caption(self, message):
        self.captions.append(message)

    def button(self, _label, *, key=None, **_kwargs):
        return key in self.clicked

    def rerun(self):
        self.rerun_count += 1


def test_periodic_diagnostic_notice_lists_unique_atoms_and_element_pairs():
    context = SimpleNamespace(
        periodic_display=SimpleNamespace(
            diagnostics=(
                PeriodicDisplayDiagnostic(
                    "ambiguous_periodic_attachment",
                    (1, 2, 3),
                    ("b1",),
                    (("O", "Ca"), ("O", "Si")),
                ),
                PeriodicDisplayDiagnostic(
                    "ambiguous_periodic_attachment",
                    (3, 4),
                    ("b2",),
                    (("Ca", "O"),),
                ),
            )
        )
    )

    notice = _periodic_diagnostic_notice(context)

    assert "2 项冲突" in notice
    assert "4 个原子" in notice
    assert "Ca–O、O–Si" in notice
    assert notice.count("Ca–O") == 1
    assert "O–Ca" not in notice
    assert "化学键" in notice
    assert "参与周期整理" in notice
    assert "冲突部分已保守保持原位" in notice


def test_periodic_diagnostic_notice_is_absent_without_diagnostics():
    context = SimpleNamespace(periodic_display=SimpleNamespace(diagnostics=()))

    assert _periodic_diagnostic_notice(context) is None


def test_snapshot_import_flow_remembers_cancelled_payload_until_retried():
    """取消后同一文件不再自动暂存；换文件重新开始；重试才再次暂存。"""
    state = VisualizationState(load_default_style().style)
    first, second = (
        build_workspace_snapshot(Atoms("H", positions=[[0, 0, 0]]), name, state, name, "0.11.0")
        for name in ("first", "second")
    )
    flow = SnapshotImport()
    assert flow.sync(None, None) is SnapshotImportStatus.IDLE

    assert flow.sync(first, "sha-first") is SnapshotImportStatus.PENDING
    assert flow.sync(first, "sha-first") is SnapshotImportStatus.PENDING
    assert flow.payload_sha256 == "sha-first"

    flow.cancel()
    assert flow.sync(first, "sha-first") is SnapshotImportStatus.CANCELLED
    assert flow.pending is None
    assert flow.sync(second, "sha-second") is SnapshotImportStatus.PENDING  # 换文件重新开始

    flow.retry()
    assert flow.sync(second, "sha-second") is SnapshotImportStatus.PENDING
    flow.complete()
    assert flow.sync(second, "sha-second") is SnapshotImportStatus.IDLE
    assert flow.cancelled is False
    assert flow.sync(None, None) is SnapshotImportStatus.IDLE
    assert (flow.payload_sha256, flow.handled_sha256) == (None, None)


def test_reset_reinitialize_consumes_browser_rehydrated_visual_drafts():
    state = {
        RESET_WIDGET_REINITIALIZE_KEY: True,
        "meia_atom_cell_global_scale": 1.2,
        "meia_bond_form_draw": False,
        "meia_cell_periodic_a_end": 2,
        "meia_atom_selection_range": "1",
        "meia_export_form_format": "png",
        "meia_applied_camera": "keep",
    }

    assert _consume_reset_widget_reinitialize(state) is True
    assert state == {
        "meia_export_form_format": "png",
        "meia_applied_camera": "keep",
    }
    assert _consume_reset_widget_reinitialize(state) is False


def test_app_reset_clears_browser_rehydrated_selection_draft():
    """还原后的重跑不得让浏览器把旧选择输入重新写回侧栏。"""
    app, _active = _loaded_app()
    next(
        item for item in app.text_input if item.label == "按序号加入选择"
    ).set_value("1")
    app.button(key="meia_reset_visual_modules").click()
    app.run(timeout=30)

    selection_range = next(
        item for item in app.text_input if item.label == "按序号加入选择"
    )
    assert selection_range.value == ""
    revision = app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY]
    assert app.session_state[
        atom_selection_draft_widget_key(
            "meia_atom_selection_range",
            revision,
        )
    ] == ""


def _viewer_event(app, active, **fields):
    """按当前组件修订伪造一个浏览器回传的 3D 组件事件。"""
    revision = (
        f"{active.structure_id}:{app.session_state['meia_view_revision']}"
        f":sel{app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY]}"
    )
    return {"event_id": "evt-1", "structure_id": active.structure_id, "view_revision": revision, **fields}


def _selected(app):
    return app.session_state[VISUAL_STATE_KEY].atom_selection.selected_atom_indices


def test_reset_invalidates_the_lingering_3d_selection_event():
    """一键还原后，浏览器里仍滞留的旧框选事件不得被立即重放。"""
    app, active = _loaded_app()
    stale = _viewer_event(app, active, event_type="select_atoms", atom_indices=[1])
    app.session_state["meia_3d_viewer"] = stale
    app.run(timeout=30)
    assert _selected(app) == (1,)

    app.button(key="meia_reset_visual_modules").click()
    app.run(timeout=30)
    assert _selected(app) == ()
    # 浏览器仍保留旧事件的值；再次运行也不得重新应用它。
    app.session_state["meia_3d_viewer"] = stale
    app.run(timeout=30)
    assert not app.exception
    assert _selected(app) == ()


def test_applied_preset_view_survives_the_lingering_camera_event():
    """应用风格预设后，滞留的旧“应用视角”事件不得覆盖预设视角。"""
    app, active = _loaded_app()
    stale = _viewer_event(
        app, active, event_type="apply_camera", camera=CameraState(eye=(0.0, 2.0, 0.0)).to_plotly_dict()
    )
    app.session_state["meia_3d_viewer"] = stale
    app.run(timeout=30)
    assert app.session_state["meia_applied_camera"] == CameraState(eye=(0.0, 2.0, 0.0))

    # 等价于导入一份视角不同的风格预设后的会话状态。
    preset_camera = CameraState(eye=(1.0, 1.0, 0.0))
    state = app.session_state[VISUAL_STATE_KEY]
    app.session_state[VISUAL_STATE_KEY] = replace(
        state, style=replace(state.style, view=replace(state.style.view, camera=preset_camera))
    )
    app.session_state["meia_3d_viewer"] = stale
    app.run(timeout=30)

    assert not app.exception
    assert app.session_state["meia_applied_camera"] == preset_camera


def test_english_interface_renders_without_chinese_text():
    app, _active = _loaded_app(Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]), "english.xyz", locale=Locale.EN)
    visible = "".join(
        str(getattr(element, "value", "") or getattr(element, "label", ""))
        for collection in ("title", "markdown", "caption", "subheader", "button")
        for element in getattr(app, collection)
    )
    assert "Interactive 3D Preview" in visible
    assert re.search(r"[\u3400-\u9fff]", visible) is None


def test_in_cell_switches_between_whole_molecules_and_atoms_on_consecutive_submits():
    atoms = Atoms("OH2", positions=[[19.6, 3, 2], [20.56, 3, 2], [19.36, 3.93, 2]],
                  cell=[10] * 3, pbc=True)
    app, active = _loaded_app(atoms)
    original = app.session_state[PREVIEW_ARTIFACT_KEY].key

    def submit(wrap, unwrap):
        app.checkbox(key="meia_cell_periodic_wrap_into_cell").set_value(wrap)
        app.checkbox(key="meia_cell_periodic_unwrap_bonded_groups").set_value(unwrap)
        next(b for b in app.button if b.label == "应用晶胞与周期性设置").click().run(timeout=30)
        assert not app.exception
        scene = json.loads(app.get("component_instance")[0].proto.json_args)["figure"]
        return [point[0] for point in scene["points"]]

    assert submit(True, True) == pytest.approx([9.6, 10.56, 9.36])
    whole = app.session_state[PREVIEW_ARTIFACT_KEY].key
    assert submit(True, False) == pytest.approx([9.6, 0.56, 9.36])
    assert len({original, whole, app.session_state[PREVIEW_ARTIFACT_KEY].key}) == 3
    assert submit(False, True) == pytest.approx([19.6, 20.56, 19.36])
    assert app.session_state[PREVIEW_ARTIFACT_KEY].key == original
    assert active.atoms == atoms


def test_loaded_app_renders_3d_2d_preview_and_downloads():
    """上传后的核心路径：3D 组件、2D 预览与三种下载同时可用。"""
    app, _active = _loaded_app(Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]), "water.xyz")
    assert len(app.get("component_instance")) == 1
    assert any('class="meia-2d-preview"' in item.value for item in app.markdown)
    assert [button.label for button in app.get("download_button")] == [
        "下载通用风格预设", "下载工作状态快照",
    ]
    assert app.button(key="meia_download_images").label == "下载图片"
    assert app.button(key="meia_download_2d_svg").label == "下载 2D SVG"
    assert app.button(key="meia_download_2d_png").label == "下载 2D PNG"
    assert app.button(key="meia_download_2d_pdf").label == "下载 2D PDF"
    assert EXPORT_RECORD_KEY not in app.session_state
    app.button(key="meia_download_images").click().run(timeout=30)
    assert not app.exception
    assert app.session_state[EXPORT_RECORD_KEY].export_bytes.startswith(b"<?xml")
    assert app.session_state[PREVIEW_ARTIFACT_KEY].preview_png.startswith(b"\x89PNG")


def test_failed_export_keeps_the_preview_and_waits_for_a_retry(monkeypatch):
    """预览成功但导出失败：只报一次带原因的错误，预览保留，rerun 不重渲染。"""
    import meia.export as meia_export

    calls = []

    def failing_export(fig, export_format, config=None, *args, **kwargs):
        calls.append(export_format)
        raise RuntimeError("svg writer exploded")

    # 走真实的 export_figure 包装，验证 export.generation_error 保留原因。
    monkeypatch.setattr(meia_export, "_export_figure_unchecked", failing_export)
    app, _active = _loaded_app(Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]), "water.xyz")
    assert any('class="meia-2d-preview"' in item.value for item in app.markdown)
    app.button(key="meia_download_images").click().run(timeout=30)
    assert json.loads(app.get("component_instance")[0].proto.json_args)["export_request"] is None
    assert [item.value for item in app.error] == [
        "无法生成 memory 的 SVG 导出（RuntimeError）：RuntimeError: svg writer exploded。"
    ]
    assert app.session_state[PREVIEW_ARTIFACT_KEY].key is not None
    app.run(timeout=30)
    assert calls == ["svg"]  # 没有 rerun 重渲染
    assert len(app.error) == 1

    app.button(key="meia_retry_export").click()
    app.run(timeout=30)
    assert calls == ["svg", "svg"]  # 重试才重新导出
    assert len(app.error) == 1


class _Upload:
    """st.file_uploader / UploadedFile 的最小替身。"""

    def __init__(self, name, payload):
        self.name = name
        self._payload = payload

    def getvalue(self):
        return self._payload


def test_upload_reads_the_structure_and_skips_unchanged_payloads(monkeypatch, tmp_path):
    source = tmp_path / "water.xyz"
    write(source, Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]))
    payload = source.read_bytes()
    monkeypatch.setattr(app_module, "st", SimpleNamespace(session_state={}))
    resolve = app_module._active_workspace_from_upload

    active, replaced = resolve(_Upload("water.xyz", payload))

    assert replaced is True
    assert (active.origin, active.source_name) == ("upload", "water.xyz")
    assert active.atoms.get_chemical_symbols() == ["H", "O"]
    assert resolve(_Upload("water.xyz", payload)) == (active, False)
    with pytest.raises(LocalizedError):
        resolve(_Upload("notes.txt", payload))
    with pytest.raises(StructureReadError):
        resolve(_Upload("broken.xyz", b"not a structure"))


def test_structure_replacement_requires_fresh_confirmation_and_preserves_selection(monkeypatch):
    # AppTest 1.38 没有上传控件的写入接口，只替换文件来源，保留实际页面和表单。
    files = {"meia_structure_upload": _Upload("old.xyz", b"1\nold\nHe 0 0 0\n")}
    monkeypatch.setattr(st, "file_uploader", lambda *args, key, **kwargs: files.get(key))
    app = _app_test(str(APP_PATH)).run(timeout=30)
    old = app.session_state[ACTIVE_WORKSPACE_KEY]
    assert old.source_name == "old.xyz" and not app.exception
    app.text_input(key=atom_selection_draft_widget_key(
        "meia_atom_selection_range", app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY],
    )).input("1")

    def click(label):
        next(b for b in app.button if b.label == label).click().run(timeout=30)
        assert not app.exception

    def confirm_box():
        return next(c for c in app.checkbox if c.label == "我确认覆盖当前已导入结构")

    click("仅更新选区")
    assert _selected(app) == (0,)
    saved = app.session_state[VISUAL_STATE_KEY]
    poscar = b"sample\n1.0\n8 0 0\n0 8 0\n0 0 8\nH\n1\nDirect\n0 0 0\n"
    files["meia_structure_upload"] = _Upload("POSCAR", poscar)
    app.run(timeout=30)
    assert not confirm_box().value
    click("确认导入构型文件")
    assert any("请先勾选" in w.value for w in app.warning)
    assert app.session_state[ACTIVE_WORKSPACE_KEY] is old
    assert app.session_state[UPLOADED_WORKSPACE_KEY].workspace is old
    assert app.session_state[VISUAL_STATE_KEY] is saved

    confirm_box().check().run(timeout=30)
    files["meia_structure_upload"] = _Upload("POSCAR", poscar.replace(b"\nH\n", b"\nO\n"))
    app.run(timeout=30)
    assert not confirm_box().value
    confirm_box().check()
    click("取消本次构型导入")
    app.run(timeout=30)
    assert app.session_state[ACTIVE_WORKSPACE_KEY] is old and _selected(app) == (0,)
    app.button(key="meia_upload_retry").click().run(timeout=30)
    assert not confirm_box().value
    confirm_box().check()
    click("确认导入构型文件")
    app.run(timeout=30)
    new = app.session_state[ACTIVE_WORKSPACE_KEY]
    assert new.source_name == "POSCAR" and new.atoms.get_chemical_symbols() == ["O"]
    assert not _selected(app) and PENDING_UPLOAD_KEY not in app.session_state
    assert app.session_state[UPLOADED_WORKSPACE_KEY].workspace is new

    files["meia_structure_upload"] = _Upload("next.xyz", b"1\nnew\nHe 0 0 0\n")
    app.run(timeout=30)
    assert not confirm_box().value
    files["meia_structure_upload"] = _Upload("invalid.xyz", b"broken")
    app.run(timeout=30)
    assert not app.exception and app.get("component_instance")
    assert any("invalid.xyz" in e.value and "无法读取" in e.value for e in app.error)
    assert app.session_state[ACTIVE_WORKSPACE_KEY] is new and PENDING_UPLOAD_KEY not in app.session_state


def test_upload_and_snapshot_confirmations_are_independent(monkeypatch):
    files = {"meia_structure_upload": _Upload("first.xyz", b"1\nold\nHe 0 0 0\n")}
    monkeypatch.setattr(st, "file_uploader", lambda *args, key, **kwargs: files.get(key))
    app = _app_test(str(APP_PATH)).run(timeout=30)
    snapshot = build_workspace_snapshot(
        Atoms("C"), "snap.xyz", VisualizationState(load_default_style().style), "snapshot", meia_version,
    )
    files["meia_structure_upload"] = _Upload("second.xyz", b"1\nnew\nH 0 0 0\n")
    files["meia_snapshot_upload"] = _Upload("snapshot.workspace.meia.json", workspace_snapshot_to_json(snapshot).encode())
    app.run(timeout=30)
    upload_box, snapshot_box = [c for c in app.checkbox if c.label == "我确认覆盖当前已导入结构"]
    assert not upload_box.value and not snapshot_box.value
    upload_box.check()
    next(b for b in app.button if b.label == "确认导入工作状态快照").click().run(timeout=30)
    assert app.session_state[ACTIVE_WORKSPACE_KEY].source_name == "first.xyz"
    app.checkbox(key=app_module.SNAPSHOT_CONFIRM_KEY).check()
    next(b for b in app.button if b.label == "确认导入工作状态快照").click().run(timeout=30)
    app.run(timeout=30)
    assert not app.exception and app.session_state[ACTIVE_WORKSPACE_KEY].source_name == "snap.xyz"
    [remaining] = [c for c in app.checkbox if c.label == "我确认覆盖当前已导入结构"]
    assert not remaining.value


def test_workspace_cache_isolates_remote_uploads_and_same_name_versions(monkeypatch, tmp_path):
    from meia.workspace_cache import WorkspaceCache

    monkeypatch.setenv("MEIA_CACHE_DIR", str(tmp_path))
    cache = WorkspaceCache(desktop=False)
    other = WorkspaceCache(desktop=False)
    state = VisualizationState(load_default_style().style)
    for symbol in ("H", "He"):
        active = ActiveWorkspace.from_upload(Atoms(symbol), "same.xyz")
        cache.activate(active)
        cache.save({}, active, state)
    entries = cache.entries("Unspecified")
    assert len(set(entries.values())) == 2
    assert all(label.startswith("Unspecified/same.xyz · ") for label in entries.values())
    assert not other.entries("Unspecified") and not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        cache.read("../outside.workspace.meia.json")
    assert {cache.read(name).structure.symbols for name in entries} == {("H",), ("He",)}


def test_workspace_switch_local_folders_and_atomic_overwrite(monkeypatch, tmp_path):
    from meia.trajectory import picker
    from meia.presets import parse_preset

    monkeypatch.setenv("MEIA_CACHE_DIR", str(tmp_path / "cache"))
    paths = [tmp_path / folder / "POSCAR" for folder in ("界面一", "界面二")]
    for path in paths:
        path.parent.mkdir()
        path.write_text("sample\n1.0\n8 0 0\n0 8 0\n0 0 8\nH\n1\nDirect\n0 0 0\n")
    choices = iter(paths)
    monkeypatch.setattr(picker, "local_desktop", lambda: True)
    monkeypatch.setattr(picker, "choose_file", lambda label: next(choices))
    app = _app_test(str(APP_PATH)).run(timeout=30)

    def choose():
        app.button(key="meia_choose_trajectory").click().run(timeout=30)
        assert not app.error and not app.exception

    def switch(label):
        app.selectbox(key=app_module.SWITCH_KEY).select(label).run(timeout=30)
        assert not app.exception

    choose()
    cache = app.session_state[app_module.WORKSPACE_CACHE_KEY]
    first = cache.directory / cache.current
    assert not first.exists()
    app.text_input(key=atom_selection_draft_widget_key(
        "meia_atom_selection_range", app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY],
    )).input("1")
    next(b for b in app.button if b.label == "仅更新选区").click().run(timeout=30)
    choose()
    assert _selected(app) == (0,) and not first.exists()
    next(c for c in app.checkbox if c.label == "我确认覆盖当前已导入结构").check()
    next(b for b in app.button if b.label == "确认导入构型文件").click().run(timeout=30)
    assert not app.error and not app.exception
    second = cache.directory / cache.current
    assert second != first and not second.exists()
    assert str(tmp_path) not in first.read_text()
    assert parse_preset(first.read_bytes()).state.atom_selection.selected_atom_indices == (0,)
    assert not _selected(app)
    assert set(app.selectbox(key=app_module.SWITCH_KEY).options) == {"界面一/POSCAR", "界面二/POSCAR"}
    switch("界面一/POSCAR")
    assert not app.error and _selected(app) == (0,) and second.exists()
    original = first.read_bytes()
    app.session_state[VISUAL_STATE_KEY] = VisualizationState(load_default_style().style)
    with monkeypatch.context() as ctx:
        def fail_replace(*args):
            raise PermissionError("read-only")

        ctx.setattr("meia.workspace_cache.os.replace", fail_replace)
        switch("界面二/POSCAR")
    assert app.error and cache.current == first.name and first.read_bytes() == original
    assert app.selectbox(key=app_module.SWITCH_KEY).value == "界面一/POSCAR"
    switch("界面二/POSCAR")
    assert not app.error and cache.current == second.name
    assert not parse_preset(first.read_bytes()).state.atom_selection.selected_atom_indices
    assert set(cache.directory.iterdir()) == {first, second}
    first.write_bytes(b"broken")
    switch("界面一/POSCAR")
    assert app.error and cache.current == second.name
    first.write_bytes(original)
    fresh = _app_test(str(APP_PATH)).run(timeout=30)
    fresh.selectbox(key=app_module.SWITCH_KEY).select("界面一/POSCAR").run(timeout=30)
    assert not fresh.error and not fresh.exception and _selected(fresh) == (0,)


def test_workspace_switch_trajectory_after_snapshot_import(monkeypatch, tmp_path):
    from meia.trajectory import picker
    from meia.trajectory.readers import CellOptions

    monkeypatch.setenv("MEIA_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(picker, "local_desktop", lambda: True)
    files = {"meia_structure_upload": _Upload("pos.xyz", b"1\nfirst\nH 0 0 0\n1\nnext\nH 1 0 0\n")}
    monkeypatch.setattr(st, "file_uploader", lambda *args, key, **kwargs: files.get(key))
    app = _app_test(str(APP_PATH)).run(timeout=30)
    cache = app.session_state[app_module.WORKSPACE_CACHE_KEY]
    app.text_input(key="meia_folder_" + cache.current).input("run/step2").run(timeout=30)
    active = app.session_state[ACTIVE_WORKSPACE_KEY]
    opts = CellOptions(fixed=(10., 0., 0., -1., 10., 0., 0., 0., 12.), pbc=(True, True, False))
    app.session_state[ACTIVE_WORKSPACE_KEY] = active.at_frame(1, opts)
    snapshot = build_workspace_snapshot(Atoms("C"), "snap.xyz", VisualizationState(load_default_style().style),
                                        "snapshot", meia_version)
    files["meia_snapshot_upload"] = _Upload("test.workspace.meia.json", workspace_snapshot_to_json(snapshot).encode())
    app.run(timeout=30)
    app.checkbox(key=app_module.SNAPSHOT_CONFIRM_KEY).check()
    next(b for b in app.button if b.label == "确认导入工作状态快照").click().run(timeout=30)
    assert not app.error and not app.exception
    assert app.session_state[ACTIVE_WORKSPACE_KEY].source_name == "snap.xyz"
    assert len(list(cache.directory.iterdir())) == 1
    files.clear()
    app.run(timeout=30)
    app.selectbox(key=app_module.SWITCH_KEY).select("step2/pos.xyz").run(timeout=30)
    assert not app.error and not app.exception
    restored = app.session_state[ACTIVE_WORKSPACE_KEY]
    assert restored.frame == 1 and restored.trajectory.token != active.trajectory.token
    assert restored.atoms.cell[1, 0] == -1. and restored.atoms.pbc.tolist() == [True, True, False]
    assert len(list(cache.directory.iterdir())) == 2
    fresh = _app_test(str(APP_PATH)).run(timeout=30)
    fresh.selectbox(key=app_module.SWITCH_KEY).select("step2/pos.xyz").run(timeout=30)
    assert not fresh.error and not fresh.exception
    assert ACTIVE_WORKSPACE_KEY not in fresh.session_state
    next(c for c in fresh.checkbox if c.label == "仅恢复快照中的静态单帧").check().run(timeout=30)
    assert not fresh.exception and not fresh.error
    assert fresh.session_state[ACTIVE_WORKSPACE_KEY].trajectory is None
    assert fresh.session_state[ACTIVE_WORKSPACE_KEY].atoms.positions[0, 0] == 1.


def test_snapshot_workspace_can_return_to_the_uploaded_structure(monkeypatch, tmp_path):
    """应用快照后，上传器仍是同一载荷时不得被覆盖，并提供返回上传构型的入口。"""
    source = tmp_path / "water.xyz"
    write(source, Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]))
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()
    session_state = {}
    monkeypatch.setattr(app_module, "st", SimpleNamespace(session_state=session_state))
    uploaded, _ = _active_workspace_from_upload(_Upload("water.xyz", payload), digest)
    snapshot_ws = ActiveWorkspace.from_snapshot(
        build_workspace_snapshot(
            Atoms("C", positions=[[0, 0, 0]]), "snap.xyz", VisualizationState(load_default_style().style), "s", "0.11.0"
        )
    )
    session_state[ACTIVE_WORKSPACE_KEY] = snapshot_ws

    # 同一载荷：保持快照为活动结构，但记住上传的工作区以便返回。
    assert _active_workspace_from_upload(_Upload("water.xyz", payload), digest) == (snapshot_ws, False)
    actions = []
    fake = SimpleNamespace(
        session_state=session_state,
        button=lambda _label=None, **kwargs: actions.append(kwargs["key"]) or True,
        rerun=lambda: actions.append("rerun"),
    )
    monkeypatch.setattr(app_module, "st", fake)

    # 活动结构就是上传本身：没有返回入口。
    _offer_upload_restore(uploaded, digest, I18n(Locale.EN))
    assert actions == []
    _offer_upload_restore(snapshot_ws, digest, I18n(Locale.EN))
    _offer_upload_restore(snapshot_ws, "another-payload", I18n(Locale.EN))

    assert actions == ["meia_restore_upload", "rerun"]
    assert session_state[ACTIVE_WORKSPACE_KEY] is snapshot_ws
    assert session_state[PENDING_UPLOAD_KEY].upload.workspace is uploaded
    assert _active_workspace_from_upload(_Upload("water.xyz", payload), digest) == (snapshot_ws, False)
    fake = _ImportBoundaryStreamlit(session_state, {"确认导入构型文件"})
    session_state[VISUAL_STATE_KEY] = VisualizationState(load_default_style().style)
    monkeypatch.setattr(app_module, "st", fake)
    _render_pending_upload(snapshot_ws, load_default_style(), I18n(Locale.ZH_CN))
    assert session_state[ACTIVE_WORKSPACE_KEY] is uploaded
    assert "snap.xyz" not in session_state["meia_notice"]


def test_reset_skips_the_throwaway_topology(monkeypatch):
    """还原只做廉价校验：不构建随后即丢弃的完整拓扑，仍拒绝越界的周期范围。"""
    atoms = Atoms("HO", positions=[[0, 0, 0], [0.96, 0, 0]], cell=[8, 8, 8], pbc=True)
    current = VisualizationState(load_default_style().style)
    baseline = replace(
        _portable_style_with_complete_palette(),
        cell_periodic=CellPeriodicSettings(a=PeriodicRange(0, 2)),
    )
    monkeypatch.setattr(meia_render_topology, "build_render_topology", lambda *a, **k: pytest.fail("full topology"))

    reset = reset_visual_modules_from_style(current, baseline, atoms)

    assert reset.style.cell_periodic.a == PeriodicRange(0, 2)
    assert reset.style.view is current.style.view
    assert reset.atom_selection == AtomSelectionSettings()
    with pytest.raises(LocalizedError, match="50,000"):
        reset_visual_modules_from_style(
            current, replace(baseline, cell_periodic=CellPeriodicSettings(a=PeriodicRange(0, 25_001))), atoms
        )


def test_reset_click_builds_the_topology_once(monkeypatch):
    """点击还原时不再做一次结果被丢弃的全量拓扑解析。"""
    calls = []
    real = meia_render_topology.build_render_topology
    monkeypatch.setattr(
        meia_render_topology, "build_render_topology", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    app, _active = _loaded_app()
    state = app.session_state[VISUAL_STATE_KEY]
    bonds = replace(state.style.bonds, defaults=replace(state.style.bonds.defaults, bond_cutoff=0.5))
    app.session_state[VISUAL_STATE_KEY] = replace(state, style=replace(state.style, bonds=bonds))
    app.run(timeout=30)  # 会话缓存里现在是改动后状态的拓扑
    calls.clear()

    app.button(key="meia_reset_visual_modules").click()
    app.run(timeout=30)

    assert not app.exception
    assert len(calls) == 1  # 只有还原后真正的渲染
    assert app.session_state[VISUAL_STATE_KEY].style.bonds.defaults.bond_cutoff != 0.5
    assert "已还原到最近应用的风格（预设或快照）；尚未应用过时为默认风格。" in [item.value for item in app.success]


def test_import_shows_a_non_blocking_notice_for_other_meia_versions(monkeypatch):
    style = _portable_style_with_complete_palette()
    incoming = style_preset_to_json(
        build_style_preset(VisualizationState(style), "incoming", "0.10.0")
    ).encode("utf-8")
    fake = _ImportBoundaryStreamlit({}, set())
    monkeypatch.setattr(app_module, "st", fake)

    _render_json_imports(None, VisualizationState(style), _Upload("incoming.meia.json", incoming), None, nullcontext())

    assert len(fake.captions) == 1 and "0.10.0" in fake.captions[0] and meia_version in fake.captions[0]
    assert fake.errors == []


def test_style_import_updates_state_and_reset_baseline_only_when_applied(monkeypatch):
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]),
        "active.xyz",
    )
    current = VisualizationState(_portable_style_with_complete_palette())
    incoming_style = replace(
        current.style, atom_cell=replace(current.style.atom_cell, outline_width=0.85),
    )
    incoming = style_preset_to_json(
        build_style_preset(VisualizationState(incoming_style), "incoming", "0.11.0")
    ).encode("utf-8")
    old_baseline = PortableStyle(atom_cell=replace(current.style.atom_cell, outline_width=0.25))
    session_state = {
        RESET_STYLE_BASELINE_KEY: old_baseline,
        APP_LOCALE_KEY: "en",
        APP_LOCALE_SOURCE_KEY: "manual",
    }
    fake = _ImportBoundaryStreamlit(session_state, set())
    monkeypatch.setattr(app_module, "st", fake)

    _render_json_imports(
        active, current, _Upload("incoming.meia.json", incoming), None, nullcontext()
    )
    assert session_state[RESET_STYLE_BASELINE_KEY] is old_baseline
    assert "meia_visual_state" not in session_state

    fake.submitted_labels.add("应用通用风格预设")
    _render_json_imports(
        active, current, _Upload("incoming.meia.json", incoming), None, nullcontext()
    )

    assert session_state[RESET_STYLE_BASELINE_KEY] == incoming_style
    assert session_state["meia_visual_state"].style.atom_cell.outline_width == 0.85
    assert (session_state[APP_LOCALE_KEY], fake.rerun_count) == ("en", 1)


def test_snapshot_import_needs_confirmation_and_replaces_the_workspace(monkeypatch):
    old_active = ActiveWorkspace.from_upload(
        Atoms("H", positions=[[0, 0, 0]]),
        "old.xyz",
    )
    state = VisualizationState(load_default_style().style)
    snapshot = build_workspace_snapshot(
        Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]),
        "snapshot.xyz",
        state,
        "snapshot",
        "0.11.0",
    )
    payload = workspace_snapshot_to_json(snapshot).encode("utf-8")
    baseline = _portable_style_with_complete_palette()
    session_state = {
        ACTIVE_WORKSPACE_KEY: old_active,
        VISUAL_STATE_KEY: state,
        VISUAL_STRUCTURE_ID_KEY: old_active.structure_id,
        RESET_STYLE_BASELINE_KEY: baseline,
    }
    fake = _ImportBoundaryStreamlit(session_state, set())
    monkeypatch.setattr(app_module, "st", fake)
    upload = _Upload("snapshot.workspace.meia.json", payload)

    _render_json_imports(old_active, state, None, upload, nullcontext())
    assert session_state[ACTIVE_WORKSPACE_KEY] is old_active

    fake.submitted_labels.add("确认导入工作状态快照")
    _render_json_imports(old_active, state, None, upload, nullcontext())

    assert session_state[ACTIVE_WORKSPACE_KEY].source_name == "snapshot.xyz"
    assert session_state[ACTIVE_WORKSPACE_KEY].atoms.get_chemical_symbols() == ["H", "O"]
    # 还原基准跟随快照自带的风格。
    assert session_state[RESET_STYLE_BASELINE_KEY] == state.style
    assert fake.rerun_count == 1


def test_cancelled_snapshot_offers_feedback_and_retry(monkeypatch):
    """取消后重选同一文件：明确反馈 + 重试按钮，重试才重新暂存。"""
    state = VisualizationState(load_default_style().style)
    payload = workspace_snapshot_to_json(
        build_workspace_snapshot(Atoms("H", positions=[[0, 0, 0]]), "snapshot.xyz", state, "s", meia_version)
    ).encode("utf-8")
    session_state = {}
    fake = _ImportBoundaryStreamlit(session_state, set())
    monkeypatch.setattr(app_module, "st", fake)
    upload = _Upload("snapshot.workspace.meia.json", payload)
    flow = lambda: session_state[SNAPSHOT_IMPORT_KEY]

    _render_json_imports(None, state, None, upload, nullcontext())  # 暂存
    assert flow().pending is not None and not fake.captions
    fake.submitted_labels.add("取消本次快照导入")
    _render_json_imports(None, state, None, upload, nullcontext())  # 取消
    assert flow().pending is None and fake.rerun_count == 1
    fake.submitted_labels.clear()
    _render_json_imports(None, state, None, upload, nullcontext())  # 同一文件：只反馈
    assert flow().pending is None and fake.captions and fake.rerun_count == 1

    fake.clicked.add("meia_snapshot_retry")
    _render_json_imports(None, state, None, upload, nullcontext())  # 重试
    assert fake.rerun_count == 2
    _render_json_imports(None, state, None, upload, nullcontext())  # 重新暂存
    assert flow().pending is not None and flow().payload_sha256 is not None


class _DownloadStreamlit:
    def __init__(self):
        self.downloads = []
        self.errors = []
        self.session_state = {}

    def download_button(self, **kwargs):
        self.downloads.append(kwargs)

    def error(self, message):
        self.errors.append(message)

    def caption(self, message):
        pass


def test_sidebar_json_downloads_are_independent_of_images(monkeypatch):
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]),
        "fixture.xyz",
    )
    state = VisualizationState(load_default_style().style)
    fake = _DownloadStreamlit()
    monkeypatch.setattr(app_module, "st", fake)
    zh = I18n(Locale.ZH_CN)
    monkeypatch.setattr(meia_preview, "st", fake)
    render_export_downloads(nullcontext(), active, state, "   ", zh)
    assert [item["label"] for item in fake.downloads] == ["下载通用风格预设", "下载工作状态快照"]
    assert [item["file_name"] for item in fake.downloads] == [
        "meia-visual-state.style.meia.json", "meia-visual-state.workspace.meia.json",
    ]
    assert all(b'"schema_version": 7' in item["data"] for item in fake.downloads)
    assert fake.errors == []


def test_download_json_bytes_are_cached_until_the_state_changes(monkeypatch):
    """风格与快照 JSON 只在结构、状态指纹、导出名或版本变化时重新序列化。"""
    active = ActiveWorkspace.from_upload(Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]), "fixture.xyz")
    state = VisualizationState(load_default_style().style)
    fake = _DownloadStreamlit()
    monkeypatch.setattr(meia_preview, "st", fake)
    builds = []
    real = meia_preview.cached_download_bytes

    def counting(session_state, *args):
        builds.append(1)
        return real(session_state, *args)

    monkeypatch.setattr(meia_preview, "cached_download_bytes", counting)
    for _ in range(3):
        render_export_downloads(nullcontext(), active, state, "name", I18n(Locale.ZH_CN))
    assert builds == [1, 1, 1]
    assert fake.downloads[1]["data"] == fake.downloads[3]["data"] == fake.downloads[5]["data"]
    session_state = fake.session_state
    _, first = real(session_state, active, state, "n", "0.11.0")
    assert real(session_state, active, state, "n", "0.11.0")[1] == first
    selected = replace_atom_selection(state, AtomSelectionSettings(selected_atom_indices=(0,)))
    assert real(session_state, active, selected, "n", "0.11.0")[1] != first
    style_n = real(session_state, active, state, "n", "0.11.0")[0]
    assert real(session_state, active, state, "other", "0.11.0")[0] != style_n


def _download_args(app, key):
    app.button(key=key).click().run(timeout=30)
    assert not app.exception
    proto = app.get("component_instance")[0].proto
    args = json.loads(proto.json_args)
    data = next((b.bytes for b in proto.special_args if b.key == "export_2d_bytes"), None)
    return args, data


def test_export_view_switches_gate_images_independently():
    app, _active = _loaded_app()
    assert app.checkbox(key="meia_export_form_3d").value
    assert app.checkbox(key="meia_export_form_2d").value
    args, data = _download_args(app, "meia_download_images")
    assert args["export_request"]["three_d"] and args["export_request"]["format"] == "svg"
    assert data.startswith(b"<?xml")
    app.checkbox(key="meia_export_form_2d").uncheck().run(timeout=30)
    assert not app.exception
    assert not any(b.key == "meia_download_2d_png" for b in app.button)
    args, data = _download_args(app, "meia_download_images")
    assert data is None and args["export_request"]["three_d"]
    app.checkbox(key="meia_export_form_2d").check()
    app.checkbox(key="meia_export_form_3d").uncheck().run(timeout=30)
    args, data = _download_args(app, "meia_download_images")
    assert not args["export_request"]["three_d"] and data.startswith(b"<?xml")
    app.checkbox(key="meia_export_form_2d").uncheck().run(timeout=30)
    assert app.button(key="meia_download_images").disabled


def test_apply_measurements_without_camera_motion_and_keep_download_independent():
    app, active = _loaded_app(Atoms("HOH", positions=[[1, 0, 0], [0, 0, 0], [0, 0, 1]]))
    original = app.session_state[PREVIEW_ARTIFACT_KEY]
    camera = app.session_state["meia_applied_camera"].to_plotly_dict()
    specs = [{"id": i, "mic": False, "atomNumbers": True, "keys": [[k, 0, 0, 0] for k in rows]}
             for i, rows in ((1, [0, 1]), (3, [0, 1, 2]))]

    def apply(event_id, records):
        app.session_state["meia_3d_viewer"] = _viewer_event(
            app, active, event_id=event_id, event_type="apply_camera", camera=camera, measurements=records)
        app.run(timeout=30)
        assert not app.exception
        return app.session_state[PREVIEW_ARTIFACT_KEY]

    marked = apply("both", specs)
    assert not app.error
    assert marked.preview_png != original.preview_png
    assert [rec.spec() for rec in marked.measurements] == specs
    args, clean = _download_args(app, "meia_download_2d_svg")
    assert args["applied_measurements"] == specs and b"meia-measurement" not in clean
    assert app.session_state[PREVIEW_ARTIFACT_KEY] == marked
    bad = [dict(specs[0], mic=True)]  # No periodic axes.
    assert apply("invalid", bad) == marked and app.error
    assert app.session_state["meia_processed_viewer_event_id"] == "both"
    reduced = apply("distance", specs[:1])
    assert reduced.preview_png != marked.preview_png
    assert apply("clear", []).preview_png == original.preview_png


def test_apply_marks_refreshes_manual_preview_once_and_handles_clear(monkeypatch):
    # 用很低的阈值进入大体系路径，避免在测试中构造数千个图元。
    monkeypatch.setattr(meia_preview, "MANUAL_2D_ARTIST_THRESHOLD", 1)
    app, active = _loaded_app()
    assert PREVIEW_ARTIFACT_KEY not in app.session_state
    camera = app.session_state["meia_applied_camera"].to_plotly_dict()
    record = {"id": 1, "mic": False, "keys": [[0, 0, 0, 0], [1, 0, 0, 0]]}
    for event_id, specs in (("apply", [record]), ("clear", [])):
        app.session_state["meia_3d_viewer"] = _viewer_event(
            app, active, event_id=event_id, event_type="apply_camera", camera=camera, measurements=specs)
        app.run(timeout=30)
        assert not app.exception and not app.error
        artifact = app.session_state[PREVIEW_ARTIFACT_KEY]
        assert len(artifact.measurements) == len(specs)
        app.run(timeout=30)
        assert app.session_state[PREVIEW_ARTIFACT_KEY] is artifact


def test_marked_2d_export_requests_live_records_and_isolates_clean_cache():
    app, _ = _loaded_app(Atoms("HOH", positions=[[1, 0, 0], [0, 0, 0], [0, 0, 1]]))
    key = "meia_export_form_measurements"
    assert not app.checkbox(key=key).value
    _, clean = _download_args(app, "meia_download_2d_svg")
    assert b"meia-measurement" not in clean
    app.checkbox(key=key).check()
    args, data = _download_args(app, "meia_download_images")
    request = args["export_request"]
    assert data is None and request["collect_measurements"]
    specs = [{"id": i, "mic": False, "atomNumbers": True, "keys": [[k, 0, 0, 0] for k in rows]}
             for i, rows in ((1, [0, 1]), (3, [0, 1, 2]))]
    app.session_state["meia_3d_viewer"] = {
        "event_type": "measurement_export", "event_id": request["id"], "measurements": specs}
    app.run(timeout=30)
    assert not app.exception and not app.error
    proto = app.get("component_instance")[0].proto
    response = json.loads(proto.json_args)["export_request"]
    assert response["three_d"] and response["measurements"] == specs
    svg = next(b.bytes for b in proto.special_args if b.key == "export_2d_bytes")
    assert b"meia-measurement-1-label" in svg and b"meia-measurement-3-arc-ink" in svg
    assert b"meia-measurement-3-leader-ink" in svg
    assert svg.count(b"meia-atom-number-2-label") == 1
    assert b"meia-atom-number-3-label" in svg
    assert b"meia-measurement-2" not in svg
    app.run(timeout=30)
    assert json.loads(app.get("component_instance")[0].proto.json_args)["export_request"] is None
    app.checkbox(key=key).uncheck()
    _, clean = _download_args(app, "meia_download_2d_svg")
    assert b"meia-measurement" not in clean


def test_export_format_dpi_and_quick_buttons():
    from io import BytesIO
    from PIL import Image

    app, _ = _loaded_app()
    app.selectbox(key="meia_export_form_format").select("PDF")
    app.number_input(key="meia_export_form_dpi").set_value(150)
    next(b for b in app.button if b.label == "应用导出设置").click().run(timeout=30)
    args, data = _download_args(app, "meia_download_images")
    assert args["export_request"]["format"] == "pdf" and data.startswith(b"%PDF")
    assert args["export_dpi"] == 150
    args, data = _download_args(app, "meia_download_2d_pdf")
    assert not args["export_request"]["three_d"] and data.startswith(b"%PDF")
    args, data = _download_args(app, "meia_download_2d_png")
    assert not args["export_request"]["three_d"] and args["export_request"]["format"] == "png"
    with Image.open(BytesIO(data)) as image:
        assert image.info["dpi"] == pytest.approx((150,150), abs=.02)
    args, data = _download_args(app, "meia_download_2d_svg")
    assert not args["export_request"]["three_d"] and data.startswith(b"<?xml")
    assert app.session_state[VISUAL_STATE_KEY].style.export.format == "pdf"
    app.selectbox(key="meia_export_form_format").select("SVG")
    next(b for b in app.button if b.label == "应用导出设置").click().run(timeout=30)
    args, data = _download_args(app, "meia_download_images")
    assert args["export_request"]["format"] == "svg" and data.startswith(b"<?xml")


def test_atom_controls_apply_independent_colors_and_restore_only_3d():
    app, _ = _loaded_app()
    app.color_picker(key="meia_atom_cell_3d_color_O").set_value("#336699")
    app.color_picker(key="meia_atom_cell_color_O").set_value("#996633")
    app.slider(key="meia_atom_cell_brightness").set_value(86)
    app.slider(key="meia_atom_cell_fade").set_value(24)
    next(b for b in app.button if b.label == "应用原子设置").click().run()
    assert not app.exception
    settings = app.session_state[VISUAL_STATE_KEY].style.atom_cell
    assert settings.element_colors["O"] == "#996633"
    assert settings.element_colors_3d["O"] == "#336699"
    assert (settings.brightness_3d, settings.depth_fade) == (.86, .24)
    # Streamlit 1.38 AppTest may retain the pre-rerun form alongside the new
    # one. Reconcile the widget tree before targeting the next submit button.
    app.run()
    next(b for b in app.button if b.label == "恢复 3D 配色和光照").click().run()
    assert not app.exception
    restored = app.session_state[VISUAL_STATE_KEY].style.atom_cell
    assert restored.element_colors["O"] == "#996633"
    assert restored.element_colors_3d == {}
    assert (restored.brightness_3d, restored.depth_fade) == (.97, .24)


def test_hide_picked_replicas_clear_and_restore_independently():
    app, active = _loaded_app(Atoms("Ca", positions=[[1, 1, 1]], cell=[5, 5, 5], pbc=True))
    state = app.session_state[VISUAL_STATE_KEY]
    periodic = replace(state.style.cell_periodic, b=PeriodicRange(-1, 1))
    app.session_state[VISUAL_STATE_KEY] = replace(state, style=replace(state.style, cell_periodic=periodic))
    app.session_state["meia_3d_viewer"] = _viewer_event(
        app, active, event_type="select_atoms", atom_indices=[0], atom_replicas=[[0, 0, -1, 0], [0, 0, 0, 0]])
    app.run(timeout=30)

    def submit(label):
        next(b for b in app.button if b.label == label).click().run(timeout=30)
        assert not app.exception and not app.error
        app.run(timeout=30)
        return app.session_state[VISUAL_STATE_KEY].atom_selection

    def key(field):
        return atom_selection_draft_widget_key(
            "meia_atom_selection_" + field, app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY])

    assert len(app.session_state[VISUAL_STATE_KEY].atom_selection.selected_replicas) == 2
    app.checkbox(key=key("change_visibility")).check()
    assert len(submit("应用原子操作").hidden_atoms) == 2
    app.checkbox(key=key("clear")).check()
    cleared = submit("仅更新选区")
    assert not cleared.selected_atom_indices and not cleared.selected_replicas
    picker = next(w for w in app.multiselect if w.label == "选择要恢复的原子或镜像")
    assert set(picker.options) == {"Ca #1 · 主晶胞 [0, 0, 0]", "Ca #1 · 周期镜像 [0, -1, 0]"}
    picker.set_value(["Ca #1 · 周期镜像 [0, -1, 0]"])
    assert submit("恢复选中项").hidden_instances == {(0, (0, 0, 0))}
    assert not submit("全部恢复").hidden_atoms

    app.session_state["meia_3d_viewer"] = _viewer_event(
        app, active, event_id="evt-2", event_type="select_atoms", atom_indices=[0], atom_replicas=[[0, 0, -1, 0]])
    app.run(timeout=30)
    app.checkbox(key=key("change_visibility")).check()
    assert submit("应用原子操作").hidden_instances == {(0, (0, -1, 0))}
    restored = submit("全部恢复")
    assert restored.selected_replicas == ((0, (0, -1, 0)),)
    assert app.multiselect(key=key("indices")).value == [0]


def test_exclude_3d_selection_from_fade_then_clear_and_restore_by_number():
    app, active = _loaded_app()
    app.session_state["meia_3d_viewer"] = _viewer_event(
        app, active, event_type="select_atoms", atom_indices=[1])
    app.run(timeout=30)

    def key(field):
        return atom_selection_draft_widget_key(
            "meia_atom_selection_" + field, app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY])

    def submit():
        next(b for b in app.button if b.label == "应用原子操作").click().run(timeout=30)
        assert not app.exception
        app.run(timeout=30)
        assert not app.exception
        return app.session_state[VISUAL_STATE_KEY].atom_selection

    app.selectbox(key=key("fade")).select("exempt")
    assert submit().fade_exempt_indices == (1,)
    assert app.selectbox(key=key("fade")).value == "unchanged"
    app.checkbox(key=key("clear")).check()
    cleared = submit()
    assert cleared.selected_atom_indices == () and cleared.fade_exempt_indices == (1,)
    assert any("免远景淡化共 1 个原子（O #2）" in c.value for c in app.caption)
    app.text_input(key=key("range")).input("2")
    app.selectbox(key=key("fade")).select("restore")
    assert submit().fade_exempt_indices == ()


def test_applying_only_a_zoom_keeps_the_selection_and_updates_2d():
    app, active = _loaded_app()
    app.session_state["meia_3d_viewer"] = _viewer_event(
        app, active, event_type="select_atoms", atom_indices=[1])
    app.run(timeout=30)
    camera = app.session_state["meia_applied_camera"]
    app.session_state["meia_3d_viewer"] = _viewer_event(
        app, active, event_type="apply_camera", camera=camera.to_plotly_dict(),
        viewport=dict(origin=[0,0,0], pan=[.2,-.15], width=1.8, height=1.2))
    app.run(timeout=30)
    assert not app.exception
    state = app.session_state[VISUAL_STATE_KEY]
    assert state.viewport.pan == (.2, -.15)
    assert state.atom_selection.selected_atom_indices == (1,)
    assert state.style.view.camera == camera


def test_element_selection_can_be_copied_to_existing_custom_surface():
    atoms = Atoms("O3Si", positions=[[1, 1, 3], [1, 4, 3], [4, 1, 3], [2, 2, 1]], cell=[6, 6, 12], pbc=True)
    app, _ = _loaded_app(atoms)
    group = app.selectbox(key="meia_surface_group_density")
    assert group.options == ["全部水氧", "表层水氧", "自定义原子"]
    elements = next(w for w in app.multiselect if w.label == "按元素选择（可多选）")
    assert elements.options == ["O (3)", "Si (1)"]
    elements.set_value(["O"])
    next(b for b in app.button if b.label == "应用原子操作").click().run(timeout=30)
    assert _selected(app) == (0, 1, 2)
    app.selectbox(key="meia_surface_mode").select("fit").run(timeout=30)
    app.selectbox(key="meia_surface_group_fit").select("custom").run(timeout=30)
    app.button(key="meia_action_surface_copy").click().run(timeout=30)
    assert app.text_input(key="meia_surface_ids").value == "1, 2, 3"
    app.checkbox(key="meia_surface_show").check()
    detail = app.selectbox(key="meia_surface_svg_detail")
    assert "2D / 3D" in detail.label
    detail.select("fine")
    next(b for b in app.button if b.label == "应用曲面设置").click().run(timeout=30)
    assert not app.exception
    surface = app.session_state[VISUAL_STATE_KEY].surface
    assert surface.enabled and surface.group == "custom" and surface.indices == (0, 1, 2)
    assert surface.svg_detail == "fine"
    assert any("三角面片" in caption.value for caption in app.caption)
    app.selectbox(key="meia_surface_svg_detail").select("editable")
    next(b for b in app.button if b.label == "应用曲面设置").click().run(timeout=30)
    assert not app.exception
    assert app.session_state[VISUAL_STATE_KEY].surface == replace(surface, svg_detail="editable")


def test_select_by_element_replaces_or_extends_the_selection():
    app, active = _loaded_app(Atoms("HOH", positions=[[0, 0, 0], [1, 0, 0], [1, 1, 0]]))
    app.session_state["meia_3d_viewer"] = _viewer_event(
        app, active, event_type="select_atoms", atom_indices=[1])
    app.run(timeout=30)
    assert _selected(app) == (1,)

    def key(field):
        return atom_selection_draft_widget_key(
            "meia_atom_selection_" + field, app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY])

    def submit():
        next(b for b in app.button if b.label == "应用原子操作").click().run(timeout=30)
        assert not app.exception
        app.run(timeout=30)
        assert not app.exception

    app.checkbox(key=key("only_elements")).check()
    next(b for b in app.button if b.label == "应用原子操作").click().run(timeout=30)
    assert any("至少选择一种元素" in msg.value for msg in app.error)
    assert _selected(app) == (1,)
    app.multiselect(key=key("elements")).set_value(["H"])
    submit()
    assert _selected(app) == (0, 2)
    assert app.multiselect(key=key("indices")).value == [0, 2]
    assert not app.checkbox(key=key("only_elements")).value
    assert app.multiselect(key=key("elements")).value == []
    app.multiselect(key=key("elements")).set_value(["O"])
    submit()
    assert _selected(app) == (0, 1, 2)


def test_species_table_and_batch_selection_can_skip_or_apply_atom_operations():
    atoms = Atoms(
        "OH2OH2H3ONO3",
        positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0],
                   [0, 0, 4], [0.96, 0, 4], [-0.24, 0.93, 4],
                   [1, 0, 8], [-0.5, 0.86, 8], [-0.5, -0.86, 8], [0, 0, 8],
                   [0, 0, 12], [1.3, 0, 12], [-0.65, 1.1, 12], [-0.65, -1.1, 12]],
    )
    app, _ = _loaded_app(atoms)

    def key(field):
        return atom_selection_draft_widget_key(
            "meia_atom_selection_" + field, app.session_state[ATOM_SELECTION_DRAFT_REVISION_KEY])

    def table():
        tables = (json.loads(chart.proto.spec)["data"][0] for chart in app.get("plotly_chart"))
        return next(t["cells"]["values"] for t in tables if t["header"]["values"][0] == "类别")

    def submit(label):
        next(b for b in app.button if b.label == label).click().run(timeout=30)
        assert not app.exception and not app.error
        app.run(timeout=30)
        return app.session_state[VISUAL_STATE_KEY].atom_selection

    assert table() == [["H₂O", "H₃O⁺", "NO₃⁻"], [2, 1, 1], [6, 4, 4], [0, 0, 0]]
    app.checkbox(key=key("change_visibility")).check()
    app.multiselect(key=key("species")).set_value(["H3O+", "NO3-"])
    ions = submit("仅更新选区")
    assert ions.selected_atom_indices == tuple(range(6, 14))
    assert not ions.hidden_atoms and table()[-1] == [0, 4, 4]
    assert app.multiselect(key=key("species")).value == []

    app.multiselect(key=key("species")).set_value(["H2O"])
    app.checkbox(key=key("only_elements")).check()
    water = submit("应用原子操作")
    assert water.selected_atom_indices == tuple(range(6))
    assert {item.atom_index for item in water.hidden_atoms} == set(range(6))
    assert table()[-1] == [6, 0, 0]
    app.multiselect(key=key("species")).set_value(["NO3-"])
    app.multiselect(key=key("elements")).set_value(["N"])
    assert submit("仅更新选区").selected_atom_indices == (*range(6), *range(10, 14))


def test_trajectory_cell_and_in_cell_refresh_only_read_the_displayed_frame(monkeypatch):
    from meia.trajectory.readers import Trajectory

    xyz = b"2\nframe\nO 10.2 1 1\nH 11.16 1 1\n" * 40
    files = {"meia_structure_upload": _Upload("pos.xyz", xyz)}
    monkeypatch.setattr(st, "file_uploader", lambda *args, key, **kwargs: files.get(key))
    reads = []
    raw = Trajectory.raw

    def record_read(self, index):
        reads.append(index)
        return raw(self, index)

    monkeypatch.setattr(Trajectory, "raw", record_read)
    app = _app_test(str(APP_PATH)).run(timeout=30)
    active = app.session_state[ACTIVE_WORKSPACE_KEY]
    prefix = "meia_basis_" + active.trajectory.token
    app.session_state[ACTIVE_WORKSPACE_KEY] = active.at_frame(17)
    reads.clear()
    files[prefix + "_file"] = _Upload("cell.inp", b"&CELL\n A 10 0 0\n B -0.04 12 0\n C 0 0 14\n&END CELL")
    app.radio(key=prefix + "_mode").set_value("file").run(timeout=30)
    next(b for b in app.button if b.label == "应用晶胞与周期方向").click().run(timeout=30)
    assert app.session_state[ACTIVE_WORKSPACE_KEY].atoms.pbc.all()
    app.checkbox(key="meia_cell_periodic_wrap_into_cell").check()
    next(b for b in app.button if b.label == "应用晶胞与周期性设置").click().run(timeout=30)
    assert not app.exception and not app.error
    args = json.loads(app.get("component_instance")[0].proto.json_args)
    assert args["trajectory"]["index"] == 17 and args["trajectory"]["total"] == 40
    assert args["figure"]["points"][0][0] == pytest.approx(.2)
    assert set(reads) == {17}


def test_local_trajectory_snapshot_relink_from_a_fresh_session(monkeypatch, tmp_path):
    from meia.trajectory import picker
    from meia.workspace import DOWNLOAD_BYTES_KEY

    monkeypatch.setenv("MEIA_CACHE_DIR", str(tmp_path / "cache"))
    selected = tmp_path / "local path.xyz"
    selected.write_bytes(b"1\nfirst\nH 0 0 0\n1\nnext\nH 1 0 0\n")
    files = {}
    monkeypatch.setattr(st, "file_uploader", lambda *args, key, **kwargs: files.get(key))
    monkeypatch.setattr(picker, "local_desktop", lambda: True)
    monkeypatch.setattr(picker, "choose_file", lambda label: selected)
    app = _app_test(str(APP_PATH)).run(timeout=30)
    app.button(key="meia_choose_trajectory").click().run(timeout=30)
    assert not app.exception and not app.error
    original = app.session_state[ACTIVE_WORKSPACE_KEY]
    assert original.trajectory.source == selected
    data = app.session_state[DOWNLOAD_BYTES_KEY].workspace_bytes
    files["meia_snapshot_upload"] = _Upload("local.workspace.meia.json", data)

    def button(label):
        return next(b for b in restored.button if b.label == label)

    restored = _app_test(str(APP_PATH)).run(timeout=30)
    assert button("确认导入工作状态快照").disabled
    selected = selected.rename(tmp_path / "moved.xyz")
    button("重新选择原轨迹文件").click().run(timeout=30)
    assert not button("确认导入工作状态快照").disabled
    restored.checkbox(key=app_module.SNAPSHOT_CONFIRM_KEY).check()
    button("确认导入工作状态快照").click().run(timeout=30)
    assert not restored.exception and not restored.error
    linked = restored.session_state[ACTIVE_WORKSPACE_KEY]
    assert linked.origin == "snapshot" and linked.trajectory.source == selected
    assert linked.at_frame(1).atoms.positions[0, 0] == 1.


def test_lammps_sibling_suggestion_can_be_edited_and_remembered(monkeypatch, tmp_path):
    from meia.trajectory import picker

    monkeypatch.setenv("MEIA_CACHE_DIR", str(tmp_path / "cache"))
    first = tmp_path / "all.lammpstrj"
    first.write_text("ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n"
                     "0 10\n0 10\n0 10\nITEM: ATOMS id type x y z\n1 2 1 2 3\n2 1 3 4 5\n")
    second = tmp_path / "other" / first.name
    second.parent.mkdir()
    second.write_bytes(first.read_bytes())
    (tmp_path / "input.lammps").write_text("pair_coeff * * H O\n")
    choices = iter([first, second])
    monkeypatch.setattr(picker, "local_desktop", lambda: True)
    monkeypatch.setattr(picker, "choose_file", lambda label: next(choices))
    app = _app_test(str(APP_PATH)).run(timeout=30)

    def choose():
        app.button(key="meia_choose_trajectory").click().run(timeout=30)
        assert not app.error and not app.exception
        return next(i for i in app.text_input if i.label.startswith("类型 "))

    field = choose()
    assert field.value == "H O"
    assert any("input.lammps" in c.value for c in app.caption)
    field.input("C O")
    next(i for i in app.checkbox if "本次会话" in i.label).check()
    next(i for i in app.button if i.label == "确认元素映射").click().run(timeout=30)
    assert app.session_state[ACTIVE_WORKSPACE_KEY].trajectory.mapping == {1: "C", 2: "O"}
    assert choose().value == "C O"


def test_static_structure_analysis_exposes_both_distributions_and_csv():
    atoms = Atoms("HO", positions=[[0., 0., 0.], [1., 0., 0.]], cell=[10]*3, pbc=True)
    app, _ = _loaded_app(atoms)
    menu = next(box for box in app.selectbox if box.label == "分析类型")
    assert menu.options == ["径向分布函数 RDF", "原子数密度分布"]
    for mode in ("rdf", "density"):
        if mode == "density":
            next(box for box in app.selectbox if box.label == "分析类型").select(mode).run(timeout=30)
        next(button for button in app.button if button.label == "计算曲线").click().run(timeout=30)
        assert not app.error and not app.exception
        traces = [row for chart in app.get("plotly_chart") for row in json.loads(chart.proto.spec)["data"]
                  if row["type"] == "scatter"]
        assert len(traces) == 1 and len(traces[0]["x"]) == 100
        assert traces[0]["name"] == ("H–O" if mode == "rdf" else "全部原子")
        assert "下载曲线数据 CSV" in [b.label for b in app.get("download_button")]


def test_reloaded_trajectory_accepts_surface_apply_and_keeps_frame(monkeypatch, tmp_path):
    """A running Streamlit tab can outlive the workspace class used to index a trajectory."""
    from meia import workspace
    from meia.trajectory import controls
    from meia.trajectory.readers import CellOptions

    sites = [(x, y, z) for x in (1., 4.) for y in (1., 4.) for z in (3., 6., 9.)]
    atoms = Atoms("OHH" * len(sites), cell=[6, 6, 18], pbc=True,
                  positions=[(x + dx, y + dy, z) for x, y, z in sites
                             for dx, dy in ((0., 0.), (.96, 0.), (-.24, .93))])
    path = tmp_path / "slab.extxyz"
    write(path, [atoms, atoms], format="extxyz")
    monkeypatch.setattr(controls, "local_source", lambda _: path)
    app = _app_test(str(APP_PATH)).run(timeout=30)
    initial = app.session_state[ACTIVE_WORKSPACE_KEY]
    options = CellOptions(pbc=(True, True, False))
    app.session_state[ACTIVE_WORKSPACE_KEY] = initial.at_frame(1, options)

    class ReloadedWorkspace(ActiveWorkspace):
        pass

    monkeypatch.setattr(workspace, "ActiveWorkspace", ReloadedWorkspace)
    monkeypatch.setattr(controls, "ActiveWorkspace", ReloadedWorkspace)
    app.run(timeout=30)
    app.checkbox(key="meia_surface_show").check()
    next(b for b in app.button if b.label == "应用曲面设置").click().run(timeout=30)
    assert not app.exception and not app.error
    assert app.session_state[VISUAL_STATE_KEY].surface.enabled
    active = app.session_state[ACTIVE_WORKSPACE_KEY]
    assert active.view_id == initial.view_id and active.frame == 1
    assert active.cell_options.pbc == (True, True, False)
    assert app.session_state["meia_md_index"][1] is active.trajectory
    args = json.loads(app.get("component_instance")[0].proto.json_args)
    assert args["figure"]["surface"]["faces"] and args["trajectory"]["animatedSurface"]

    # Reload the reader and visual types too. The cached JSON is still valid,
    # but the Python objects behind it no longer pass isinstance checks.
    class NewReader(controls.Trajectory):
        pass

    class NewWorkspace(ReloadedWorkspace):
        pass

    monkeypatch.setattr(controls, "Trajectory", NewReader)
    monkeypatch.setattr(workspace, "ActiveWorkspace", NewWorkspace)
    monkeypatch.setattr(controls, "ActiveWorkspace", NewWorkspace)
    app.session_state[VISUAL_STATE_KEY] = SimpleNamespace()
    app.run(timeout=30)
    assert not app.exception and not app.error
    recovered = app.session_state[ACTIVE_WORKSPACE_KEY]
    assert isinstance(recovered.trajectory, NewReader)
    assert recovered.view_id == initial.view_id and recovered.frame == 1
    assert app.session_state[VISUAL_STATE_KEY].surface.enabled
    assert any("三角面片" in caption.value for caption in app.caption)
