"""Streamlit 页面：AppTest 冒烟流程与关键会话边界。"""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import write
from streamlit.testing.v1 import AppTest

import app as app_module
from app import (
    ACTIVE_WORKSPACE_KEY,
    ATOM_SELECTION_DRAFT_REVISION_KEY,
    PENDING_SNAPSHOT_HASH_KEY,
    PREVIEW_ARTIFACT_KEY,
    RESET_STYLE_BASELINE_KEY,
    RESET_WIDGET_REINITIALIZE_KEY,
    SNAPSHOT_CONFIRMATION_KEY,
    SNAPSHOT_CONFIRMATION_RESET_KEY,
    VISUAL_STRUCTURE_ID_KEY,
    _commit_confirmed_snapshot,
    _consume_reset_widget_reinitialize,
    _consume_snapshot_confirmation_reset,
    _periodic_diagnostic_notice,
    _render_export_downloads,
    _render_json_imports,
    _reset_snapshot_confirmation_for_payload,
    atom_selection_draft_widget_key,
)
from meia.style import AtomSelectionSettings, AtomCellSettings, PortableStyle
from meia.i18n import APP_LOCALE_KEY, APP_LOCALE_SOURCE_KEY, Locale, LocalizedError
from meia.io import StructureReadError
from meia.periodic_display import CellPeriodicSettings, PeriodicDisplayDiagnostic, PeriodicRange
from meia.presets import PresetError, load_default_style, style_preset_to_json, workspace_snapshot_to_json
from meia.preview import PreviewArtifact, PreviewKey
from meia.sidebar import VISUAL_STATE_KEY
from meia.view_state import CameraState
from meia.state import VisualizationState
from meia.workspace import ActiveWorkspace, build_style_preset, build_workspace_snapshot, stage_snapshot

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


def _portable_style_with_complete_palette(**changes):
    """为严格预设边界构造与默认 JSON 无关的完整调色板。"""
    atom_cell = AtomCellSettings(
        element_colors={symbol: "#808080" for symbol in chemical_symbols[1:119]}
    )
    return replace(PortableStyle(atom_cell=atom_cell), **changes)


def test_snapshot_commit_preserves_old_session_values_when_validation_rejects():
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
    pending = stage_snapshot(
        build_workspace_snapshot(
            snapshot_atoms,
            "too-large.legacy",
            invalid_state,
            "too-large",
            "0.8.0",
        )
    )

    with pytest.raises(PresetError, match="50,000"):
        _commit_confirmed_snapshot(session_state, pending, confirmed=True)

    assert session_state[ACTIVE_WORKSPACE_KEY] is old_active
    assert session_state["meia_visual_state"] is old_state
    assert session_state[VISUAL_STRUCTURE_ID_KEY] == old_active.structure_id


class _ImportBoundaryStreamlit:
    """只模拟 JSON 导入边界需要的 Streamlit 表单交互。"""

    def __init__(self, session_state, submitted_labels):
        self.session_state = session_state
        self.submitted_labels = set(submitted_labels)
        self.errors = []
        self.rerun_count = 0

    def form(self, *_args, **_kwargs):
        return nullcontext()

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

    def rerun(self):
        self.rerun_count += 1


class _JsonUpload:
    def __init__(self, name, payload):
        self.name = name
        self._payload = payload

    def getvalue(self):
        return self._payload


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


def test_new_snapshot_requires_a_fresh_overwrite_confirmation():
    """取消后或换文件时，不得沿用上一份快照的覆盖确认。"""
    state = {
        PENDING_SNAPSHOT_HASH_KEY: "first-payload",
        SNAPSHOT_CONFIRMATION_KEY: True,
    }

    changed = _reset_snapshot_confirmation_for_payload(
        state,
        "second-payload",
    )

    assert changed is True
    assert state[SNAPSHOT_CONFIRMATION_KEY] is False

    state[SNAPSHOT_CONFIRMATION_KEY] = True
    state[SNAPSHOT_CONFIRMATION_RESET_KEY] = True
    _consume_snapshot_confirmation_reset(state)
    assert state[SNAPSHOT_CONFIRMATION_KEY] is False
    assert SNAPSHOT_CONFIRMATION_RESET_KEY not in state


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
    app_path = str(APP_PATH)
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]),
        "fixture.xyz",
    )
    app = _app_test(app_path)
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.run(timeout=30)

    next(
        item for item in app.text_input if item.label == "按序号加入选择"
    ).set_value("1")
    next(item for item in app.button if item.label == "一键还原初始配置").click()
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
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]),
        "fixture.xyz",
    )
    app = _app_test(str(APP_PATH))
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.run(timeout=30)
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
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]),
        "fixture.xyz",
    )
    app = _app_test(str(APP_PATH))
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.run(timeout=30)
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
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [0.9, 0, 0]]),
        "english.xyz",
    )
    app = _app_test(str(APP_PATH), locale=Locale.EN)
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.run(timeout=30)

    assert not app.exception
    visible = "".join(
        str(getattr(element, "value", "") or getattr(element, "label", ""))
        for collection in ("title", "markdown", "caption", "subheader", "button")
        for element in getattr(app, collection)
    )
    assert "Interactive 3D Preview" in visible
    assert re.search(r"[\u3400-\u9fff]", visible) is None


def test_loaded_app_renders_3d_2d_preview_and_downloads():
    """上传后的核心路径：3D 组件、2D 预览与三种下载同时可用。"""
    active = ActiveWorkspace.from_upload(
        Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]),
        "water.xyz",
    )
    app = _app_test(str(APP_PATH))
    app.session_state[ACTIVE_WORKSPACE_KEY] = active
    app.run(timeout=30)

    assert not app.exception
    assert len(app.get("component_instance")) == 1
    assert any('class="meia-2d-preview"' in item.value for item in app.markdown)
    assert [button.label for button in app.get("download_button")] == [
        "下载 SVG", "下载通用风格预设", "下载工作状态快照",
    ]
    assert app.session_state[PREVIEW_ARTIFACT_KEY].export_bytes.startswith(b"<?xml")


class _Upload:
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
        active, current, _JsonUpload("incoming.meia.json", incoming), None, nullcontext()
    )
    assert session_state[RESET_STYLE_BASELINE_KEY] is old_baseline
    assert "meia_visual_state" not in session_state

    fake.submitted_labels.add("应用通用风格预设")
    _render_json_imports(
        active, current, _JsonUpload("incoming.meia.json", incoming), None, nullcontext()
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
    upload = _JsonUpload("snapshot.workspace.meia.json", payload)

    _render_json_imports(old_active, state, None, upload, nullcontext())
    assert session_state[ACTIVE_WORKSPACE_KEY] is old_active

    fake.submitted_labels.add("确认导入工作状态快照")
    _render_json_imports(old_active, state, None, upload, nullcontext())

    assert session_state[ACTIVE_WORKSPACE_KEY].source_name == "snapshot.xyz"
    assert session_state[ACTIVE_WORKSPACE_KEY].atoms.get_chemical_symbols() == ["H", "O"]
    assert session_state[RESET_STYLE_BASELINE_KEY] is baseline
    assert fake.rerun_count == 1


class _DownloadStreamlit:
    def __init__(self):
        self.downloads = []
        self.errors = []

    def download_button(self, **kwargs):
        self.downloads.append(kwargs)

    def error(self, message):
        self.errors.append(message)

    def caption(self, message):
        pass


def test_export_downloads_need_a_current_image_but_always_offer_json(monkeypatch):
    active = ActiveWorkspace.from_upload(
        Atoms("HO", positions=[[0, 0, 0], [1.0, 0, 0]]),
        "fixture.xyz",
    )
    state = VisualizationState(load_default_style().style)
    fake = _DownloadStreamlit()
    monkeypatch.setattr(app_module, "st", fake)
    current_key = PreviewKey("structure", "style", "camera")
    artifact = PreviewArtifact(current_key, b"png", "svg", b"<svg/>")

    _render_export_downloads(nullcontext(), artifact, current_key, active, state, "   ")
    _render_export_downloads(
        nullcontext(), artifact, replace(current_key, camera_sha256="other"), active, state, "paper-style"
    )

    assert [item["label"] for item in fake.downloads] == [
        "下载 SVG",
        "下载通用风格预设",
        "下载工作状态快照",
        "下载通用风格预设",
        "下载工作状态快照",
    ]
    assert [item["file_name"] for item in fake.downloads[:3]] == [
        "fixture_meia.svg", "meia-visual-state.style.meia.json", "meia-visual-state.workspace.meia.json",
    ]
    assert all(b'"schema_version": 7' in item["data"] for item in fake.downloads[1:])
    assert fake.errors == []
