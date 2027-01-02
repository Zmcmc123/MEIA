"""MEIA Streamlit 交互界面。"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import os
import tempfile
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import streamlit as st
import streamlit.components.v1 as components
from ase import Atoms

from meia import DEFAULT_EXPORT_STEM, LOCALE_STORAGE_KEY, PRODUCT_FULL_NAME, PRODUCT_NAME, __version__
from meia.i18n import (
    APP_LOCALE_SOURCE_KEY,
    APP_LOCALE_WIDGET_KEY,
    I18n,
    Locale,
    LocalizedError,
    initialize_locale,
    load_locale,
    locale_cookie_markup,
    restore_locale_drafts,
    set_manual_locale,
    snapshot_locale_drafts,
)
from meia.io import StructureReadError, is_supported_structure_filename, read_structure
from meia.measurements import measurement_cell, measurement_geometry, parse_measurements, visible_measurements
from meia.periodic_display import normalize_periodic_settings, periodic_diagnostic_notice
from meia.presets import PresetError, StylePreset, WorkspaceSnapshot, apply_style_preset, load_default_style, parse_preset
from meia.preview import (QUICK_DOWNLOAD_KEY, PreviewKey, measure_display_complexity, prepare_2d_download,
                          render_2d_section, render_export_downloads)
from meia.render_topology import TopologyCacheEntry, build_render_topology, compose_render_context, topology_key
from meia.sidebar import (
    ATOM_SELECTION_DRAFT_REVISION_KEY,
    atom_selection_draft_widget_key,
    load_visual_state,
    render_atom_cell_form,
    render_atom_selection_form,
    render_hidden_atoms,
    render_bond_form,
    render_cell_periodic_form,
    render_export_form,
    render_surface_controls,
    session_surface,
    store_visual_state,
)
from meia.state import (
    PortableStyle,
    VisualizationState,
    apply_camera_only,
    initial_state,
    replace_atom_and_size_profiles,
    replace_atom_selection,
    replace_bonds_and_size_profiles,
    replace_cell_periodic,
    replace_export,
    replace_selected_indices,
    reset_visual_modules_from_style,
)
from meia.trajectory import picker
from meia.trajectory.controls import cell_controls, extraction_controls, indexed_upload, local_source
from meia.trajectory.panels import analysis_panel, tracking_controls
from meia.trajectory.playback import FORWARDED, trajectory_viewer
from meia.trajectory.readers import FORMATS, CellOptions, Trajectory
from meia.viewer import atom_viewer, create_3d_figure
from meia.view_state import (
    AppliedViewState,
    ViewerEventError,
    accept_apply_camera_event,
    accept_atom_selection_batch_event,
    camera_for_lattice_axis,
    camera_to_rotation_matrix,
    load_applied_view_state,
    store_applied_view_state,
    update_applied_view,
)
from meia.workspace import (DOWNLOAD_BYTES_KEY, ActiveWorkspace, PendingUpload, SnapshotImport, SnapshotImportStatus,
                            UploadedStructure, confirm_pending_snapshot, stage_snapshot)
from meia.workspace_cache import WorkspaceCache, cache_filename


ACTIVE_WORKSPACE_KEY = "meia_active_workspace"
WORKSPACE_CACHE_KEY = "meia_workspace_cache"
SWITCH_KEY = "meia_workspace_switch"
SWITCH_REQUEST_KEY = "meia_workspace_switch_request"
UPLOADED_WORKSPACE_KEY = "meia_uploaded_workspace"
PENDING_UPLOAD_KEY = "meia_pending_structure_upload"
VISUAL_STRUCTURE_ID_KEY = "meia_visual_state_structure_id"
SNAPSHOT_IMPORT_KEY = "meia_snapshot_import"
SNAPSHOT_CONFIRM_KEY = "meia_snapshot_overwrite_confirmed"
MEASUREMENT_REQUEST_KEY = "meia_pending_measurement_export"
APPLIED_MEASUREMENTS_KEY = "meia_applied_measurements"
MEASUREMENT_REFRESH_KEY = "meia_refresh_applied_measurements"
TOPOLOGY_CACHE_KEY = "meia_render_topology_cache"
RESET_STYLE_BASELINE_KEY = "meia_reset_style_baseline"
RESET_WIDGET_REINITIALIZE_KEY = "meia_reset_widget_reinitialize"
# 侧栏各模块表单控件的 key 前缀；导出表单排在最后，还原时不清理它。
FORM_WIDGET_PREFIXES = (
    "meia_atom_cell_",
    "meia_bond_form_",
    "meia_surface_",
    "meia_cell_periodic_",
    "meia_atom_selection_",
    "meia_export_form_",
)
RESET_WIDGET_KEYS = ("meia_processed_selection_event_id", "meia_pending_atom_selection_indices")

# Streamlit 1.38 的侧栏外层在展开长表单后可能沿用旧的触控板滚动上限。
# 将滚动交给可收缩的内容区，保留原生惯性；DOM 结构不匹配时沿用默认布局。
SIDEBAR_SCROLL_STYLE = """
<style id="meia-sidebar-scroll">
[data-testid="stSidebarContent"]:has(> [data-testid="stSidebarUserContent"]) {
    display: flex;
    flex-direction: column;
    overflow: visible;
}
[data-testid="stSidebarContent"] > [data-testid="stSidebarHeader"] {
    flex: none;
}
[data-testid="stSidebarContent"] > [data-testid="stSidebarUserContent"] {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
}
</style>
"""


def _initialize_i18n() -> I18n:
    """从 Cookie 或请求语言初始化与可视化状态隔离的界面语言。"""
    current = initialize_locale(
        st.session_state,
        stored_locale=st.context.cookies.get(LOCALE_STORAGE_KEY),
        accept_language=st.context.headers.get("Accept-Language"),
    )
    if st.session_state.get(APP_LOCALE_SOURCE_KEY) == "manual":
        components.html(locale_cookie_markup(current), height=0, width=0)
    return I18n(current)


def _render_locale_selector(i18n: I18n) -> I18n:
    """在侧栏顶部渲染始终可见的手动语言开关；切换时暂存并在下一轮恢复表单草稿。"""
    current = load_locale(st.session_state)
    if current is None:
        raise RuntimeError("locale must be initialized before rendering its selector")
    restore_locale_drafts(st.session_state)
    selected = Locale(st.sidebar.radio(
        i18n.text("locale.selector.label"),
        options=(Locale.ZH_CN, Locale.EN),
        index=0 if current is Locale.ZH_CN else 1,
        format_func=lambda locale: i18n.text("locale.option.zh" if locale is Locale.ZH_CN else "locale.option.en"),
        horizontal=True,
        key=APP_LOCALE_WIDGET_KEY,
        label_visibility="collapsed",
    ))
    if selected is current:
        return i18n
    snapshot_locale_drafts(st.session_state, FORM_WIDGET_PREFIXES, keys=("meia_preset_name",))
    set_manual_locale(st.session_state, selected)
    st.rerun()
    return I18n(selected)


def _read_uploaded_structure(uploaded) -> Atoms:
    """把上传内容写入带原扩展名的临时文件，再交给 ASE 读取。"""
    if isinstance(uploaded, Path):
        return read_structure(uploaded)
    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name
    try:
        return read_structure(tmp_path)
    except StructureReadError as exc:
        raise StructureReadError(
            str(exc).replace(tmp_path, uploaded.name),
            message_key=exc.message_key,
            message_params={**exc.message_params, "filename": uploaded.name},
        ) from exc
    finally:
        os.unlink(tmp_path)


def _selection_draft_revision(session_state) -> int:
    revision = session_state.get(ATOM_SELECTION_DRAFT_REVISION_KEY, 0)
    return revision if isinstance(revision, int) and revision >= 0 else 0


def _advance_atom_selection_draft_revision(session_state) -> int:
    """切换选择表单控件身份，避免浏览器恢复已经作废的旧草稿。

    该修订同时进入 3D 组件修订，使浏览器里滞留的旧选择事件随之失效。
    """
    revision = _selection_draft_revision(session_state) + 1
    session_state[ATOM_SELECTION_DRAFT_REVISION_KEY] = revision
    return revision


def _drop_widgets(session_state, prefixes) -> None:
    for key in list(session_state):
        if key.startswith(prefixes):
            del session_state[key]


def _clear_buffered_visual_widgets(session_state) -> None:
    """丢弃浏览器可能回放的旧表单草稿，并让选择草稿换代。"""
    _drop_widgets(session_state, FORM_WIDGET_PREFIXES)
    _advance_atom_selection_draft_revision(session_state)


def _clear_reset_scoped_widgets(session_state) -> None:
    """只清理还原模块草稿与选择事件，保留视角、导出和快照状态。"""
    _drop_widgets(session_state, FORM_WIDGET_PREFIXES[:-1] + RESET_WIDGET_KEYS)


def _consume_reset_widget_reinitialize(session_state) -> bool:
    """在还原后的下一次运行开头再次清理浏览器回传的旧控件值。"""
    if not session_state.pop(RESET_WIDGET_REINITIALIZE_KEY, False):
        return False
    _clear_reset_scoped_widgets(session_state)
    return True


def _recover_reloaded_trajectory(session, previous, prepared, digest):
    """Rebind a live upload after Streamlit reloads Python modules but retains session objects."""
    if (prepared is None or prepared.trajectory is None or not digest
            or getattr(previous, "origin", None) != "upload"
            or getattr(previous, "view_id", None) != prepared.view_id
            or getattr(session.get(UPLOADED_WORKSPACE_KEY), "payload_sha256", None) != digest):
        return None
    old = previous.cell_options
    options = CellOptions(old.fixed, old.cells, old.pbc, token=old.token)
    active = prepared.at_frame(previous.frame, options)
    if active.structure_id != previous.structure_id:
        return None
    # Use the same validated snapshot as the download button to recover typed
    # settings, including nested enums. Never apply another frame's cached style.
    if not isinstance(session.get("meia_visual_state"), VisualizationState):
        cached = session.get(DOWNLOAD_BYTES_KEY)
        if (cached is None or cached.key[:2] != (active.structure_id, active.frame_name)
                or cached.key[5:8] != (active.view_id, active.frame, options.token)):
            return None
        try:
            snapshot = parse_preset(cached.workspace_bytes)
        except PresetError:
            return None
        if not isinstance(snapshot, WorkspaceSnapshot):
            return None
        store_visual_state(session, snapshot.state)
        session.pop("meia_view_control_token", None)
    session[ACTIVE_WORKSPACE_KEY] = active
    session[UPLOADED_WORKSPACE_KEY] = UploadedStructure(active, digest)
    return active


def _active_workspace_from_upload(
    uploaded,
    payload_sha256: str | None = None,
    prepared: ActiveWorkspace | None = None,
) -> tuple[ActiveWorkspace | None, bool]:
    """首次上传直接打开。已有构型时只暂存新文件，不改动当前工作区或上次上传记录。"""
    current = st.session_state.get(ACTIVE_WORKSPACE_KEY)
    if current is not None and not isinstance(current, ActiveWorkspace):
        recovered = _recover_reloaded_trajectory(st.session_state, current, prepared, payload_sha256)
        if recovered is not None:
            return recovered, False
        st.session_state.pop(ACTIVE_WORKSPACE_KEY, None)
        current = None
    if uploaded is None:
        st.session_state.pop(PENDING_UPLOAD_KEY, None)
        return current, False
    if payload_sha256 is None:
        payload_sha256 = sha256(uploaded.getvalue()).hexdigest()
    pending = st.session_state.get(PENDING_UPLOAD_KEY)
    if (
        current is not None
        and isinstance(pending, PendingUpload)
        and pending.upload.matches(uploaded.name, payload_sha256)
    ):
        return current, False
    # 即使下一个文件无法读取，也不能留下针对上一个文件的确认入口。
    st.session_state.pop(PENDING_UPLOAD_KEY, None)
    if prepared is None and not is_supported_structure_filename(uploaded.name):
        raise LocalizedError(
            "unsupported structure filename or extension",
            message_key="file.unsupported_filename",
            message_params={"filename": uploaded.name},
        )
    stored = st.session_state.get(UPLOADED_WORKSPACE_KEY)
    if (isinstance(stored, UploadedStructure) and isinstance(stored.workspace, ActiveWorkspace)
            and stored.matches(uploaded.name, payload_sha256)
            and (prepared is None or (stored.workspace.trajectory is not None
                                       and prepared.trajectory.mapping == stored.workspace.trajectory.mapping))):
        if current is not None:
            return current, False
        candidate = stored
    else:
        workspace = prepared or ActiveWorkspace.from_upload(_read_uploaded_structure(uploaded), uploaded.name)
        candidate = UploadedStructure(workspace, payload_sha256, uploaded if isinstance(uploaded, Path) else None)
    if current is not None:
        st.session_state[PENDING_UPLOAD_KEY] = PendingUpload(candidate)
        return current, False
    st.session_state[ACTIVE_WORKSPACE_KEY] = candidate.workspace
    st.session_state[UPLOADED_WORKSPACE_KEY] = candidate
    _workspace_cache(st.session_state).activate(candidate.workspace, path=candidate.local_path)
    return candidate.workspace, True


def _offer_upload_restore(active, payload_sha256: str | None, i18n: I18n) -> None:
    """活动结构来自快照且上传器仍是本会话上传的同一载荷时，提供返回入口。"""
    stored = st.session_state.get(UPLOADED_WORKSPACE_KEY)
    if (
        payload_sha256 is None
        or active is None
        or active.origin != "snapshot"
        or PENDING_UPLOAD_KEY in st.session_state
        or not isinstance(stored, UploadedStructure)
        or stored.payload_sha256 != payload_sha256
    ):
        return
    cache = st.session_state.get(WORKSPACE_CACHE_KEY)
    if cache and cache.directory and (cache.directory / cache_filename(stored.workspace, stored.local_path)).is_file():
        return
    source = stored.workspace.source_name
    if st.button(i18n.text("file.restore_upload", source=source), key="meia_restore_upload"):
        st.session_state[PENDING_UPLOAD_KEY] = PendingUpload(stored)
        st.rerun()


def _overwrite_form(
    form_id: str, checkbox_key: str, apply_label: str, cancel_label: str, i18n: I18n, *, ready=True,
) -> tuple[bool, bool]:
    """构型和快照共用提示与提交门槛，确认值只属于当前表单。"""
    with st.form(form_id, clear_on_submit=False):
        confirmed = st.checkbox(i18n.text("file.overwrite_confirm"), key=checkbox_key)
        apply = st.form_submit_button(apply_label, type="primary", disabled=not ready)
        cancel = st.form_submit_button(cancel_label)
    if apply and not confirmed:
        st.warning(i18n.text("file.overwrite_required"))
    return apply and confirmed, cancel


def _render_pending_upload(active: ActiveWorkspace, default_style: StylePreset, i18n: I18n) -> None:
    pending = st.session_state.get(PENDING_UPLOAD_KEY)
    if not isinstance(pending, PendingUpload):
        return
    upload = pending.upload
    candidate = upload.workspace
    if pending.cancelled:
        st.caption(i18n.text("file.upload_cancelled", filename=candidate.source_name))
        if st.button(i18n.text("file.retry_upload"), key="meia_upload_retry"):
            st.session_state[PENDING_UPLOAD_KEY] = PendingUpload(upload)
            st.rerun()
        return

    # 提示和表单作为一个整体撤下，避免重跑时残留已经失效的确认控件。
    with st.container():
        st.info(i18n.text("file.upload_pending", filename=candidate.source_name, count=len(candidate.atoms),
                          current=active.source_name, current_count=len(active.atoms)))
        st.warning(i18n.text("file.upload_warning"))
        apply, cancel = _overwrite_form(
            f"meia_structure_import_form_{pending.token}", f"meia_structure_confirm_{pending.token}",
            i18n.text("file.apply_upload"), i18n.text("file.cancel_upload"), i18n,
        )
    if cancel:
        st.session_state[PENDING_UPLOAD_KEY] = replace(pending, cancelled=True)
        st.rerun()
    if not apply:
        return
    try:
        normalize_periodic_settings(candidate.atoms, default_style.style.cell_periodic)
        state = initial_state(candidate.atoms, default_style)
    except (TypeError, ValueError, RuntimeError) as exc:
        st.error(i18n.error_text(exc, "file.structure_read_failed"))
        return
    if not _replace_workspace(st.session_state, candidate, state, i18n, path=upload.local_path):
        return
    st.session_state[UPLOADED_WORKSPACE_KEY] = upload
    st.session_state.pop(PENDING_UPLOAD_KEY)
    st.session_state[SNAPSHOT_CONFIRM_KEY] = False
    st.session_state["meia_notice"] = i18n.text("file.upload_applied", source=candidate.source_name)
    st.rerun()


def _reset_visual_state_for_structure(active, default_style: StylePreset, *, force: bool = False):
    """新结构从默认风格开始（还原基准随之回到默认），同一结构保留当前状态。"""
    structure_id = active.view_id if active is not None else "no-structure"
    if (
        force
        or st.session_state.get(VISUAL_STRUCTURE_ID_KEY) != structure_id
        or "meia_visual_state" not in st.session_state
    ):
        state = initial_state(active.atoms if active is not None else Atoms(), default_style)
        store_visual_state(st.session_state, state)
        st.session_state[VISUAL_STRUCTURE_ID_KEY] = structure_id
        st.session_state["meia_processed_selection_event_id"] = None
        st.session_state.pop(APPLIED_MEASUREMENTS_KEY, None)
        st.session_state.pop(MEASUREMENT_REFRESH_KEY, None)
        st.session_state.pop(RESET_STYLE_BASELINE_KEY, None)
        _clear_buffered_visual_widgets(st.session_state)
        return state
    return load_visual_state(st.session_state)


def _resolve_cached_topology(active: ActiveWorkspace, state: VisualizationState):
    """Share the applied bond graph between the selection form and rendering."""
    key = topology_key(active.atoms, state, structure_id=active.structure_id)
    cached = st.session_state.get(TOPOLOGY_CACHE_KEY)
    if isinstance(cached, TopologyCacheEntry) and cached.key == key:
        topology = cached.topology
    else:
        topology = build_render_topology(active.atoms, state, structure_id=active.structure_id)
        st.session_state[TOPOLOGY_CACHE_KEY] = TopologyCacheEntry(key=topology.key, topology=topology)
    return topology


def _resolve_cached_render_context(active: ActiveWorkspace, state: VisualizationState):
    return compose_render_context(
        active.atoms,
        state,
        _resolve_cached_topology(active, state),
        structure_id=active.structure_id,
        fixed_instances=active.trajectory is not None,
        surface_builder=lambda atoms, settings: session_surface(active, settings),
    )


def _adopt_visual_state(session_state, active, state, baseline) -> None:
    """一次性切换活动结构与已应用状态；还原基准跟随最近应用的风格。"""
    session_state[ACTIVE_WORKSPACE_KEY] = active
    store_visual_state(session_state, state)
    session_state[RESET_STYLE_BASELINE_KEY] = baseline
    session_state[VISUAL_STRUCTURE_ID_KEY] = active.view_id
    _clear_buffered_visual_widgets(session_state)


def _workspace_cache(session) -> WorkspaceCache:
    cache = session.get(WORKSPACE_CACHE_KEY)
    if cache is None:
        cache = session[WORKSPACE_CACHE_KEY] = WorkspaceCache(desktop=picker.local_desktop())
    return cache


def _replace_workspace(session, active, state, i18n, *, path=None, cache_name=None) -> bool:
    """候选已通过校验。先保存离开前的已应用状态，写入失败则维持原工作区。"""
    cache = _workspace_cache(session)
    previous = session.get(ACTIVE_WORKSPACE_KEY)
    if previous is not None:
        try:
            cache.save(session, previous, load_visual_state(session))
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            st.error(i18n.text("file.cache_save_failed", error=type(exc).__name__))
            return False
        if (cache_name is None and active.origin == "snapshot" and not active.trajectory
                and not previous.trajectory and active.source_name == previous.source_name
                and active.structure_id == previous.structure_id):
            cache_name = cache.current
    cache.activate(active, name=cache_name, path=path)
    _adopt_visual_state(session, active, state, state.style if active.origin == "snapshot" else None)
    for key in (APPLIED_MEASUREMENTS_KEY, MEASUREMENT_REFRESH_KEY, MEASUREMENT_REQUEST_KEY,
                "meia_view_control_token", SWITCH_REQUEST_KEY, *RESET_WIDGET_KEYS):
        session.pop(key, None)
    return True


def _snapshot_source(active, reference, i18n, *, prefix="meia_relink_"):
    """Use an already authorized source or require the user to select the original again."""
    t = i18n.text
    st.caption(t("md.snapshot_ref", file=reference.source_name, frame=reference.frame + 1, count=reference.count))
    key = prefix + reference.sha256
    if st.checkbox(t("md.frame_only"), key=key + "_still"):
        return True, None
    indexed = st.session_state.get("meia_md_index")
    sources = _workspace_cache(st.session_state).trajectories
    for source in (active.trajectory if active else None, indexed[1] if indexed else None, *sources.values()):
        if reference.matches(source):
            st.caption(t("md.linked", file=source.name))
            return True, source
    st.info(t("md.relink"))
    file = picker.trajectory_picker(i18n, key, relink=True)
    if file is None:
        file = st.file_uploader(t("md.reupload"), type=[ext[1:] for ext in FORMATS], key=key + "_upload")
    return file is not None, file


def _apply_pending_snapshot(session_state, flow: SnapshotImport, *, confirmed: bool, i18n: I18n,
                            source=None, cache_name=None) -> None:
    """先完成快照规范化与校验，成功后才同时替换会话状态。"""
    try:
        if confirmed and source is not None and not isinstance(source, Trajectory):
            source = Trajectory(source.name, source if isinstance(source, Path) else source.getvalue())
        activated, normalized_state = confirm_pending_snapshot(flow.pending, confirmed=confirmed, source=source)
    except (OSError, EOFError):
        st.error(i18n.text("md.source_unavailable"))
        return
    except (PresetError, TypeError, ValueError) as exc:
        st.error(i18n.error_text(exc, "file.snapshot_not_applied"))
        return
    if not _replace_workspace(session_state, activated, normalized_state, i18n, cache_name=cache_name):
        return
    if activated.trajectory:
        reference = flow.pending.snapshot.trajectory
        session_state["meia_dt_" + activated.view_id] = reference.timestep_fs
        session_state["meia_playback_" + activated.view_id] = reference.playback
    flow.complete()
    # 覆盖对象变化时使旧勾选失效，保留已解析文件和用户的取消决定。
    pending = session_state.get(PENDING_UPLOAD_KEY)
    if isinstance(pending, PendingUpload) and not pending.cancelled:
        session_state[PENDING_UPLOAD_KEY] = PendingUpload(pending.upload)
    session_state["meia_notice"] = i18n.text("md.snapshot_applied" if activated.trajectory else "file.snapshot_applied")
    st.rerun()


def _request_workspace_switch(options):
    session = st.session_state
    session[SWITCH_REQUEST_KEY] = options.get(session[SWITCH_KEY])


def _render_workspace_switcher(active, i18n):
    session = st.session_state
    t = i18n.text
    cache = _workspace_cache(session)
    if active is not None and cache.current is None:
        cache.activate(active)
    menu = st.empty()
    if active is not None:
        # 普通浏览器上传只带文件名。这里只接受显示用的单级目录名。
        folder_key = "meia_folder_" + cache.current
        if "/" not in cache.labels[cache.current] or folder_key in session:
            folder = st.text_input(t("file.folder"), key=folder_key, max_chars=255,
                                   help=t("file.folder_help")).strip()
            folder = Path(folder.replace("\\", "/")).name
            cache.labels[cache.current] = f"{folder}/{active.source_name}" if folder else active.source_name
    try:
        entries = cache.entries(t("file.folder_unknown"))
    except OSError:
        st.error(t("file.cache_list_failed"))
        return
    if not entries:
        return
    choice = session.pop(SWITCH_REQUEST_KEY, None)
    if choice and choice != cache.current:
        try:
            snapshot = cache.read(choice)
        except (OSError, ValueError, TypeError):
            st.error(t("file.cache_read_failed"))
        else:
            reference = snapshot.trajectory
            source = cache.trajectories.get(choice) if reference else None
            ready = True
            target = choice
            if reference and not reference.matches(source):
                ready, source = _snapshot_source(active, reference, i18n, prefix="meia_cache_relink_")
                if source is None:
                    target = None  # 单帧另存，保留原轨迹快照
                if not ready and not st.button(t("file.cache_cancel"), key="meia_cancel_switch"):
                    session[SWITCH_REQUEST_KEY] = choice
            if ready:
                session[SNAPSHOT_CONFIRM_KEY] = False
                _apply_pending_snapshot(session, SnapshotImport(pending=stage_snapshot(snapshot)),
                                        confirmed=True, i18n=i18n, source=source, cache_name=target)
    options = {label: name for name, label in entries.items()}
    session[SWITCH_KEY] = entries.get(cache.current)
    menu.selectbox(t("file.switch"), list(options), index=None, key=SWITCH_KEY, placeholder=t("file.switch_hint"),
                   on_change=_request_workspace_switch, args=(options,), help=t("file.switch_help"))
    st.caption(t("file.cache_path", path=str(cache.directory)) if cache.desktop else t("file.cache_session"))


def _periodic_diagnostic_notice(render_context, i18n: I18n | None = None) -> str | None:
    """零长度晶胞轴、多周期块与跨边界键冲突的提示文案由 periodic_display 统一给出。"""
    return periodic_diagnostic_notice(render_context.periodic_display.diagnostics, i18n or I18n(Locale.ZH_CN))


def _parse_document(upload, expected):
    """严格解析 JSON，并拒绝放错导入口的预设类型。"""
    parsed = parse_preset(upload.getvalue())
    if not isinstance(parsed, expected):
        raise PresetError(
            f"expected {expected.__name__}",
            message_key="preset.workspace_in_style_slot" if expected is StylePreset else "preset.style_in_workspace_slot",
        )
    return parsed


def _render_json_imports(active, visual_state, style_upload, snapshot_upload, container, i18n: I18n | None = None) -> None:
    """解析两份 JSON：风格直接应用；快照走“暂存 → 确认覆盖 → 应用”两步。"""
    i18n = i18n or I18n(Locale.ZH_CN)
    with container:
        documents = {}
        for label, upload, expected, invalid_key in (
            ("style", style_upload, StylePreset, "file.style_invalid"),
            ("snapshot", snapshot_upload, WorkspaceSnapshot, "file.snapshot_invalid"),
        ):
            if upload is None:
                continue
            try:
                documents[label] = _parse_document(upload, expected)
            except PresetError as exc:
                st.error(i18n.error_text(exc, invalid_key))
                return
        for document in documents.values():
            if document.metadata.meia_version != __version__:
                st.caption(i18n.text("file.version_notice", version=document.metadata.meia_version, current=__version__))

        preset = documents.get("style")
        with st.form("meia_style_import_form", clear_on_submit=False):
            apply_style = st.form_submit_button(
                i18n.text("file.apply_style"), type="primary", disabled=active is None or preset is None
            )
        if apply_style:
            try:
                updated = apply_style_preset(visual_state, preset, active.atoms)
            except (PresetError, TypeError, ValueError) as exc:
                st.error(i18n.error_text(exc, "file.style_not_applied"))
            else:
                _adopt_visual_state(st.session_state, active, updated, preset.style)
                st.session_state["meia_notice"] = i18n.text("file.style_applied")
                st.rerun()

        flow = st.session_state.get(SNAPSHOT_IMPORT_KEY)
        if not isinstance(flow, SnapshotImport):
            flow = st.session_state[SNAPSHOT_IMPORT_KEY] = SnapshotImport()
        previous_sha256 = flow.payload_sha256
        payload_sha256 = sha256(snapshot_upload.getvalue()).hexdigest() if snapshot_upload else None
        status = flow.sync(documents.get("snapshot"), payload_sha256)
        # 重新运行时整体替换提示和表单，包括确认后不再显示控件的情况。
        snapshot_slot = st.empty()
        if status is SnapshotImportStatus.PENDING:
            if flow.payload_sha256 != previous_sha256:
                st.session_state[SNAPSHOT_CONFIRM_KEY] = False  # 新内容必须重新确认
            with snapshot_slot.container():
                st.info(i18n.text("file.snapshot_pending", filename=snapshot_upload.name,
                                  source=flow.pending.source_name, count=flow.pending.atom_count))
                reference = flow.pending.snapshot.trajectory
                ready, source = _snapshot_source(active, reference, i18n) if reference else (True, None)
                st.warning(i18n.text("file.snapshot_warning"))
                apply_snapshot, cancel_snapshot = _overwrite_form(
                    f"meia_snapshot_import_form_{payload_sha256}", SNAPSHOT_CONFIRM_KEY,
                    i18n.text("file.apply_snapshot"), i18n.text("file.cancel_snapshot"), i18n, ready=ready,
                )
            if cancel_snapshot:
                flow.cancel()
                st.session_state["meia_notice"] = i18n.text("file.snapshot_cancelled")
                st.rerun()
            if apply_snapshot and ready:
                _apply_pending_snapshot(st.session_state, flow, confirmed=apply_snapshot, i18n=i18n, source=source)
        if status is SnapshotImportStatus.CANCELLED:
            st.caption(i18n.text("file.snapshot_cancelled"))
            if st.button(i18n.text("file.retry_snapshot"), key="meia_snapshot_retry"):
                flow.retry()
                st.rerun()


def _view_control_token(structure_id: str, style, viewport=None) -> tuple:
    """决定“预设视角”身份的字段；它们变化时已应用视角回到预设。"""
    view = style.view
    return (structure_id, view.rotation, view.camera.eye, view.camera.up, view.camera.center, viewport)


def _initialize_applied_view(structure_id: str, visual_state) -> AppliedViewState:
    """控制令牌变化时重置已应用视角，并让此前处理过的事件 ID 失效。"""
    control_token = _view_control_token(structure_id, visual_state.style, visual_state.viewport)
    required = ("meia_applied_camera", "meia_applied_rotation_matrix", "meia_processed_viewer_event_id", "meia_view_revision")
    if st.session_state.get("meia_view_control_token") != control_token or not all(map(st.session_state.__contains__, required)):
        applied = AppliedViewState(
            camera=visual_state.style.view.camera,
            rotation_matrix=camera_to_rotation_matrix(visual_state.style.view.camera),
            event_id=None,
            view_revision="state:" + sha256(repr(control_token).encode("utf-8")).hexdigest()[:16],
        )
        st.session_state["meia_view_control_token"] = control_token
        store_applied_view_state(st.session_state, applied)
        return applied
    return load_applied_view_state(st.session_state)


def _apply_viewer_event(raw_event, active, visual_state, applied_view, component_revision: str, i18n: I18n,
                        context) -> None:
    """只接受属于当前组件修订的事件；其余滞留值由校验层静默丢弃。"""
    if not isinstance(raw_event, dict) or raw_event.get("event_type") in ("measurement_export", "md_window", "md_seek"):
        return
    session_state = st.session_state
    identity = {"current_structure_id": active.view_id, "component_revision": component_revision}
    try:
        if raw_event.get("event_type") == "select_atoms":
            selection = accept_atom_selection_batch_event(
                raw_event,
                **identity,
                processed_event_id=session_state.get("meia_processed_selection_event_id"),
                atom_count=len(active.atoms),
            )
            if selection is None:
                return
            current = visual_state.atom_selection
            retained = context.config.selection_keys()
            if any(key not in retained and (key not in context.periodic_display.atom_by_key
                                            or key[0] in context.hidden_atom_indices)
                   for key in selection.replicas):
                raise ViewerEventError("selected replica is no longer visible")
            updated = replace_selected_indices(current, selection.atom_indices, len(active.atoms))
            updated = replace(updated, selected_replicas=selection.replicas)
            store_visual_state(session_state, replace_atom_selection(visual_state, updated))
            session_state["meia_processed_selection_event_id"] = selection.event_id
            session_state["meia_pending_atom_selection_indices"] = updated.selected_atom_indices
            st.rerun()
        accepted = accept_apply_camera_event(raw_event, **identity, processed_event_id=applied_view.event_id)
        if accepted is None:
            return
        # 先校验整组实例与几何，避免无效标注破坏已应用的视角或后续预览。
        try:
            records = parse_measurements(raw_event.get("measurements", []), context)
            if records:
                cell = measurement_cell(active.atoms)
                for record in records:
                    measurement_geometry(active.atoms, record, cell)
        except ValueError:
            st.error(i18n.text("preview.measurement_invalid"))
            return
        visual_state = apply_camera_only(visual_state, accepted.camera, accepted.viewport)
        store_applied_view_state(session_state, update_applied_view(applied_view, accepted))
        session_state[MEASUREMENT_REFRESH_KEY] = bool(
            active.trajectory or records or session_state.get(APPLIED_MEASUREMENTS_KEY)
        )
        session_state[APPLIED_MEASUREMENTS_KEY] = records
        store_visual_state(session_state, visual_state)
        session_state["meia_view_control_token"] = _view_control_token(
            active.view_id, visual_state.style, visual_state.viewport
        )
        st.rerun()
    except ViewerEventError as exc:
        st.error(i18n.error_text(exc, "viewer.event_failed"))


def _render_global_forms(active, visual_state, default_style, i18n: I18n):
    atoms = active.atoms if active is not None else Atoms()
    style = visual_state.style

    def commit(state):
        store_visual_state(st.session_state, state)
        return state

    with st.sidebar:
        st.divider()
        st.header(i18n.text("sidebar.parameters"))
        if active and active.trajectory:
            st.caption(i18n.text("md.sidebar_frame", frame=active.frame + 1))
            st.button(i18n.text("md.sidebar_refresh"), key="meia_md_refresh_sidebar")
        with st.expander(i18n.text("sidebar.atoms"), expanded=False):
            submitted = render_atom_cell_form(
                style.atom_cell, style.size_profiles, atoms, default_style.style.atom_cell.element_colors, i18n
            )
            if submitted is not None:
                visual_state = commit(replace_atom_and_size_profiles(visual_state, submitted.atom_cell, submitted.size_profiles))
                st.rerun()  # 全局倍率联动所有元素半径：立即重跑，让 keyed 控件从新状态重新初始化
        with st.expander(i18n.text("sidebar.bonds"), expanded=False):
            submitted = render_bond_form(style.bonds, style.size_profiles, atoms, i18n)
            if submitted is not None:
                visual_state = commit(replace_bonds_and_size_profiles(visual_state, submitted.bonds, submitted.size_profiles))
        missing = bool(active and active.trajectory and atoms.cell.rank == 0)
        title = i18n.text("md.complete_cell" if missing else "sidebar.periodic")
        with st.expander(title, expanded=missing):
            if active is not None:
                cell_controls(active, i18n, lambda candidate: _change_frame(candidate, visual_state))
            # 固定表单默认值，避免 Streamlit 更换控件 ID 后丢失连续两次提交中的第二次修改。
            initial = st.session_state.setdefault("meia_cell_periodic_initial", style.cell_periodic)
            submitted = render_cell_periodic_form(
                style.cell_periodic, atoms, i18n, initial=initial, live_motion=bool(active and active.trajectory)
            )
            if submitted is not None:
                visual_state = commit(replace_cell_periodic(visual_state, submitted))
        if active is not None:
            with st.expander(i18n.text("sidebar.selection"), expanded=False):
                topology = _resolve_cached_topology(active, visual_state)

                def restore_hidden(restored):
                    commit(replace_atom_selection(load_visual_state(st.session_state), restored))
                    # “已隐藏”后缀变化会让 Streamlit 重建多选控件，显式保留已确认的选区。
                    key = atom_selection_draft_widget_key(
                        "meia_atom_selection_indices", _selection_draft_revision(st.session_state))
                    st.session_state[key] = list(restored.selected_atom_indices)

                render_hidden_atoms(visual_state.atom_selection, atoms, topology.periodic_display, i18n, restore_hidden)
                submitted = render_atom_selection_form(
                    visual_state.atom_selection, atoms, topology.bond_resolution.match_counts, i18n,
                    species=topology.species,
                )
                if submitted is not None:
                    previous = visual_state.atom_selection
                    selection_changed = (submitted.selected_atom_indices != previous.selected_atom_indices
                                         or submitted.selected_replicas != previous.selected_replicas)
                    if submitted.hidden_atoms != previous.hidden_atoms:
                        st.session_state["meia_reset_visibility"] = True
                        selection_changed = True
                    visual_state = commit(replace_atom_selection(visual_state, submitted))
                    # Refresh the list and consume one-shot operations before another selection.
                    revision = _selection_draft_revision(st.session_state)
                    fade_key = atom_selection_draft_widget_key("meia_atom_selection_fade", revision)
                    clear_key = atom_selection_draft_widget_key("meia_atom_selection_clear", revision)
                    elements_key = atom_selection_draft_widget_key("meia_atom_selection_elements", revision)
                    species_key = atom_selection_draft_widget_key("meia_atom_selection_species", revision)
                    if (selection_changed or st.session_state[fade_key] != "unchanged" or st.session_state[clear_key]
                            or st.session_state[elements_key] or st.session_state.get(species_key)):
                        st.session_state["meia_pending_atom_selection_indices"] = submitted.selected_atom_indices
                        st.rerun()
            if active.trajectory:
                tracking_controls(active, visual_state, topology, i18n)
            surface_state = render_surface_controls(active, visual_state, i18n)
            if surface_state.surface != visual_state.surface:
                commit(surface_state)
                # Streamlit 会按更新后的控件默认值重新分配 ID。立即同步，避免吞掉下一次精度切换。
                st.rerun()
        with st.expander(i18n.text("sidebar.export"), expanded=False):
            c3, c2 = st.columns(2)
            include_3d = c3.checkbox(i18n.text("export.include_3d"), value=True, key="meia_export_form_3d")
            include_2d = c2.checkbox(i18n.text("export.include_2d"), value=True, key="meia_export_form_2d")
            st.checkbox(i18n.text("export.measurements"), key="meia_export_form_measurements")
            st.caption(i18n.text("export.hint"))
            # Keep widget IDs stable across Apply and the next download. A
            # structure or preset change clears the entire form prefix.
            initial = st.session_state.setdefault("meia_export_form_initial", style.export)
            submitted = render_export_form(style.export, i18n, initial=initial)
            if submitted is not None and submitted != visual_state.style.export:
                visual_state = commit(replace_export(visual_state, submitted))
            export_name = st.text_input(i18n.text("export.name"), value=DEFAULT_EXPORT_STEM, key="meia_preset_name")
            request = st.button(i18n.text("export.download_image"), key="meia_download_images",
                                disabled=active is None or not (include_2d or include_3d),
                                use_container_width=True)
            download_container = st.container()

        # 基准是最近应用的风格（预设或快照），否则是默认风格。
        if st.button(i18n.text("sidebar.reset"), disabled=active is None, use_container_width=True, key="meia_reset_visual_modules"):
            baseline = st.session_state.get(RESET_STYLE_BASELINE_KEY)
            if not isinstance(baseline, PortableStyle):
                baseline = default_style.style
            try:
                reset_state = reset_visual_modules_from_style(visual_state, baseline, atoms)
            except (TypeError, ValueError) as exc:
                st.error(i18n.error_text(exc, "sidebar.reset_failed"))
            else:
                commit(reset_state)
                _clear_reset_scoped_widgets(st.session_state)
                _advance_atom_selection_draft_revision(st.session_state)
                st.session_state[RESET_WIDGET_REINITIALIZE_KEY] = True
                st.session_state["meia_notice"] = i18n.text("sidebar.reset_done")
                st.rerun()
    return visual_state, export_name, download_container, include_3d, include_2d, request


def _render_structure_notices(render_context, visual_state, i18n: I18n, *, frame=None) -> None:
    """曲面状态、周期整理诊断与“无可见原子”提示。"""
    surface = render_context.surface
    if surface is not None:
        if visual_state.surface.mode == "density":
            status = i18n.text("surface.density_status", count=len(surface.indices), coverage=f"{surface.coverage:.1%}")
        else:
            status = i18n.text("surface.fit_status", count=len(surface.indices), residual=f"{surface.max_residual:.2g}")
        if visual_state.surface.enabled:
            status += " · " + i18n.text("surface.mesh_status", faces=len(surface.faces))
        if frame is not None:
            status = f'{i18n.text("player.frame")} {frame + 1} · {status}'
        st.caption(status)
        if visual_state.surface.enabled and not len(surface.faces):
            st.warning(i18n.text("surface.no_mesh"))
    diagnostic = _periodic_diagnostic_notice(render_context, i18n)
    if diagnostic is not None:
        st.warning(diagnostic)
    display = render_context.periodic_display
    if display.extra_image_count:
        st.caption(i18n.text("periodic.extra_images", count=display.extra_image_count))
    if display.omitted_forced_bonds:
        st.warning(i18n.text("periodic.omitted_forced", count=display.omitted_forced_bonds))
    hidden = render_context.hidden_atom_indices
    if not any(i.source_atom_index not in hidden for i in render_context.periodic_display.atom_instances):
        st.caption(i18n.text("structure.no_visible_atoms"))


def _render_main_title(i18n: I18n) -> None:
    if i18n.locale is Locale.ZH_CN:
        st.title(i18n.text("app.title.zh"))
        return
    st.markdown(
        f'<h1><strong>{PRODUCT_NAME}</strong> <span style="font-size:0.55em;font-weight:500">'
        f"- {PRODUCT_FULL_NAME}</span></h1>",
        unsafe_allow_html=True,
    )


def _prepare_image_request(active, state, context, fmt, send_2d, send_3d, include_marks, i18n,
                           preview_measurements=()):
    """带标注下载取点击时的可见记录，独立于已应用的 2D 标注。"""
    session = st.session_state
    pending = session.pop(MEASUREMENT_REQUEST_KEY, None)
    records, specs = (), None
    if not send_2d and not send_3d:
        reply = session.get(FORWARDED) or session.get("meia_3d_viewer")
        if not (pending and isinstance(reply, dict) and reply.get("event_type") == "measurement_export"
                and reply.get("event_id") == pending["id"]):
            return None, None
        try:
            if not include_marks or pending["key"] != PreviewKey.build(
                active.structure_id, state, context.config.rotation_matrix
            ):
                raise ValueError("stale measurement request")
            specs = reply.get("measurements")
            records = parse_measurements(specs, context)
        except ValueError:
            st.error(i18n.text("export.measurement_invalid"))
            return None, None
        fmt, send_2d, send_3d = pending["format"], True, pending["three_d"]
    request = {"id": uuid4().hex, "format": fmt, "three_d": send_3d}
    if not send_2d:
        return request, None
    if include_marks and specs is None:
        session[MEASUREMENT_REQUEST_KEY] = {
            **request, "key": PreviewKey.build(active.structure_id, state, context.config.rotation_matrix),
        }
        return {**request, "collect_measurements": True}, None
    data = prepare_2d_download(active.atoms, context, active.structure_id, state, fmt, i18n,
                               measurements=records, preview_measurements=preview_measurements)
    if specs is not None:
        request["measurements"] = specs  # 双图共用点击下载时的同一份记录。
    return (request, data) if data else (None, None)


def _change_frame(candidate, state):
    """Commit only validated frames. Preserve the visual state and recalculate image shifts."""
    session = st.session_state
    previous = session[ACTIVE_WORKSPACE_KEY]
    normalize_periodic_settings(candidate.atoms, state.style.cell_periodic)
    session_surface(candidate, state.surface)
    marks = session.get(APPLIED_MEASUREMENTS_KEY)
    if marks:
        old = _resolve_cached_topology(previous, state).periodic_display.base_image_shifts
        new = _resolve_cached_topology(candidate, state).periodic_display.base_image_shifts

        def move(key):
            i, *shift = key
            return (i, *(x - a + b for x, a, b in zip(shift, old[i], new[i])))

        session[APPLIED_MEASUREMENTS_KEY] = tuple(
            replace(mark, keys=tuple(map(move, mark.keys))) for mark in marks
            if not mark.mic or candidate.atoms.pbc.any()
        )
    session[ACTIVE_WORKSPACE_KEY] = candidate
    stored = session.get(UPLOADED_WORKSPACE_KEY)
    if previous.trajectory and stored and stored.workspace.trajectory is previous.trajectory:
        session[UPLOADED_WORKSPACE_KEY] = replace(stored, workspace=candidate)
    session[VISUAL_STRUCTURE_ID_KEY] = candidate.view_id
    session.pop(MEASUREMENT_REQUEST_KEY, None)


def _upload_digest(file):
    if file is None:
        return None
    if isinstance(file, Path):
        stat = file.stat()
        return f"local-{stat.st_dev}-{stat.st_ino}-{stat.st_mtime_ns}-{stat.st_size}"
    # The Streamlit uploader assigns a fresh file_id for every replacement.
    file_id = getattr(file, "file_id", None)
    cached = st.session_state.get("meia_upload_digest")
    if file_id and cached and file_id == cached[0]:
        return cached[1]
    digest = sha256(file.getvalue()).hexdigest()
    st.session_state["meia_upload_digest"] = file_id, digest
    return digest


def main() -> None:
    page_locale = load_locale(st.session_state)
    st.set_page_config(
        page_title=I18n(page_locale).text("app.page_title") if page_locale is not None else "MEIA",
        page_icon="⚛",
        layout="wide",
    )
    i18n = _render_locale_selector(_initialize_i18n())
    _consume_reset_widget_reinitialize(st.session_state)
    if st.session_state.pop("meia_reset_visibility", False):
        key = atom_selection_draft_widget_key(
            "meia_atom_selection_change_visibility", _selection_draft_revision(st.session_state))
        st.session_state[key] = False
    pending_selection = st.session_state.pop("meia_pending_atom_selection_indices", None)
    if pending_selection is not None:
        revision = _selection_draft_revision(st.session_state)
        for field, value in (
            ("indices", list(pending_selection)), ("fade", "unchanged"), ("range", ""),
            ("elements", []), ("species", []), ("only_elements", False), ("invert", False), ("clear", False),
        ):
            st.session_state[atom_selection_draft_widget_key("meia_atom_selection_" + field, revision)] = value
        for key in list(st.session_state):
            if key.startswith("meia_atom_selection_page_indices_"):
                st.session_state[key] = []
    _render_main_title(i18n)
    st.caption(i18n.text("app.subtitle"))
    st.caption(i18n.text("app.author"))
    notice = st.session_state.pop("meia_notice", None)
    if notice:
        st.success(notice)
    try:
        default_style = load_default_style()
    except PresetError as exc:
        st.error(i18n.error_text(exc, "file.default_style_failed"))
        return

    file_module = st.sidebar.expander(
        i18n.text("file.module"), expanded=st.session_state.get(ACTIVE_WORKSPACE_KEY) is None
    )
    with file_module:
        switcher = st.empty()
        structure_upload = picker.trajectory_picker(i18n, "meia_choose_trajectory") or st.file_uploader(
            i18n.text("file.upload_structure"), help=i18n.text("file.upload_structure_help"), key="meia_structure_upload"
        )
        try:
            structure_upload = structure_upload or local_source(i18n)
            upload_sha256 = _upload_digest(structure_upload)
            ready, prepared = indexed_upload(structure_upload, upload_sha256, i18n)
            active, replaced_structure = _active_workspace_from_upload(
                structure_upload if ready else None, upload_sha256, prepared)
        except Exception as exc:
            st.session_state.pop(PENDING_UPLOAD_KEY, None)
            name = getattr(structure_upload, "name", "")
            if not isinstance(exc, LocalizedError):
                exc = StructureReadError(str(exc), message_key="file.structure_read_error",
                                         message_params=dict(filename=name, format=Path(name).suffix[1:],
                                                             error_type=type(exc).__name__, detail=str(exc)))
            st.error(i18n.error_text(exc, "file.structure_read_failed"))
            active, replaced_structure = st.session_state.get(ACTIVE_WORKSPACE_KEY), False
            upload_sha256 = None
        with switcher.container():
            _render_workspace_switcher(active, i18n)
        if active is not None:
            _render_pending_upload(active, default_style, i18n)
            _offer_upload_restore(active, upload_sha256, i18n)
        if active and active.trajectory and active.trajectory.kind == "dump":
            st.number_input(i18n.text("md.dt"), min_value=0., value=0., format="%.6f",
                            key="meia_dt_" + active.view_id)
        style_upload = st.file_uploader(i18n.text("file.import_style"), type=["json"], key="meia_style_upload")
        st.caption(i18n.text("file.default_style_path_hint"))
        snapshot_upload = st.file_uploader(i18n.text("file.import_snapshot"), type=["json"], key="meia_snapshot_upload")
    visual_state = _reset_visual_state_for_structure(active, default_style, force=replaced_structure)
    _render_json_imports(active, visual_state, style_upload, snapshot_upload, file_module, i18n)
    visual_state, export_name, download_container, include_3d, include_2d, request = _render_global_forms(
        active, visual_state, default_style, i18n
    )
    st.sidebar.html(SIDEBAR_SCROLL_STYLE)
    if active is None:
        with st.sidebar:
            st.caption(i18n.text("file.empty_sidebar_help"))
        st.info(i18n.text("file.start_prompt"))
        return

    if active.trajectory:
        if active.trajectory.truncated:
            st.warning(i18n.text("md.truncated", count=len(active.trajectory.frames)))
        st.caption(i18n.text("md.help"))
        if active.atoms.cell.rank == 0:
            st.info(i18n.text("md.cell_hint"))
    st.success(i18n.text("structure.current", source=active.source_name, count=len(active.atoms)))
    if active.trajectory:
        st.subheader(i18n.text("viewer.title"))
        st.caption(i18n.text("viewer.interaction_caption"))

    def render_frame(current, mount=None, first=True):
        _render_frame(current, visual_state, i18n, mount, export_name, download_container,
                      include_3d, include_2d, request and first)

    if active.trajectory:
        trajectory_viewer(active, visual_state, i18n,
                          lambda candidate: _change_frame(candidate, visual_state), render_frame)
    else:
        render_frame(active)
    analysis_panel(active, i18n)


def _render_frame(active, visual_state, i18n, mount, export_name, download_container,
                  include_3d, include_2d, request):
    atoms = active.atoms
    render_context = _resolve_cached_render_context(active, visual_state)
    _render_structure_notices(render_context, visual_state, i18n,
                              frame=active.frame if active.trajectory else None)
    applied_view = _initialize_applied_view(active.view_id, visual_state)
    # 组件修订同时覆盖视角与选择草稿代次：任何一次重置都会让浏览器里
    # 滞留的旧相机/选择事件因修订不符而被丢弃。
    component_revision = (
        f"{active.view_id}:{applied_view.view_revision}:sel{_selection_draft_revision(st.session_state)}"
    )
    output_context = replace(
        render_context, config=replace(render_context.config, rotation_matrix=applied_view.rotation_matrix)
    )
    complexity = measure_display_complexity(len(atoms), output_context)
    selected_indices = visual_state.atom_selection.selected_atom_indices
    if not active.trajectory:
        st.subheader(i18n.text("viewer.title"))
        st.caption(i18n.text("viewer.interaction_caption"))
    if complexity.large_3d_interaction:
        st.caption(i18n.text(
            "viewer.large_system_notice", source=complexity.source_atom_count, instances=complexity.atom_instance_count
        ))
    quick_2d = st.session_state.pop(QUICK_DOWNLOAD_KEY, None)
    fmt = quick_2d or visual_state.style.export.format
    send_3d = request and include_3d
    send_2d = include_2d and (request or quick_2d is not None)
    include_marks = st.session_state["meia_export_form_measurements"]
    applied_marks = visible_measurements(st.session_state.get(APPLIED_MEASUREMENTS_KEY, ()), output_context)
    export_request, image_2d = _prepare_image_request(
        active, visual_state, output_context, fmt, send_2d, send_3d, include_marks, i18n, applied_marks)
    if active.trajectory:
        component_revision += f":frame{active.frame}:{active.structure_id}"
    viewer_args = dict(
        figure=create_3d_figure(
            atoms,
            output_context,
            camera=applied_view.camera,
            uirevision=component_revision,
            selected_atom_indices=selected_indices,
            figure_messages=i18n.bundle("figure3d"),
            webgl_only=active.trajectory is not None,
        ),
        structure_id=active.view_id,
        view_revision=component_revision,
        applied_camera=applied_view.camera,
        applied_event_id=applied_view.event_id,
        applied_measurements=[record.spec() for record in applied_marks],
        locale=i18n.locale,
        messages=i18n.bundle("viewer"),
        axis_cameras={axis: camera_for_lattice_axis(atoms.cell.array, axis) for axis in ("a", "b", "c")},
        selected_atom_indices=selected_indices,
        extreme_3d_interaction=complexity.extreme_3d_interaction,
        axis_vectors=None if output_context.lattice_axes is None else output_context.lattice_axes.tolist(),
        show_axes=visual_state.style.cell_periodic.show_axes,
        export_3d=include_3d,
        export_measurements=include_marks,
        export_name=os.path.splitext(active.frame_name)[0] + "_meia",
        export_dpi=visual_state.style.export.dpi,
        export_request=export_request,
        export_2d_bytes=image_2d,
        key="meia_3d_viewer",
    )
    if active.trajectory:
        raw_event = mount(output_context, **viewer_args)
        extraction_controls(active, i18n)
        download_container = st.expander(i18n.text("md.snapshot", frame=active.frame + 1))
    else:
        raw_event = atom_viewer(**viewer_args)
    raw_event = st.session_state.pop(FORWARDED, raw_event)
    _apply_viewer_event(raw_event, active, visual_state, applied_view, component_revision, i18n, output_context)
    render_2d_section(atoms, output_context, active.structure_id, visual_state,
                      complexity, i18n=i18n, include_2d=include_2d, measurements=applied_marks,
                      manual=active.trajectory is not None,
                      refresh_requested=st.session_state.pop(MEASUREMENT_REFRESH_KEY, False))
    render_export_downloads(download_container, active, visual_state, export_name, i18n)


if __name__ == "__main__":
    main()
