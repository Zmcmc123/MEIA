"""MEIA Streamlit 交互界面。"""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from ase import Atoms

from meia import (
    DEFAULT_EXPORT_STEM,
    LOCALE_STORAGE_KEY,
    PRODUCT_FULL_NAME,
    PRODUCT_NAME,
    STYLE_JSON_SUFFIX,
    WORKSPACE_JSON_SUFFIX,
    __version__,
)
from meia.periodic_display import periodic_diagnostic_notice
from meia.export import export_figure
from meia.i18n import (
    APP_LOCALE_SOURCE_KEY,
    APP_LOCALE_WIDGET_KEY,
    I18n,
    Locale,
    LocalizedError,
    initialize_locale,
    load_locale,
    locale_cookie_markup,
    set_manual_locale,
)
from meia.io import StructureReadError, is_supported_structure_filename, read_structure
from meia.presets import (
    PresetError,
    StylePreset,
    WorkspaceSnapshot,
    apply_style_preset,
    load_default_style,
    parse_preset,
)
from meia.preview import (
    PREVIEW_CSS_HEIGHT,
    PREVIEW_CSS_WIDTH,
    ExportRecord,
    PreviewArtifact,
    PreviewKey,
    PreviewStatus,
    current_export,
    measure_display_complexity,
    preview_image_html,
    preview_status,
    render_preview_png,
    should_render_preview,
)
from meia.render_topology import (
    TopologyCacheEntry,
    build_render_topology,
    compose_render_context,
    topology_key,
)
from meia.sidebar import (
    ATOM_SELECTION_DRAFT_REVISION_KEY,
    atom_selection_draft_widget_key,
    load_visual_state,
    matched_bond_pairs,
    render_atom_cell_form,
    render_atom_selection_form,
    render_bond_form,
    render_cell_periodic_form,
    render_export_form,
    render_surface_controls,
    session_surface,
    store_visual_state,
)
from meia.renderer import render_2d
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
from meia.workspace import (
    ActiveWorkspace,
    SnapshotImport,
    SnapshotImportStatus,
    UploadedStructure,
    cached_download_bytes,
    confirm_pending_snapshot,
)


ACTIVE_WORKSPACE_KEY = "meia_active_workspace"
UPLOADED_WORKSPACE_KEY = "meia_uploaded_workspace"
VISUAL_STRUCTURE_ID_KEY = "meia_visual_state_structure_id"
SNAPSHOT_IMPORT_KEY = "meia_snapshot_import"
SNAPSHOT_CONFIRM_KEY = "meia_snapshot_overwrite_confirmed"
TOPOLOGY_CACHE_KEY = "meia_render_topology_cache"
RESET_STYLE_BASELINE_KEY = "meia_reset_style_baseline"
PREVIEW_ARTIFACT_KEY = "meia_2d_preview_artifact"
EXPORT_RECORD_KEY = "meia_image_export_record"
LOCALE_DRAFT_SNAPSHOT_KEY = "meia_locale_draft_snapshot"
LOCALE_DRAFT_PREFIXES = (
    "meia_atom_cell_",
    "meia_bond_form_",
    "meia_surface_",
    "meia_cell_periodic_",
    "meia_atom_selection_",
    "meia_export_form_",
)
LOCALE_DRAFT_KEYS = ("meia_preset_name",)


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
    """在侧栏顶部渲染始终可见的手动语言开关。"""
    current = load_locale(st.session_state)
    if current is None:
        raise RuntimeError("locale must be initialized before rendering its selector")
    selected = st.sidebar.radio(
        i18n.text("locale.selector.label"),
        options=(Locale.ZH_CN, Locale.EN),
        index=0 if current is Locale.ZH_CN else 1,
        format_func=lambda locale: i18n.text(
            "locale.option.zh" if locale is Locale.ZH_CN else "locale.option.en"
        ),
        horizontal=True,
        key=APP_LOCALE_WIDGET_KEY,
        label_visibility="collapsed",
    )
    selected_locale = Locale(selected)
    if selected_locale is not current:
        st.session_state[LOCALE_DRAFT_SNAPSHOT_KEY] = {
            key: value
            for key, value in st.session_state.items()
            if key.startswith(LOCALE_DRAFT_PREFIXES) or key in LOCALE_DRAFT_KEYS
        }
        set_manual_locale(st.session_state, selected_locale)
        st.rerun()
        return I18n(selected_locale)
    draft_snapshot = st.session_state.pop(LOCALE_DRAFT_SNAPSHOT_KEY, None)
    if isinstance(draft_snapshot, dict):
        for key, value in draft_snapshot.items():
            st.session_state[key] = value
    return i18n


def _read_uploaded_structure(uploaded) -> tuple[bytes, Atoms]:
    uploaded_bytes = uploaded.getvalue()
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}") as tmp:
            tmp.write(uploaded_bytes)
            tmp_path = tmp.name
        try:
            atoms = read_structure(tmp_path)
        except StructureReadError as exc:
            cause = exc.__cause__ or exc
            raise StructureReadError(
                f"unable to read uploaded structure {uploaded.name}: {cause}",
                message_key="file.structure_read_error",
                message_params={
                    "filename": uploaded.name,
                    "error_type": type(cause).__name__,
                    "detail": str(cause),
                },
            ) from exc
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return uploaded_bytes, atoms


RESET_WIDGET_PREFIXES = (
    "meia_surface_",
    "meia_atom_cell_",
    "meia_bond_form_",
    "meia_cell_periodic_",
    "meia_atom_selection_",
)

RESET_WIDGET_KEYS = (
    "meia_processed_selection_event_id",
    "meia_pending_atom_selection_indices",
)
RESET_WIDGET_REINITIALIZE_KEY = "meia_reset_widget_reinitialize"


def _clear_reset_scoped_widgets(session_state) -> None:
    """只清理还原模块草稿与选择事件，保留视角、导出和快照状态。"""
    for key in list(session_state):
        if key.startswith(RESET_WIDGET_PREFIXES) or key in RESET_WIDGET_KEYS:
            del session_state[key]


def _consume_reset_widget_reinitialize(session_state) -> bool:
    """在还原后的下一次运行开头再次清理浏览器回传的旧控件值。"""
    if not session_state.pop(RESET_WIDGET_REINITIALIZE_KEY, False):
        return False
    _clear_reset_scoped_widgets(session_state)
    return True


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


BUFFERED_WIDGET_PREFIXES = (
    "meia_view_form_",
    "meia_atom_cell_",
    "meia_bond_form_",
    "meia_surface_",
    "meia_cell_periodic_",
    "meia_atom_selection_",
    "meia_export_form_",
)


def _clear_buffered_visual_widgets(session_state) -> None:
    """丢弃浏览器可能回放的旧表单草稿，并让选择草稿换代。"""
    for key in list(session_state):
        if key.startswith(BUFFERED_WIDGET_PREFIXES):
            del session_state[key]
    _advance_atom_selection_draft_revision(session_state)


def _active_workspace_from_upload(
    uploaded,
    payload_sha256: str | None = None,
) -> tuple[ActiveWorkspace | None, bool]:
    """新载荷替换活动结构；同一载荷保持现状，不覆盖之后应用的快照。"""
    current = st.session_state.get(ACTIVE_WORKSPACE_KEY)
    if current is not None and not isinstance(current, ActiveWorkspace):
        current = None
        st.session_state.pop(ACTIVE_WORKSPACE_KEY, None)
    if uploaded is None:
        return current, False
    if not is_supported_structure_filename(uploaded.name):
        raise LocalizedError(
            "unsupported structure filename or extension",
            message_key="file.unsupported_filename",
            message_params={"filename": uploaded.name},
        )
    if payload_sha256 is None:
        payload_sha256 = sha256(uploaded.getvalue()).hexdigest()
    stored = st.session_state.get(UPLOADED_WORKSPACE_KEY)
    if isinstance(stored, UploadedStructure) and stored.payload_sha256 == payload_sha256:
        return current or stored.workspace, current is None

    _payload, atoms = _read_uploaded_structure(uploaded)
    active = ActiveWorkspace.from_upload(atoms, uploaded.name)
    st.session_state[ACTIVE_WORKSPACE_KEY] = active
    st.session_state[UPLOADED_WORKSPACE_KEY] = UploadedStructure(active, payload_sha256)
    return active, True


def _offer_upload_restore(active, payload_sha256: str | None, i18n: I18n) -> None:
    """活动结构来自快照且上传器仍是本会话上传的同一载荷时，提供返回入口。"""
    stored = st.session_state.get(UPLOADED_WORKSPACE_KEY)
    if (
        payload_sha256 is None
        or active is None
        or active.origin != "snapshot"
        or not isinstance(stored, UploadedStructure)
        or stored.payload_sha256 != payload_sha256
    ):
        return
    if st.button(
        i18n.text("file.restore_upload", source=stored.workspace.source_name),
        key="meia_restore_upload",
    ):
        st.session_state[ACTIVE_WORKSPACE_KEY] = stored.workspace
        st.session_state["meia_notice"] = i18n.text(
            "file.upload_restored", source=stored.workspace.source_name
        )
        st.rerun()


def _reset_visual_state_for_structure(
    active: ActiveWorkspace | None,
    default_style: StylePreset,
    *,
    force: bool = False,
):
    structure_id = active.structure_id if active is not None else "no-structure"
    if (
        force
        or st.session_state.get(VISUAL_STRUCTURE_ID_KEY) != structure_id
        or "meia_visual_state" not in st.session_state
    ):
        atoms = active.atoms if active is not None else Atoms()
        state = initial_state(atoms, default_style)
        store_visual_state(st.session_state, state)
        st.session_state[VISUAL_STRUCTURE_ID_KEY] = structure_id
        st.session_state["meia_processed_selection_event_id"] = None
        # 新结构从默认风格开始，还原基准随之回到默认风格。
        st.session_state.pop(RESET_STYLE_BASELINE_KEY, None)
        _clear_buffered_visual_widgets(st.session_state)
        return state
    return load_visual_state(st.session_state)


def _resolve_cached_render_context(
    active: ActiveWorkspace,
    state: VisualizationState,
):
    """Reuse one validated topology within the current Streamlit session."""
    key = topology_key(
        active.atoms,
        state,
        structure_id=active.structure_id,
    )
    cached = st.session_state.get(TOPOLOGY_CACHE_KEY)
    if isinstance(cached, TopologyCacheEntry) and cached.key == key:
        topology = cached.topology
    else:
        topology = build_render_topology(
            active.atoms,
            state,
            structure_id=active.structure_id,
        )
        st.session_state[TOPOLOGY_CACHE_KEY] = TopologyCacheEntry(
            key=topology.key,
            topology=topology,
        )
    return compose_render_context(
        active.atoms,
        state,
        topology,
        structure_id=active.structure_id,
        surface_builder=lambda atoms, settings: session_surface(active, settings),
    )


def _adopt_visual_state(session_state, active, state, baseline) -> None:
    """一次性切换活动结构与已应用状态；还原基准跟随最近应用的风格。"""
    session_state[ACTIVE_WORKSPACE_KEY] = active
    store_visual_state(session_state, state)
    session_state[RESET_STYLE_BASELINE_KEY] = baseline
    session_state[VISUAL_STRUCTURE_ID_KEY] = active.structure_id
    _clear_buffered_visual_widgets(session_state)


def _apply_pending_snapshot(session_state, flow: SnapshotImport, *, confirmed: bool, i18n: I18n) -> None:
    """先完成快照规范化与校验，成功后才同时替换会话状态。"""
    try:
        activated, normalized_state = confirm_pending_snapshot(flow.pending, confirmed=confirmed)
    except (PresetError, TypeError, ValueError) as exc:
        st.error(i18n.error_text(exc, "file.snapshot_not_applied"))
        return
    flow.complete()
    _adopt_visual_state(session_state, activated, normalized_state, normalized_state.style)
    session_state["meia_processed_selection_event_id"] = None
    session_state["meia_notice"] = i18n.text("file.snapshot_applied")
    st.rerun()


def _periodic_diagnostic_notice(
    render_context,
    i18n: I18n | None = None,
) -> str | None:
    """零长度晶胞轴、多周期块与跨边界键冲突的提示文案由 periodic_display 统一给出。"""
    return periodic_diagnostic_notice(
        render_context.periodic_display.diagnostics,
        i18n or I18n(Locale.ZH_CN),
    )


def _parse_document(upload, expected):
    """严格解析 JSON，并拒绝放错导入口的预设类型。"""
    parsed = parse_preset(upload.getvalue())
    if not isinstance(parsed, expected):
        raise PresetError(
            f"expected {expected.__name__}",
            message_key=(
                "preset.workspace_in_style_slot"
                if expected is StylePreset
                else "preset.style_in_workspace_slot"
            ),
        )
    return parsed


def _render_json_imports(
    active: ActiveWorkspace | None,
    visual_state,
    style_upload,
    snapshot_upload,
    container,
    i18n: I18n | None = None,
) -> None:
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
                st.caption(i18n.text("file.version_notice", version=document.metadata.meia_version,
                                     current=__version__))

        preset = documents.get("style")
        with st.form("meia_style_import_form", clear_on_submit=False):
            apply_style = st.form_submit_button(
                i18n.text("file.apply_style"),
                type="primary",
                disabled=active is None or preset is None,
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
        if status is SnapshotImportStatus.PENDING and flow.payload_sha256 != previous_sha256:
            st.session_state[SNAPSHOT_CONFIRM_KEY] = False  # 新内容必须重新确认
        if status is SnapshotImportStatus.PENDING:
            st.info(i18n.text("file.snapshot_pending", filename=snapshot_upload.name,
                              source=flow.pending.source_name, count=flow.pending.atom_count))
            st.warning(i18n.text("file.snapshot_warning"))
        with st.form("meia_snapshot_import_form", clear_on_submit=False):
            idle = status is not SnapshotImportStatus.PENDING
            confirmed = st.checkbox(
                i18n.text("file.snapshot_confirm"), key=SNAPSHOT_CONFIRM_KEY, disabled=idle,
            )
            apply_snapshot = st.form_submit_button(
                i18n.text("file.apply_snapshot"), type="primary", disabled=idle,
            )
            cancel_snapshot = st.form_submit_button(
                i18n.text("file.cancel_snapshot"), disabled=idle,
            )
        if cancel_snapshot:
            flow.cancel()
            st.session_state["meia_notice"] = i18n.text("file.snapshot_cancelled")
            st.rerun()
        if apply_snapshot:
            _apply_pending_snapshot(st.session_state, flow, confirmed=confirmed, i18n=i18n)
        if status is SnapshotImportStatus.CANCELLED:
            st.caption(i18n.text("file.snapshot_cancelled"))
            if st.button(i18n.text("file.retry_snapshot"), key="meia_snapshot_retry"):
                flow.retry()
                st.rerun()


def _initialize_applied_view(structure_id: str, visual_state) -> AppliedViewState:
    active_view = visual_state.style.view
    control_token = (
        structure_id,
        active_view.rotation,
        active_view.camera.eye,
        active_view.camera.up,
        active_view.camera.center,
    )
    required = {
        "meia_applied_camera",
        "meia_applied_rotation_matrix",
        "meia_processed_viewer_event_id",
        "meia_view_revision",
    }
    if (
        st.session_state.get("meia_view_control_token") != control_token
        or not required.issubset(st.session_state)
    ):
        revision = "state:" + sha256(repr(control_token).encode("utf-8")).hexdigest()[:16]
        applied = AppliedViewState(
            camera=active_view.camera,
            rotation_matrix=camera_to_rotation_matrix(active_view.camera),
            event_id=None,
            view_revision=revision,
        )
        st.session_state["meia_view_control_token"] = control_token
        store_applied_view_state(st.session_state, applied)
        return applied
    return load_applied_view_state(st.session_state)


def _render_global_forms(
    active,
    visual_state,
    default_style,
    i18n: I18n | None = None,
):
    i18n = i18n or I18n(Locale.ZH_CN)
    atoms = active.atoms if active is not None else Atoms()
    with st.sidebar:
        st.divider()
        st.header(i18n.text("sidebar.parameters"))

        with st.expander(i18n.text("sidebar.atoms"), expanded=False):
            submitted_atom_cell = render_atom_cell_form(
                visual_state.style.atom_cell,
                visual_state.style.size_profiles,
                atoms,
                default_style.style.atom_cell.element_colors,
                i18n,
            )
            if submitted_atom_cell is not None:
                visual_state = replace_atom_and_size_profiles(
                    visual_state,
                    submitted_atom_cell.atom_cell,
                    submitted_atom_cell.size_profiles,
                )
                store_visual_state(st.session_state, visual_state)
                # 全局倍率或基础半径会联动所有元素的绝对半径字段；立即重跑，
                # 让 keyed 控件从刚应用的类型化状态重新初始化。
                st.rerun()

        with st.expander(i18n.text("sidebar.bonds"), expanded=False):
            submitted_bonds = render_bond_form(
                visual_state.style.bonds,
                visual_state.style.size_profiles,
                atoms,
                i18n,
            )
            if submitted_bonds is not None:
                visual_state = replace_bonds_and_size_profiles(
                    visual_state,
                    submitted_bonds.bonds,
                    submitted_bonds.size_profiles,
                )
                store_visual_state(st.session_state, visual_state)

        with st.expander(i18n.text("sidebar.periodic"), expanded=False):
            submitted_cell_periodic = render_cell_periodic_form(
                visual_state.style.cell_periodic,
                atoms,
                i18n,
            )
            if submitted_cell_periodic is not None:
                visual_state = replace_cell_periodic(
                    visual_state,
                    submitted_cell_periodic,
                )
                store_visual_state(st.session_state, visual_state)

        if active is not None:
            with st.expander(i18n.text("sidebar.selection"), expanded=False):
                submitted_selection = render_atom_selection_form(
                    visual_state.atom_selection,
                    atoms,
                    matched_bond_pairs(visual_state.style.bonds, atoms),
                    i18n,
                )
                if submitted_selection is not None:
                    visual_state = replace_atom_selection(
                        visual_state,
                        submitted_selection,
                    )
                    store_visual_state(st.session_state, visual_state)

            surface_state = render_surface_controls(active, visual_state, i18n)
            if surface_state is not visual_state:
                visual_state = surface_state
                store_visual_state(st.session_state, visual_state)

        with st.expander(i18n.text("sidebar.export"), expanded=False):
            submitted_export = render_export_form(visual_state.style.export, i18n)
            if submitted_export is not None:
                visual_state = replace_export(visual_state, submitted_export)
                store_visual_state(st.session_state, visual_state)
            export_name = st.text_input(
                i18n.text("export.name"),
                value=DEFAULT_EXPORT_STEM,
                key="meia_preset_name",
            )
            download_container = st.container()

        reset_clicked = st.button(
            i18n.text("sidebar.reset"),
            disabled=active is None,
            use_container_width=True,
            key="meia_reset_visual_modules",
        )
        if reset_clicked:
            # 基准是最近应用的风格（预设或快照），否则是默认风格。
            baseline = st.session_state.get(RESET_STYLE_BASELINE_KEY)
            if not isinstance(baseline, PortableStyle):
                baseline = default_style.style
            try:
                reset_state = reset_visual_modules_from_style(
                    visual_state,
                    baseline,
                    atoms,
                )
            except (TypeError, ValueError) as exc:
                st.error(i18n.error_text(exc, "sidebar.reset_failed"))
            else:
                store_visual_state(st.session_state, reset_state)
                _clear_reset_scoped_widgets(st.session_state)
                _advance_atom_selection_draft_revision(st.session_state)
                st.session_state[RESET_WIDGET_REINITIALIZE_KEY] = True
                st.session_state["meia_notice"] = i18n.text("sidebar.reset_done")
                st.rerun()

    return visual_state, export_name, download_container


def _show_2d_preview(status: PreviewStatus, png: bytes | None, i18n: I18n) -> None:
    st.caption(i18n.text(f"preview.{status.value}"))
    if png:
        st.markdown(
            preview_image_html(png, alt_text=i18n.text("preview.alt")),
            unsafe_allow_html=True,
        )
        st.caption(
            i18n.text(
                "preview.pixel_density",
                width=PREVIEW_CSS_WIDTH,
                height=PREVIEW_CSS_HEIGHT,
            )
        )


def _render_export_downloads(
    container,
    export_record: ExportRecord | None,
    active,
    state,
    export_name,
    i18n: I18n | None = None,
) -> None:
    """发布两份 JSON；图像下载只在导出字节与当前预览一致时可用。"""
    i18n = i18n or I18n(Locale.ZH_CN)
    with container:
        safe_name = export_name.strip() or DEFAULT_EXPORT_STEM
        try:
            style_bytes, workspace_bytes = cached_download_bytes(
                st.session_state, active, state, safe_name, __version__
            )
        except Exception as exc:
            st.error(i18n.error_text(exc, "export.generation_failed"))
            return

        stem = os.path.splitext(active.source_name)[0]
        if export_record is not None and not export_record.failed:
            export_format = export_record.export_format
            st.download_button(
                label=i18n.text("export.download_image", format=export_format.upper()),
                data=export_record.export_bytes,
                file_name=f"{stem}_meia.{export_format}",
                mime={
                    "svg": "image/svg+xml",
                    "png": "image/png",
                    "pdf": "application/pdf",
                }.get(export_format, "application/octet-stream"),
            )
        else:
            st.caption(i18n.text(
                "export.image_failed" if export_record else "export.image_unavailable"
            ))
        st.download_button(
            label=i18n.text("export.download_style"),
            data=style_bytes,
            file_name=f"{safe_name}{STYLE_JSON_SUFFIX}",
            mime="application/json",
        )
        st.download_button(
            label=i18n.text("export.download_workspace"),
            data=workspace_bytes,
            file_name=f"{safe_name}{WORKSPACE_JSON_SUFFIX}",
            mime="application/json",
        )


def _generate_2d_outputs(
    atoms,
    output_context,
    preview_key: PreviewKey,
    export_format: str,
    *,
    preview_needed: bool,
    export_needed: bool,
    i18n: I18n,
) -> None:
    """渲染一次 2D 图，分别缓存预览 PNG 与导出字节。

    导出失败只记录原因：预览保留，之后的 rerun 不再重渲染，直到用户点击重试。
    """
    session_state = st.session_state
    figure_2d = None
    error = None
    try:
        with st.spinner(i18n.text("preview.rendering")):
            figure_2d = render_2d(atoms, output_context)
        if preview_needed:
            preview_png = render_preview_png(
                figure_2d,
                transparent=output_context.config.transparent,
            )
            if not preview_png:
                raise ValueError("preview image data was not generated")
            session_state[PREVIEW_ARTIFACT_KEY] = PreviewArtifact(preview_key, preview_png)
        if export_needed:
            with st.spinner(i18n.text("export.preparing_image", format=export_format.upper())):
                export_bytes = export_figure(figure_2d, export_format, output_context.config)
            if not export_bytes:
                raise ValueError("export image data was not generated")
            session_state[EXPORT_RECORD_KEY] = ExportRecord(
                preview_key, export_format, export_bytes=export_bytes
            )
    except Exception as exc:
        error = exc
    finally:
        if figure_2d is not None:
            plt.close(figure_2d)
    if error is None:
        return
    preview_is_current = (
        preview_status(session_state.get(PREVIEW_ARTIFACT_KEY), preview_key)
        is PreviewStatus.CURRENT
    )
    if preview_needed and not preview_is_current:
        st.error(i18n.error_text(error, "export.generation_failed"))  # 预览本身失败：下次运行重试
    else:
        session_state[EXPORT_RECORD_KEY] = ExportRecord(preview_key, export_format, error=error)


def _apply_viewer_event(
    raw_event,
    active,
    visual_state,
    applied_view,
    component_revision: str,
    i18n: I18n | None = None,
) -> None:
    """只接受属于当前组件修订的事件；其余滞留值由校验层静默丢弃。"""
    i18n = i18n or I18n(Locale.ZH_CN)
    if not isinstance(raw_event, dict):
        return
    identity = {
        "current_structure_id": active.structure_id,
        "component_revision": component_revision,
    }
    try:
        if raw_event.get("event_type") == "select_atoms":
            selection = accept_atom_selection_batch_event(
                raw_event,
                **identity,
                processed_event_id=st.session_state.get(
                    "meia_processed_selection_event_id"
                ),
                atom_count=len(active.atoms),
            )
            if selection is None:
                return
            updated = replace_selected_indices(
                visual_state.atom_selection,
                selection.atom_indices,
                len(active.atoms),
            )
            visual_state = replace_atom_selection(visual_state, updated)
            store_visual_state(st.session_state, visual_state)
            st.session_state["meia_processed_selection_event_id"] = selection.event_id
            st.session_state["meia_pending_atom_selection_indices"] = (
                updated.selected_atom_indices
            )
            st.rerun()

        accepted_camera = accept_apply_camera_event(
            raw_event,
            **identity,
            processed_event_id=applied_view.event_id,
        )
        if accepted_camera is None:
            return
        updated_view = update_applied_view(applied_view, accepted_camera)
        store_applied_view_state(st.session_state, updated_view)
        visual_state = apply_camera_only(visual_state, accepted_camera.camera)
        store_visual_state(st.session_state, visual_state)
        st.session_state["meia_view_control_token"] = (
            active.structure_id,
            visual_state.style.view.rotation,
            visual_state.style.view.camera.eye,
            visual_state.style.view.camera.up,
            visual_state.style.view.camera.center,
        )
        st.rerun()
    except ViewerEventError as exc:
        st.error(i18n.error_text(exc, "viewer.event_failed"))


def _render_main_title(i18n: I18n) -> None:
    if i18n.locale is Locale.ZH_CN:
        st.title(i18n.text("app.title.zh"))
        return
    st.markdown(
        f'<h1><strong>{PRODUCT_NAME}</strong> '
        '<span style="font-size:0.55em;font-weight:500">'
        f'- {PRODUCT_FULL_NAME}'
        '</span></h1>',
        unsafe_allow_html=True,
    )


def main() -> None:
    page_locale = load_locale(st.session_state)
    page_title = (
        I18n(page_locale).text("app.page_title")
        if page_locale is not None
        else "MEIA"
    )
    st.set_page_config(page_title=page_title, page_icon="⚛", layout="wide")
    i18n = _initialize_i18n()
    i18n = _render_locale_selector(i18n)
    _consume_reset_widget_reinitialize(st.session_state)
    pending_selection = st.session_state.pop(
        "meia_pending_atom_selection_indices", None
    )
    selection_revision = _selection_draft_revision(st.session_state)
    if pending_selection is not None:
        st.session_state[
            atom_selection_draft_widget_key("meia_atom_selection_indices", selection_revision)
        ] = list(pending_selection)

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
        i18n.text("file.module"),
        expanded=st.session_state.get(ACTIVE_WORKSPACE_KEY) is None,
    )
    with file_module:
        structure_upload = st.file_uploader(
            i18n.text("file.upload_structure"),
            help=i18n.text("file.upload_structure_help"),
            key="meia_structure_upload",
        )
        style_upload = st.file_uploader(
            i18n.text("file.import_style"),
            type=["json"],
            key="meia_style_upload",
        )
        st.caption(i18n.text("file.default_style_path_hint"))
        snapshot_upload = st.file_uploader(
            i18n.text("file.import_snapshot"),
            type=["json"],
            key="meia_snapshot_upload",
        )

    upload_sha256 = (
        sha256(structure_upload.getvalue()).hexdigest() if structure_upload is not None else None
    )
    try:
        active, replaced_structure = _active_workspace_from_upload(structure_upload, upload_sha256)
    except Exception as exc:
        st.error(i18n.error_text(exc, "file.structure_read_failed"))
        return

    visual_state = _reset_visual_state_for_structure(
        active,
        default_style,
        force=replaced_structure,
    )
    _render_json_imports(active, visual_state, style_upload, snapshot_upload, file_module, i18n)
    with file_module:
        _offer_upload_restore(active, upload_sha256, i18n)
    visual_state, export_name, download_container = _render_global_forms(
        active,
        visual_state,
        default_style,
        i18n,
    )

    if active is None:
        with st.sidebar:
            st.caption(i18n.text("file.empty_sidebar_help"))
        st.info(i18n.text("file.start_prompt"))
        return

    atoms = active.atoms
    st.success(
        i18n.text(
            "structure.current",
            source=active.source_name,
            count=len(atoms),
        )
    )
    render_context = _resolve_cached_render_context(active, visual_state)
    if render_context.surface is not None:
        surface = render_context.surface
        if visual_state.surface.mode == "density":
            st.caption(i18n.text("surface.density_status", count=len(surface.indices),
                                 coverage=f"{surface.coverage:.1%}"))
        else:
            st.caption(i18n.text("surface.fit_status", count=len(surface.indices),
                                 residual=f"{surface.max_residual:.2g}"))
    diagnostic_notice = _periodic_diagnostic_notice(render_context, i18n)
    if diagnostic_notice is not None:
        st.warning(diagnostic_notice)
    if not any(
        instance.source_atom_index not in render_context.hidden_atom_indices
        for instance in render_context.periodic_display.atom_instances
    ):
        st.caption(i18n.text("structure.no_visible_atoms"))
    applied_view = _initialize_applied_view(active.structure_id, visual_state)
    # 组件修订同时覆盖视角与选择草稿代次：任何一次重置都会让浏览器里
    # 滞留的旧相机/选择事件因修订不符而被丢弃。
    component_revision = (
        f"{active.structure_id}:{applied_view.view_revision}:sel{selection_revision}"
    )
    selected_indices = visual_state.atom_selection.selected_atom_indices
    output_config = replace(
        render_context.config,
        rotation_matrix=applied_view.rotation_matrix,
    )
    output_context = replace(render_context, config=output_config)
    complexity = measure_display_complexity(len(atoms), output_context)
    st.subheader(i18n.text("viewer.title"))
    st.caption(i18n.text("viewer.interaction_caption"))
    if complexity.large_3d_interaction:
        st.caption(
            i18n.text(
                "viewer.large_system_notice",
                source=complexity.source_atom_count,
                instances=complexity.atom_instance_count,
            )
        )
    figure_3d = create_3d_figure(
        atoms,
        output_context,
        camera=applied_view.camera,
        uirevision=component_revision,
        selected_atom_indices=selected_indices,
        figure_messages=i18n.bundle("figure3d"),
    )
    axis_cameras = {
        axis: camera_for_lattice_axis(atoms.cell.array, axis)
        for axis in ("a", "b", "c")
    }
    raw_event = atom_viewer(
        figure=figure_3d,
        structure_id=active.structure_id,
        view_revision=component_revision,
        applied_camera=applied_view.camera,
        locale=i18n.locale,
        messages=i18n.bundle("viewer"),
        axis_cameras=axis_cameras,
        selected_atom_indices=selected_indices,
        extreme_3d_interaction=complexity.extreme_3d_interaction,
        key="meia_3d_viewer",
    )
    _apply_viewer_event(raw_event, active, visual_state, applied_view, component_revision, i18n)

    st.subheader(i18n.text("preview.title"))
    current_preview_key = PreviewKey.build(
        active.structure_id,
        visual_state,
        applied_view.rotation_matrix,
    )
    preview_artifact = st.session_state.get(PREVIEW_ARTIFACT_KEY)
    if not isinstance(preview_artifact, PreviewArtifact) or (
        preview_artifact.key.structure_id != active.structure_id
    ):
        st.session_state.pop(PREVIEW_ARTIFACT_KEY, None)
        preview_artifact = None
    status = preview_status(preview_artifact, current_preview_key)
    refresh_requested = False
    if complexity.manual_2d_recommended:
        st.caption(
            i18n.text(
                "preview.complexity",
                source=complexity.source_atom_count,
                instances=complexity.atom_instance_count,
                artists=complexity.estimated_2d_artist_count,
            )
        )
        refresh_requested = st.button(
            i18n.text("preview.refresh"),
            key="meia_refresh_2d_preview",
            use_container_width=True,
        )

    export_format = visual_state.style.export.format
    export_record = current_export(
        st.session_state.get(EXPORT_RECORD_KEY), current_preview_key, export_format
    )
    preview_needed = should_render_preview(
        complexity, status, refresh_requested=refresh_requested
    )
    # 导出只在预览刚渲染、或预览仍有效但尚无导出记录（重试）时进行；
    # 大体系的 2D 渲染仍完全由用户点击触发。
    export_needed = export_record is None and (preview_needed or status is PreviewStatus.CURRENT)
    if preview_needed or export_needed:
        _generate_2d_outputs(
            atoms,
            output_context,
            current_preview_key,
            export_format,
            preview_needed=preview_needed,
            export_needed=export_needed,
            i18n=i18n,
        )

    preview_artifact = st.session_state.get(PREVIEW_ARTIFACT_KEY)
    status = preview_status(
        preview_artifact if isinstance(preview_artifact, PreviewArtifact) else None,
        current_preview_key,
    )
    _show_2d_preview(
        status,
        preview_artifact.preview_png if isinstance(preview_artifact, PreviewArtifact) else None,
        i18n,
    )
    export_record = current_export(
        st.session_state.get(EXPORT_RECORD_KEY), current_preview_key, export_format
    )
    if export_record is not None and export_record.failed:
        st.error(i18n.error_text(export_record.error, "export.generation_failed"))
        if st.button(i18n.text("export.retry"), key="meia_retry_export"):
            st.session_state.pop(EXPORT_RECORD_KEY, None)
            st.rerun()
    _render_export_downloads(
        download_container, export_record, active, visual_state, export_name, i18n
    )


if __name__ == "__main__":
    main()
