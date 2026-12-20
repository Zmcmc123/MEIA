"""3D 相机、已应用视角、Viewer 事件、组件适配与 Plotly 图元。"""

import json
import re
from pathlib import Path
from unittest.mock import Mock

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms
from ase.utils import rotate
from matplotlib.patches import Ellipse, Polygon

from meia.atom_styles import AtomSelectionSettings, HiddenAtom
from meia.components import atom_viewer as atom_viewer_package
from meia.components.atom_viewer import REQUIRED_MESSAGE_KEYS, render_atom_viewer
from meia.config import RenderConfig
from meia.i18n import I18n, Locale
from meia.bond_rules import BondPairRule, BondSettings
from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.presets import PresetError, load_default_style, parse_preset
from meia.presets import style_preset_to_json
from meia.renderer import render_2d
from meia.size_profiles import CovalentSizeProfile, SizeProfileSettings
from meia.view_state import (
    AcceptedCameraEvent,
    AppliedViewState,
    ApplyCameraEvent,
    AtomSelectionEvent,
    CameraState,
    CameraValidationError,
    ViewerEventError,
    accept_apply_camera_event,
    accept_atom_selection_batch_event,
    accept_atom_selection_event,
    camera_for_lattice_axis,
    camera_to_rotation_matrix,
    load_applied_view_state,
    parse_apply_camera_event,
    parse_atom_selection_batch_event,
    rotation_matrix_to_camera,
    store_applied_view_state,
    update_applied_view,
)
from meia.visual_state import (
    BondModuleSettings,
    PortableStyle,
    VisualizationState,
    resolve_render_context,
)


def valid_event(structure_id="structure-a", event_id="event-1"):
    """返回包含全部协议字段的有效 apply_camera 事件。"""
    return {
        "event_type": "apply_camera",
        "event_id": event_id,
        "structure_id": structure_id,
        "camera": {
            "eye": {"x": 1.0, "y": 1.0, "z": 1.0},
            "up": {"x": 0.0, "y": 0.0, "z": 1.0},
            "center": {"x": 0.0, "y": 0.0, "z": 0.0},
            "projection": {"type": "orthographic"},
        },
    }


def valid_selection_event(
    structure_id="structure-a",
    event_id="selection-1",
    atom_index=1,
    atom_symbol="O",
):
    """返回一个完整的 select_atom 事件。"""
    return {
        "event_type": "select_atom",
        "event_id": event_id,
        "structure_id": structure_id,
        "atom_index": atom_index,
        "atom_symbol": atom_symbol,
    }


def valid_batch_selection_event(
    structure_id="structure-a",
    event_id="selection-batch-1",
    atom_indices=None,
):
    """返回一个完整的 select_atoms 批量确认事件。"""
    return {
        "event_type": "select_atoms",
        "event_id": event_id,
        "structure_id": structure_id,
        "atom_indices": [0, 2] if atom_indices is None else atom_indices,
    }


def test_camera_state_fills_defaults_and_serializes_plotly_shape():
    """缺少字段时仍应得到完整且固定为正交投影的 Plotly 相机。"""
    camera = CameraState.from_mapping({"eye": {"x": 1, "y": 1, "z": 0}})

    assert camera.center == (0.0, 0.0, 0.0)
    assert camera.up == (0.0, 0.0, 1.0)
    assert camera.projection == "orthographic"
    assert camera.to_plotly_dict()["projection"] == {"type": "orthographic"}


def test_camera_matrix_uses_columns_for_row_vector_projection():
    """行向量投影必须依次产生屏幕右、屏幕上和深度坐标。"""
    camera = CameraState(
        eye=(1.0, 1.0, 0.0),
        center=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
    )

    rotation = camera_to_rotation_matrix(camera)
    root_two = np.sqrt(2.0)

    assert np.allclose(
        np.array([-1.0 / root_two, 1.0 / root_two, 0.0]) @ rotation,
        [1.0, 0.0, 0.0],
    )
    assert np.allclose(rotation.T @ rotation, np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_camera_pan_does_not_change_2d_orientation():
    """Plotly 平移同时移动 eye 与 center，不应改变 2D 旋转矩阵。"""
    applied = CameraState(eye=(1.0, 1.0, 1.0))
    pan = np.array((0.3, -0.2, 0.1))
    panned = CameraState(
        eye=tuple(np.array((1.0, 1.0, 1.0)) + pan),
        center=tuple(pan),
    )

    assert np.allclose(
        camera_to_rotation_matrix(applied),
        camera_to_rotation_matrix(panned),
    )


def test_camera_rotation_follows_center_minus_eye():
    """只移动 center 而保持 eye 不动是绕目标点旋转，2D 方向必须跟随变化。"""
    camera = CameraState(eye=(3.0, -1.0, 2.0), center=(0.5, 0.25, 0.0))
    shifted = CameraState(eye=(2.5, -1.25, 2.0))

    rotation = camera_to_rotation_matrix(camera)

    assert np.allclose(rotation, camera_to_rotation_matrix(shifted))
    assert not np.allclose(rotation, camera_to_rotation_matrix(
        CameraState(eye=camera.eye)
    ))


def test_lattice_axis_camera_uses_nonorthogonal_direct_vector_and_orthogonalizes_up():
    """非正交晶胞的 a 视角不得退化为全局 X 轴。"""
    cell = np.array(
        [
            [2.0, 1.0, 0.0],
            [0.0, 3.0, 0.5],
            [0.2, 0.0, 4.0],
        ]
    )

    camera = camera_for_lattice_axis(cell, "a", eye_distance=2.0)

    assert np.allclose(
        np.asarray(camera.eye) / np.linalg.norm(camera.eye),
        cell[0] / np.linalg.norm(cell[0]),
    )
    assert np.linalg.norm(camera.eye) == pytest.approx(2.0)
    assert np.linalg.norm(camera.up) == pytest.approx(1.0)
    assert np.dot(camera.eye, camera.up) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "camera",
    [
        {"eye": {"x": 0, "y": 0, "z": 0}},
        {"eye": {"x": 1, "y": 1, "z": 1}, "center": {"x": 1, "y": 1, "z": 1}},
        {"eye": {"x": 0, "y": 0, "z": 2}, "up": {"x": 0, "y": 0, "z": 1}},
        {"eye": {"x": 1, "y": 1, "z": 0}, "up": {"x": 0, "y": 0, "z": 0}},
        {"projection": {"type": "perspective"}},
    ],
)
def test_degenerate_camera_is_rejected_before_rendering(camera):
    """退化或透视相机在解析边界就被拒绝，不会等到渲染或还原时才失败。"""
    with pytest.raises(CameraValidationError):
        CameraState.from_mapping(camera)
    with pytest.raises(ViewerEventError):
        accept_apply_camera_event(
            {**valid_event(), "camera": camera},
            current_structure_id="structure-a",
            processed_event_id=None,
        )


def test_preset_camera_is_rejected_at_the_parse_boundary():
    """预设或工作状态快照里的坏相机在解析时报告可翻译错误。"""
    document = json.loads(style_preset_to_json(load_default_style()))
    document["view"]["camera"]["eye"] = {"x": 0.0, "y": 0.0, "z": 0.0}

    with pytest.raises(PresetError) as rejected:
        parse_preset(json.dumps(document))

    assert rejected.value.message_key == "camera.invalid"
    assert rejected.value.message_params["detail"] == "camera eye vector must be non-zero"


@pytest.mark.parametrize("rotation_text", ["45z,90x"])
def test_rotation_matrix_camera_round_trip_preserves_orientation(rotation_text):
    """预设矩阵反转为相机后必须无损恢复观察方向。"""
    rotation = rotate(rotation_text)

    camera = rotation_matrix_to_camera(rotation)
    recovered = camera_to_rotation_matrix(camera)

    assert np.allclose(recovered, rotation, atol=1e-10)


@pytest.mark.parametrize("rotation", [np.eye(2), np.diag([1.0, 1.0, -1.0])])
def test_invalid_rotation_matrix_is_rejected(rotation):
    """非 3×3 或左手矩阵不得生成 Plotly 相机。"""
    with pytest.raises(CameraValidationError):
        rotation_matrix_to_camera(rotation)


def test_apply_camera_events_are_typed_deduplicated_and_structure_bound():
    """只有当前构型、未处理过且格式完整的事件才能成为相机更新。"""
    event = parse_apply_camera_event(valid_event())
    assert isinstance(event, ApplyCameraEvent)
    assert event.camera.projection == "orthographic"
    assert parse_apply_camera_event(None) is None

    accepted = accept_apply_camera_event(
        valid_event(), current_structure_id="structure-a", processed_event_id=None
    )
    assert np.allclose(accepted.rotation_matrix, camera_to_rotation_matrix(accepted.camera))
    assert accept_apply_camera_event(
        valid_event(), current_structure_id="structure-a", processed_event_id="event-1"
    ) is None
    assert accept_apply_camera_event(
        valid_event(structure_id="old"), current_structure_id="new", processed_event_id=None
    ) is None


@pytest.mark.parametrize(
    "event",
    [
        "apply_camera",
        {"event_type": "apply_camera", "event_id": "event-1", "structure_id": "s"},
        {**valid_event(), "structure_id": " "},
        {**valid_event(), "camera": {"projection": {"type": "perspective"}}},
        {**valid_event(), "camera": {"eye": {"x": float("nan"), "y": 1.0, "z": 1.0}}},
    ],
)
def test_malformed_viewer_event_is_rejected(event):
    """不完整、未知或数值无效的组件事件必须保留上一视角。"""
    with pytest.raises(ViewerEventError):
        accept_apply_camera_event(
            event, current_structure_id="structure-a", processed_event_id=None
        )


def test_atom_selection_event_follows_the_current_structure_once():
    event = accept_atom_selection_event(
        valid_selection_event(),
        current_structure_id="structure-a",
        processed_event_id=None,
        atom_symbols=["C", "O", "H"],
    )
    assert event == AtomSelectionEvent(
        event_id="selection-1", structure_id="structure-a", atom_index=1, atom_symbol="O"
    )
    assert accept_atom_selection_event(
        valid_selection_event(),
        current_structure_id="structure-a",
        processed_event_id="selection-1",
        atom_symbols=["C", "O"],
    ) is None
    assert accept_atom_selection_event(
        valid_selection_event(),
        current_structure_id="new",
        processed_event_id=None,
        atom_symbols=["C", "O"],
    ) is None


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (valid_selection_event(atom_index=True), "atom_index"),
        (valid_selection_event(atom_symbol=""), "atom_symbol"),
        (valid_selection_event(atom_index=2), "range"),
        (valid_selection_event(atom_symbol="C"), "symbol"),
    ],
)
def test_atom_selection_event_rejects_malformed_or_mismatched_atoms(event, message):
    """组件不能用隐式数值转换、空身份或越界索引绕过点选协议。"""
    with pytest.raises(ViewerEventError, match=message):
        accept_atom_selection_event(
            event,
            current_structure_id="structure-a",
            processed_event_id=None,
            atom_symbols=["C", "O"],
        )


def test_batch_selection_event_requires_a_canonical_in_range_set():
    event = parse_atom_selection_batch_event(valid_batch_selection_event())
    assert event.atom_indices == (0, 2)
    arguments = {
        "current_structure_id": "structure-a",
        "processed_event_id": None,
        "atom_count": 3,
    }
    assert accept_atom_selection_batch_event(
        valid_batch_selection_event(), **arguments
    ) is not None
    arguments["processed_event_id"] = "selection-batch-1"
    assert accept_atom_selection_batch_event(
        valid_batch_selection_event(), **arguments
    ) is None


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (valid_batch_selection_event(atom_indices=[0, True]), "atom_indices"),
        (valid_batch_selection_event(atom_indices=[2, 0]), "canonical"),
        (valid_batch_selection_event(atom_indices=[0, 3]), "range"),
    ],
)
def test_batch_selection_event_rejects_malformed_or_out_of_range_indices(event, message):
    """批量协议拒绝隐式转换、重复、非升序和越界索引。"""
    with pytest.raises(ViewerEventError, match=message):
        accept_atom_selection_batch_event(
            event,
            current_structure_id="structure-a",
            processed_event_id=None,
            atom_count=3,
        )


def _applied_view(rotation="90x", view_revision="preset:structure-a:90x"):
    matrix = np.asarray(rotate(rotation), dtype=float)
    return AppliedViewState(
        camera=rotation_matrix_to_camera(matrix),
        rotation_matrix=matrix,
        event_id=None,
        view_revision=view_revision,
    )


def test_accepted_event_replaces_applied_view_atomically():
    """一次用户确认必须同步替换相机、矩阵、事件 ID 和 revision。"""
    initial = _applied_view()
    camera = CameraState(eye=(0.0, 2.0, 0.0))
    accepted = AcceptedCameraEvent(
        event_id="event-2",
        camera=camera,
        rotation_matrix=camera_to_rotation_matrix(camera),
    )

    updated = update_applied_view(initial, accepted)

    assert updated.event_id == "event-2"
    assert updated.camera == camera
    assert np.allclose(updated.rotation_matrix, accepted.rotation_matrix)
    assert updated.view_revision == "camera:event-2"


def test_applied_view_session_adapter_uses_fixed_keys():
    """Session 适配器必须集中维护设计中约定的状态键。"""
    session = {}
    expected = _applied_view()

    store_applied_view_state(session, expected)
    actual = load_applied_view_state(session)

    assert set(session) == {
        "meia_applied_camera",
        "meia_applied_rotation_matrix",
        "meia_processed_viewer_event_id",
        "meia_view_revision",
    }
    assert actual.camera == expected.camera
    assert np.allclose(actual.rotation_matrix, expected.rotation_matrix)
    assert actual.event_id is None


def _viewer_call(**overrides):
    """返回传给组件适配器的最小完整参数集。"""
    figure = Mock()
    figure.to_json.return_value = '{"data": [], "layout": {}}'
    arguments = {
        "figure": figure,
        "structure_id": "abc",
        "view_revision": "preset:abc:90x",
        "applied_camera": CameraState(),
        "locale": Locale.EN,
        "messages": I18n(Locale.EN).bundle("viewer"),
        "axis_cameras": {
            axis: camera_for_lattice_axis(np.eye(3), axis) for axis in ("a", "b", "c")
        },
        "key": "viewer",
    }
    arguments.update(overrides)
    return arguments


def test_component_adapter_crosses_the_json_boundary(monkeypatch):
    """Adapter 传入标准 JSON 标量、界面语言与 viewer 词条，并转发晶轴预设相机。"""
    component = Mock(return_value=None)
    monkeypatch.setattr("meia.components.atom_viewer._component", component)
    arguments = _viewer_call(
        selected_atom_indices=(0, 2),
        batch_selection_enabled=True,
        extreme_3d_interaction=True,
    )

    result = render_atom_viewer(**arguments)

    assert result is None
    kwargs = component.call_args.kwargs
    assert kwargs["figure"] == {"data": [], "layout": {}}
    assert kwargs["applied_camera"] == CameraState().to_plotly_dict()
    assert kwargs["selected_atom_indices"] == [0, 2]
    assert (kwargs["batch_selection_enabled"], kwargs["extreme_3d_interaction"]) == (True, True)
    assert (kwargs["locale"], kwargs["default"]) == ("en", None)
    # 只下发前端声明的词条；应用自用的 viewer.* 文案不进入 iframe。
    assert kwargs["messages"] == {
        key: arguments["messages"][key] for key in sorted(REQUIRED_MESSAGE_KEYS)
    }
    assert len(arguments["messages"]) > len(kwargs["messages"])
    assert kwargs["axis_cameras"] == {
        axis: camera.to_plotly_dict()
        for axis, camera in arguments["axis_cameras"].items()
    }
    assert kwargs["axis_cameras"]["c"]["up"] == {"x": 0.0, "y": 1.0, "z": 0.0}

    with pytest.raises(TypeError):
        render_atom_viewer(**_viewer_call(extreme_3d_interaction="yes"))


def test_component_adapter_reports_missing_frontend_messages(monkeypatch):
    """缺少前端必需词条时在 Python 侧列出缺失键，而不是让 iframe 报技术错误。"""
    component = Mock(return_value=None)
    monkeypatch.setattr("meia.components.atom_viewer._component", component)
    messages = I18n(Locale.EN).bundle("viewer")
    del messages["selection.confirming"]
    del messages["orbit.left"]

    with pytest.raises(ValueError, match=r"\['orbit.left', 'selection.confirming'\]"):
        render_atom_viewer(**_viewer_call(messages=messages))

    component.assert_not_called()


def test_frontend_and_python_agree_on_required_viewer_messages():
    """前端、适配器与两份语言包对 viewer 词条键集合必须完全一致。"""
    source = (
        Path(atom_viewer_package.__file__).parent / "frontend" / "src" / "viewer-messages.mjs"
    ).read_text(encoding="utf-8")
    declared = re.search(
        r"REQUIRED_VIEWER_MESSAGE_KEYS = Object\.freeze\(\[(.*?)\]\)", source, re.S
    )

    frontend_keys = frozenset(re.findall(r'"([^"]+)"', declared.group(1)))

    assert frontend_keys == REQUIRED_MESSAGE_KEYS
    for locale in Locale:
        assert REQUIRED_MESSAGE_KEYS <= I18n(locale).bundle("viewer").keys()


def _replica_context(**selection):
    """沿 a 展开两个副本的 H2O 片段（一个 O–H 键），用于 3D 副本身份测试。"""
    atoms = Atoms(
        "HO",
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=[True, False, False],
    )
    style = PortableStyle(
        size_profiles=SizeProfileSettings(covalent=CovalentSizeProfile(global_scale=0.5)),
        bonds=BondModuleSettings(pair_rules=(BondPairRule("H", "O", 0.8, 1.0),)),
        cell_periodic=CellPeriodicSettings(show_unit_cell=0, a=PeriodicRange(0, 2)),
    )
    return atoms, resolve_render_context(
        atoms, VisualizationState(style=style, atom_selection=AtomSelectionSettings(**selection))
    )


def _trace(figure, role):
    return next(
        trace for trace in figure.data if trace.meta and trace.meta.get("meia_role") == role
    )


def test_3d_figure_renders_replicas_and_selects_by_source_identity(figure3d):
    """副本沿用源原子身份；选择高亮与化学键都按显示像落在两个副本上。"""
    atoms, context = _replica_context()

    fig = figure3d(atoms, context.config, selected_atom_indices=(0,), render_context=context)

    atoms_trace = _trace(fig, "atoms")
    assert atoms_trace.meta["meia_source_atom_indices"] == [0, 1, 0, 1]
    assert list(atoms_trace.x) == pytest.approx([0.0, 0.9, 4.0, 4.9])
    assert list(atoms_trace.customdata[2][2]) == [1, 0, 0]
    assert "显示像 (1,0,0)" in atoms_trace.text[2]
    selection = _trace(fig, "selection")
    assert list(selection.x) == pytest.approx([0.0, 4.0])
    assert selection.meta["meia_source_atom_indices"] == [0, 0]
    bond_x = [
        value
        for trace in fig.data
        if trace.meta and trace.meta.get("meia_role") == "bonds"
        for value in trace.x
        if value is not None
    ]
    assert (len(bond_x), min(bond_x), max(bond_x)) == (8, pytest.approx(0.155), pytest.approx(4.57))


def test_3d_figure_hides_every_replica_of_a_hidden_atom_and_its_bonds(figure3d):
    """隐藏源原子后，任何副本或关联周期键残留都必须失败。"""
    atoms, context = _replica_context(hidden_atoms=(HiddenAtom(0, "H"),))

    fig = figure3d(atoms, context.config, render_context=context)

    assert _trace(fig, "atoms").meta["meia_source_atom_indices"] == [1, 1]
    assert not any(
        trace.meta and trace.meta.get("meia_role") in {"bonds", "bond_outlines", "selection"}
        for trace in fig.data
    )


def test_create_3d_figure_can_disable_bonds(figure3d):
    """同一个 UI 开关也必须移除 3D 预览中的化学键 trace。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])

    fig = figure3d(atoms, RenderConfig(), draw_bonds=False)

    assert [trace.name for trace in fig.data] == ["原子"]


def test_create_3d_figure_takes_the_bond_switch_from_render_context(figure3d):
    """传入 render_context 时，是否成键取自该上下文，显式的 draw_bonds 不生效。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])
    context = resolve_render_context(
        atoms,
        VisualizationState(style=PortableStyle(bonds=BondModuleSettings(draw_bonds=False))),
    )

    fig = figure3d(atoms, RenderConfig(), draw_bonds=True, render_context=context)

    assert [trace.name for trace in fig.data] == ["原子"]


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ([0.5], "must contain integers"),
        ([True], "must contain integers"),
        (["0"], "must contain integers"),
        ([2], "out-of-range"),
        ([-1], "out-of-range"),
    ],
)
def test_selected_atom_indices_distinguish_non_integers_from_out_of_range(
    figure3d, indices, message,
):
    """非整数下标与越界下标报不同的错，而不是一律说“越界”。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])

    with pytest.raises(ValueError, match=message):
        figure3d(atoms, RenderConfig(), selected_atom_indices=indices)


def test_selected_atom_indices_accept_numpy_integers(figure3d):
    """numpy 整数下标是合法选择，不得被误报为越界。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])

    fig = figure3d(
        atoms,
        RenderConfig(),
        selected_atom_indices=np.array([1, 0, 1], dtype=np.int64),
    )

    assert _trace(fig, "selection").meta["meia_source_atom_indices"] == [0, 1]


def test_same_pair_rule_hides_bonds_in_2d_and_3d(figure3d):
    """2D 与 3D 必须读取同一份元素对规则，不能各自重新判断。"""
    atoms = Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.30, 0.0, 0.0]])
    settings = BondSettings(
        pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8, enabled=False),),
    )

    fig_2d = render_2d(atoms, RenderConfig(show_unit_cell=0), bond_settings=settings)
    bond_patches = [
        patch
        for patch in fig_2d.axes[0].patches
        if isinstance(patch, Polygon) or type(patch) is Ellipse
    ]
    fig_3d = figure3d(
        atoms,
        RenderConfig(show_unit_cell=0),
        bond_settings=settings,
    )

    assert bond_patches == []
    assert [trace.name for trace in fig_3d.data] == ["原子"]
    plt.close(fig_2d)


def test_2d_and_3d_both_use_the_unwrapped_periodic_bond_instance(figure3d):
    """3D 接入周期显示图后，也必须使用展开后的跨边界键端点。"""
    atoms = Atoms(
        "OSi",
        positions=[[0.0, 0.0, 19.5], [0.0, 0.0, 1.1]],
        cell=[10.0, 10.0, 20.0],
        pbc=True,
    )
    settings = BondSettings(
        pair_rules=(BondPairRule("O", "Si", 1.5, 1.7, enabled=True),),
    )
    config = RenderConfig(show_unit_cell=0)

    fig_2d = render_2d(atoms, config, bond_settings=settings)
    fig_3d = figure3d(atoms, config, bond_settings=settings)
    bond_patches = [
        patch
        for patch in fig_2d.axes[0].patches
        if isinstance(patch, Polygon) or type(patch) is Ellipse
    ]

    assert len(bond_patches) == 4
    bond_traces = [
        trace for trace in fig_3d.data
        if trace.meta and trace.meta.get("meia_role") == "bonds"
    ]
    assert len(bond_traces) == 2
    atom_trace = next(
        trace for trace in fig_3d.data
        if trace.meta and trace.meta.get("meia_role") == "atoms"
    )
    assert list(atom_trace.z) == pytest.approx([-0.5, 1.1])
    assert sorted(
        float(value)
        for trace in bond_traces
        for value in trace.z
        if value is not None
    ) == pytest.approx([-0.104, 0.165, 0.165, 0.434])
    plt.close(fig_2d)


def test_create_3d_figure_uses_clipped_two_color_bond_halves(figure3d):
    """3D 预览不得继续用一根中心到中心的单色线表示化学键。"""
    atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]])

    fig = figure3d(
        atoms,
        RenderConfig(radius_scale=0.6, show_unit_cell=0),
    )

    bond_traces = [trace for trace in fig.data if trace.name == "化学键"]
    assert len(bond_traces) == 2
    traces_by_color = {trace.line.color: trace for trace in bond_traces}

    carbon_half = traces_by_color["#3F4F6A"]
    oxygen_half = traces_by_color["#E5A6A6"]
    assert np.allclose(carbon_half.x[:2], [0.456, 0.630])
    assert np.allclose(oxygen_half.x[:2], [0.630, 0.804])


def test_create_3d_figure_uses_applied_orthographic_camera(figure3d, sample_atoms):
    """3D figure 必须显式使用已应用相机和对应的 view revision。"""
    camera = CameraState(eye=(0.0, 2.0, 0.0))

    fig = figure3d(
        sample_atoms,
        RenderConfig(),
        camera=camera,
        uirevision="preset:structure-1:90x",
    )

    assert fig.layout.scene.camera.eye.y == 2.0
    assert fig.layout.scene.camera.projection.type == "orthographic"
    assert fig.layout.scene.uirevision == "preset:structure-1:90x"
