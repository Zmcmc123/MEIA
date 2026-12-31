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

from meia.style import (
    AtomSelectionSettings,
    HiddenAtom,
    CovalentSizeProfile,
    SizeProfileSettings,
    BondModuleSettings,
    PortableStyle,
)
from meia.components import atom_viewer as atom_viewer_package
from meia.components.atom_viewer import REQUIRED_MESSAGE_KEYS, render_atom_viewer
from meia.state import VisualizationState, resolve_render_context
from meia.i18n import I18n, Locale
from meia.bond_rules import BondPairRule
from meia.periodic_display import CellPeriodicSettings, PeriodicRange
from meia.presets import PresetError, load_default_style, parse_preset, style_preset_to_json
from meia.renderer import render_2d
from meia.view_state import (
    AcceptedCameraEvent,
    AppliedViewState,
    ApplyCameraEvent,
    CameraState,
    CameraValidationError,
    ViewerEventError,
    accept_apply_camera_event,
    accept_atom_selection_batch_event,
    camera_for_lattice_axis,
    camera_to_rotation_matrix,
    load_applied_view_state,
    parse_apply_camera_event,
    parse_atom_selection_batch_event,
    rotation_matrix_to_camera,
    store_applied_view_state,
    update_applied_view,
)


CURRENT_REVISION = "structure-a:state:r0"


def valid_event(
    structure_id="structure-a",
    event_id="event-1",
    view_revision=CURRENT_REVISION,
):
    """返回包含全部协议字段的有效 apply_camera 事件。"""
    return {
        "event_type": "apply_camera",
        "event_id": event_id,
        "structure_id": structure_id,
        "view_revision": view_revision,
        "camera": {
            "eye": {"x": 1.0, "y": 1.0, "z": 1.0},
            "up": {"x": 0.0, "y": 0.0, "z": 1.0},
            "center": {"x": 0.0, "y": 0.0, "z": 0.0},
            "projection": {"type": "orthographic"},
        },
    }


def valid_batch_selection_event(
    structure_id="structure-a",
    event_id="selection-batch-1",
    atom_indices=None,
    view_revision=CURRENT_REVISION,
):
    """返回一个完整的 select_atoms 批量确认事件。"""
    return {
        "event_type": "select_atoms",
        "event_id": event_id,
        "structure_id": structure_id,
        "view_revision": view_revision,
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
            component_revision=CURRENT_REVISION,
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
        valid_event(),
        current_structure_id="structure-a",
        component_revision=CURRENT_REVISION,
        processed_event_id=None,
    )
    assert np.allclose(accepted.rotation_matrix, camera_to_rotation_matrix(accepted.camera))
    assert accept_apply_camera_event(
        valid_event(),
        current_structure_id="structure-a",
        component_revision=CURRENT_REVISION,
        processed_event_id="event-1",
    ) is None
    assert accept_apply_camera_event(
        valid_event(structure_id="old"),
        current_structure_id="new",
        component_revision=CURRENT_REVISION,
        processed_event_id=None,
    ) is None


def test_events_from_an_earlier_component_revision_are_ignored():
    """还原、应用预设或快照后仍滞留的旧事件不得覆盖新的视角或选区。"""
    stale = {"current_structure_id": "structure-a", "component_revision": "structure-a:state:r1"}
    assert accept_apply_camera_event(valid_event(), **stale, processed_event_id=None) is None
    assert accept_atom_selection_batch_event(
        valid_batch_selection_event(), **stale, processed_event_id=None, atom_count=3
    ) is None
    # 解析出的修订必须原样保留，供调用方对照。
    assert parse_apply_camera_event(valid_event()).view_revision == CURRENT_REVISION
    assert (
        parse_atom_selection_batch_event(valid_batch_selection_event()).view_revision
        == CURRENT_REVISION
    )


@pytest.mark.parametrize(
    "event",
    [
        "apply_camera",
        {"event_type": "apply_camera", "event_id": "event-1", "structure_id": "s"},
        {**valid_event(), "structure_id": " "},
        {**valid_event(), "view_revision": " "},
        {key: value for key, value in valid_event().items() if key != "view_revision"},
        {**valid_event(), "camera": {"projection": {"type": "perspective"}}},
        {**valid_event(), "camera": {"eye": {"x": float("nan"), "y": 1.0, "z": 1.0}}},
    ],
)
def test_malformed_viewer_event_is_rejected(event):
    """不完整、未知或数值无效的组件事件必须保留上一视角。"""
    with pytest.raises(ViewerEventError):
        accept_apply_camera_event(
            event,
            current_structure_id="structure-a",
            component_revision=CURRENT_REVISION,
            processed_event_id=None,
        )


def test_batch_selection_event_requires_a_canonical_in_range_set():
    event = parse_atom_selection_batch_event(valid_batch_selection_event())
    assert event.atom_indices == (0, 2)
    arguments = {
        "current_structure_id": "structure-a",
        "component_revision": CURRENT_REVISION,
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
        (valid_batch_selection_event(view_revision=None), "view_revision"),
    ],
)
def test_batch_selection_event_rejects_malformed_or_out_of_range_indices(event, message):
    """批量协议拒绝隐式转换、重复、非升序、越界索引和缺失的修订。"""
    with pytest.raises(ViewerEventError, match=message):
        accept_atom_selection_batch_event(
            event,
            current_structure_id="structure-a",
            component_revision=CURRENT_REVISION,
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


# 与前端 src/axis-indicator.test.mjs 共用：期望值由 CameraState(...).rotation_matrix() 计算后写入。
_AXIS_DIRECTIONS = json.loads((Path(__file__).parent / "fixtures" / "axis_directions.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", _AXIS_DIRECTIONS["cases"], ids=lambda case: case["id"])
def test_axis_direction_fixture_is_reproduced_by_the_camera_rotation(case):
    """共享 fixture 的 R@v、kind 与方向都能由 Python 侧重算（容差 1e-12）。"""
    tolerance = _AXIS_DIRECTIONS["tolerance"]
    camera = CameraState(
        eye=case["camera"]["eye"],
        up=case["camera"]["up"],
        center=case["camera"]["center"],
    )
    rotation = camera.rotation_matrix()

    assert np.allclose(rotation, case["rotation_matrix"], rtol=0, atol=tolerance)
    assert len(case["expected"]) == 3
    for label, vector, expected in zip("abc", case["vectors"], case["expected"], strict=True):
        # 行向量约定：positions @ matrix，与 CameraState.rotation_matrix 的文档一致。
        projected = np.asarray(vector, dtype=float) @ rotation
        assert np.allclose(projected, expected["projected"], rtol=0, atol=tolerance)

        # kind 与 direction 由同一投影按统一规则导出，fixture 不得与规则脱节。
        screen_length = float(np.hypot(projected[0], projected[1]))
        normal = screen_length < _AXIS_DIRECTIONS["normal_marker_fraction"] * float(np.linalg.norm(projected))
        assert (expected["label"], expected["kind"]) == (label, "normal" if normal else "arrow")
        direction = (
            [0.0, 0.0]
            if normal
            else [float(projected[0] / screen_length), float(projected[1] / screen_length)]
        )
        assert np.allclose(direction, expected["direction"], rtol=0, atol=tolerance)


def test_axis_direction_fixture_covers_both_marker_kinds():
    """语料必须同时包含箭头和“指向观察者”标记，否则两端一致性测试形同虚设。"""
    kinds = {
        expected["kind"]
        for case in _AXIS_DIRECTIONS["cases"]
        for expected in case["expected"]
    }

    assert kinds == {"arrow", "normal"}
    assert 4 <= len(_AXIS_DIRECTIONS["cases"]) <= 6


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
        extreme_3d_interaction=True,
    )

    result = render_atom_viewer(**arguments)

    assert result is None
    kwargs = component.call_args.kwargs
    assert kwargs["figure"] == {"data": [], "layout": {}}
    assert kwargs["applied_camera"] == CameraState().to_plotly_dict()
    assert kwargs["selected_atom_indices"] == [0, 2]
    assert kwargs["extreme_3d_interaction"] is True
    assert "batch_selection_enabled" not in kwargs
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


@pytest.mark.parametrize(
    ("axis_vectors", "expected"),
    [
        pytest.param(None, None, id="none"),
        pytest.param(
            np.diag([2.5, 2.5, 2.5]),
            [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 2.5]],
            id="numpy-array",
        ),
        pytest.param(
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [1.0, 1.0, 5.0]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [1.0, 1.0, 5.0]],
            id="non-orthogonal-list",
        ),
    ],
)
def test_component_adapter_passes_axis_vectors_as_json_scalars(monkeypatch, axis_vectors, expected):
    """晶格矢量以标准 JSON 标量（3×3，每行一个）跨过组件边界，``None`` 原样保留。"""
    component = Mock(return_value=None)
    monkeypatch.setattr("meia.components.atom_viewer._component", component)

    render_atom_viewer(**_viewer_call(axis_vectors=axis_vectors, show_axes=True))

    kwargs = component.call_args.kwargs
    assert kwargs["axis_vectors"] == expected
    assert kwargs["show_axes"] is True
    # Components v1 用 stdlib json.dumps，因此不能残留 NumPy 标量或数组。
    assert json.loads(json.dumps(kwargs["axis_vectors"])) == expected


def test_component_adapter_defaults_to_no_axis_indicator(monkeypatch):
    """未提供晶格矢量或开关时，前端收到 ``None`` 与 ``False``。"""
    component = Mock(return_value=None)
    monkeypatch.setattr("meia.components.atom_viewer._component", component)

    render_atom_viewer(**_viewer_call(axis_vectors=np.eye(3)))

    kwargs = component.call_args.kwargs
    assert kwargs["axis_vectors"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert kwargs["show_axes"] is False


@pytest.mark.parametrize(
    ("axis_vectors", "error"),
    [
        pytest.param([["a", 0, 0], [0, 1, 0], [0, 0, 1]], TypeError, id="text"),
        pytest.param([[object(), 0, 0], [0, 1, 0], [0, 0, 1]], TypeError, id="object"),
        pytest.param(np.eye(4), ValueError, id="4x4"),
        pytest.param([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], ValueError, id="2x3"),
        pytest.param([[np.nan, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ValueError, id="nan"),
        pytest.param([[1.0, 0.0, 0.0], [0.0, np.inf, 0.0], [0.0, 0.0, 1.0]], ValueError, id="inf"),
    ],
)
def test_component_adapter_rejects_invalid_axis_vectors(monkeypatch, axis_vectors, error):
    """非数值、形状不是 3×3 或含非有限数的晶格矢量在 Python 侧拒绝。"""
    component = Mock(return_value=None)
    monkeypatch.setattr("meia.components.atom_viewer._component", component)

    with pytest.raises(error, match="axis_vectors"):
        render_atom_viewer(**_viewer_call(axis_vectors=axis_vectors, show_axes=True))

    component.assert_not_called()


@pytest.mark.parametrize("show_axes", ["yes", 1, None])
def test_component_adapter_rejects_non_boolean_axis_switch(monkeypatch, show_axes):
    """轴开关 ``show_axes`` 只接受布尔值。"""
    component = Mock(return_value=None)
    monkeypatch.setattr("meia.components.atom_viewer._component", component)

    with pytest.raises(TypeError, match="show_axes"):
        render_atom_viewer(**_viewer_call(show_axes=show_axes))

    component.assert_not_called()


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


def test_3d_figure_renders_replicas_and_selects_the_picked_copy(figure3d):
    """按源编号选主副本，显式点选可单独高亮镜像。"""
    atoms, context = _replica_context()

    fig = figure3d(atoms, context, selected_atom_indices=(0,))

    atoms_trace = _trace(fig, "atoms")
    assert atoms_trace.meta["meia_source_atom_indices"] == [0, 1, 0, 1]
    assert list(atoms_trace.x) == pytest.approx([0.0, 0.9, 4.0, 4.9])
    assert list(atoms_trace.customdata[2][2]) == [1, 0, 0]
    assert "显示像 (1,0,0)" in atoms_trace.text[2]
    selection = _trace(fig, "selection")
    assert list(selection.x) == pytest.approx([0.0])
    assert selection.meta["meia_source_atom_indices"] == [0]
    _, picked = _replica_context(selected_atom_indices=(0,), selected_replicas=((0, (1, 0, 0)),))
    mirror = figure3d(atoms, picked, selected_atom_indices=(0,))
    assert list(_trace(mirror, "selection").x) == pytest.approx([4.0])
    assert mirror.layout.meta["meia_webgl"]["selectedReplicas"] == [[0, 1, 0, 0]]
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

    fig = figure3d(atoms, context)

    assert _trace(fig, "atoms").meta["meia_source_atom_indices"] == [1, 1]
    assert not any(
        trace.meta and trace.meta.get("meia_role") in {"bonds", "bond_outlines", "selection"}
        for trace in fig.data
    )


def test_create_3d_figure_takes_the_bond_switch_from_render_context(figure3d, context_for):
    """是否成键只取自渲染上下文中的已应用键设置。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])

    off = figure3d(atoms, context_for(atoms, bonds=BondModuleSettings(draw_bonds=False)))
    on = figure3d(atoms, context_for(atoms))

    assert {trace.meta["meia_role"] for trace in off.data} == {"atoms"}
    assert {trace.meta["meia_role"] for trace in on.data} == {"atoms", "bond_outlines", "bonds"}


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
    figure3d, context_for, indices, message,
):
    """非整数下标与越界下标报不同的错，而不是一律说“越界”。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])

    with pytest.raises(ValueError, match=message):
        figure3d(atoms, context_for(atoms), selected_atom_indices=indices)


def test_selected_atom_indices_accept_numpy_integers(figure3d, context_for):
    """numpy 整数下标是合法选择，不得被误报为越界。"""
    atoms = Atoms("HO", positions=[[0.0, 0.0, 0.0], [0.90, 0.0, 0.0]])

    fig = figure3d(
        atoms,
        context_for(atoms),
        selected_atom_indices=np.array([1, 0, 1], dtype=np.int64),
    )

    assert _trace(fig, "selection").meta["meia_source_atom_indices"] == [0, 1]


def test_same_pair_rule_hides_bonds_in_2d_and_3d(figure3d, context_for):
    """2D 与 3D 必须读取同一份元素对规则，不能各自重新判断。"""
    atoms = Atoms("CaO", positions=[[0.0, 0.0, 0.0], [2.30, 0.0, 0.0]])
    context = context_for(
        atoms,
        cell_periodic=CellPeriodicSettings(show_unit_cell=0),
        bonds=BondModuleSettings(
            pair_rules=(BondPairRule("Ca", "O", 2.1, 2.8, enabled=False),),
        ),
    )

    fig_2d = render_2d(atoms, context)
    bond_patches = [
        patch
        for patch in fig_2d.axes[0].patches
        if isinstance(patch, Polygon) or type(patch) is Ellipse
    ]
    fig_3d = figure3d(atoms, context)

    assert bond_patches == []
    assert [trace.name for trace in fig_3d.data] == ["原子"]
    plt.close(fig_2d)


def test_2d_and_3d_both_use_the_unwrapped_periodic_bond_instance(figure3d, context_for):
    """3D 接入周期显示图后，也必须使用展开后的跨边界键端点。"""
    atoms = Atoms(
        "OSi",
        positions=[[0.0, 0.0, 19.5], [0.0, 0.0, 1.1]],
        cell=[10.0, 10.0, 20.0],
        pbc=True,
    )
    context = context_for(
        atoms,
        cell_periodic=CellPeriodicSettings(show_unit_cell=0),
        bonds=BondModuleSettings(
            pair_rules=(BondPairRule("O", "Si", 1.5, 1.7, enabled=True),),
        ),
    )

    fig_2d = render_2d(atoms, context)
    fig_3d = figure3d(atoms, context)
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


def test_create_3d_figure_uses_clipped_two_color_bond_halves(figure3d, context_for):
    """3D 预览不得继续用一根中心到中心的单色线表示化学键。"""
    atoms = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]])

    fig = figure3d(atoms, context_for(atoms, cell_periodic=CellPeriodicSettings(show_unit_cell=0)))

    bond_traces = [trace for trace in fig.data if trace.name == "化学键"]
    assert len(bond_traces) == 2
    traces_by_color = {trace.line.color: trace for trace in bond_traces}

    carbon_half = traces_by_color["#3F4F6A"]
    oxygen_half = traces_by_color["#E5A6A6"]
    assert np.allclose(carbon_half.x[:2], [0.456, 0.630])
    assert np.allclose(oxygen_half.x[:2], [0.630, 0.804])


def test_create_3d_figure_uses_applied_orthographic_camera(figure3d, sample_atoms, context_for):
    """3D figure 必须显式使用已应用相机和对应的 view revision。"""
    camera = CameraState(eye=(0.0, 2.0, 0.0))

    fig = figure3d(
        sample_atoms,
        context_for(sample_atoms),
        camera=camera,
        uirevision="preset:structure-1:90x",
    )

    assert fig.layout.scene.camera.eye.y == 2.0
    assert fig.layout.scene.camera.projection.type == "orthographic"
    assert fig.layout.scene.uirevision == "preset:structure-1:90x"
