"""测试共享配置、小型原子构型与常用构造函数。"""

import os
from pathlib import Path
import tempfile
from types import MappingProxyType

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "meia-mpl-cache")
)

import numpy as np
import pytest
from ase import Atoms

from meia.bond_rules import ResolvedBond
from meia.i18n import I18n, Locale
from meia.periodic_display import BondDisplayInstance
from meia.projection import ProjectionResult
from meia.state import PortableStyle, VisualizationState, resolve_render_context
from meia.viewer import create_3d_figure as _create_3d_figure


ZERO_SHIFT = (0, 0, 0)


@pytest.fixture
def sample_atoms() -> Atoms:
    """返回一个无外部文件依赖的多元素周期构型。"""
    return Atoms(
        symbols=["Ca", "O", "C", "O", "H"],
        positions=[
            [0.2, 0.2, 0.2],
            [2.5, 0.2, 0.2],
            [0.5, 3.0, 0.8],
            [1.7, 3.0, 0.8],
            [0.5, 4.09, 0.8],
        ],
        cell=[6.0, 7.0, 8.0],
        pbc=True,
    )


@pytest.fixture
def figure3d():
    """返回带默认中文图元文案的 ``create_3d_figure``。"""
    def build(*args, **kwargs):
        kwargs.setdefault("figure_messages", I18n(Locale.ZH_CN).bundle("figure3d"))
        return _create_3d_figure(*args, **kwargs)

    return build


@pytest.fixture
def context_for():
    """通过公开入口由通用风格片段构造渲染上下文。"""
    def build(atoms, **style):
        return resolve_render_context(atoms, VisualizationState(style=PortableStyle(**style)))

    return build


@pytest.fixture
def make_projection():
    """构造只含两个原子实例（C 在 x=0、O 在 x=4）的最小投影结果。"""
    def build(*, depths, radii_2d=(1.0, 1.0)):
        return ProjectionResult(
            positions_2d=np.array([[0.0, 1.0], [4.0, 1.0]]),
            depths=np.asarray(depths, dtype=float),
            radii_2d=np.asarray(radii_2d, dtype=float),
            colors=["#3F4F6A", "#E5A6A6"],
            symbols=["C", "O"],
            numbers=np.array([6, 8]),
            scale=1.0,
            width=4.0,
            height=2.0,
            rotation_matrix=np.eye(3),
            cell_lines_2d=None,
            source_atom_indices=np.array([0, 1]),
            instance_keys=((0, ZERO_SHIFT), (1, ZERO_SHIFT)),
            image_shifts=np.array([[0, 0, 0], [0, 0, 0]]),
            instance_index_by_key=MappingProxyType(
                {(0, ZERO_SHIFT): 0, (1, ZERO_SHIFT): 1}
            ),
        )

    return build


@pytest.fixture
def bond_instance():
    """返回一根连接投影实例 0 与 1 的 C–O 显示键的构造函数。"""
    def build(*, visible=True, atom_j_replica=ZERO_SHIFT):
        source = ResolvedBond(
            i=0,
            j=1,
            offset=ZERO_SHIFT,
            distance=5.0,
            pair=("C", "O"),
            bond_id="bond_source",
            visible=visible,
            visibility_source="pair_enabled" if visible else "pair_disabled",
        )
        return BondDisplayInstance(
            source_bond=source,
            atom_i_key=(0, ZERO_SHIFT),
            atom_j_key=(1, atom_j_replica),
            bond_instance_id="bond_instance",
        )

    return build
