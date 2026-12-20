"""原子构型文件读取入口测试。"""

from ase import Atoms
from ase.io import write
import pytest

from meia.i18n import I18n, Locale
from meia.io import StructureReadError, is_supported_structure_filename, read_structure


def test_structure_read_error_preserves_filename_and_has_english_semantics(
    monkeypatch,
):
    def fail_read(*_args, **_kwargs):
        raise RuntimeError("ASE parser failed")

    monkeypatch.setattr("meia.io.read", fail_read)
    with pytest.raises(StructureReadError) as captured:
        read_structure("/tmp/中文构型.xyz")

    assert I18n(Locale.EN).error_text(
        captured.value, "file.structure_read_failed"
    ) == (
        "Could not read extxyz file /tmp/中文构型.xyz (RuntimeError): "
        "ASE parser failed"
    )


def test_supported_filename_accepts_extensionless_vasp_names():
    """POSCAR/CONTCAR 是标准无后缀文件名，不能被上传层拒绝。"""
    assert is_supported_structure_filename("POSCAR")
    assert is_supported_structure_filename("CONTCAR")
    assert is_supported_structure_filename("sample.data")
    assert not is_supported_structure_filename("notes.txt")


def test_read_structure_handles_lammps_data_extension(tmp_path):
    """`.data` 必须显式走 ASE LAMMPS data 解析器。"""
    source = Atoms(
        "HO",
        positions=[[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
        cell=[5.0, 5.0, 5.0],
        pbc=True,
    )
    filepath = tmp_path / "structure.data"
    write(filepath, source, format="lammps-data")

    loaded = read_structure(filepath)

    assert len(loaded) == 2
    assert loaded.positions.shape == (2, 3)
    assert loaded.pbc.all()


def test_read_boundary_rejects_non_finite_coordinates_and_virtual_atoms(tmp_path):
    """NaN 坐标与虚拟原子 X 在读取边界报本地化错误，并带原子序号。"""
    (tmp_path / "nan.xyz").write_text("2\n\nH 0 0 0\nO nan 0 0\n")
    (tmp_path / "virtual.xyz").write_text("2\n\nX 0 0 0\nO 1 0 0\n")

    with pytest.raises(StructureReadError) as captured:
        read_structure(tmp_path / "nan.xyz")
    assert captured.value.message_key == "file.non_finite_coordinates"
    assert captured.value.message_params["atom"] == 2
    assert "nan" in I18n(Locale.EN).error_text(captured.value, "file.structure_read_failed")
    with pytest.raises(StructureReadError) as captured:
        read_structure(tmp_path / "virtual.xyz")
    assert (captured.value.message_key, captured.value.message_params["atoms"]) == (
        "file.virtual_atoms", "1",
    )

    (tmp_path / "frames.xyz").write_text(
        "2\n\nH 0 0 0\nH 0.7 0 0\n3\n\nO 0 0 0\nH 0.9 0 0\nH -0.9 0 0\n"
    )
    assert read_structure(tmp_path / "frames.xyz").get_chemical_symbols() == ["O", "H", "H"]


LAMMPS_HEADER = (
    "3 atoms\n{types}\n0 20 xlo xhi\n0 20 ylo yhi\n0 20 zlo zhi\n\n"
    "Masses\n\n1 15.9994{oxygen}\n2 1.008{hydrogen}\n\nAtoms\n\n"
)


def test_lammps_atom_style_uses_atom_type_count_and_refuses_ambiguity(tmp_path):
    """整数电荷的 charge 风格不得误判为 molecular；无法唯一判定时报错不猜。"""
    path = tmp_path / "structure.data"
    path.write_text(
        LAMMPS_HEADER.format(types="2 atom types", oxygen="  # O", hydrogen="  # H")
        + "1 1 -1 0 0 0\n2 2 1 1 0 0\n3 1 -1 2 0 0\n"
    )
    assert read_structure(path).get_chemical_symbols() == ["O", "H", "O"]

    # 没有 “N atom types” 时用 Masses 段的条目数判别分子编号与类型编号；
    # 注释里没有元素符号时按质量取最接近的元素。
    path.write_text(
        LAMMPS_HEADER.format(types="", oxygen="", hydrogen="")
        + "1 5 1 0 0 0\n2 5 2 1 0 0\n3 9 1 2 0 0\n"
    )
    assert read_structure(path).get_chemical_symbols() == ["O", "H", "O"]

    path.write_text(
        LAMMPS_HEADER.format(types="2 atom types", oxygen="  # O", hydrogen="  # H")
        + "1 1 1 0 0 0\n2 2 2 1 0 0\n"
    )
    with pytest.raises(StructureReadError) as captured:
        read_structure(path)
    assert captured.value.message_key == "file.lammps_style_ambiguous"
