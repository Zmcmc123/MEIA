"""显示半径按唯一元素解析后展开，结果与逐原子计算逐位一致。"""

import numpy as np
from ase.data import atomic_numbers, covalent_radii

from meia.size_profiles import CovalentSizeProfile, SizeProfileSettings, resolve_display_radii


def test_display_radii_expand_per_element_values_in_input_order():
    profile = SizeProfileSettings(
        covalent=CovalentSizeProfile(
            global_scale=0.5, reference_overrides_angstrom={"C": 0.9}
        )
    )
    symbols = ["H", "C", "O", "C", "H"]
    expected = [0.45 if symbol == "C" else covalent_radii[atomic_numbers[symbol]] * 0.5 for symbol in symbols]

    np.testing.assert_array_equal(resolve_display_radii(profile, symbols), expected)
    assert resolve_display_radii(profile, [], mode="uniform").shape == (0,)
    assert resolve_display_radii(profile, ["O"], mode="uniform")[0] == 0.35
