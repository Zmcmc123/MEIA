"""按源构型的有限成键分量识别常见分子与离子，供整类选择使用。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from ase.formula import Formula

from .bond_rules import ResolvedBond
from .periodic_display import PeriodicLink, finite_bonded_groups


@dataclass(frozen=True)
class SpeciesGroup:
    """同类基团的源原子编号，每个成员是一整个基团。"""

    formula: str
    kind: Literal["identified", "composition", "atom"]
    members: tuple[tuple[int, ...], ...]

    @property
    def atom_count(self) -> int:
        return len(self.members) * len(self.members[0])

    @property
    def key(self) -> str:
        # 仅组成相同的未知构型不能混入已识别的同分异构体。
        return self.formula if self.kind == "identified" else f"{self.kind}:{self.formula}"


def _signature(environments: Iterable[tuple[str, Iterable[str]]]):
    """保留每个原子的元素和全部直接邻居的元素，消除原子排列顺序的影响。"""
    return tuple(sorted((symbol, tuple(sorted(neighbors))) for symbol, neighbors in environments))


def _star(center: str, ligand: str, count: int):
    return _signature([(center, [ligand] * count)] + [(ligand, [center])] * count)


def _oxoacid(center: str, oxygens: int, hydroxyls: int):
    return _signature(
        [(center, ["O"] * oxygens)]
        + [("O", [center])] * (oxygens - hydroxyls)
        + [("O", [center, "H"]), ("H", ["O"])] * hydroxyls
    )


# 这些简单结构的电荷是按常见连接方式推定的形式电荷。
_FORMULAS = {
    _star("O", "H", 1): "OH-",
    _star("O", "H", 2): "H2O",
    _star("O", "H", 3): "H3O+",
    _star("N", "H", 3): "NH3",
    _star("N", "H", 4): "NH4+",
    _star("N", "O", 3): "NO3-",
    _oxoacid("N", 3, 1): "HNO3",
    _star("C", "O", 2): "CO2",
    _star("C", "O", 3): "CO3^2-",
    _oxoacid("C", 3, 1): "HCO3-",
    _oxoacid("C", 3, 2): "H2CO3",
}
SPECIES_TEMPLATES = tuple(_FORMULAS.values())
_MAX_TEMPLATE_SIZE = max(map(len, _FORMULAS))


def identify_species(
    symbols: Sequence[str], topology_bonds: Sequence[ResolvedBond | PeriodicLink],
) -> tuple[SpeciesGroup, ...]:
    """整组匹配模板。未知有限分量仅按组成归类，单原子不推断价态。"""
    groups = defaultdict(list)
    for neighbors in finite_bonded_groups(len(symbols), topology_bonds):
        indices = tuple(neighbors)
        if len(indices) == 1:
            groups["atom", symbols[indices[0]]].append(indices)
            continue
        formula = None
        if len(indices) <= _MAX_TEMPLATE_SIZE:
            signature = _signature(
                (symbols[i], [symbols[j] for j in adjacent])
                for i, adjacent in neighbors.items()
            )
            formula = _FORMULAS.get(signature)
        if formula is None:
            composition = Formula.from_list([symbols[i] for i in indices]).format("hill")
            groups["composition", composition].append(indices)
        else:
            groups["identified", formula].append(indices)

    entries = (SpeciesGroup(formula, kind, tuple(members)) for (kind, formula), members in groups.items())
    return tuple(sorted(entries, key=lambda group: (
        group.kind != "identified", -len(group.members), group.key,
    )))
