"""Read literal LAMMPS element lists without executing an input script."""
from __future__ import annotations

from pathlib import Path

from ase.data import atomic_numbers


def _element_lists(script):
    continued = ""
    for line in script.splitlines():
        line = continued + line.partition("#")[0].strip()
        if line.endswith("&"):
            continued = line[:-1] + " "
            continue
        continued = ""
        words = line.split()
        if len(words) < 4 or "$" in line:
            continue
        if words[:3] == ["pair_coeff", "*", "*"]:
            values = words[3:]
            # Some pair styles put a potential file before the element list.
            if "." in values[0] and not values[0][0].isdigit():
                values = values[1:]
        elif words[0] == "dump_modify" and words[2] == "element":
            values = words[3:]
        else:
            continue
        if values and all(s == "NULL" or atomic_numbers.get(s) for s in values):
            yield values


def local_mappings(source):
    """Return distinct suggestions, keyed by the types present in this dump."""
    path = source.source
    if not isinstance(path, Path) or not source.types or min(source.types) < 1:
        return {}
    try:
        names = [p for p in path.parent.iterdir() if p != path and (
            p.name in ("in", "input") or p.match("in.*") or p.match("input*.lammps") or p.match("*.in")
        ) and not p.name.startswith(".")]
    except OSError:
        return {}
    if len(names) > 32:
        return {}
    hints = {}
    for candidate in sorted(names, key=lambda p: (p.name != "input.lammps", p.name)):
        try:
            if candidate.is_symlink() or not candidate.is_file():
                continue
            with candidate.open("rb") as stream:
                data = stream.read(512 * 1024 + 1)
        except OSError:
            continue
        if len(data) > 512 * 1024 or b"\0" in data:
            continue
        for values in _element_lists(data.decode("utf-8", "replace")):
            if max(source.types) <= len(values):
                symbols = tuple(values[i - 1] for i in source.types)
                if "NULL" not in symbols:
                    hints.setdefault(symbols, candidate.name)
    return hints
