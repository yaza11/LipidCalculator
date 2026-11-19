"""Trivial names (literature, LIPID MAPS common names) mapped to names of other conventions (see
vocabulary.TRIVIAL)."""
from functools import lru_cache

from LipidCalculator.nomenclature.lipid import Lipid, NotSupported
from LipidCalculator.nomenclature.vocabulary import TRIVIAL

# trivial name -> (convention, name), the first trivial name of a structure is used when formatting
TRIVIAL_NAMES: dict[str, tuple[str, str]] = TRIVIAL
_BY_LOWER: dict[str, str] = {k.lower(): k for k in TRIVIAL_NAMES}


def parse(name: str) -> Lipid:
    from LipidCalculator.nomenclature.names import parse_name
    key = _BY_LOWER.get(name.strip().lower())
    if key is None:
        raise NotSupported(f'{name} is not a known trivial name')
    convention, other = TRIVIAL_NAMES[key]
    return parse_name(other, convention=convention)


@lru_cache(maxsize=None)
def _by_lipid() -> dict[Lipid, str]:
    """Lipid -> its first trivial name"""
    from LipidCalculator.nomenclature.names import parse_name
    out: dict[Lipid, str] = {}
    for trivial, (convention, other) in TRIVIAL_NAMES.items():
        out.setdefault(parse_name(other, convention=convention), trivial)
    return out


def name(lipid: Lipid) -> str | None:
    return _by_lipid().get(lipid)
