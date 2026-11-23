# Removed from LipidCalculator/nomenclature/lipidmaps.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def lipid_from_pieces(names: list[str], kwargs: dict, family: str) -> Lipid:
    """Heads before the core, chains after it"""
    groups = [ABBREVIATION_TO_GROUP.get(n) for n in names]
    # index of the core
    i_core = next(i for i, g in enumerate(groups) if g in CORE_GROUPS)
    return Lipid(heads=tuple(names[:i_core]), core=names[i_core], chains=tuple(names[i_core + 1:]),
                 core_chains=kwargs.get('core_chains'), core_double_bonds=kwargs.get('core_double_bonds', 0),
                 family=family)
