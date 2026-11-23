# Removed from LipidCalculator/nomenclature/shorthand.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


# levels of structural detail (pygoslin LipidLevel), from low to high
LEVELS: tuple[str, ...] = ('species', 'molecular_species', 'sn_position', 'structure_defined', 'full_structure',
                           'complete_structure')


def level(name: str) -> str | None:
    """Level of structural detail of the name, e.g. 'species' for PC 34:1"""
    lipid = parse(name)
    return None if lipid is None else lipid.lipid.info.level.name.lower()
