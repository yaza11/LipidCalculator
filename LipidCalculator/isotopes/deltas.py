"""Isotope ratios of the international standards and conversions between isotope fractions and delta values."""
f_VPDB_C13: float = 0.0111802
f_VSMOW_O17: float = 379.9e-6  # https://en.wikipedia.org/wiki/Vienna_Standard_Mean_Ocean_Water
f_VSMOW_H2: float = 155.76e-6  # https://en.wikipedia.org/wiki/Vienna_Standard_Mean_Ocean_Water
f_V_CDT: float = 1 / 22.220  # not sure if this is the correct value https://en.wikipedia.org/wiki/%CE%9434S
# element -> (light, heavy) isotope of its delta value
ATOM2ISOS: dict[str, tuple[str, str]] = {
    'H': ('H[1]', 'H[2]'),
    'C': ('C[12]', 'C[13]'),
    'O': ('O[16]', 'O[17]'),
    'S': ('S[32]', 'S[34]')
}
# element -> heavy / light ratio of the standard (VSMOW for H and O, VPDB for C, V-CDT for S)
STANDARD_RATIOS: dict[str, float] = {'H': f_VSMOW_H2, 'C': f_VPDB_C13, 'O': f_VSMOW_O17, 'S': f_V_CDT}
DEFAULT_MASS_TOLERANCE: float = 5e-3


def ratio_to_delta(element: str, p_light: float, p_heavy: float) -> float:
    """Delta value (permil) of an element from the fractions of its light and heavy isotope (ATOM2ISOS)"""
    if element not in STANDARD_RATIOS:
        raise ValueError(f'delta values for element {element} not supported')
    return (p_heavy / p_light / STANDARD_RATIOS[element] - 1) * 1000


def delta_to_fractions(element: str, delta: float) -> tuple[float, float]:
    """(heavy, light) fractions of an element with the delta value (permil), assuming heavy + light = 1"""
    if element not in STANDARD_RATIOS:
        raise ValueError(f'delta values for element {element} not supported')
    ratio = (delta / 1000 + 1) * STANDARD_RATIOS[element]
    heavy = ratio / (1 + ratio)
    return heavy, 1 - heavy
