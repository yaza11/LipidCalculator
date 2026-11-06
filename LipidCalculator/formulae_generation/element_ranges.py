import numpy as np

from LipidCalculator import CompoundDict
from LipidCalculator.formulae_generation.seven_golden_rules_restrictions import element_ratios, element_limits

Composition: type = dict[str, int]

COMMON_ELEMENT_RANGES: dict[str, tuple[int, int]] = {
    'N': (0, 7),
    'P': (0, 4),
    'S': (0, 2),
}
ELEMENTS: list[str] = ["C", "H", "N", "O", "P", "S"]
DEFAULT_ELEMENTS: dict[str, tuple[int, int | None]] = {el: COMMON_ELEMENT_RANGES.get(el, (0, None)) for el in ELEMENTS}


def parse_composition(formula: str | CompoundDict | Composition) -> tuple[Composition, int]:
    """Atoms and charge of a formula like C5H15NO4P+ (the charge is not part of the composition)"""
    if isinstance(formula, CompoundDict):
        cd = formula
    else:
        cd = CompoundDict(formula)
    return {el: int(n) for el, n in cd.atoms.items() if n}, int(cd.charge)


def tolerance_da(mz: float | np.ndarray, tol_ppm: float | None, tol_mda: float | None) -> float | np.ndarray:
    """The stricter of both tolerances in Da (inf without any), element-wise for arrays of m/z"""
    tolerance = np.inf
    if tol_ppm is not None:
        tolerance = np.minimum(tolerance, tol_ppm * 1e-6 * np.asarray(mz, dtype=float))
    if tol_mda is not None:
        tolerance = np.minimum(tolerance, tol_mda * 1e-3)
    return float(tolerance) if np.ndim(tolerance) == 0 else tolerance


def golden_rules_ratios(extended: bool = False) -> dict[tuple[str, str], tuple[float | None, float | None]]:
    """X/C ratio limits of the Seven Golden Rules (Kind & Fiehn 2007), common (99.7 %) or extended (99.99 %) range"""
    kind = 'Extended' if extended else 'Common'
    ratios = {}
    for _, row in element_ratios.iterrows():
        numerator, denominator = row.Element_Ratio.split('/')
        low = row[f'{kind}_Min']
        ratios[(numerator, denominator)] = (low if low > 0 else None, row[f'{kind}_Max'])
    return ratios


def golden_rules_element_maxima(mass: float) -> dict[str, int]:
    """Maximum element counts of the Seven Golden Rules for the mass range of mass (None above 3000 Da)"""
    for (low, high), row in element_limits.iterrows():
        if low <= mass < high:
            return {column.removesuffix('_max'): int(value) for column, value in row.items() if not np.isnan(value)}
    return {}


def get_biggest_possible_bounds(
        M_obs: float,
        element_masses: list[float]
) -> tuple[list[int], list[int]]:
    return [0] * len(element_masses), [int(np.ceil(M_obs / el_m)) for el_m in element_masses]


def encode_ratio_constraints(
        min_ratios: dict[tuple[str, str], float],
        max_ratios: dict[tuple[str, str], float],
        elements: list[str]
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    min_ratios_encode = {}
    for (el_nom, el_denom), min_ratio in min_ratios.items():
        idx_el_nom = elements.index(el_nom)
        idx_el_denom = elements.index(el_denom)
        min_ratios_encode[(idx_el_nom, idx_el_denom)] = min_ratio

    max_ratios_encoded = {}
    for (el_nom, el_denom), max_ratio in max_ratios.items():
        idx_el_nom = elements.index(el_nom)
        idx_el_denom = elements.index(el_denom)
        max_ratios_encoded[(idx_el_nom, idx_el_denom)] = max_ratio
    return min_ratios_encode, max_ratios_encoded


def get_min_max_ratios_extended() -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    # lower limits of 0 do not restrict the solution at all since this is the same as 0 <= num_el_nom
    min_ratios = {
        ('H', 'C'): .429
    }
    max_ratios = {
        ('H', 'C'): 3.5,
        ('O', 'C'): 4.0,
    }
    return min_ratios, max_ratios


def get_common_element_bounds(
        M_obs: float,
        elements: list[str]
) -> tuple[list[int], list[int]]:
    lower, upper = get_biggest_possible_bounds(M_obs, [CompoundDict(el).mass for el in elements])
    for el, (l, u) in COMMON_ELEMENT_RANGES.items():
        if el not in elements:
            continue
        # attempt to restrict the ranges
        el_idx = elements.index(el)
        if lower[el_idx] < l:
            lower[el_idx] = l
        if upper[el_idx] > u:
            upper[el_idx] = u
    return lower, upper
