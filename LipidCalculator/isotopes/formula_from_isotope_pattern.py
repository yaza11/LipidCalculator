"""Restrict formula space from isotope pattern."""
import numpy as np

from LipidCalculator.isotopes.isotope_pattern import IsotopePattern
from LipidCalculator.isotopes.isotopes import C13_DISTANCE
from LipidCalculator.isotopes.standards_and_deltas import f_VPDB_C13, f_VSMOV_H2


def isotope_ratio_i1_i0(mzs, intensities, mz: float, tolerance: float, charge: int = 1) -> float:
    """
    Intensity ratio of the M+1 and the monoisotopic peak (I1 / I0) in a measured spectrum: M+0 is the highest peak
    within the tolerance (Da) of mz, M+1 the highest one within the tolerance of M+0 + 13C / |charge|.
    NaN if the spectrum has no M+0 peak, 0 if it has no M+1 peak.
    """
    mzs, intensities = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)

    def highest_peak_near(target_mz: float) -> int | None:
        near_idcs = np.flatnonzero(np.abs(mzs - target_mz) <= tolerance)
        return None if near_idcs.size == 0 else int(near_idcs[np.argmax(intensities[near_idcs])])

    monoisotopic_idx = highest_peak_near(mz)
    if monoisotopic_idx is None or intensities[monoisotopic_idx] <= 0:
        return np.nan
    first_isotope_idx = highest_peak_near(mzs[monoisotopic_idx] + C13_DISTANCE / abs(charge))
    if first_isotope_idx is None:
        return 0.
    return float(intensities[first_isotope_idx] / intensities[monoisotopic_idx])


def carbon_range_from_i1_i0(
        i1_i0: float,
        relative_error: float = .1,
        d13c_range: tuple[float, float] = (-60., 20.),
        d2h: float = -200.,
        max_h_per_c: float = 2.5,
        max_other_contribution: float = .03
) -> tuple[int, int]:
    """
    Range of the number of C atoms from the intensity ratio I(M+1) / I(M+0) of the monoisotopic and first isotope peak.

    To first order I1 / I0 = n_C R13C + n_H R2H + n_O R17O + n_N R15N + ..., with R the heavy / light isotope ratio
    (the same approximation as direct_predict_d13C in isotope_pattern, solved for n_C instead of R13C).
    The upper limit assumes that all of I1 comes from 13C at the lowest delta 13C, the lower limit removes the largest
    contribution of H (max_h_per_c H per C at d2h) and other elements (max_other_contribution, e.g. 20 O and 7 N
    give 0.03) at the highest delta 13C. relative_error is the uncertainty of the measured ratio. The delta 13C range
    covers depleted lipids (e.g. of methanotrophic archaea down to about -100 permil, widen it for those).
    """
    if not i1_i0 > 0:
        raise ValueError(f'I1 / I0 must be positive, not {i1_i0}')
    # heavy / light isotope ratios
    ratio_c13_lowest, ratio_c13_highest = (f_VPDB_C13 * (1 + delta / 1000) for delta in d13c_range)
    ratio_h2 = f_VSMOV_H2 * (1 + d2h / 1000)
    max_carbon = int(np.floor(i1_i0 * (1 + relative_error) / ratio_c13_lowest))
    lowest_carbon_contribution = max(0., i1_i0 * (1 - relative_error) - max_other_contribution)
    min_carbon = int(np.ceil(lowest_carbon_contribution / (ratio_c13_highest + max_h_per_c * ratio_h2)))
    return max(min_carbon, 0), max(max_carbon, 0)


def element_constraints_from_pattern(
        pattern: IsotopePattern,
        element_candidates: list[str],
        **kwargs
) -> dict[str, tuple[int, int]]:
    """
    Element count ranges from the measured isotope pattern (intensities of M+0 and M+1 in the first two entries).
    Currently, the number of C atoms (see carbon_range_from_i1_i0, kwargs are passed on).
    """
    constraints: dict[str, tuple[int, int]] = {}
    if 'C' in element_candidates and len(pattern.intensities) >= 2 and pattern.intensities[0] > 0 and \
            pattern.intensities[1] > 0:
        constraints['C'] = carbon_range_from_i1_i0(pattern.intensities[1] / pattern.intensities[0], **kwargs)
    return constraints
