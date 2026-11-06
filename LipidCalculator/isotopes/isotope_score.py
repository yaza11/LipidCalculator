"""
Score how well the measured isotope pattern (MS1) of a feature fits the isotope pattern of a formula candidate.

The score is the likelihood of SIRIUS (Böcker et al. 2009, Bioinformatics 25, 218, section 3.4), with peaks j = 0
(monoisotopic), 1, 2, ... of measured mass M_j and intensity f_j and theoretical mass m_j and intensity p_j:

    P(D | M) = prod_j P(M_j | m_j) * prod_j P(f_j | p_j)                                            (eq. 5)

- intensities: theoretical and measured intensities are normalised to sum 1 over the compared peaks, the measured
  ones are corrected for the underestimation of small and overestimation of large peaks with an offset:
      f~_j = (f_j + off) / sum_i (f_i + off)
- masses: M+0 is compared by its absolute mass, the other peaks by their distance to M+0 (removes calibration
  shifts): deviation |(M_j - M_0) - (m_j - m_0)| for j >= 1, |M_0 - m_0| for j = 0
- mass precision, interpolated linearly with the theoretical intensity between alpha_1 (ppm at full intensity) and
  alpha_0 (ppm at minimal intensity), 99.7 % of the errors within the accuracy:
      sigma_j = 1/3 * (p_j * alpha_1 + (1 - p_j) * alpha_0) * 1e-6 * M_j
- intensity precision of the log ratio log(f~_j / p_j), with beta_1 / beta_0 in % at full / minimal intensity:
      sigma^_j = 1/3 * log(1 + p_j * beta_1 / 100 + (1 - p_j) * beta_0 / 100)
- each deviation x with standard deviation sigma contributes the probability of a deviation at least as large:
      P = erfc(|x| / (sqrt(2) * sigma))                                                             (eq. 6)

Extension (not in SIRIUS): theoretical peaks without a measured peak that should have been detected (expected above
the detection limit and within the measured m/z range) are compared with a measured intensity of 0, i.e.
f~_j = off / sum_i (f_i + off), so a missing peak costs according to its expected intensity.

score = exp(mean(log P)) over all mass and intensity terms is in (0, 1], 1 = perfect match.

The theoretical pattern is IsotopePattern.from_formula with the isotopologues merged at the resolution of the
measurement (intensity-weighted mean m/z); theoretical peaks that fall onto the same measured peak are summed (the
measurement did not resolve them).
"""
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.special import log_ndtr

from LipidCalculator import Adduct, CompoundDict
from LipidCalculator.compound_creation.formula_parser import hill_formula
from LipidCalculator.isotopes.isotope_pattern import IsotopePattern

# resolution of the MS1 spectra (m / FWHM) for merging the theoretical isotopologues, typical for a TOF
DEFAULT_RESOLUTION: int = 40_000
# parameters of SIRIUS for oa-TOF data (Böcker et al. 2009, section 4.1)
# mass accuracy in ppm at (full, minimal) intensity
DEFAULT_ALPHA_PPM: tuple[float, float] = (5., 6.5)
# intensity precision in % at (full, minimal) intensity
DEFAULT_BETA_PERCENT: tuple[float, float] = (10., 90.)
# offset added to the measured normalised intensities
DEFAULT_INTENSITY_OFFSET: float = .02


@lru_cache(maxsize=8192)
def _merged_pattern(ion_formula: str, resolution: int | None) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if resolution:
        pattern = IsotopePattern.from_formula(ion_formula, mass_resolution=resolution, merge_method='weighted_average')
    else:
        pattern = IsotopePattern.from_formula(ion_formula)
    by_mz = np.argsort(pattern.masses)
    return tuple(np.asarray(pattern.masses)[by_mz]), tuple(np.asarray(pattern.intensities)[by_mz])


def theoretical_pattern(
        formula: str | CompoundDict | dict[str, int],
        adduct: str | Adduct | None = None,
        resolution: int | None = DEFAULT_RESOLUTION
) -> IsotopePattern:
    """
    Isotope pattern (sorted by m/z, intensities relative to the monoisotopic peak) of the ion of formula with adduct,
    or of a charged formula (e.g. C5H15NO4P+) without adduct, merged at the resolution (None: isotopic fine
    structure). Cached by the ion formula.
    """
    ion = formula.copy() if isinstance(formula, CompoundDict) else CompoundDict(formula)
    if adduct is not None:
        ion = (adduct if isinstance(adduct, Adduct) else Adduct(adduct)).ion_composition(ion)
    if not ion.charge:
        raise ValueError('the pattern is calculated for ions, provide an adduct or a charged formula')
    mzs, intensities = _merged_pattern(hill_formula(ion, with_charge=True), resolution)
    return IsotopePattern(mzs, np.array(intensities) / intensities[0])


@dataclass
class IsotopeScore:
    """
    score: exp(mean(log P)) of all mass and intensity terms, in (0, 1], 1 = perfect match
    log_likelihood: log P(D | M) = sum of log P of all terms (SIRIUS eq. 5 with eq. 6)
    n_matched / n_missing: compared peaks (theoretical peaks summed per measured peak) with / without (but expected) a
        measured peak, n_matched includes M+0
    mass_errors_ppm: deviation of M+0 and of the distances M+k - M+0 of the matched peaks (ppm of M_j)
    intensity_ratios: corrected measured / theoretical normalised intensity f~_j / p_j of the compared peaks (M+0
        first, then the matched peaks by m/z, then the missing peaks)
    rms_intensity_deviation: RMS of (measured - theoretical) intensities relative to M+0 in % of M+0 (incl. missing
        peaks, without offset), comparable in spirit to the sigma values of Bruker software
    """
    score: float
    log_likelihood: float
    n_matched: int
    n_missing: int
    mass_errors_ppm: list[float] = field(default_factory=list)
    intensity_ratios: list[float] = field(default_factory=list)
    rms_intensity_deviation: float = np.nan


def _log_erfc(z: np.ndarray) -> np.ndarray:
    """
    z = |M_j - m_j| / sigma_j
    log erfc(|z| / sqrt(2)) = log(2 * Phi(-|z|)) (eq. 6 with z = x / sigma), numerically stable for large z"""
    return np.log(2.) + log_ndtr(-np.abs(z))


def isotope_score(
        theoretical: IsotopePattern,
        mzs,
        intensities,
        mz_tolerance_da: float,
        alpha_ppm: tuple[float, float] = DEFAULT_ALPHA_PPM,
        beta_percent: tuple[float, float] = DEFAULT_BETA_PERCENT,
        intensity_offset: float = DEFAULT_INTENSITY_OFFSET,
        min_relative_intensity: float = .01,
        detection_limit: float = None
) -> IsotopeScore:
    """
    Compare the measured MS1 peaks (mzs, intensities) with the theoretical pattern (e.g. theoretical_pattern) by the
    likelihood of SIRIUS (see module docstring).

    M+0 is the most intense measured peak within mz_tolerance_da of the theoretical monoisotopic peak (without it the
    score is 0). Each further theoretical peak is assigned to the nearest measured peak within the tolerance around its
    m/z shifted by the measured M+0 error, theoretical peaks assigned to the same measured peak are summed (intensity-
    weighted mean m/z). Theoretical peaks below min_relative_intensity (of M+0) are not compared, nor are missing peaks
    beyond the highest measured m/z (the stored spectrum may end after M+1) or expected below the detection limit.
    alpha_ppm: mass accuracy (ppm) at (full, minimal) intensity
    beta_percent: intensity precision (%) at (full, minimal) intensity
    intensity_offset: off added to the measured normalised intensities (0: an expected but missing peak gives score 0)
    detection_limit: lowest intensity that would have been detected (default: the lowest measured intensity)
    """
    mzs, intensities = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)
    if mzs.size == 0:
        return IsotopeScore(0., -np.inf, 0, 1)
    if detection_limit is None:
        detection_limit: float = intensities[intensities > 0].min() if (intensities > 0).any() else 0.

    theoretical_mzs = np.asarray(theoretical.masses, dtype=float)
    theoretical_intensities = np.asarray(theoretical.intensities, dtype=float)
    theoretical_intensities = theoretical_intensities / theoretical_intensities[0]  # relative to M+0
    # measured monoisotopic peak (M+0)
    near_monoisotopic: np.ndarray = np.flatnonzero(np.abs(mzs - theoretical_mzs[0]) <= mz_tolerance_da)
    if near_monoisotopic.size == 0 or intensities[near_monoisotopic].max() <= 0:
        return IsotopeScore(0., -np.inf, 0, 1)
    monoisotopic_idx: int = int(near_monoisotopic[np.argmax(intensities[near_monoisotopic])])
    monoisotopic_intensity: float = intensities[monoisotopic_idx]
    mz_offset: float = mzs[monoisotopic_idx] - theoretical_mzs[0]

    # theoretical peaks assigned to each measured peak (summed later) and theoretical peaks without measured peak
    theoretical_idcs_of_measured: dict[int, list[int]] = {}
    missing_theoretical_idcs: list[int] = []
    for theoretical_idx in range(1, theoretical_mzs.size):
        distances = np.abs(mzs - (theoretical_mzs[theoretical_idx] + mz_offset))
        distances[monoisotopic_idx] = np.inf  # M+0 is already assigned
        nearest_idx: int = int(np.argmin(distances))
        if distances[nearest_idx] <= mz_tolerance_da:
            theoretical_idcs_of_measured.setdefault(nearest_idx, []).append(theoretical_idx)
        else:
            missing_theoretical_idcs.append(theoretical_idx)

    # compared peaks, M+0 first: theoretical m/z and intensity (relative to M+0) and the measured ones (nan / 0 for
    # missing peaks)
    compared_theoretical_mzs: list[float] = [theoretical_mzs[0]]
    compared_theoretical_intensities: list[float] = [1.]
    compared_measured_mzs: list[float] = [mzs[monoisotopic_idx]]
    compared_measured_intensities: list[float] = [1.]
    for measured_idx in sorted(theoretical_idcs_of_measured, key=lambda idx: mzs[idx]):
        theoretical_idcs: list[int] = theoretical_idcs_of_measured[measured_idx]
        theoretical_intensity: float = theoretical_intensities[theoretical_idcs].sum()
        if theoretical_intensity < min_relative_intensity:
            continue
        compared_theoretical_mzs.append(
            np.average(theoretical_mzs[theoretical_idcs], weights=theoretical_intensities[theoretical_idcs]))
        compared_theoretical_intensities.append(theoretical_intensity)
        compared_measured_mzs.append(mzs[measured_idx])
        compared_measured_intensities.append(intensities[measured_idx] / monoisotopic_intensity)
    n_matched = len(compared_theoretical_mzs)
    for theoretical_idx in missing_theoretical_idcs:
        theoretical_intensity = theoretical_intensities[theoretical_idx]
        beyond_spectrum = theoretical_mzs[theoretical_idx] + mz_offset > mzs.max() + mz_tolerance_da
        below_detection_limit = theoretical_intensity * monoisotopic_intensity <= detection_limit
        if theoretical_intensity < min_relative_intensity or beyond_spectrum or below_detection_limit:
            continue
        compared_theoretical_mzs.append(theoretical_mzs[theoretical_idx])
        compared_theoretical_intensities.append(theoretical_intensity)
        compared_measured_mzs.append(np.nan)
        compared_measured_intensities.append(0.)
    n_missing = len(compared_theoretical_mzs) - n_matched
    theoretical_mz = np.array(compared_theoretical_mzs)
    measured_mz = np.array(compared_measured_mzs)
    theoretical_relative = np.array(compared_theoretical_intensities)
    measured_relative = np.array(compared_measured_intensities)

    # normalised intensities: p_j (theoretical) and f~_j (measured, with offset correction)
    theoretical_normalised = theoretical_relative / theoretical_relative.sum()
    measured_normalised = measured_relative / measured_relative.sum() + intensity_offset
    measured_normalised /= measured_normalised.sum()

    # mass terms of the matched peaks: deviation of M+0, deviation of the distance to M+0 for the others
    mass_deviations = measured_mz[:n_matched] - theoretical_mz[:n_matched]
    mass_deviations[1:] -= mass_deviations[0]
    alpha_full, alpha_minimal = alpha_ppm
    p_matched = theoretical_normalised[:n_matched]
    mass_sigmas = (p_matched * alpha_full + (1 - p_matched) * alpha_minimal) * 1e-6 * measured_mz[:n_matched] / 3

    # intensity terms of all compared peaks
    with np.errstate(divide='ignore'):  # without offset a missing peak has probability 0
        log_ratios = np.log(measured_normalised / theoretical_normalised)
    beta_full, beta_minimal = beta_percent
    log_sigmas = np.log(
        1 + theoretical_normalised * beta_full / 100 + (1 - theoretical_normalised) * beta_minimal / 100) / 3

    log_probabilities = np.concatenate([_log_erfc(mass_deviations / mass_sigmas), _log_erfc(log_ratios / log_sigmas)])
    if measured_relative.size > 1:
        rms_deviation = float(np.sqrt(np.mean(np.square(measured_relative[1:] - theoretical_relative[1:]))) * 100)
    else:
        rms_deviation = np.nan
    return IsotopeScore(
        score=float(np.exp(log_probabilities.mean())),
        log_likelihood=float(log_probabilities.sum()),
        n_matched=n_matched,
        n_missing=n_missing,
        mass_errors_ppm=list(mass_deviations / measured_mz[:n_matched] * 1e6),
        intensity_ratios=list(measured_normalised / theoretical_normalised),
        rms_intensity_deviation=rms_deviation
    )
