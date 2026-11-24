"""
Formulas of a precursor and its MS2 fragment peaks that are consistent with each other.

Every fragment ion is a subformula of the precursor ion (atoms of the molecule(s) plus the adduct), so
- precursor -> fragments: the formula of the precursor limits the formulas of the fragments (assign_fragments,
  exact enumeration of the subformulas within the MS2 tolerance),
- fragments -> precursor: formulas of fragments (pinned by the user) are lower bounds of the precursor composition
  (find_precursor_candidates with min_ion_composition),
- joint: precursor and fragment formulas are found together, maximising the explained MS2 intensity (rank_candidates
  by enumeration, joint_search as mixed integer linear program extending milp.py).
Annotated differences between two peaks (e.g. a loss of H2O between them) restrict both peaks.

Candidates are ranked by the isotope score of the MS1 pattern (isotopes.isotope_score) and the fraction of the MS2
intensity explained by subformulas, similar to the MS/MS score of MZmine (Pluskal et al. 2012, Anal. Chem. 84, 4396).
Positive ions are tested, negative ions use the same code with negative charges.
"""
import logging
from dataclasses import dataclass, field

import numpy as np

from LipidCalculator import Adduct, Composition
from LipidCalculator.chemistry.composition import hill_formula
from LipidCalculator.chemistry.valences import VALENCE_ELECTRONS
from LipidCalculator.formulas.constraints import FormulaConstraints, dbe_rule
from LipidCalculator.formulas.element_bounds import Counts, parse_composition
from LipidCalculator.formulas.milp import MilpModel, add_exclusion_cut, add_mass_error_rows, add_precursor_rules, \
    top_k_formulas
from LipidCalculator.formulas.enumeration import enumerate_counts, to_compositions
from LipidCalculator.isotopes.carbon_range import carbon_range_from_i1_i0, isotope_ratio_i1_i0
from LipidCalculator.isotopes.score import IsotopeScore, isotope_score, theoretical_pattern
from LipidCalculator.chemistry.isotope_data import isotope_mass

logger = logging.getLogger(__name__)

# peaks are identified by their m/z rounded to this many decimals (as in msIO)
PEAK_KEY_DECIMALS: int = 4
# standard deviation of fragment m/z errors relative to the MS2 tolerance (a fragment at the tolerance counts exp(-2))
FRAGMENT_ERROR_SIGMA: float = .5


def peak_key(mz: float) -> float:
    return round(float(mz), PEAK_KEY_DECIMALS)


def ion_of(composition: Counts, adduct: str | Adduct) -> Counts:
    """Atoms of the ion of a neutral molecule with the adduct (Adduct.ion_composition as plain dict)"""
    return parse_composition(Adduct.from_any(adduct).ion_composition(Composition(dict(composition))))[0]


def ion_formula(composition: Counts, charge: int) -> str:
    """Hill formula of the ion made of the atoms in composition with the charge, e.g. C5H15NO4P+"""
    return hill_formula({**composition, '+': charge}, with_charge=True)


def ion_mz(composition: Counts, charge: int) -> float:
    """m/z of the ion made of the atoms in composition with the charge"""
    return Composition({**composition, '+': charge}).mz


@dataclass
class PeakDifference:
    """Annotated difference between two peaks: neutral formula lost from the higher to the lower peak, None: the lower
    peak is a fragment of the higher one (any subformula)"""
    mz_high: float
    mz_low: float
    formula: str | None = None


@dataclass
class PeakFormulaAssignment:
    """
    Formula of an MS2 peak: formula of the ion (with charge, e.g. C5H15NO4P+), its composition, the m/z error and the
    alternatives (ion formula, error in mDa), best first (including the assigned one). pinned: set by the user.
    """
    mz: float
    intensity: float
    formula: str | None = None
    composition: Counts | None = None
    error_mda: float | None = None
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    pinned: bool = False


@dataclass
class PrecursorCandidate:
    """
    Formula candidate of the precursor (neutral molecule) with the scores of MS1 and MS2.

    ms2_explained: fraction of the intensity of the considered MS2 peaks explained by subformulas
    ms2_score: like ms2_explained, but each peak weighted with the likelihood of its m/z error (normal distribution,
        FRAGMENT_ERROR_SIGMA * tolerance), so peaks explained by chance with large errors count less (as in SIRIUS)
    score: weighted mean of the isotope score and ms2_score (those that are available)
    """
    formula: str
    composition: Counts
    adduct: str
    ion_formula: str
    ion_composition: Counts
    error_ppm: float
    error_mda: float
    dbe: float
    checks: dict[str, bool]
    isotope: IsotopeScore | None = None
    peak_formula_assignments: list[PeakFormulaAssignment] = field(default_factory=list)
    ms2_explained: float = np.nan
    ms2_score: float = np.nan
    n_explained: int = 0
    score: float = np.nan


# ---- compositions of fragments and differences ---------------------------------------------------------------
def is_subformula(small: Counts, large: Counts) -> bool:
    return all(count <= large.get(el, 0) for el, count in small.items())


def _ion_rules_mask(elements: list[str], counts: np.ndarray, charge: int, allow_radicals: bool) -> np.ndarray:
    """Non-empty compositions (rows of counts) of ions (charge 0: neutral losses) that are even-electron unless
    radicals are allowed (as Composition.is_lewis of the ion), the RDBE is a linear rule of enumerate_counts"""
    fulfilled = counts.sum(axis=1) > 0
    if not allow_radicals:
        valence_electrons = counts @ np.array([VALENCE_ELECTRONS[el] for el in elements])
        fulfilled &= (valence_electrons - charge) % 2 == 0
    return fulfilled


def fragment_counts(
        mz: float,
        max_counts: Counts,
        constraints: FormulaConstraints,
        charge: int = 1
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Element counts of the fragment ions of a peak within max_counts (e.g. the precursor ion) and the MS2 tolerance:
    even-electron ions unless radicals are allowed, RDBE >= fragment_min_dbe, as (elements, counts, errors of the m/z
    in Da), smallest error first.
    """
    elements, counts, mass_errors = enumerate_counts(
        Adduct.from_charge(charge).mz_to_mass(mz), max_counts, constraints.ms2_tolerance(mz) * abs(charge),
        linear_rules=[dbe_rule(list(max_counts), constraints.fragment_min_dbe)])
    fulfilled = _ion_rules_mask(elements, counts, charge, constraints.allow_radical_fragments)
    return elements, counts[fulfilled], mass_errors[fulfilled] / abs(charge)


def fragment_formulas(
        mz: float,
        precursor_ion: Counts,
        constraints: FormulaConstraints,
        charge: int = 1
) -> list[tuple[Counts, float]]:
    """fragment_counts of the subformulas of the precursor ion as (composition, error of the m/z in Da)"""
    elements, counts, mz_errors = fragment_counts(mz, precursor_ion, constraints, charge)
    return list(zip(to_compositions(elements, counts), (float(error) for error in mz_errors)))


def delta_formulas(
        delta_mz: float,
        tolerance: float,
        within: Counts | None = None,
        charge: int = 1,
        allow_radicals: bool = False,
        elements: list[str] = None
) -> list[tuple[Counts, float]]:
    """
    Neutral formulas for the difference of two peaks of charge `charge` (e.g. losses like H2O between fragments), as
    (composition, error in Da), smallest error first. within: the loss must be a subformula of it (e.g. the precursor
    ion). Even-electron molecules with DBE >= 0 unless radicals are allowed.
    """
    mass = delta_mz * abs(charge)
    if within is None:
        within = {el: int(mass / isotope_mass(el)) + 1 for el in elements or ['C', 'H', 'N', 'O', 'P', 'S']}
    found_elements, counts, mass_errors = enumerate_counts(
        mass, within, tolerance * abs(charge), linear_rules=[] if allow_radicals else [dbe_rule(list(within), 0)])
    fulfilled = _ion_rules_mask(found_elements, counts, 0, allow_radicals)
    return list(zip(to_compositions(found_elements, counts[fulfilled]),
                    (float(error) / abs(charge) for error in mass_errors[fulfilled])))


# ---- peaks -------------------------------------------------------------------------------------------------------
def select_peaks(
        mzs,
        intensities,
        precursor_mz: float = None,
        max_peaks: int = 30,
        min_relative_intensity: float = .01,
        tolerance: float = .01
) -> list[tuple[float, float]]:
    """The max_peaks most intense peaks above min_relative_intensity (of the base peak) up to the precursor m/z, sorted
    by m/z (neutral loss rows with negative m/z are ignored)"""
    mzs, intensities = np.asarray(mzs, dtype=float), np.asarray(intensities, dtype=float)
    selected = (mzs > 0) & (intensities > 0)
    if precursor_mz is not None:
        selected &= mzs <= precursor_mz + tolerance
    if not selected.any():
        return []
    selected &= intensities >= min_relative_intensity * intensities[selected].max()
    peak_idcs = np.flatnonzero(selected)
    most_intense_idcs = peak_idcs[np.argsort(-intensities[peak_idcs])][:max_peaks]
    return sorted((float(mzs[i]), float(intensities[i])) for i in most_intense_idcs)


def _consistent(alternatives_of_peaks: dict[float, list[tuple[Counts, float]]],
                differences: list[PeakDifference]) -> dict[float, list[tuple[Counts, float]]]:
    """Keep the alternatives (composition, error) of peaks connected by differences that are consistent with an
    alternative of the other peak (repeated until nothing changes)"""
    changed = True
    while changed:
        changed = False
        for difference in differences:
            key_high, key_low = peak_key(difference.mz_high), peak_key(difference.mz_low)
            if key_high not in alternatives_of_peaks or key_low not in alternatives_of_peaks:
                continue
            loss = None if difference.formula is None else parse_composition(difference.formula)[0]

            def fits(composition_high: Counts, composition_low: Counts) -> bool:
                if loss is None:
                    return is_subformula(composition_low, composition_high)
                elements = set(composition_high) | set(composition_low) | set(loss)
                return all(composition_high.get(el, 0) - composition_low.get(el, 0) == loss.get(el, 0)
                           for el in elements)

            alternatives_high, alternatives_low = alternatives_of_peaks[key_high], alternatives_of_peaks[key_low]
            new_high = [alternative_high for alternative_high in alternatives_high
                        if any(fits(alternative_high[0], alternative_low[0]) for alternative_low in alternatives_low)]
            new_low = [alternative_low for alternative_low in alternatives_low
                       if any(fits(alternative_high[0], alternative_low[0]) for alternative_high in alternatives_high)]
            if len(new_high) != len(alternatives_high) or len(new_low) != len(alternatives_low):
                alternatives_of_peaks[key_high], alternatives_of_peaks[key_low] = new_high, new_low
                changed = True
    return alternatives_of_peaks


def assign_fragments(
        precursor_ion: Counts,
        peaks: list[tuple[float, float]],
        constraints: FormulaConstraints,
        charge: int = 1,
        pinned: dict[float, str] = None,
        differences: list[PeakDifference] = None
) -> list[PeakFormulaAssignment]:
    """
    Formulas of the MS2 peaks (m/z, intensity) as subformulas of the precursor ion (precursor -> fragments).
    pinned: {m/z: ion formula} fixed by the user (kept even if not a subformula), differences restrict both peaks.
    The assigned formula of a peak is its alternative with the smallest m/z error.
    """
    pinned = {peak_key(mz): formula for mz, formula in (pinned or {}).items()}
    alternatives_of_peaks: dict[float, list[tuple[Counts, float]]] = {}
    for mz, _ in peaks:
        key = peak_key(mz)
        if key in pinned:
            pinned_composition, pinned_charge = parse_composition(pinned[key])
            alternatives_of_peaks[key] = [
                (pinned_composition, ion_mz(pinned_composition, pinned_charge or charge) - mz)]
        else:
            alternatives_of_peaks[key] = fragment_formulas(mz, precursor_ion, constraints, charge)
    alternatives_of_peaks = _consistent(alternatives_of_peaks, differences or [])
    assignments = []
    for mz, intensity in peaks:
        alternatives = alternatives_of_peaks[peak_key(mz)]
        best_composition, best_error = alternatives[0] if alternatives else (None, None)
        assignments.append(PeakFormulaAssignment(
            mz=mz, intensity=intensity,
            formula=None if best_composition is None else ion_formula(best_composition, charge),
            composition=best_composition,
            error_mda=None if best_error is None else best_error * 1e3,
            alternatives=[(ion_formula(composition, charge), error * 1e3) for composition, error in alternatives],
            pinned=peak_key(mz) in pinned
        ))
    return assignments


def error_weight(error_da: np.ndarray | float, tolerance_da: float) -> np.ndarray | float:
    """Likelihood relative to no error (1) of a fragment m/z error, normal distribution with standard deviation
    FRAGMENT_ERROR_SIGMA * tolerance"""
    return np.exp(-.5 * (np.asarray(error_da) / (FRAGMENT_ERROR_SIGMA * tolerance_da)) ** 2)


def explained_fraction(assignments: list[PeakFormulaAssignment], constraints: FormulaConstraints = None
                       ) -> tuple[float, float, int]:
    """
    Fraction of the intensity of the peaks with a formula, the same weighted with the likelihood of the m/z errors
    (see error_weight, needs constraints for the tolerance) and the number of peaks with a formula
    """
    total_intensity = sum(assignment.intensity for assignment in assignments)
    explained = [assignment for assignment in assignments if assignment.formula is not None]
    if not total_intensity:
        return np.nan, np.nan, len(explained)
    fraction = sum(assignment.intensity for assignment in explained) / total_intensity
    if constraints is None:
        return fraction, np.nan, len(explained)
    weighted_intensity = sum(
        assignment.intensity * float(error_weight(assignment.error_mda * 1e-3,
                                                  constraints.ms2_tolerance(assignment.mz)))
        for assignment in explained)
    return fraction, weighted_intensity / total_intensity, len(explained)


# ---- precursor candidates ------------------------------------------------------------------------------------------
def precursor_bounds(
        mz: float,
        adduct: str | Adduct,
        constraints: FormulaConstraints,
        ms1: tuple = None,
        min_ion_composition: Counts = None
) -> tuple[list[int], list[int]]:
    """
    Lower and upper element counts of the neutral precursor (order of constraints.element_list): the constraints and
    the mass, atoms removed by the adduct (e.g. H2O of [M+H-H2O]+) must be present, with constraints.ms1_carbon_bounds
    the number of C atoms from I(M+1) / I(M+0) of ms1 (mzs, intensities), min_ion_composition: atoms the ion must
    contain (e.g. union of pinned fragment formulas). Empty element ranges (low > high) if impossible.
    """
    adduct = Adduct.from_any(adduct)
    adduct_atoms, charge = parse_composition(adduct.composition)
    elements = constraints.element_list
    lower, upper = constraints.bounds(adduct.mz_to_mass(mz))
    # atoms the ion must contain: count in the molecule * multiplicity + atoms of the adduct >= minimum of the ion
    min_ion_counts = {el: -count for el, count in adduct_atoms.items() if count < 0}
    for el, count in (min_ion_composition or {}).items():
        min_ion_counts[el] = max(min_ion_counts.get(el, 0), count)
    if ms1 is not None and constraints.ms1_carbon_bounds and 'C' in elements:
        ratio_m1_m0 = isotope_ratio_i1_i0(*ms1, mz, constraints.ms1_tolerance(mz), charge)
        if ratio_m1_m0 > 0:  # NaN without M+0, 0 without M+1
            min_carbon_ion, max_carbon_ion = carbon_range_from_i1_i0(
                ratio_m1_m0, relative_error=constraints.carbon_bounds_error)
            carbon_idx = elements.index('C')
            # the ratio describes the whole ion
            min_ion_counts['C'] = max(min_ion_counts.get('C', 0), min_carbon_ion)
            upper[carbon_idx] = min(upper[carbon_idx], int(np.floor(
                (max_carbon_ion - adduct_atoms.get('C', 0)) / adduct.multiplicity)))
    for el, min_ion_count in min_ion_counts.items():
        min_molecule_count = int(np.ceil((min_ion_count - adduct_atoms.get(el, 0)) / adduct.multiplicity))
        if el in elements:
            element_idx = elements.index(el)
            lower[element_idx] = max(lower[element_idx], min_molecule_count)
        elif min_molecule_count > 0:  # the ion needs an element the precursor can't have
            return [1] * len(elements), [0] * len(elements)
    return lower, upper


def find_precursor_candidates(
        mz: float,
        adduct: str | Adduct,
        constraints: FormulaConstraints,
        n_max: int | None = 20,
        ms1: tuple = None,
        min_ion_composition: Counts = None
) -> list[Counts]:
    """
    Neutral compositions of the precursor within the MS1 tolerance that fulfil the constraints and precursor_bounds,
    smallest m/z error first, at most n_max (None: all). Found by exact enumeration (enumerate_counts), the MILP of
    milp.py is the fallback for very large element spaces.
    """
    adduct = Adduct.from_any(adduct)
    elements = constraints.element_list
    molecule_mass = adduct.mz_to_mass(mz)
    mass_tolerance = constraints.ms1_tolerance(mz) * abs(adduct.charge) / adduct.multiplicity
    lower, upper = precursor_bounds(mz, adduct, constraints, ms1, min_ion_composition)
    if any(low > high for low, high in zip(lower, upper)):
        return []
    try:
        found_elements, counts, _ = enumerate_counts(
            molecule_mass, dict(zip(elements, upper)), mass_tolerance, min_counts=dict(zip(elements, lower)),
            linear_rules=constraints.linear_rules(elements))
    except ValueError:
        logger.info('element space too large for the enumeration, using the MILP')
    else:
        counts = counts[constraints.rules_mask(found_elements, counts)]
        return to_compositions(found_elements, counts if n_max is None else counts[:n_max])
    min_ratios, max_ratios = constraints.encoded_ratios(elements)
    exclusive_idcs = [elements.index(el) for el in constraints.exclusive_elements if el in elements]
    solutions, _ = top_k_formulas(
        molecule_mass, [isotope_mass(el) for el in elements], lower, upper,
        mass_tolerance_Da=mass_tolerance, min_ratios=min_ratios, max_ratios=max_ratios,
        add_multi_el_constraint_for=exclusive_idcs or None, elements=elements, dbe_range=constraints.dbe_range,
        k=n_max or 100, check_lewis=constraints.lewis, check_senior=constraints.senior
    )
    return [{el: int(count) for el, count in zip(elements, solution) if count} for solution in solutions]


def _isotope_score(ion: Counts, charge: int, mz: float, ms1: tuple,
                   constraints: FormulaConstraints) -> IsotopeScore:
    return isotope_score(theoretical_pattern({**ion, '+': charge}, resolution=constraints.ms1_resolution),
                         ms1[0], ms1[1], constraints.ms1_tolerance(mz),
                         alpha_ppm=constraints.isotope_alpha_ppm, beta_percent=constraints.isotope_beta_percent,
                         intensity_offset=constraints.isotope_intensity_offset)


def _weighted_mean(weights_and_scores: list[tuple[float, float | np.ndarray]]) -> float | np.ndarray:
    return (sum(weight * score for weight, score in weights_and_scores)
            / sum(weight for weight, _ in weights_and_scores))


def score_candidate(
        composition: Counts,
        mz: float,
        adduct: str | Adduct,
        constraints: FormulaConstraints,
        ms1: tuple = None,
        peaks: list[tuple[float, float]] = None,
        pinned: dict[float, str] = None,
        differences: list[PeakDifference] = None,
        weights: tuple[float, float] = (1., 1.)
) -> PrecursorCandidate:
    """Errors, rules, isotope score (with ms1) and MS2 assignment (with peaks) of a precursor composition"""
    adduct = Adduct.from_any(adduct)
    charge = adduct.charge
    ion = ion_of(composition, adduct)
    molecule = Composition(dict(composition))
    mz_theoretical = adduct.mass_to_mz(molecule.mass)
    candidate = PrecursorCandidate(
        formula=hill_formula(composition), composition=composition,
        adduct=adduct.name,
        ion_formula=ion_formula(ion, charge), ion_composition=ion,
        error_ppm=(mz - mz_theoretical) / mz_theoretical * 1e6, error_mda=(mz - mz_theoretical) * 1e3,
        dbe=molecule.DBE, checks=constraints.check(composition)
    )
    weights_and_scores: list[tuple[float, float]] = []
    if ms1 is not None and len(ms1[0]):
        candidate.isotope = _isotope_score(ion, charge, mz, ms1, constraints)
        weights_and_scores.append((weights[0], candidate.isotope.score))
    if peaks:
        candidate.peak_formula_assignments = assign_fragments(ion, peaks, constraints, charge, pinned, differences)
        candidate.ms2_explained, candidate.ms2_score, candidate.n_explained = explained_fraction(
            candidate.peak_formula_assignments, constraints)
        weights_and_scores.append((weights[1], candidate.ms2_score))
    if weights_and_scores:
        candidate.score = _weighted_mean(weights_and_scores)
    return candidate


def explained_intensities(
        ions: list[Counts],
        peaks: list[tuple[float, float]],
        constraints: FormulaConstraints,
        charge: int = 1,
        chunk_size: int = 2000
) -> np.ndarray:
    """
    MS2 score of each precursor ion (see PrecursorCandidate.ms2_score): intensity of the peaks with a fragment formula
    that is a subformula of the ion, weighted with the likelihood of the smallest m/z error, relative to the total
    intensity (all ions at once: the fragment formulas are enumerated once for the largest counts of all ions).
    """
    elements = sorted({el for ion in ions for el in ion})
    ion_counts = np.array([[ion.get(el, 0) for el in elements] for ion in ions], dtype=int)
    explained_intensity = np.zeros(len(ions))
    total_intensity = sum(intensity for _, intensity in peaks)
    if not ions or not total_intensity:
        return explained_intensity
    max_counts = dict(zip(elements, (int(count) for count in ion_counts.max(axis=0))))
    for mz, intensity in peaks:
        fragment_elements, counts, mz_errors = fragment_counts(mz, max_counts, constraints, charge)
        if counts.shape[0] == 0:
            continue
        # columns of the fragments in the order of the elements of the ions
        fragment_counts_of_peak = np.zeros((counts.shape[0], len(elements)), dtype=int)
        for column, el in enumerate(fragment_elements):
            fragment_counts_of_peak[:, elements.index(el)] = counts[:, column]
        # smallest error of a fragment of each ion (inf: no fragment of the ion), in chunks to limit the memory
        smallest_error = np.full(len(ions), np.inf)
        for start in range(0, fragment_counts_of_peak.shape[0], chunk_size):
            chunk = fragment_counts_of_peak[start:start + chunk_size]
            # (ions x fragments)
            is_fragment_of_ion = (chunk[None, :, :] <= ion_counts[:, None, :]).all(axis=2)
            errors_of_fragments = np.where(is_fragment_of_ion, np.abs(mz_errors[start:start + chunk_size]), np.inf)
            smallest_error = np.minimum(smallest_error, errors_of_fragments.min(axis=1))
        has_fragment = np.isfinite(smallest_error)
        weight = error_weight(np.where(has_fragment, smallest_error, 0.), constraints.ms2_tolerance(mz))
        explained_intensity += intensity * np.where(has_fragment, weight, 0.)
    return explained_intensity / total_intensity


def rank_candidates(
        mz: float,
        adduct: str | Adduct,
        constraints: FormulaConstraints,
        ms1: tuple = None,
        ms2: tuple = None,
        n_candidates: int = 20,
        max_peaks: int = 30,
        min_relative_intensity: float = .01,
        pinned: dict[float, str] = None,
        differences: list[PeakDifference] = None,
        weights: tuple[float, float] = (1., 1.),
        compositions: list[Counts] = None,
        max_enumerated: int = 20000
) -> list[PrecursorCandidate]:
    """
    Joint search of precursor and fragment formulas: all precursor compositions within the MS1 tolerance that fulfil
    the constraints (or the given compositions, at most max_enumerated, smallest m/z error first) are scored by the
    isotope score (ms1) and the explained MS2 intensity (ms2), the n_candidates best get the full assignment of
    fragment formulas (alternatives, differences) and are returned sorted by the combined score.
    ms1 / ms2: (mzs, intensities). Pinned fragment formulas restrict the precursor (fragments -> precursor).
    """
    adduct = Adduct.from_any(adduct)
    charge = adduct.charge
    peaks = select_peaks(*ms2, precursor_mz=mz, max_peaks=max_peaks,
                         min_relative_intensity=min_relative_intensity) if ms2 is not None else []
    if compositions is None:
        compositions = find_precursor_candidates(
            mz, adduct, constraints, max_enumerated, ms1,
            min_ion_composition=union_of_pinned(pinned))
    if len(compositions) > n_candidates and (peaks or ms1 is not None):
        # quick scores of all candidates, the best get the full assignment
        ions = [ion_of(composition, adduct) for composition in compositions]
        weights_and_scores: list[tuple[float, np.ndarray]] = []
        if ms1 is not None and len(ms1[0]):
            isotope_scores = np.array([_isotope_score(ion, charge, mz, ms1, constraints).score for ion in ions])
            weights_and_scores.append((weights[0], isotope_scores))
        if peaks:
            weights_and_scores.append((weights[1], explained_intensities(ions, peaks, constraints, charge)))
        quick_scores = _weighted_mean(weights_and_scores)
        # stable: ties keep the order of the m/z error
        best_idcs = np.argsort(-quick_scores, kind='stable')[:n_candidates]
        compositions = [compositions[i] for i in best_idcs]
    candidates = [score_candidate(composition, mz, adduct, constraints, ms1, peaks, pinned, differences, weights)
                  for composition in compositions]
    return sorted(candidates, key=_candidate_order)


def _candidate_order(candidate: PrecursorCandidate) -> tuple[float, float]:
    """Sort key of candidates: best score first (without score last), then smallest m/z error"""
    return -np.nan_to_num(candidate.score, nan=-1.), abs(candidate.error_ppm)


def union_of_pinned(pinned: dict[float, str] | None) -> Counts:
    """Smallest composition containing all pinned fragment formulas"""
    union: Counts = {}
    for formula in (pinned or {}).values():
        for el, count in parse_composition(formula)[0].items():
            union[el] = max(union.get(el, 0), count)
    return union


# ---- joint MILP --------------------------------------------------------------------------------------------------
@dataclass
class _JointPrecursor:
    """Precursor in the joint MILP: elements (those of the constraints and of the adduct), variable of the count of each
    element in the neutral molecule, its bounds and the largest counts in the ion"""
    elements: list[str]
    count: dict[str, int]
    bounds: dict[str, tuple[int, int]]
    adduct_atoms: Counts
    charge: int
    multiplicity: int
    max_ion_counts: dict[str, int]


def _add_joint_precursor(
        model: MilpModel,
        mz: float,
        adduct: Adduct,
        constraints: FormulaConstraints,
        ms1: tuple | None,
        precursor_error_weight: float
) -> _JointPrecursor | None:
    """Counts, relative m/z error and rules of the neutral precursor (as find_precursor_candidates), None if the
    precursor_bounds are empty"""
    adduct_atoms, charge = parse_composition(adduct.composition)
    multiplicity = adduct.multiplicity
    elements = constraints.element_list
    all_elements = elements + [el for el in adduct_atoms if el not in elements]
    lower, upper = precursor_bounds(mz, adduct, constraints, ms1)
    bounds = {el: (lower[i], upper[i]) for i, el in enumerate(elements)}
    bounds |= {el: (0, 0) for el in all_elements if el not in elements}
    if any(low > high for low, high in bounds.values()):
        return None
    count = {el: model.add_variable(*bounds[el]) for el in all_elements}
    precursor_error = model.add_variable(0., 1., integer=False, cost=precursor_error_weight)
    # precursor mass: |multiplicity * mass of the molecule - measured| <= tolerance * precursor_error
    add_mass_error_rows(model, list(count.values()), [isotope_mass(el) * multiplicity for el in all_elements],
                        precursor_error, adduct.mz_to_mass(mz) * multiplicity,
                        constraints.ms1_tolerance(mz) * abs(charge))
    # rules of the neutral precursor (as in milp.py)
    count_of_elements = {el: count[el] for el in elements}
    for rule in constraints.linear_rules(elements):  # DBE range and ratios
        model.add_rule(rule, count_of_elements)
    exclusive = [elements.index(el) for el in constraints.exclusive_elements if el in elements]
    add_precursor_rules(model, elements, list(count_of_elements.values()), [bounds[el][1] for el in elements],
                        constraints.lewis, constraints.senior, exclusive or None)
    max_ion_counts = {el: bounds[el][1] * multiplicity + adduct_atoms.get(el, 0) for el in all_elements}
    return _JointPrecursor(all_elements, count, bounds, adduct_atoms, charge, multiplicity, max_ion_counts)


def _add_joint_peak(
        model: MilpModel,
        precursor: _JointPrecursor,
        peak_mz: float,
        relative_intensity: float,
        constraints: FormulaConstraints,
        fragment_error_weight: float,
        pinned_formula: str | None
) -> tuple[int, dict[str, int]]:
    """Fragment of a peak as subformula of the precursor ion, as (is_explained, fragment_count) variables"""
    elements, charge = precursor.elements, precursor.charge
    fragment_tolerance = constraints.ms2_tolerance(peak_mz) * abs(charge)
    fragment_atoms_mass = Adduct.from_charge(charge).mz_to_mass(peak_mz)
    # big M: switches the mass rows off for unexplained peaks
    big_m = fragment_atoms_mass + fragment_tolerance + 1.
    is_explained = model.add_variable(0, 1, cost=-relative_intensity)
    fragment_count = {el: model.add_variable(0, max(0, min(precursor.max_ion_counts[el],
                                                           int(fragment_atoms_mass / isotope_mass(el)) + 1)))
                      for el in elements}
    fragment_error = model.add_variable(0., np.inf, integer=False,
                                        cost=fragment_error_weight * relative_intensity / fragment_tolerance)
    for el in elements:
        # subformula of the ion: fragment count <= multiplicity * precursor count + atoms of the adduct
        model.add_row({fragment_count[el]: 1, precursor.count[el]: -precursor.multiplicity},
                      upper=precursor.adduct_atoms.get(el, 0))
        # no atoms if the peak is not explained
        model.add_row({fragment_count[el]: 1, is_explained: -max(precursor.max_ion_counts[el], 1)}, upper=0)
    fragment_mass_row = {fragment_count[el]: isotope_mass(el) for el in elements}
    # if explained: |fragment mass - measured| <= tolerance and fragment_error >= |fragment mass - measured|
    model.add_row(fragment_mass_row | {is_explained: big_m},
                  upper=fragment_atoms_mass + fragment_tolerance + big_m)
    model.add_row(fragment_mass_row | {is_explained: -big_m},
                  lower=fragment_atoms_mass - fragment_tolerance - big_m)
    model.add_row({fragment_error: 1} | {variable: -mass for variable, mass in fragment_mass_row.items()}
                  | {is_explained: -big_m}, lower=-fragment_atoms_mass - big_m)
    model.add_row({fragment_error: 1} | fragment_mass_row | {is_explained: -big_m},
                  lower=fragment_atoms_mass - big_m)
    # RDBE of the fragment ion (also fulfilled by the empty fragment)
    model.add_rule(dbe_rule(elements, constraints.fragment_min_dbe), fragment_count)
    if not constraints.allow_radical_fragments:
        # even-electron ion: valence electrons - charge even (only if explained)
        half_electrons = model.add_variable(0, sum(VALENCE_ELECTRONS[el] * precursor.max_ion_counts[el]
                                                   for el in elements))
        model.add_row({fragment_count[el]: VALENCE_ELECTRONS[el] for el in elements}
                      | {half_electrons: -2, is_explained: -charge}, 0, 0)
    if pinned_formula is not None:
        pinned_composition, _ = parse_composition(pinned_formula)
        if any(el not in elements for el in pinned_composition):
            raise ValueError(f'pinned formula {pinned_formula} contains elements the precursor can not have')
        model.fix(is_explained, 1)
        for el in elements:
            model.fix(fragment_count[el], pinned_composition.get(el, 0))
    return is_explained, fragment_count


def _add_joint_differences(
        model: MilpModel,
        elements: list[str],
        differences: list[PeakDifference],
        is_explained_of_peaks: dict[float, int],
        fragment_count_of_peaks: dict[float, dict[str, int]]
):
    """Both peaks of a difference are explained, the lower one is a fragment of the higher one or differs by the loss"""
    for difference in differences:
        key_high, key_low = peak_key(difference.mz_high), peak_key(difference.mz_low)
        if key_high not in fragment_count_of_peaks or key_low not in fragment_count_of_peaks:
            continue
        model.variable_lower[is_explained_of_peaks[key_high]] = 1
        model.variable_lower[is_explained_of_peaks[key_low]] = 1
        counts_high, counts_low = fragment_count_of_peaks[key_high], fragment_count_of_peaks[key_low]
        loss = None if difference.formula is None else parse_composition(difference.formula)[0]
        for el in elements:
            if loss is None:  # the lower peak is a fragment of the higher one
                model.add_row({counts_low[el]: 1, counts_high[el]: -1}, upper=0)
            else:  # high - low = loss
                model.add_row({counts_high[el]: 1, counts_low[el]: -1}, loss.get(el, 0), loss.get(el, 0))


def _enumerate_joint_precursors(model: MilpModel, precursor: _JointPrecursor, n_solutions: int,
                                time_limit: float | None) -> list[Counts]:
    """The n_solutions best precursors: earlier solutions are excluded by at least one different element count"""
    count_variables = [precursor.count[el] for el in precursor.elements]
    lower, upper = zip(*(precursor.bounds[el] for el in precursor.elements))
    solutions: list[Counts] = []
    for _ in range(n_solutions):
        result = model.solve(time_limit)
        if result.x is None or result.status not in (0, 1):
            logger.info(f'joint search stopped after {len(solutions)} solutions: {result.message}')
            break
        solution = {el: int(round(result.x[precursor.count[el]])) for el in precursor.elements}
        solutions.append({el: count for el, count in solution.items() if count})
        add_exclusion_cut(model, count_variables, list(lower), list(upper), list(solution.values()))
    return solutions


def joint_search(
        mz: float,
        adduct: str | Adduct,
        constraints: FormulaConstraints,
        ms2: tuple,
        ms1: tuple = None,
        n_solutions: int = 5,
        max_peaks: int = 30,
        min_relative_intensity: float = .01,
        pinned: dict[float, str] = None,
        differences: list[PeakDifference] = None,
        precursor_error_weight: float = .05,
        fragment_error_weight: float = .02,
        weights: tuple[float, float] = (1., 1.),
        time_limit: float = 20.
) -> list[PrecursorCandidate]:
    """
    Precursor and fragment formulas found together: maximise the intensity of the MS2 peaks explained by subformulas
    of the precursor ion, with small penalties for the m/z errors of precursor and fragments (weights relative to the
    explained intensity fraction). Constraints of the precursor as in find_precursor_candidates (rows as in
    milp.solve_formula_milp), fragments are even-electron ions (unless radicals are allowed) with
    RDBE >= fragment_min_dbe. Pinned fragment formulas and differences between peaks are fixed. The n_solutions best
    precursors are enumerated (exclusion cuts), then scored like rank_candidates (exact fragment assignment and isotope
    score). Slow for many peaks, rank_candidates is the fast alternative.

    Variables of the MILP:
    - precursor_count[element]: atoms of the neutral molecule
    - precursor_error: relative m/z error of the precursor (0..1 of the MS1 tolerance)
    - per peak: fragment_count[element] (atoms of the fragment ion), is_explained (binary: the peak has a fragment
      formula), fragment_error (m/z error in Da, only if explained)
    - auxiliary integers for the parity rules (Lewis, Senior, even-electron fragments) and binaries for the exclusive
      elements and the exclusion of earlier solutions
    """
    adduct = Adduct.from_any(adduct)
    peaks = select_peaks(*ms2, precursor_mz=mz, max_peaks=max_peaks, min_relative_intensity=min_relative_intensity)
    pinned = {peak_key(mz_pinned): formula for mz_pinned, formula in (pinned or {}).items()}
    differences = differences or []
    model = MilpModel()
    precursor = _add_joint_precursor(model, mz, adduct, constraints, ms1, precursor_error_weight)
    if precursor is None:
        return []
    total_intensity = sum(intensity for _, intensity in peaks) or 1.
    is_explained_of_peaks: dict[float, int] = {}
    fragment_count_of_peaks: dict[float, dict[str, int]] = {}
    for peak_mz, intensity in peaks:
        key = peak_key(peak_mz)
        is_explained_of_peaks[key], fragment_count_of_peaks[key] = _add_joint_peak(
            model, precursor, peak_mz, intensity / total_intensity, constraints, fragment_error_weight,
            pinned.get(key))
    _add_joint_differences(model, precursor.elements, differences, is_explained_of_peaks, fragment_count_of_peaks)
    solutions = _enumerate_joint_precursors(model, precursor, n_solutions, time_limit)
    candidates = [score_candidate(composition, mz, adduct, constraints, ms1, peaks, pinned, differences, weights)
                  for composition in solutions]
    return sorted(candidates, key=_candidate_order)
