"""
Constraints on molecular formulas, shared by the formula search from the precursor m/z (MS1) and the assignment of
formulas to MS2 peaks (see precursor_fragments.py).

Compositions are dicts {element: count} of neutral atoms. Ions are described by the composition of their atoms and a
charge (the electrons are not part of the composition), e.g. [M+H]+ of C2H6O is ({'C': 2, 'H': 7, 'O': 1}, +1); as
Composition the charge is the '+' / '-' entry (Composition.atoms, .charge, .mass includes the electrons).
"""
from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np

from LipidCalculator.chemistry.valences import EL_TO_DBE, SENIOR_VALENCES, VALENCE_ELECTRONS
from LipidCalculator.formulas.element_bounds import Counts, tolerance_da, DEFAULT_ELEMENTS, \
    golden_rules_ratios, \
    golden_rules_element_maxima, max_counts_for_mass, encode_ratio_constraints
from LipidCalculator.formulas.enumeration import LinearRule, linear_rules_mask
from LipidCalculator.isotopes.score import DEFAULT_ALPHA_PPM, DEFAULT_BETA_PERCENT, DEFAULT_INTENSITY_OFFSET
from LipidCalculator.chemistry.isotope_data import isotope_mass


def dbe_rule(elements: list[str], low: float | None = None, high: float | None = None) -> LinearRule:
    """low <= DBE <= high as linear rule, DBE = 1 + sum(EL_TO_DBE[el] * n_el) (as Composition.DBE)"""
    return ({el: EL_TO_DBE[el] for el in elements},
            None if low is None else low - 1, None if high is None else high - 1)


def ratio_rules(numerator: str, denominator: str, low: float | None, high: float | None) -> list[LinearRule]:
    """low <= n_numerator / n_denominator <= high as linear rules (n_num >= low n_den, n_num <= high n_den), as in the
    MILP: without the denominator element, a maximum allows none of the numerator"""
    rules = []
    if low is not None:
        rules.append(({numerator: 1., denominator: -low}, 0., None))
    if high is not None:
        rules.append(({numerator: 1., denominator: -high}, None, 0.))
    return rules


@dataclass
class FormulaConstraints:
    """
    Constraints of the formula search (neutral precursor) and of the MS2 peak assignment (fragment ions).

    elements: element -> (min, max) count in the neutral precursor, max None: limited by the mass only
    ratios: (numerator, denominator) -> (min, max) of the ratio of element counts, None: no limit
    dbe_range: DBE of the neutral precursor, lewis / senior: rules of the neutral precursor
    exclusive_elements: at most one of these elements in a formula (e.g. 'NPS')
    ms1_tol_*, ms2_tol_*: m/z tolerances, the stricter of ppm and mDa is used
    ms1_resolution: resolution of the MS1 spectra for the theoretical isotope patterns (None: fine structure)
    fragment_min_dbe: lowest RDBE of fragment ions (even-electron cations have half-integer RDBE, e.g. -0.5 for H3O+)
    allow_radical_fragments: odd-electron fragment ions are allowed (default: even-electron ions only)
    isotope_alpha_ppm, isotope_beta_percent, isotope_intensity_offset: parameters of the isotope score (SIRIUS):
        mass accuracy (ppm) and intensity precision (%) at (full, minimal) intensity, offset added to the measured
        normalised intensities (defaults: SIRIUS values for oa-TOF data)
    ms1_carbon_bounds: limit the number of C atoms with I(M+1) / I(M+0) (hard constraint, only for reliable isotope
        ratios), carbon_bounds_error: relative error of the ratio for these bounds
    """
    elements: dict[str, tuple[int, int | None]] = field(default_factory=lambda: dict(DEFAULT_ELEMENTS))
    # the common ranges of the Seven Golden Rules: without them, large masses have many exotic formulas (e.g. O/C > 1)
    # with smaller m/z errors than the right one
    ratios: dict[tuple[str, str], tuple[float | None, float | None]] = field(
        default_factory=lambda: golden_rules_ratios(extended=False))
    dbe_range: tuple[float, float] = (0, 36)
    lewis: bool = True
    senior: bool = True
    exclusive_elements: str = ''
    ms1_tol_ppm: float | None = 5.
    ms1_tol_mda: float | None = None
    ms2_tol_ppm: float | None = 10.
    ms2_tol_mda: float | None = 5.
    ms1_resolution: int | None = 40_000
    fragment_min_dbe: float = -.5
    allow_radical_fragments: bool = False
    isotope_alpha_ppm: tuple[float, float] = DEFAULT_ALPHA_PPM
    isotope_beta_percent: tuple[float, float] = DEFAULT_BETA_PERCENT
    isotope_intensity_offset: float = DEFAULT_INTENSITY_OFFSET
    ms1_carbon_bounds: bool = False
    carbon_bounds_error: float = .3

    @property
    def element_list(self) -> list[str]:
        return list(self.elements)

    def ms1_tolerance(self, mz: float) -> float:
        return tolerance_da(mz, self.ms1_tol_ppm, self.ms1_tol_mda)

    def ms2_tolerance(self, mz: float) -> float:
        return tolerance_da(mz, self.ms2_tol_ppm, self.ms2_tol_mda)

    def bounds(self, mass: float) -> tuple[list[int], list[int]]:
        """Lower and upper element counts (in the order of element_list) of a neutral molecule of the mass"""
        _, max_counts_by_mass = max_counts_for_mass(mass, [isotope_mass(el) for el in self.elements])
        lower = [int(low) for low, _ in self.elements.values()]
        upper = [max_by_mass if high is None else min(int(high), max_by_mass)
                 for (_, high), max_by_mass in zip(self.elements.values(), max_counts_by_mass)]
        return lower, upper

    def encoded_ratios(self, elements: list[str] = None) -> tuple[dict[tuple[int, int], float],
    dict[tuple[int, int], float]]:
        """Ratio limits as {(index numerator, index denominator): limit} for milp.py (elements in the list)"""
        elements = self.element_list if elements is None else elements
        usable = {key: limits for key, limits in self.ratios.items() if set(key) <= set(elements)}
        return encode_ratio_constraints({key: low for key, (low, _) in usable.items() if low is not None},
                                        {key: high for key, (_, high) in usable.items() if high is not None},
                                        elements)

    def with_golden_rules_maxima(self, mass: float) -> Self:
        """Copy whose element maxima are limited to those of the Seven Golden Rules for the mass"""
        golden_maxima = golden_rules_element_maxima(mass)
        elements = {}
        for el, (low, high) in self.elements.items():
            if el in golden_maxima:
                high = golden_maxima[el] if high is None else min(high, golden_maxima[el])
            elements[el] = (low, high)
        return replace(self, elements=elements)

    def ratio_rules(self) -> list[LinearRule]:
        """The ratios as linear rules"""
        return [rule for (numerator, denominator), (low, high) in self.ratios.items()
                for rule in ratio_rules(numerator, denominator, low, high)]

    def linear_rules(self, elements: list[str]) -> list[LinearRule]:
        """DBE range and ratios of the neutral precursor as linear rules (for enumerate_counts)"""
        return [dbe_rule(elements, *self.dbe_range)] + self.ratio_rules()

    # SIMPLIFY: the DBE / Lewis / Senior rules exist in six places: Composition (DBE, is_lewis, is_senior), here,
    #   milp.py, precursor_fragments._Model, table/build_database.py (SQL) and table/build_list.py (own DBE table); keep
    #   these vectorized masks and one helper that writes the MILP rows
    def rule_masks(self, elements: list[str], counts: np.ndarray) -> dict[str, np.ndarray]:
        """
        Which compositions of neutral molecules (rows of counts, columns in the order of elements) fulfil the ratios,
        the DBE (whole number in dbe_range), Lewis and Senior rules and the exclusivity (all rules are evaluated,
        regardless of the switches lewis / senior). The rules are those of milp.py and Composition (DBE,
        is_lewis, is_senior), in a form for many compositions at once.
        """
        counts = np.atleast_2d(counts)
        n_compositions = counts.shape[0]
        counts_of_element = {el: counts[:, column] for column, el in enumerate(elements)}
        dbe = 1 + sum(EL_TO_DBE[el] * counts_of_element[el] for el in elements)
        valence_electrons = sum(VALENCE_ELECTRONS[el] * counts_of_element[el] for el in elements)
        valence_sum = sum(SENIOR_VALENCES[el] * counts_of_element[el] for el in elements)
        if elements:
            highest_valence = np.max(np.column_stack(
                [np.where(counts_of_element[el] > 0, SENIOR_VALENCES[el], 0) for el in elements]), axis=1)
        else:
            highest_valence = np.zeros(n_compositions, dtype=int)
        exclusive_elements = [el for el in self.exclusive_elements if el in counts_of_element]
        if exclusive_elements:
            n_exclusive_present = sum((counts_of_element[el] > 0).astype(int) for el in exclusive_elements)
            exclusive = n_exclusive_present <= 1
        else:
            exclusive = np.ones(n_compositions, dtype=bool)
        return dict(
            ratios=linear_rules_mask(self.ratio_rules(), elements, counts),
            dbe=linear_rules_mask([dbe_rule(elements, *self.dbe_range)], elements, counts) & np.isclose(
                dbe, np.round(dbe)),
            lewis=valence_electrons % 2 == 0,
            # even sum of valences, enough partners for the highest valence, n atoms need n - 1 bonds
            senior=(valence_sum % 2 == 0) & (valence_sum >= 2 * highest_valence) & (
                    sum((SENIOR_VALENCES[el] - 2) * counts_of_element[el] for el in elements) >= -2),
            exclusive=exclusive
        )

    def rules_mask(self, elements: list[str], counts: np.ndarray) -> np.ndarray:
        """rule_masks combined (Lewis and Senior only if switched on)"""
        masks = self.rule_masks(elements, counts)
        mask = masks['ratios'] & masks['dbe'] & masks['exclusive']
        if self.lewis:
            mask &= masks['lewis']
        if self.senior:
            mask &= masks['senior']
        return mask

    def check(self, composition: Counts) -> dict[str, bool]:
        """Which constraints a neutral composition fulfils (for displaying candidates)"""
        all_counts = {el: composition.get(el, 0) for el in set(composition) | set(self.elements)}
        only_allowed_elements = all(el in self.elements for el, count in all_counts.items() if count)
        counts_within_ranges = all(low <= all_counts[el] and (high is None or all_counts[el] <= high)
                                   for el, (low, high) in self.elements.items())
        within = only_allowed_elements and counts_within_ranges
        elements = list(all_counts)
        try:
            masks = self.rule_masks(elements, np.array([[all_counts[el] for el in elements]]))
        except KeyError:  # no rules for an element
            return dict(elements=within, ratios=False, exclusive=False, dbe=False, lewis=False, senior=False)
        return dict(elements=within, **{rule: bool(mask[0]) for rule, mask in masks.items()})

    @classmethod
    def golden_rules(cls, extended: bool = False, **kwargs) -> Self:
        """Ratios of the Seven Golden Rules, element maxima are added for a mass with with_golden_rules_maxima"""
        return cls(ratios=golden_rules_ratios(extended), **kwargs)


if __name__ == '__main__':
    f = FormulaConstraints()
