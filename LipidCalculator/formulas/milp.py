import logging

import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix

from LipidCalculator import Adduct, Composition
from LipidCalculator.chemistry.valences import VALENCE_ELECTRONS, SENIOR_VALENCES
from LipidCalculator.formulas.constraints import dbe_rule
from LipidCalculator.formulas.element_bounds import ELEMENTS, get_common_element_bounds, \
    get_min_max_ratios_extended, encode_ratio_constraints
from LipidCalculator.formulas.enumeration import LinearRule

ATOMIC_MASSES: list[float] = [Composition(el).mass for el in ELEMENTS]

logger = logging.getLogger(__name__)


class MilpModel:
    """
    Small builder of a sparse mixed integer linear program for scipy.optimize.milp. Variables are referred to by their
    index (returned by add_variable), constraints are rows lower <= sum(coefficient * variable) <= upper.
    """

    def __init__(self):
        self.variable_lower, self.variable_upper, self.integrality, self.cost = [], [], [], []
        self.rows: list[dict[int, float]] = []  # variable index -> coefficient
        self.row_lower, self.row_upper = [], []

    def add_variable(self, lower: float, upper: float, integer: bool = True, cost: float = 0.) -> int:
        self.variable_lower.append(lower)
        self.variable_upper.append(upper)
        self.integrality.append(int(integer))
        self.cost.append(cost)
        return len(self.variable_lower) - 1

    def add_row(self, coefficients: dict[int, float], lower: float = -np.inf, upper: float = np.inf):
        self.rows.append(coefficients)
        self.row_lower.append(lower)
        self.row_upper.append(upper)

    def add_rule(self, rule: LinearRule, count_variables: dict[str, int]):
        """Linear rule on element counts (count_variables: element -> index of the variable of its count)"""
        coefficients, lower_limit, upper_limit = rule
        self.add_row({count_variables[el]: coefficient for el, coefficient in coefficients.items()
                      if el in count_variables},
                     -np.inf if lower_limit is None else lower_limit, np.inf if upper_limit is None else upper_limit)

    def fix(self, variable: int, value: float):
        self.variable_lower[variable] = self.variable_upper[variable] = value

    def solve(self, time_limit: float = None):
        values, row_idcs, column_idcs = [], [], []
        for row_idx, coefficients in enumerate(self.rows):
            for variable, coefficient in coefficients.items():
                if coefficient:
                    row_idcs.append(row_idx)
                    column_idcs.append(variable)
                    values.append(coefficient)
        matrix = csc_matrix((values, (row_idcs, column_idcs)), shape=(len(self.rows), len(self.variable_lower)))
        options = dict(disp=False)
        if time_limit is not None:
            options['time_limit'] = time_limit
        problem = dict(c=np.array(self.cost), integrality=np.array(self.integrality),
                       bounds=Bounds(np.array(self.variable_lower, dtype=float),
                                     np.array(self.variable_upper, dtype=float)),
                       constraints=LinearConstraint(matrix, np.array(self.row_lower, dtype=float),
                                                    np.array(self.row_upper, dtype=float)))
        result = milp(options=dict(options), **problem)  # a copy: milp pops 'disp'
        if result.status == 4:
            # HiGHS presolve occasionally fails on these badly scaled problems (depends on the exact tolerance value),
            # solving without presolve is more robust
            logger.debug(f'milp failed ({result.message}), retrying without presolve')
            result = milp(options=options | dict(presolve=False), **problem)
        return result


def add_mass_error_rows(model: MilpModel, count_variables: list[int], masses: list[float], error: int,
                        target_mass: float, tolerance: float):
    """|sum(mass * count) - target_mass| <= tolerance * error (two rows scaled by the tolerance, abs is not linear)"""
    scaled_mass_row = {variable: mass / tolerance for variable, mass in zip(count_variables, masses)}
    model.add_row(scaled_mass_row | {error: -1.}, upper=target_mass / tolerance)
    model.add_row({variable: -coefficient for variable, coefficient in scaled_mass_row.items()} | {error: -1.},
                  upper=-target_mass / tolerance)


def add_precursor_rules(model: MilpModel, elements: list[str] | None, count_variables: list[int], upper: list[int],
                        lewis: bool, senior: bool, exclusive: list[int] | None):
    """
    Lewis and Senior rules of a neutral molecule and at most one of the exclusive elements (positions in elements,
    None: no such rule). count_variables / upper: variables and upper bounds of the counts in the order of elements.
    The auxiliary variables (halves of the parity sums, binaries of the exclusive elements) are added first.
    """
    if lewis or senior:
        assert elements is not None
    # the auxiliary variables are half the sum of valences, so a lower bound from the element lower bounds would have
    # to be halved, 0 is always valid
    if lewis:
        half_valence_electrons = model.add_variable(0, sum(
            [VALENCE_ELECTRONS[el] * high for el, high in zip(elements, upper)]))
    if senior:
        half_valence_sum = model.add_variable(0, sum([SENIOR_VALENCES[el] * high for el, high in zip(elements, upper)]))
    may_be_present = [model.add_variable(0, 1) for _ in exclusive] if exclusive is not None else []
    if lewis:
        # sum of valence electrons even: sum = 2 * half_valence_electrons
        model.add_row({count: VALENCE_ELECTRONS[el] for el, count in zip(elements, count_variables)}
                      | {half_valence_electrons: -2}, 0, 0)
    if senior:
        # sum of valences even, at least twice the highest valence, n atoms need n - 1 bonds
        # (V >= 2 * (n - 1) <==> sum (v_i - 2) x_i >= -2)
        model.add_row({count: SENIOR_VALENCES[el] for el, count in zip(elements, count_variables)}
                      | {half_valence_sum: -2}, 0, 0)
        model.add_row({count: SENIOR_VALENCES[el] for el, count in zip(elements, count_variables)},
                      lower=2 * max([SENIOR_VALENCES[el] for el in elements]))
        model.add_row({count: SENIOR_VALENCES[el] - 2 for el, count in zip(elements, count_variables)}, lower=-2)
    if exclusive is not None:
        # binary per element: the element may be present (count <= upper * binary), at most one of them
        for idx, present in zip(exclusive, may_be_present):
            model.add_row({count_variables[idx]: 1, present: -upper[idx]}, upper=0)
        model.add_row({present: 1 for present in may_be_present}, upper=1)


def add_exclusion_cut(model: MilpModel, count_variables: list[int], lower: list[int], upper: list[int],
                      found: list[int], indicators: list[int] = None):
    """
    Exclude an earlier solution (found counts): at least one count differs. indicators: binaries (is_higher, is_lower)
    per count, added if not given.
    """
    if indicators is None:
        indicators = [model.add_variable(0, 1) for _ in range(2 * len(count_variables))]
    for idx, (count, low, high, found_count) in enumerate(zip(count_variables, lower, upper, found)):
        is_higher, is_lower = indicators[2 * idx], indicators[2 * idx + 1]
        # is_higher = 1 -> count >= found + 1, is_lower = 1 -> count <= found - 1
        model.add_row({count: 1, is_higher: -(found_count + 1 - low)}, lower=low)
        model.add_row({count: 1, is_lower: high - found_count + 1}, upper=high)
    model.add_row({indicator: 1 for indicator in indicators}, lower=1)


def solve_formula_milp(
        target_mass: float,
        element_masses: list[float],
        element_bounds_lower: list[int],
        element_bounds_upper: list[int],
        mass_tolerance_ppm=None,
        mass_tolerance_Da=None,
        min_ratios: dict[tuple[int, int], float] = None,
        max_ratios: dict[tuple[int, int], float] = None,
        other_solutions: list[list[int]] = None,
        add_multi_el_constraint_for: list[int] = None,
        elements: list[str] = None,
        dbe_range: tuple[float, float] = None,
        check_lewis: bool = True,
        check_senior: bool = True,
):
    if other_solutions is None:
        other_solutions = []
    if min_ratios is None:
        min_ratios = {}
    if max_ratios is None:
        max_ratios = {}
    if mass_tolerance_Da is None and mass_tolerance_ppm is None:
        mass_tolerance = float('inf')
    elif mass_tolerance_Da is not None and mass_tolerance_ppm is not None:
        # take stricter one
        mass_tolerance = min(mass_tolerance_Da, mass_tolerance_ppm * 1e-6 * target_mass)
    elif mass_tolerance_Da is not None:
        mass_tolerance = mass_tolerance_Da
    elif mass_tolerance_ppm is not None:
        mass_tolerance = mass_tolerance_ppm * 1e-6 * target_mass
    else:
        raise RuntimeError('internal error')

    n_elements: int = len(element_masses)
    if any([len(sol) != n_elements for sol in other_solutions]):
        raise ValueError('previous solutions must have the same number of elements')

    # variables: t (distance between formula mass and target mass relative to the tolerance, minimised), element
    # counts, binaries of the exclusion of earlier solutions, then the auxiliaries of add_precursor_rules
    model = MilpModel()
    t = model.add_variable(0., 1, integer=False, cost=1)
    counts = [model.add_variable(low, high) for low, high in zip(element_bounds_lower, element_bounds_upper)]
    exclusion_indicators = [[model.add_variable(0, 1) for _ in range(2 * n_elements)] for _ in other_solutions]

    add_mass_error_rows(model, counts, element_masses, t, target_mass, mass_tolerance)
    if dbe_range is not None:
        assert elements is not None
        model.add_rule(dbe_rule(elements, *dbe_range), dict(zip(elements, counts)))
    add_precursor_rules(model, elements, counts, element_bounds_upper, check_lewis, check_senior,
                        add_multi_el_constraint_for)
    # ratios: min el_nom/el_denom = r ==> 0 <= num_el_nom - num_el_denom * r (max: <= 0)
    for (idx_el_nom, idx_el_denom), min_ratio in min_ratios.items():
        model.add_row({counts[idx_el_nom]: 1, counts[idx_el_denom]: -min_ratio}, lower=0)
    for (idx_el_nom, idx_el_denom), max_ratio in max_ratios.items():
        model.add_row({counts[idx_el_nom]: 1, counts[idx_el_denom]: -max_ratio}, upper=0)
    for sol, indicators in zip(other_solutions, exclusion_indicators):
        add_exclusion_cut(model, counts, element_bounds_lower, element_bounds_upper, sol, indicators)
    return model.solve()


def milp_result_to_composition(coeffs: np.ndarray[float], element_names: list[str]):
    return Composition({el: round(coeff) for el, coeff in zip(element_names, coeffs)})


def top_k_formulas(
        target_mass: float,
        element_masses: list[float],
        element_bounds_lower: list[int],
        element_bounds_upper: list[int],
        mass_tolerance_ppm: float = None,
        mass_tolerance_Da: float = None,
        min_ratios: dict[tuple[int, int], float] = None,
        max_ratios: dict[tuple[int, int], float] = None,
        add_multi_el_constraint_for: list[int] = None,
        elements: list[str] = None,
        dbe_range: tuple[float, float] = None,
        k: int = 3,
        **kwargs
):
    sols: list[list[int]] = []
    reses = []
    for sol_idx in range(k):
        res = solve_formula_milp(
            target_mass,
            element_masses,
            element_bounds_lower,
            element_bounds_upper,
            mass_tolerance_ppm=mass_tolerance_ppm,
            mass_tolerance_Da=mass_tolerance_Da,
            min_ratios=min_ratios,
            max_ratios=max_ratios,
            add_multi_el_constraint_for=add_multi_el_constraint_for,
            elements=elements,
            dbe_range=dbe_range,
            other_solutions=sols,
            **kwargs
        )

        if (res.status == 2) or (not res.success):
            logger.info(f"Could only find {len(sols)} formulas: {res.message}")
            return sols, reses
        elif res.status != 0:
            logger.warning(f"There is a problem with milp after {len(sols)} solutions: {res.message}")
            return sols, reses
        sols.append([round(v) for v in res.x[1:len(element_masses) + 1]])
        reses.append(res)
    return sols, reses


# SIMPLIFY: gui/formula.py could use precursor_fragments.find_precursor_candidates instead (and the legacy bounds
#   get_common_element_bounds / get_min_max_ratios_extended in element_bounds.py could go), but the results differ:
#   the enumeration requires a whole-number DBE (also without Lewis, e.g. C10H15O is lost), sorts strictly by m/z
#   error, needs an adduct (the GUI also takes neutral masses) and uses other default ratios; keep formula_table until
#   the GUI is allowed to change its candidates
def formula_table(
        target_mass: float,
        mass_tolerance_ppm: float = None,
        mass_tolerance_Da: float = None,
        elements: list[str] = None,
        n_formulas_max=10,
        dbe_range: tuple[float, float] = (0, 36),
        exclusive_elements: str | list[str] = 'NPS',
        **kwargs
):
    """exclusive_elements: at most one of those elements may be present in a formula"""
    if elements is None:
        elements = ELEMENTS.copy()
    atomic_masses = [Composition(el).mass for el in elements]

    lower, upper = get_common_element_bounds(target_mass, elements)
    min_ratios, max_ratios = get_min_max_ratios_extended()
    # only keep ratios for which both elements are in the element list
    min_ratios = {k: v for k, v in min_ratios.items() if set(k) <= set(elements)}
    max_ratios = {k: v for k, v in max_ratios.items() if set(k) <= set(elements)}
    min_ratios, max_ratios = encode_ratio_constraints(min_ratios, max_ratios, elements)

    sols, res = top_k_formulas(
        target_mass,
        atomic_masses,
        lower,
        upper,
        min_ratios=min_ratios,
        max_ratios=max_ratios,
        mass_tolerance_Da=mass_tolerance_Da,
        mass_tolerance_ppm=mass_tolerance_ppm,
        k=n_formulas_max,
        add_multi_el_constraint_for=[elements.index(el) for el in exclusive_elements if el in elements] or None,
        elements=elements,
        dbe_range=dbe_range,
        **kwargs
    )
    compounds = [milp_result_to_composition(sol, elements) for sol in sols]
    errs_ppm = [(composition.mass - target_mass) / composition.mass * 1e6 for composition in compounds]

    return pd.DataFrame(
        index=range(len(compounds)),
        data=dict(
            formula=[c.formula for c in compounds],
            DBE=[c.DBE for c in compounds],
            Lewis=[c.is_lewis for c in compounds],
            Senior=[c.is_senior for c in compounds],
            err_ppm=np.around(errs_ppm, 2)
        )
    )


if __name__ == '__main__':
    err_ppm = .05

    target_mass = Composition('C86H172O6').mass
    mz = Adduct('[M+H]+').mass_to_mz(target_mass)
    # target_mass = Composition('C6H12O6').mass
    # target_mass += err_ppm * target_mass / 1e6
    # target_mass = Adduct('[M+H]+').mz_to_mass(551.25)

    df = formula_table(
        target_mass,
        n_formulas_max=20,
        mass_tolerance_ppm=10,
        check_senior=False,
        check_lewis=False
    )

    composition = Composition('C85H166N7O')
