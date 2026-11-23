"""
Exact enumeration of all element compositions of a mass within a tolerance (the alternative to the MILP of
from_mass_milp when all formulas are needed, e.g. for MS2 fragments or many precursor candidates).

The search is a tree search over the elements, heaviest first. The root is the empty composition, every level of the
tree adds one element: a node of level i holds counts of the first i elements and has one child for every count of the
next element. A count is only used if the target mass can still be reached with it, i.e.
- partial mass + smallest possible mass of the remaining elements <= target mass + tolerance and
- partial mass + largest possible mass of the remaining elements >= target mass - tolerance.
All nodes of a level are expanded at once (breadth first, numpy arrays). Every level stores for each of its nodes the
index of its parent node and the count of its element, the full compositions are collected for the hits only.

The last (lightest) element, usually H, only needs the counts that fill up the remaining mass. Linear rules on the
counts (DBE range, element ratios, see FormulaConstraints.linear_rules) therefore become bounds of the second last
element (usually C) for every node: e.g. n_H <= 3.1 n_C with n_H = (target - partial mass - 12 n_C) / 1.008 is a lower
bound of n_C. This removes most of the nodes of large masses. The other rules (Lewis, Senior, integer DBE, ...) are
applied to the result, see FormulaConstraints.rule_masks.
"""
import numpy as np

from LipidCalculator.formulae_generation.element_ranges import Composition
from LipidCalculator.isotopes.isotopes import isotope_mass

# (coefficients, lower limit, upper limit) of a rule
#   lower limit <= sum(coefficient[element] * count[element]) <= upper limit
# limit None: no limit, elements without coefficient: 0
LinearRule: type = tuple[dict[str, float], float | None, float | None]

# slack for rounding errors of floats
_EPS = 1e-9


def _expand_nodes(min_counts: np.ndarray, max_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Children of the nodes of a level: for every node i one child per count min_counts[i] <= count <= max_counts[i]
    (no child if min_counts[i] > max_counts[i]). Returns the index of the parent node and the count of every child.
    """
    n_children = np.maximum(max_counts - min_counts + 1, 0)
    parent_idcs = np.repeat(np.arange(min_counts.size), n_children)
    # index of the first child of every parent
    first_child_idcs = np.cumsum(n_children) - n_children
    position_among_siblings = np.arange(parent_idcs.size) - first_child_idcs[parent_idcs]
    return parent_idcs, min_counts[parent_idcs] + position_among_siblings


def _count_bounds_from_rules(
        rule_values_of_nodes: np.ndarray,
        mass_of_nodes: np.ndarray,
        rule_coefficients: np.ndarray,
        rule_lower_limits: np.ndarray,
        rule_upper_limits: np.ndarray,
        mass_second_last: float,
        mass_last: float,
        target_mass: float,
        tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lower and upper bound of the count of the second last element for every node of the level before it, from the
    linear rules.

    rule_values_of_nodes: (nodes x rules) sum(coefficient * count) of the elements of the node
    mass_of_nodes: partial mass of the nodes
    rule_coefficients: (rules x 2) coefficients of the second last and the last element

    With the count x of the second last element, the count of the last element follows from the mass:
        count_last = (target_mass - mass_of_node - x * mass_second_last) / mass_last + deviation,
        |deviation| <= tolerance / mass_last.
    Inserted into a rule, its value is linear in x:
        value = offset + slope * x + coefficient_last * deviation
        offset = rule value of the node + coefficient_last * (target_mass - mass_of_node) / mass_last
        slope = coefficient_second_last - coefficient_last * mass_second_last / mass_last
    and a rule can be fulfilled if offset + slope * x + max_deviation_term >= lower limit and
    offset + slope * x - max_deviation_term <= upper limit.
    """
    coefficient_second_last, coefficient_last = rule_coefficients[:, 0], rule_coefficients[:, 1]
    offsets = rule_values_of_nodes + coefficient_last * (target_mass - mass_of_nodes)[:, None] / mass_last
    slopes = coefficient_second_last - coefficient_last * mass_second_last / mass_last
    max_deviation_terms = np.abs(coefficient_last) * tolerance / mass_last
    # (nodes x rules) rule fulfilled if slope * x >= needed and slope * x <= allowed (infinite for no limit)
    needed = rule_lower_limits - max_deviation_terms - offsets
    allowed = rule_upper_limits + max_deviation_terms - offsets
    # dividing by a negative slope turns the inequalities around
    flat = np.abs(slopes) < _EPS
    safe_slopes = np.where(flat, 1., slopes)
    increasing = slopes > 0
    lower = np.where(increasing, needed / safe_slopes, allowed / safe_slopes)
    upper = np.where(increasing, allowed / safe_slopes, needed / safe_slopes)
    # rules that don't depend on x don't bound it, but nodes that violate them get an empty range
    lower[:, flat], upper[:, flat] = -np.inf, np.inf
    lower_bounds = lower.max(axis=1, initial=-np.inf)
    upper_bounds = upper.min(axis=1, initial=np.inf)
    violated = ((needed > _EPS) | (allowed < -_EPS))[:, flat].any(axis=1)
    upper_bounds[violated] = -np.inf
    return lower_bounds, upper_bounds


def enumerate_counts(
        atoms_mass: float,
        max_counts: Composition,
        tolerance: float,
        min_counts: Composition = None,
        linear_rules: list[LinearRule] = (),
        max_nodes: int = 20_000_000
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    All element counts with min_counts <= counts <= max_counts whose mass (monoisotopic masses of the atoms) is within
    tolerance of atoms_mass and that fulfil the linear rules, as (elements, counts (n x elements), mass errors in Da),
    smallest error first. Elements in the order of max_counts (those with a maximum or minimum above 0). Raises a
    ValueError if the tree gets larger than max_nodes (use the MILP for such element spaces).
    """
    min_counts = min_counts or {}
    elements = [el for el, n in max_counts.items() if n > 0 or min_counts.get(el, 0) > 0]
    element_masses = np.array([isotope_mass(el) for el in elements])
    # level of the tree -> index of its element in elements (heaviest first)
    element_idx_of_level = np.argsort(-element_masses, kind='stable')
    n_levels = len(elements)
    level_masses = element_masses[element_idx_of_level]
    level_min_counts = np.array([min_counts.get(elements[i], 0) for i in element_idx_of_level], dtype=int)
    level_max_counts = np.array([max_counts.get(elements[i], 0) for i in element_idx_of_level], dtype=int)
    # smallest and largest mass the elements of the levels after each level can add
    min_masses, max_masses = level_min_counts * level_masses, level_max_counts * level_masses
    min_mass_after_level = np.cumsum(min_masses[::-1])[::-1] - min_masses
    max_mass_after_level = np.cumsum(max_masses[::-1])[::-1] - max_masses
    lowest_mass, highest_mass = atoms_mass - tolerance, atoms_mass + tolerance

    # linear rules: coefficients as (rules x levels), limits as arrays with infinite for no limit
    rule_coefficients = np.array([[coefficients.get(elements[i], 0.) for i in element_idx_of_level]
                                  for coefficients, _, _ in linear_rules]).reshape(len(linear_rules), n_levels)
    rule_lower_limits = np.array([-np.inf if low is None else low for _, low, _ in linear_rules])
    rule_upper_limits = np.array([np.inf if high is None else high for _, _, high in linear_rules])
    second_last_level = n_levels - 2

    # the root: empty composition
    mass_of_nodes = np.zeros(1)
    # sum(coefficient * count) of every rule for every node, only needed up to the level before the second last
    rule_values_of_nodes = np.zeros((1, len(linear_rules)))
    # for every level: (index of the parent node, count of the element of the level) of all its nodes
    tree_levels: list[tuple[np.ndarray, np.ndarray]] = []
    for level in range(n_levels):
        mass_per_atom = level_masses[level]
        # counts with which the target mass can still be reached
        lowest_counts = np.maximum(level_min_counts[level], np.ceil(
            (lowest_mass - mass_of_nodes - max_mass_after_level[level]) / mass_per_atom - _EPS))
        highest_counts = np.minimum(level_max_counts[level], np.floor(
            (highest_mass - mass_of_nodes - min_mass_after_level[level]) / mass_per_atom + _EPS))
        if level == second_last_level:
            lower_from_rules, upper_from_rules = _count_bounds_from_rules(
                rule_values_of_nodes, mass_of_nodes, rule_coefficients[:, second_last_level:], rule_lower_limits,
                rule_upper_limits, level_masses[second_last_level], level_masses[-1], atoms_mass, tolerance)
            lowest_counts = np.maximum(lowest_counts, np.ceil(lower_from_rules - _EPS))
            highest_counts = np.minimum(highest_counts, np.floor(upper_from_rules + _EPS))
        # empty ranges as highest = lowest - 1 (avoids infinite values for the conversion to int)
        lowest_counts = lowest_counts.astype(int)
        highest_counts = np.maximum(highest_counts, lowest_counts - 1).astype(int)
        if (highest_counts - lowest_counts + 1).sum() > max_nodes:
            raise ValueError('too many element combinations, reduce the element counts')
        parent_idcs, counts_of_level = _expand_nodes(lowest_counts, highest_counts)
        mass_of_nodes = mass_of_nodes[parent_idcs] + counts_of_level * mass_per_atom
        if level < second_last_level:
            rule_values_of_nodes = (rule_values_of_nodes[parent_idcs]
                                    + counts_of_level[:, None] * rule_coefficients[:, level])
        tree_levels.append((parent_idcs, counts_of_level))

    # leaves within the tolerance (all of them apart from rounding), smallest error first
    mass_errors = mass_of_nodes - atoms_mass
    hit_idcs = np.flatnonzero(np.abs(mass_errors) <= tolerance)
    hit_idcs = hit_idcs[np.argsort(np.abs(mass_errors[hit_idcs]), kind='stable')]
    mass_errors = mass_errors[hit_idcs]
    # collect the counts by following the parents from the leaves back to the root
    counts = np.zeros((hit_idcs.size, len(elements)), dtype=int)
    node_idcs = hit_idcs
    for level in range(n_levels - 1, -1, -1):
        parent_idcs, counts_of_level = tree_levels[level]
        counts[:, element_idx_of_level[level]] = counts_of_level[node_idcs]
        node_idcs = parent_idcs[node_idcs]
    if linear_rules:
        # exact check: the bounds of the second last element allowed a non-integer count of the last element
        fulfilled = linear_rules_mask(linear_rules, elements, counts)
        counts, mass_errors = counts[fulfilled], mass_errors[fulfilled]
    return elements, counts, mass_errors


def linear_rules_mask(rules: list[LinearRule], elements: list[str], counts: np.ndarray) -> np.ndarray:
    """Which rows of counts (columns in the order of elements) fulfil all linear rules"""
    counts = np.atleast_2d(counts)
    fulfilled = np.ones(counts.shape[0], dtype=bool)
    for coefficients, lower_limit, upper_limit in rules:
        rule_values = counts @ np.array([coefficients.get(el, 0.) for el in elements], dtype=float)
        if lower_limit is not None:
            fulfilled &= rule_values >= lower_limit - _EPS
        if upper_limit is not None:
            fulfilled &= rule_values <= upper_limit + _EPS
    return fulfilled


def to_compositions(elements: list[str], counts: np.ndarray) -> list[Composition]:
    """Rows of counts as compositions without zero counts"""
    return [{el: int(n) for el, n in zip(elements, row) if n} for row in counts]
