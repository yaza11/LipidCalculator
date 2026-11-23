# Removed from LipidCalculator/isotopes/formula_from_isotope_pattern.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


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
