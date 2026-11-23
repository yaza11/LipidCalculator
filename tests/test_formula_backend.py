"""Tests of the formula backend: constraints, isotope score, MS1 carbon bounds, fragment assignment, joint MILP."""
import time

import numpy as np

from LipidCalculator import CompoundDict
from LipidCalculator.chemistry.composition import hill_formula as hill
from LipidCalculator.formulas.constraints import FormulaConstraints
from LipidCalculator.formulas.element_bounds import parse_composition
from LipidCalculator.formulas.precursor_fragments import (
    PeakDifference, assign_fragments, delta_formulas, find_precursor_candidates, fragment_formulas, ion_formula,
    ion_mz, ion_of, is_subformula, joint_search, rank_candidates
)
from LipidCalculator.isotopes.carbon_range import carbon_range_from_i1_i0, isotope_ratio_i1_i0
from LipidCalculator.isotopes.pattern import IsotopePattern
from LipidCalculator.isotopes.score import isotope_score, theoretical_pattern


def isotope_envelope(composition, charge=1):
    """Theoretical pattern of the ion with these atoms (TOF resolution)"""
    return theoretical_pattern({**composition, '+': charge})


PC_34_1 = {'C': 42, 'H': 82, 'N': 1, 'O': 8, 'P': 1}
GDGT_0 = {'C': 86, 'H': 172, 'O': 6}
# fragments of PC 34:1 [M+H]+: phosphocholine, loss of phosphocholine (DAG ion), choline, C5H12N+
PC_FRAGMENTS = ['C5H15NO4P+', 'C37H69O4+', 'C5H14NO+', 'C5H12N+']


def measured_ms1(composition, charge=1, n_peaks=4, noise=.0, shift_ppm=1.5, d13c=0., rng=None):
    """Simulated MS1 pattern (TOF resolution) with relative intensity noise and a mass shift"""
    rng = rng or np.random.default_rng(0)
    envelope = isotope_envelope(composition, charge)
    mzs, intensities = np.array(envelope.masses)[:n_peaks], np.array(envelope.intensities)[:n_peaks]
    if d13c:
        # 13C content changed: scale the M+k peaks by (1 + d13c / 1000) ** k (first order)
        intensities = intensities * (1 + d13c / 1000) ** np.arange(intensities.size)
    intensities = intensities * (1 + noise * rng.standard_normal(intensities.size)) * 1e5
    mzs = mzs * (1 + shift_ppm * 1e-6)
    return mzs, intensities


def pc_ms2():
    ion = ion_of(PC_34_1, '[M+H]+')
    peaks = [(ion_mz(parse_composition(f)[0], 1) + 1e-4, i) for f, i in zip(PC_FRAGMENTS, (1e5, 8e3, 3e3, 2e3))]
    peaks.append((ion_mz(ion, 1), 2e4))  # remaining precursor
    peaks.append((433.2001, 1.5e3))  # a peak without formula
    mzs, ints = zip(*peaks)
    return np.array(mzs), np.array(ints)


def test_formatting():
    assert ion_formula({'H': 15, 'C': 5, 'N': 1, 'O': 4, 'P': 1}, 1) == 'C5H15NO4P+'
    assert hill('C5H15NO4P+') == 'C5H15NO4P' and hill('C5H15NO4P+', with_charge=True) == 'C5H15NO4P+'
    assert parse_composition('C5H15NO4P+') == ({'C': 5, 'H': 15, 'N': 1, 'O': 4, 'P': 1}, 1)
    assert CompoundDict('C5H15NO4P+').is_lewis and not CompoundDict('C5H14NO4P+').is_lewis
    assert CompoundDict('C5H15NO4P+').DBE == -.5 and abs(CompoundDict('C5H15NO4P+').mz - 184.0733) < 1e-4
    fc = FormulaConstraints.golden_rules()
    assert fc.check(GDGT_0)['ratios'] and fc.check(PC_34_1)['senior']


def test_isotope_score_and_carbon_range():
    ion = ion_of(GDGT_0, '[M+H]+')
    env = isotope_envelope(ion, 1)
    assert abs(env.masses[0] - 1302.3227) < 1e-3 and .9 < env.intensities[1] < 1.0
    mzs, ints = measured_ms1(ion, noise=.03)
    # env_meas = IsotopePattern(mzs, ints, normalize=True)
    good = isotope_score(env, mzs, ints, .005)
    # same nominal mass, different composition: C85H170O6 + CH2 - ... use a formula with 6 C less and more O
    wrong = isotope_score(isotope_envelope({'C': 80, 'H': 165, 'O': 10}, 1), mzs, ints, .05)
    assert good.score > .5 and good.n_matched >= 3, good
    assert wrong.score < good.score
    assert abs(isotope_ratio_i1_i0(mzs, ints, mzs[0], .005) - ints[1] / ints[0]) < 1e-12
    low, high = carbon_range_from_i1_i0(ints[1] / ints[0])
    assert low <= 86 <= high, (low, high)
    # 13C depleted archaeal lipid (-60 permil): still within the carbon range
    mzs_d, ints_d = measured_ms1(ion, d13c=-60)
    low, high = carbon_range_from_i1_i0(ints_d[1] / ints_d[0])
    assert low <= 86 <= high, (low, high)


def test_precursor_candidates_gdgt():
    ion = ion_of(GDGT_0, '[M+H]+')
    mz = ion_mz(ion, 1) * (1 + 1e-6)
    fc = FormulaConstraints(ms1_tol_ppm=5)
    # by m/z alone, many formulas (e.g. C40H72NO44P) are closer at m/z 1302 than the right one
    comps = find_precursor_candidates(mz, '[M+H]+', fc, n_max=10)
    print('GDGT-0 by m/z only:', [hill(c) for c in comps[:5]])
    # the MS1 pattern limits the carbon number (I1 / I0, opt-in for reliable isotope ratios)
    fc = FormulaConstraints(ms1_tol_ppm=5, ms1_carbon_bounds=True, carbon_bounds_error=.1)
    ms1 = measured_ms1(ion, noise=.03)
    comps = find_precursor_candidates(mz, '[M+H]+', fc, n_max=10, ms1=ms1)
    print('GDGT-0 with carbon bounds:', [hill(c) for c in comps[:5]])
    assert GDGT_0 in comps, [hill(c) for c in comps]
    ranked = rank_candidates(mz, '[M+H]+', fc, ms1=ms1, n_candidates=10)
    print('GDGT-0 candidates:', [(c.formula, round(c.isotope.score, 3), round(c.error_ppm, 2)) for c in ranked[:5]])
    # formulas with about the same C and H (e.g. C87H168N4O2) have practically the same pattern: MS2 decides those
    assert GDGT_0 in [c.composition for c in ranked[:3]]
    true = next(c for c in ranked if c.composition == GDGT_0)
    assert all(c.isotope.score < true.isotope.score for c in ranked if abs(c.composition['C'] - 86) >= 3)


def test_fragment_assignment_pc():
    ion = ion_of(PC_34_1, '[M+H]+')
    fc = FormulaConstraints()
    mzs, ints = pc_ms2()
    peaks = list(zip(mzs, ints))
    assignments = assign_fragments(ion, peaks, fc)
    by_mz = {int(a.mz): a for a in assignments}
    print('PC fragments:', [(round(a.mz, 4), a.formula, a.alternatives[:3]) for a in assignments])
    assert by_mz[184].formula == 'C5H15NO4P+'
    assert by_mz[577].formula == 'C37H69O4+'
    assert by_mz[104].formula == 'C5H14NO+'
    assert all(a.composition is None or is_subformula(a.composition, ion) for a in assignments)
    # a pinned formula and a difference
    pinned = assign_fragments(ion, peaks, fc, pinned={mzs[1]: 'C37H69O4+'})
    assert next(a for a in pinned if int(a.mz) == 577).pinned
    with_difference = assign_fragments(ion, peaks, fc, differences=[
        PeakDifference(mzs[4], mzs[1], 'C5H14NO4P')])  # precursor - phosphocholine = DAG ion
    assert next(a for a in with_difference if int(a.mz) == 577).formula == 'C37H69O4+'
    # an inconsistent difference removes all alternatives of both peaks
    impossible = assign_fragments(ion, peaks, fc, differences=[PeakDifference(mzs[0], mzs[2], 'H2O')])
    assert next(a for a in impossible if int(a.mz) == 184).formula is None


def test_rank_and_joint_pc():
    ion = ion_of(PC_34_1, '[M+H]+')
    mz = ion_mz(ion, 1) + 5e-4
    fc = FormulaConstraints(ms1_tol_ppm=5)
    ms1 = measured_ms1(ion, noise=.03)
    ms2 = pc_ms2()
    ranked = rank_candidates(mz, '[M+H]+', fc, ms1=ms1, ms2=ms2, n_candidates=15)
    print('PC ranked:', [(c.formula, round(c.score, 3), round(c.ms2_explained, 3)) for c in ranked[:5]])
    assert ranked[0].composition == PC_34_1 and ranked[0].ms2_explained > .9
    t0 = time.perf_counter()
    joint = joint_search(mz, '[M+H]+', fc, ms2=ms2, ms1=ms1, n_solutions=3)
    print(f'joint ({time.perf_counter() - t0:.2f} s):', [(c.formula, round(c.score, 3)) for c in joint])
    assert joint and joint[0].composition == PC_34_1
    # fragments -> precursor: a pinned phosphocholine fragment requires N and P
    pinned = rank_candidates(mz, '[M+H]+', fc, ms2=ms2, n_candidates=15, pinned={ms2[0][0]: 'C5H15NO4P+'})
    assert pinned and all(c.composition.get('P', 0) >= 1 and c.composition.get('N', 0) >= 1 for c in pinned)


def test_sodium_adduct():
    ion = ion_of(PC_34_1, '[M+Na]+')
    assert ion['Na'] == 1
    mz = ion_mz(ion, 1)
    # loss of trimethylamine from [M+Na]+ keeps Na
    fragment = {**ion, 'C': ion['C'] - 3, 'H': ion['H'] - 9, 'N': 0}
    found = fragment_formulas(ion_mz({k: v for k, v in fragment.items() if v}, 1), ion, FormulaConstraints())
    assert any(c.get('Na') == 1 and c.get('N', 0) == 0 for c, _ in found), found[:3]
    comps = find_precursor_candidates(mz, '[M+Na]+', FormulaConstraints(ms1_tol_ppm=3), n_max=10)
    assert PC_34_1 in comps


def test_delta_formulas():
    water = delta_formulas(18.0106, .003)
    assert hill(water[0][0]) == 'H2O'
    phosphocholine = delta_formulas(183.0660, .003, within=ion_of(PC_34_1, '[M+H]+'))
    assert any(hill(c) == 'C5H14NO4P' for c, _ in phosphocholine)


def test_joint_timing_many_peaks():
    ion = ion_of(PC_34_1, '[M+H]+')
    mz = ion_mz(ion, 1)
    rng = np.random.default_rng(1)
    mzs, ints = pc_ms2()
    # 30 peaks: add random ones
    mzs = np.concatenate([mzs, rng.uniform(80, 700, 24)])
    ints = np.concatenate([ints, rng.uniform(5e2, 5e3, 24)])
    t0 = time.perf_counter()
    # joint search by enumeration of all precursors (the MILP joint_search is too slow for 30 peaks)
    ranked = rank_candidates(mz, '[M+H]+', FormulaConstraints(ms1_tol_ppm=5), ms1=measured_ms1(ion),
                             ms2=(mzs, ints), n_candidates=10)
    elapsed = time.perf_counter() - t0
    print(f'joint ranking with 30 peaks: {elapsed:.1f} s, top {[(c.formula, round(c.score, 3)) for c in ranked[:3]]}')
    # a third of the intensity is random peaks: C43H78N5O4P contains all real fragments as well and explains some
    # random peaks by chance, so it can be as good as the right formula
    assert PC_34_1 in [c.composition for c in ranked[:3]]
    assert elapsed < 10


if __name__ == '__main__':
    for name, func in list(globals().items()):
        if name.startswith('test_'):
            t0 = time.perf_counter()
            func()
            print(f'{name}: ok ({time.perf_counter() - t0:.2f} s)')
