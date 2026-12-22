"""
Fragments explained by building blocks (ms2/building_blocks.py) and characteristic fragments (ms2/characteristic.py).

Expected m/z values are calculated from formulas (textbook fragments of glycero(phospho)lipids and archaeal lipids),
the library test runs on a sample of the spectral library and is skipped without it:
    set LIPIDCALCULATOR_TEST_DB=path/to/library.sqlite
    pytest tests/test_characteristic_fragments.py
"""
import os

import pandas as pd
import pytest

from LipidCalculator import Adduct, Composition, Lipid
from LipidCalculator.ms2.building_blocks import candidate_fragments, decompose, explain
from LipidCalculator.ms2.characteristic import characteristic_fragments, lipid_class, normalized_name, \
    analyse_spectrum, class_rules
from LipidCalculator.ms2.library_spectra import LibrarySpectrum, iter_spectra

DB_ENV_VARIABLE: str = 'LIPIDCALCULATOR_TEST_DB'


def _ion_mz(formula: str) -> float:
    return Composition(formula).mz


def _find(candidates, mz: float, tol: float = 1e-4):
    return [c for c in candidates if abs(c.mz - mz) < tol]


def _loss_mz(lipid: Lipid, adduct: str, neutral: str) -> float:
    return Adduct(adduct).mz(lipid) - Composition(neutral).mass


def test_units():
    labels = [u.label for u in decompose(Lipid.parse('PE 16:0_18:1').mol()).units]
    assert sorted(labels) == sorted(['PE:C2H6N', 'PE:HO2P', 'backbone', 'acyl', 'acyl'])
    labels = [u.label for u in decompose(Lipid.parse('PE-AEG 16:0/18:1').mol()).units]
    assert sorted(labels) == sorted(['PE:C2H6N', 'PE:HO2P', 'backbone', 'alkyl', 'acyl'])
    # GDGT: the ethers of the macrocycle are linkages, the rings of the chains are not
    labels = [u.label for u in decompose(Lipid.parse('2Gly-GDGT-2').mol()).units]
    assert labels.count('alkyl') == 2 and labels.count('backbone') == 2


def test_pe_head_loss():
    pe = Lipid.parse('PE 16:0_18:1')
    candidates = candidate_fragments(pe, '[M+H]+')
    found = _find(candidates, _loss_mz(pe, '[M+H]+', 'C2H8NO4P'))  # loss of phosphoethanolamine (141)
    assert found and found[0].complexity == 1 and 'PE head' in found[0].rule


def test_pc_head_ion():
    pc = Lipid.parse('PC 16:0_18:1')
    found = _find(candidate_fragments(pc, '[M+H]+'), _ion_mz('C5H15NO4P+'))  # phosphocholine ion, m/z 184.0733
    assert found and found[0].complexity == 1 and found[0].rule == 'ion of PC head (+O+H)'
    # sodiated PC loses trimethylamine (59)
    found = _find(candidate_fragments(pc, '[M+Na]+'), _loss_mz(pc, '[M+Na]+', 'C3H9N'))
    assert found and found[0].complexity == 1


def test_acyl_losses():
    pe = Lipid.parse('PE 16:0_18:1')
    candidates = candidate_fragments(pe, '[M+H]+')
    for acid in ('C16H32O2', 'C18H34O2'):  # loss of the fatty acids
        found = _find(candidates, _loss_mz(pe, '[M+H]+', acid))
        assert found and found[0].rule == '[M+H]+ - acyl chain as fatty acid'


def test_glycosyl_gdgt():
    lipid = Lipid.parse('2Gly-GDGT-0')
    core = Lipid.parse('GDGT-0')
    candidates = candidate_fragments(lipid, '[M+NH4]+')
    # loss of NH3 and the dihexose (as anhydro sugars): protonated GDGT-0 core, m/z 1302.3
    found = _find(candidates, Adduct('[M+H]+').mz(core))
    assert found and 'NH3' in found[0].rule and '2G head' in found[0].rule


def test_archaeol_chain_loss():
    lipid = Lipid.parse('PG-AR')
    candidates = candidate_fragments(lipid, '[M+H]+')
    found = _find(candidates, _loss_mz(lipid, '[M+H]+', 'C20H40'))  # loss of phytene
    assert found and found[0].rule == '[M+H]+ - alkyl chain as alkene'


def test_subformulas():
    """Every fragment ion consists of atoms of the precursor ion"""
    for name, adduct in [('PE 16:0_18:1', '[M+H]+'), ('2Gly-GDGT-0', '[M+NH4]+'), ('PC 16:0_18:1', '[M+Na]+')]:
        lipid = Lipid.parse(name)
        precursor = Adduct(adduct).ion_composition(lipid.composition).atoms
        for c in candidate_fragments(lipid, adduct):
            ion = Composition(c.ion_formula).atoms
            assert all(precursor.get(el, 0) >= n for el, n in ion.items()), (name, c.ion_formula)


def test_explain():
    pc = Lipid.parse('PC 16:0_18:1')
    candidates = candidate_fragments(pc, '[M+H]+')
    peaks = [(184.0735, 1000.), (500.123, 50.)]
    explained = explain(candidates, peaks)
    assert explained[0].candidate.ion_formula == 'C5H15NO4P+' and explained[0].relative_intensity == 1.
    assert explained[1].candidate is None


def test_normalized_name():
    assert normalized_name('PC(16:0/18:1(9Z))') == 'PC 16:0/18:1'
    assert normalized_name('LysoPC(0:0/18:0)') == 'LPC 18:0'
    assert normalized_name('Ceramide (d18:1/16:0)') == 'Cer 18:1;O2/16:0'
    assert normalized_name('DG(16:0/0:0/16:0) (d5)') is None


def test_lipid_class():
    assert lipid_class(Lipid.parse('PE 16:0_18:1')) == 'PE-DAG'
    assert lipid_class(Lipid.parse('2Gly-GDGT-2')) == '2G-GDGT'
    assert lipid_class(Lipid.parse('PG-AR')) == 'PG-AR'


def _spectrum(fid: int, name: str, adduct: str, peaks: list[tuple[float, float]]) -> LibrarySpectrum:
    return LibrarySpectrum(fid, name, adduct, None, 'MSMS-Public', True, peaks, [None] * len(peaks))


def test_rules_from_spectra():
    """Rules generalise over species: the PC head ion is found in spectra of different PCs"""
    spectra = []
    for fid, name in enumerate(['PC 16:0_18:1', 'PC 18:0_18:1', 'PC 16:0_16:0']):
        precursor = Adduct('[M+H]+').mz(Lipid.parse(name))
        spectra.append(_spectrum(fid, name, '[M+H]+', [(184.0733, 1000.), (precursor, 300.)]))
    rows = []
    for s in spectra:
        status, r = analyse_spectrum(s)
        assert status == 'ok'
        rows += r
    rules = class_rules(pd.DataFrame(rows))
    head = rules[rules.rule == 'ion of PC head (+O+H)'].iloc[0]
    assert head.frequency == 1 and head.characteristic and head.characteristic_measured and head.fixed_ion
    # applied to another species
    stored = {'PC-DAG': {'[M+H]+': [dict(rule=head.rule, frequency=1., median_relative_intensity=1.,
                                         evidence='measured')]}}
    df = characteristic_fragments('PC 18:1_18:1', '[M+H]+', rules=stored)
    assert len(df) == 1 and abs(df.mz[0] - 184.0733) < 1e-3


def test_fallback_without_rules():
    df = characteristic_fragments('PE 16:0_18:1', '[M+H]+', rules={})
    assert (df.evidence == 'rule only').all() and len(df) > 0


def test_library_sample():
    path = os.environ.get(DB_ENV_VARIABLE)
    if not path or not os.path.exists(path):
        pytest.skip(f'set {DB_ENV_VARIABLE} to the path of the lipid library database')
    rows = []
    for spectrum in iter_spectra(path, sample=3000, seed=1):
        if spectrum.source != 'ArchLips' and not spectrum.source.startswith('MP1'):
            continue
        rows += analyse_spectrum(spectrum)[1]
    peaks = pd.DataFrame(rows)
    assert not peaks.empty
    # most intensity of the intense peaks of the in silico spectra is explained by simple fragmentation
    explained = (peaks.relative_intensity * peaks.explained).sum() / peaks.relative_intensity.sum()
    assert explained > .8, explained


def test_annotate_peaks():
    from LipidCalculator.ms2.characteristic import annotate_peaks
    precursor = Adduct('[M+H]+').mz(Lipid.parse('PC 16:0_18:1'))
    df = annotate_peaks('PC 16:0_18:1', '[M+H]+', [(184.0733, 1000.), (precursor, 300.), (500.1, 50.)])
    head = df[df.mz.round(4) == 184.0733].iloc[0]
    assert head.ion_formula == 'C5H15NO4P+' and head.relative_intensity == 1.
    assert df[df.mz == 500.1].ion_formula.isna().all()
    assert abs(df.attrs['explained_intensity'] - 1300 / 1350) < 1e-9
    # below the minimum relative intensity
    assert len(annotate_peaks('PC 16:0_18:1', '[M+H]+', [(184.0733, 1000.), (500.1, 50.)],
                              min_rel_intensity=.1)) == 1


def test_hydrocarbon_ions_filter():
    from LipidCalculator.ms2.building_blocks import HYDROCARBON_RULE_PREFIX
    rules = {'PG-AR': {'[M+H]+': [
        dict(rule='ion of PG head (+O+H)', frequency=1., median_relative_intensity=1., evidence='in silico'),
        dict(rule=f'{HYDROCARBON_RULE_PREFIX} C6H13+ of alkyl chain (C-C cleavage)', frequency=.9,
             median_relative_intensity=.5, evidence='in silico')]}}
    with_hc = characteristic_fragments('PG-AR', '[M+H]+', rules=rules)
    without = characteristic_fragments('PG-AR', '[M+H]+', rules=rules, hydrocarbon_ions=False)
    assert with_hc.rule.str.startswith(HYDROCARBON_RULE_PREFIX).any()
    assert not without.rule.str.startswith(HYDROCARBON_RULE_PREFIX).any() and len(without) == 1


def test_parse_peak_list():
    from LipidCalculator.gui.ms2 import parse_peak_list
    text = 'm/z\tintensity\n184.0733\t1000\n760.58, 300\n500.1;50\n  123.4  \n\n'
    assert parse_peak_list(text) == [(184.0733, 1000.), (760.58, 300.), (500.1, 50.), (123.4, 100.)]
