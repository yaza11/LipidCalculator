"""Rules of formulas and expressions (chemistry/composition.py), adduct notation and Lipid (structures/lipid.py)"""
import pytest

from LipidCalculator import Adduct, CompoundDict, ion_table
from LipidCalculator.chemistry.composition import NEG_SIGN, parse_equation
from LipidCalculator.structures.lipid import Lipid


@pytest.mark.parametrize('expr, expected', [
    ('C6H12O6', {'C': 6, 'H': 12, 'O': 6}),
    ('C6H12O6 - H2O', {'C': 6, 'H': 10, 'O': 5}),
    ('- H2O + H', {'H': -1, 'O': -1}),
    ('-H2O', {'H': -2, 'O': -1}),
    ('2 H2O', {'H': 4, 'O': 2}),
    ('(H2O)2 - H', {'H': 3, 'O': 2}),
    ('0.5 C2H4', {'C': 1, 'H': 2}),
    ('C6H12O6 + Na+', {'C': 6, 'H': 12, 'O': 6, 'Na': 1, '+': 1}),
    ('C6H12O6 - H+', {'C': 6, 'H': 11, 'O': 6, '-': 1}),
    ('H2O++', {'H': 2, 'O': 1, '+': 2}),
    ('H2O-2', {'H': 2, 'O': 1, '-': 2}),
    ('C[13]C2', {'C[13]': 1, 'C': 2}),
    ('Mg(OH)2', {'Mg': 1, 'O': 2, 'H': 2}),
    ('', {}),
])
def test_expressions(expr, expected):
    assert CompoundDict(expr) == CompoundDict(expected)
    assert parse_equation(expr) == CompoundDict(expected)


@pytest.mark.parametrize('expr', [
    'C6H12O6-H2O',  # - without spaces is a charge
    '2H2O',  # multiplier needs a space
    'C6H12O6  - H2O',  # exactly one space around separators
    'C6H12O6 -H2O',
    'C6 H12',  # no spaces in formulas
    'H2O +',  # empty part
    f'C6{NEG_SIGN}O2',  # heavy minus sign is not part of the notation
    'Xx2',  # unknown element
    '{PC 34:1',  # unmatched brace
])
def test_invalid_expressions(expr):
    with pytest.raises(ValueError):
        CompoundDict(expr)


@pytest.mark.parametrize('composition', [
    {'C': 6, 'O': -2}, {'H': -1, '+': 1}, {'Na': 1, 'H': -2, 'O': -1, '+': 1}, {'+': 1}, {'-': 2},
    {'C': 2, 'H': -2, '-': 1}, {'C': 6, 'H': 12, 'O': 6},
])
def test_formula_round_trip(composition):
    cd = CompoundDict(composition)
    assert CompoundDict(cd.formula) == cd


def test_legacy_neg_sign():
    assert CompoundDict.from_diff(f'C6{NEG_SIGN}O2') == CompoundDict('C6 - O2')


def test_named_parts():
    assert CompoundDict('{PC 34:1}').formula == 'C42H82NO8P'
    assert CompoundDict('{PG 34:1} - {DAG 34:1}') == CompoundDict('C3H7O5P')
    assert CompoundDict('2 {Archaeol}') == CompoundDict('(C43H88O3)2')


@pytest.mark.parametrize('adduct, multiplicity, charge, mz', [
    ('[M+H]+', 1, 1, 501.007276),
    ('[M-H]-', 1, -1, 498.992724),
    ('[M+2H]2+', 1, 2, 251.007276),
    ('[M+H+H]2+', 1, 2, 251.007276),
    ('[M-H2O+H]+', 1, 1, 482.996712),
    ('[2M+Na]+', 2, 1, 1022.989221),
    ('[M]+', 1, 1, 499.999451),
    ('[M-e]+', 1, 1, 499.999451),
    ('ION=[M+H]+', 1, 1, 501.007276),
    ('Na+', 1, 1, 522.989221),
])
def test_adducts(adduct, multiplicity, charge, mz):
    a = Adduct(adduct)
    assert (a.multiplicity, a.charge) == (multiplicity, charge)
    assert abs(a.mass_to_mz(500) - mz) < 1e-5


def test_adduct_repr():
    assert repr(Adduct('[M]+')) == '[M]+'
    assert repr(Adduct('[M+Na-H2O]+')) == '[M+Na-H2O]+'


@pytest.mark.parametrize('name, formula, standard', [
    ('PC 16:0_18:1', 'C42H82NO8P', 'PC 16:0_18:1'),
    ('PE DAG C16:0 C18:1', 'C39H76NO8P', 'PE 16:0_18:1'),
    ('PE DAG 16:0 18:1', 'C39H76NO8P', 'PE 16:0_18:1'),
    ('PE DAG C34:2', 'C39H74NO8P', 'PE 34:2'),
    ('2G GDGT0', 'C98H192O16', '2Gly-GDGT-0'),
    ('PG OH-AR', 'C46H95O9P', 'PG-Archaeol(20:0(OH)_20:0)'),
    ('Crenarchaeol', 'C86H162O6', 'GDGT-Cren'),
    ('Archaeol', 'C43H88O3', 'Archaeol(20:0_20:0)'),
])
def test_lipid(name, formula, standard):
    lipid = Lipid.parse(name)
    assert lipid.formula == formula
    assert lipid.name == standard
    # the names in all conventions describe the same molecule (the building blocks may differ, e.g. GDGT0 or the
    # ArchLips core GDGT-0)
    for convention, other in lipid.names.items():
        if convention != 'standard':
            assert Lipid.parse(other, convention).formula == formula, (convention, other)


def test_lipid_construction():
    assert Lipid.parse(['PG', 'AR']) == Lipid.parse('PG AR') == Lipid(heads='PG', core='AR')
    assert Lipid(heads=['PE'], core='DAG', chains=['16:0', '18:1']) == Lipid.parse('PE DAG C16:0 C18:1')


def test_lipid_ions():
    lipid = Lipid.parse('PC 34:1')
    assert abs(lipid.mz('[M+H]+') - 760.585082) < 1e-5
    assert lipid.ion('[M+Na]+').formula == 'C42H82NNaO8P+'
    table = lipid.ions(['[M+H]+', '[M+Na]+'])
    assert list(table.adduct) == ['[M+H]+', '[M+Na]+']
    assert abs(Adduct('[M+H]+').mz(lipid) - lipid.mz('[M+H]+')) < 1e-9


def test_ion_table():
    table = ion_table({'glucose': 'C6H12O6', 'PC': Lipid.parse('PC 34:1')}, ['[M+H]+', '[M-H]-'])
    assert len(table) == 4
    # ions that cannot be formed are skipped
    assert ion_table('H2', ['[M-H2O+H]+']).empty


def test_canonical_pieces():
    from LipidCalculator.structures.lipid import NotSupported
    # head group aliases and cores that are a head group on another core
    assert Lipid.parse('MMPE DAG C34:1') == Lipid.parse('PME DAG C34:1')
    assert Lipid.parse('AC AR') == Lipid.parse('Ac AR')
    assert Lipid(core='DGTS', chains=('C34:1',)) == Lipid.parse('DGTS 34:1')
    # head groups with chains need a chain
    with pytest.raises(NotSupported):
        Lipid.parse('AHex AR')
    assert Lipid.parse('TG 52:3').formula == 'C55H100O6'


@pytest.mark.parametrize('name, standard', [
    # LIPID MAPS (LMSD) class names, other spellings are parsed
    ('PEtOH 34:1', 'PEth 34:1'),
    ('PEt 34:1', 'PEth 34:1'),
    ('PI-Cer 18:0;O3/26:0', 'IPC 18:0;O3/26:0'),
    ('GM3 18:1;O2/16:0', 'NeuAcHex2Cer 18:1;O2/16:0'),
    ('PE-NMe 34:1', 'PE-NMe 34:1'),
    # other dialects through Goslin
    ('PC(16:0/18:1(9Z))', 'PC 16:0_18:1'),
    ('Cer(d18:1/16:0)', 'Cer 18:1;O2/16:0'),
    # crenarchaeol: parallel glycerols (Holzheimer et al. 2021), its antiparallel isomer
    ('GDGT-Cren', 'GDGT-Cren'),
    ("GDGT-Cren'", "GDGT-Cren'"),
])
def test_lipidmaps_names(name, standard):
    assert Lipid.parse(name).name == standard


def test_lipidmaps_bmp():
    assert Lipid.parse('LBPA 36:2') == Lipid.parse('BMP 36:2')
