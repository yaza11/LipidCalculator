"""
Attested combinations (structures/attestation.py): paths of reference lipids in the tree,
strict mode (only attested paths, also outside the rules) and relaxed modes (some steps from the rules). Uses a small
attestation built from a few lipids, and the stored attestation if it is available.

    pytest tests/test_attestation.py
    python -m tests.test_attestation
"""
import os
from functools import lru_cache

from LipidCalculator.structures.assembly import END, Assembly, AssemblyRules
from LipidCalculator.structures.attestation import ATTESTATION_FILE, Attestation, \
    AttestedRules, assembly_path
from LipidCalculator.structures.lipid import Lipid

REFERENCES: list[tuple[str, str]] = [
    ('LMSD', 'PC 16:0_18:1'),
    ('LMSD', 'PC 18:0/20:4'),
    ('MS-DIAL', 'PC 16:0_18:1'),
    ('MS-DIAL', 'PE 34:2'),
    ('MS-DIAL', 'Cer 18:1;O2/16:0'),
    ('ArchLips', '2Gly-GDGT-2a'),
    ('ArchLips', 'PG-Archaeol(20:0_20:0(OH))'),  # chains outside the rules (OH in the chain)
    ('ArchLips', '2Gly-(PG-)GDGT-0'),
    ('ArchLips', 'Mono-uns-GDGT-1'),
]


@lru_cache(maxsize=None)
def _rules() -> AssemblyRules:
    return AssemblyRules.load()


@lru_cache(maxsize=None)
def _attestation() -> Attestation:
    return Attestation.from_lipids(_rules(), [(s, Lipid.parse(n)) for s, n in REFERENCES])


def test_paths():
    rules = _rules()
    # chains at the granularity of the tree: PC 16:0_18:1 is attested as the sum composition PC 34:1
    assert assembly_path(rules, Lipid.parse('PC 16:0_18:1')) == ('DAG', ('PC',), (('C34:1',),), (0, 0, 0))
    # ring patterns of tetraethers are named cores, also ArchLips regioisomers
    assert assembly_path(rules, Lipid.parse('2Gly-GDGT-2a'))[2] == ('GDGT-2a',)
    assert assembly_path(rules, Lipid.parse('PG-Archaeol(20:0_25:0)'))[:3] == ('AR', ('PG',), ('20:0', '25:0'))
    # lyso lipids have no sum composition step
    assert isinstance(assembly_path(rules, Lipid.parse('LPC 18:1')), str)


def test_sources():
    attestation = _attestation()
    assert attestation.paths[('DAG', ('PC',), (('C34:1',),), (0, 0, 0))] == {'LMSD', 'MS-DIAL'}
    assert attestation.report['ArchLips']['path, outside the rules'] >= 1


def test_contains():
    strict = AttestedRules(_rules(), _attestation())
    assert all(strict.contains(Lipid.parse(name)) for _, name in REFERENCES)
    assert not strict.contains(Lipid.parse('PC 36:2'))
    assert all(strict.contains(lipid) for _, lipid in strict.walk())
    relaxed = AttestedRules(_rules(), _attestation(), relax=['chains'])
    assert relaxed.contains(Lipid.parse('PC 36:2'))
    assert not relaxed.contains(Lipid.parse('PS 36:2'))  # head group not attested


def test_strict_reproduces_the_attested_paths():
    attestation = _attestation()
    strict = AttestedRules(_rules(), attestation)
    assert set(strict.paths()) == set(attestation.paths)
    assert strict.count() == len(attestation.paths)
    lipids = {lipid for _, lipid in strict.walk()}
    # the ArchLips lipids come back as they were named (outside the rules too)
    for name in ('2Gly-GDGT-2a', 'PG-Archaeol(20:0_20:0(OH))', '2Gly-(PG-)GDGT-0'):
        assert Lipid.parse(name) in lipids, name


def test_sources_filter():
    only_lmsd = AttestedRules(_rules(), _attestation(), sources={'LMSD'})
    assert {p[0] for p in only_lmsd.paths()} == {'DAG'}
    assert only_lmsd.count() == 2  # PC 34:1 and PC 38:4


def test_relaxed_chains():
    relaxed = AttestedRules(_rules(), _attestation(), relax={'chains'})
    a = Assembly()
    for value in ('DAG', 'PC'):
        a = relaxed.add(a, relaxed.options(a), value)
    # attested core and head group, all chains the rules allow
    assert relaxed.options(a).count() == _rules().options(_rules().add(
        _rules().add(Assembly(), _rules().options(Assembly()), 'DAG'),
        _rules().options(Assembly(core='DAG')), 'PC')).count()
    # head groups stay attested: PS on DAG is not
    options = relaxed.options(relaxed.add(Assembly(), relaxed.options(Assembly()), 'DAG'))
    assert 'PS' not in options and 'PC' in options and 'PE' in options and END not in options


def test_stored_attestation():
    """The stored attestation (built from the reference library and LMSD) is reproduced by the strict walk"""
    if not os.path.exists(ATTESTATION_FILE):
        import pytest
        pytest.skip('no stored attestation, run attestation.py')
    attestation = Attestation.load()
    assert set(AttestedRules(_rules(), attestation).paths()) == set(attestation.paths)


if __name__ == '__main__':
    import sys
    failed = 0
    for test_name, test in list(globals().items()):
        if test_name.startswith('test_') and callable(test):
            try:
                test()
                print(f'passed  {test_name}')
            except AssertionError as error:
                failed += 1
                print(f'FAILED  {test_name}\n{error}')
    sys.exit(1 if failed else 0)
