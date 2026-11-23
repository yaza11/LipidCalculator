"""
The rules of assembly (structures/assembly.py, assembly_rules.json): membership of lipids,
the order of the steps, chain rules and the per-site chain mode.

    pytest tests/test_assembly.py
    python -m tests.test_assembly
"""
import itertools
from functools import lru_cache

from LipidCalculator.structures.assembly import END, Assembly, AssemblyRules, core_infos
from LipidCalculator.structures.lipid import Lipid


@lru_cache(maxsize=None)
def _rules(chain_mode: str | None = None) -> AssemblyRules:
    return AssemblyRules.load(chain_mode=chain_mode)


def _assembly(rules: AssemblyRules, *values) -> Assembly:
    a = Assembly()
    for value in values:
        a = rules.add(a, rules.options(a), value)
    return a


CONTAINED: list[Lipid] = [
    Lipid(('PC',), 'DAG', ('C34:1',)),  # sum composition
    Lipid(('PC',), 'DAG', ('C16:0', 'C18:1')),  # per site
    Lipid(('Acyl',), 'DAG', ('C50:2',)),  # head group with chain on a core with chains
    Lipid((), 'CER', ('C18:1', 'C16:0')),
    Lipid(('PG',), 'AR', core_chains='20:0_25:1', core_hydroxy=1),
    Lipid(('PG',), 'GDGT2', core_double_bonds=1, core_hydroxy=1),
    Lipid(('1G', 'PG'), 'GDGT0'),
    Lipid(('PG', '1G'), 'GDGT1'),  # asymmetric core: both orders
    Lipid((), 'MK', core_chains='7:7'),
    Lipid(('PG',), 'BPD2'),
    Lipid((), 'beta-Carotene'),
]
NOT_CONTAINED: list[tuple[Lipid, str]] = [
    (Lipid(('PC',), 'DAG', ('C60:1',)), 'chains longer than 24 carbons'),
    (Lipid(('PC',), 'DAG', ('C16:0', 'C18:7')), 'too many double bonds in one chain'),
    (Lipid(('Acyl',), 'GDGT0', ('C16:0',)), 'head group with chain on a core without fatty chains'),
    (Lipid(('PG', '1G'), 'GDGT0'), 'swapped head groups on a symmetric core'),
    (Lipid(('1G', 'PG'), 'GDGT0', core_double_bonds=1), 'modifications with two head groups'),
    (Lipid(('PG',), 'GDGT0', core_double_bonds=3), 'more double bonds than the rules allow'),
    (Lipid(('PG',), 'AR', core_chains='25:0_20:0'), 'archaeol chains not in non-decreasing order'),
    (Lipid(('PG',), 'AR', core_chains='30:0_30:0'), 'archaeol chains longer than 25 carbons'),
    (Lipid(('PG',), 'MK', core_chains='7:7'), 'quinones take no head groups'),
    (Lipid(('PG', 'PG'), 'BPD0'), 'biphytanyl diols take one head group'),
    (Lipid((), 'GDGT-2a'), 'regioisomer that is not a preset of pieces.json'),
]


def test_contains():
    assert not (missing := [str(lipid) for lipid in CONTAINED if not _rules().contains(lipid)]), missing


def test_not_contains():
    wrong = [reason for lipid, reason in NOT_CONTAINED if _rules().contains(lipid)]
    assert not wrong, f'contained despite: {wrong}'


def test_order_of_steps():
    rules = _rules()
    assert rules.options(Assembly()).kind == 'core'
    a = _assembly(rules, 'DAG')
    assert rules.options(a).kind == 'head' and END in rules.options(a)
    a = _assembly(rules, 'DAG', 'PC')  # DAG has one head group site, the chains follow
    assert a.heads_closed and rules.options(a).kind == 'sum'
    options = rules.options(_assembly(rules, 'GDGT', '1G', 'PG'))
    assert options.kind == 'presets' and 'GDGT0' in options
    # PG comes after 1G in the list of second head groups: on symmetric cores only the other order
    options = rules.options(_assembly(rules, 'GDGT', 'PG', '1G'))
    assert 'GDGT0' not in options and 'GDGT1' in options
    assert rules.options(_assembly(rules, 'GDGT', '1G', 'PG', 'GDGT0')).count() == 1  # unmodified only
    assert rules.complete(_assembly(rules, 'beta-Carotene'))  # no head group sites, chains as they are


def test_isoprenoid_cores_by_type():
    assert 'GDGT' in core_infos() and 'GDGT0' not in core_infos()
    assert core_infos()['GDGT'].presets[:3] == ('GDGT0', 'GDGT1', 'GDGT2')
    assert core_infos()['AR'].single_chains and not core_infos()['GDGT'].single_chains


def test_tetraether_families():
    """The tetraether family of the rules covers the tetraether families of the ArchLips names"""
    from LipidCalculator.structures.isoprenoid.archlips_cores import TETRAETHER_FAMILIES
    family = next(f for f in _rules().families if f.name == 'tetraethers')
    assert sorted(family.match['core_types']) == sorted(TETRAETHER_FAMILIES)


def test_chain_rule():
    rules = _rules()
    options = rules.options(_assembly(rules, 'AR', END))
    assert options.kind == 'chain' and '25:5' in options and '25:6' not in options and '20:0(cp7)' not in options
    assert options.count() == 5 + 6  # 20:0-20:4, 25:0-25:5
    second = rules.options(_assembly(rules, 'AR', END, '20:2'))
    assert '20:1' not in second and '20:2' in second and second.count() == 3 + 6


def test_sites_mode():
    rules = _rules('sites')
    a = _assembly(rules, 'DAG', 'PC')
    sn1 = rules.options(a)
    assert sn1.kind == 'chain' and sn1.site == 'sn1' and 'C18:1' in sn1 and 'C11:0' not in sn1
    lipids = list(itertools.islice(rules.walk(a), 3))
    assert lipids[0][1] == Lipid(('PC',), 'DAG', ('C12:0', 'C12:0'))
    # the head group chains follow the chains of the core
    assert [s.name for s in rules.chain_sites(_assembly(rules, 'DAG', 'Acyl'))] == ['sn1', 'sn2', 'Acyl chain']


def test_walk_is_unique():
    """Every lipid of a subtree is reached once (sample: archaeol with PG)"""
    rules = _rules()
    lipids = [lipid for _, lipid in rules.walk(_assembly(rules, 'AR', 'PG'))]
    assert len(lipids) == len(set(lipids)) > 0
    assert all(rules.contains(lipid) for lipid in lipids)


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
