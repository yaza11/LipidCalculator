"""
The assembly tree without constraints (structures/unconstrained.py, the Build tab of the GUI): typed values beyond the
rules, the checks whether they fit, and the lipids of the paths.

    pytest tests/test_unconstrained.py
    python -m tests.test_unconstrained
"""
from functools import lru_cache

import pytest

from LipidCalculator.structures.assembly import END, Assembly, AssemblyRules
from LipidCalculator.structures.unconstrained import UnconstrainedRules


@lru_cache(maxsize=None)
def _rules(chain_mode: str | None = None) -> UnconstrainedRules:
    return UnconstrainedRules(AssemblyRules.load(), chain_mode)


def _lipid(rules: UnconstrainedRules, *steps):
    """Lipid of the steps, str steps starting with ! are typed (Options.parse)"""
    a = Assembly()
    for value in steps:
        options = rules.options(a)
        if isinstance(value, str) and value.startswith('!'):
            value = options.parse(value[1:])
        assert value in options, (options.site, value)
        a = rules.add(a, options, value)
    assert rules.options(a) is None, 'incomplete'
    return rules.lipid(a)


@pytest.mark.parametrize('chain_mode, steps, name', [
    (None, ('DAG', 'PC', '!70:3;O'), 'PC 70:3;O'),  # beyond the chain rules
    (None, ('DAG', 'Acyl', '!52:2'), 'TG 52:2'),  # head group with chains (not allowed by the rules)
    (None, ('CER', 'PC', END, '!18:1;O2/16:0'), 'SM 18:1;O2/16:0'),  # oxygens of the base are part of the core
    (None, ('CER', 'PC', END, '!34:1;O3'), 'SM 18:1;O2/16:0;O'),
    ('sites', ('DAG', 'PC', '!18:1;(2OH)', '!26:0'), 'PC 18:1;(2OH)_26:0'),
    (None, ('AR', 'PG', '!30:0', '!20:1(OH)', (0, 0, 0)), 'PG-Archaeol(30:0_20:1(OH))'),  # any order
    (None, ('GDGT', 'PG', '1G', '!40:0_40:0(2cp)', (0, 0, 0)), 'PG-(Gly-)GDGT-2b'),  # spec of the ring pattern
    (None, ('GDGT', 'PG', END, 'GDGT-2a', '!1 1 0'), 'PG-Mono-uns-OH-GDGT-2'),  # ArchLips core with modifications
    (None, ('MK', '!9:9'), 'MK(9:9)'),
])
def test_typed_values(chain_mode, steps, name):
    assert _lipid(_rules(chain_mode), *steps).name == name


def test_space():
    """Values that do not fit into the molecule are not in the options"""
    sum_options = _rules().options(Assembly('DAG', ('PC',), 'sum'))
    assert sum_options.parse('4:1') in sum_options
    assert sum_options.parse('2:1') not in sum_options  # both acyl carbons are carbonyls
    a = Assembly()
    for value in ('GDGT', 'PG', END, 'GDGT0'):
        a = _rules().add(a, _rules().options(a), value)
    modifications = _rules().options(a)
    assert (16, 0, 0) in modifications and (17, 0, 0) not in modifications
    assert (16, 4, 4) not in modifications  # each fits alone, not together
    with pytest.raises(ValueError):
        sum_options.parse('34:x')


def test_replayed_values_of_other_kinds():
    """A value of another step kind (sum composition in a per-site step) is not in the options"""
    options = _rules('sites').options(Assembly('DAG', ('PC',), 'sites'))
    assert ('C34:1',) not in options
