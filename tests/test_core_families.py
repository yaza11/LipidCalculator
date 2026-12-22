"""
Core families (pieces.CORE_FAMILIES): the variants of the steroid and carotenoid backbones, listed in pieces.json or
generated, and their steps in the assembly tree (family, then one step per site).

    pytest tests/test_core_families.py
    python -m tests.test_core_families
"""
import json

from rdkit import Chem

from LipidCalculator.structures.assembly import Assembly, AssemblyRules, core_infos, core_path
from LipidCalculator.structures.backbones import BACKBONES
from LipidCalculator.structures.core_names import variant_name
from LipidCalculator.structures.lipid import Lipid
from LipidCalculator.structures.pieces import CORE_ALIASES, CORE_FAMILIES, CORE_VARIANTS, GENERATED_CORES, \
    core_family, core_with_sites, family_cores, piece_smiles


def _rules(**families) -> AssemblyRules:
    rules = AssemblyRules.load()
    if not families:
        return rules
    data = json.loads(json.dumps(rules.data))
    for family, variants in families.items():
        data['core_families'][family]['variants'] = variants
    return AssemblyRules(data)


def _replay(rules: AssemblyRules, values: list) -> Assembly:
    a = Assembly()
    for value in values:
        options = rules.options(a)
        assert value in options, (value, options.site, list(options))
        a = rules.add(a, options, value)
    return a


def test_generated_names():
    """Generated cores are named by their variants, uniquely, and the names of the listed variants are aliases"""
    for name, variant in GENERATED_CORES.items():
        assert variant_name(variant) == name
        assert core_with_sites(variant.backbone, **dict(variant.sites)) == name
        assert Chem.MolFromSmiles(piece_smiles(name)) is not None, name
    for alias, core in CORE_ALIASES.items():
        assert variant_name(CORE_VARIANTS[core]) == alias
    assert CORE_ALIASES['SE 27:1'] == 'CE'
    n = {family: len(family_cores(family)) for family in CORE_FAMILIES}
    assert n == {'steroid': 39, 'carotenoid': 1653}


def test_core_step():
    """The core step offers the families, not their members; one variant step per site ends in the core"""
    rules = _rules()
    values = list(rules.options(Assembly()))
    assert set(CORE_FAMILIES) <= set(values)
    assert not any(core_family(v) for v in values)
    for family in CORE_FAMILIES:
        for core in family_cores(family, listed_only=True):
            path = core_path(core)
            assert path[0] == family and len(path) == 1 + len(BACKBONES[family].sites)
            a = _replay(rules, path)
            assert a.core == core and a.family == family


def test_variants_lead_to_members():
    """Each variant offered leads to at least one core (steroids: sterol nuclei only with sterol side chains)"""
    rules = _rules()
    a = _replay(rules, ['steroid', 'lithocholic'])
    assert list(rules.options(a)) == ['acid', 'glycine', 'taurine']
    a = _replay(rules, ['steroid', 'lithocholic', 'acid'])
    assert list(rules.options(a)) == ['acyl', 'sulfate']  # no hexosides of bile acids
    a = _replay(rules, ['carotenoid', 'ψ'])
    assert 'β' not in list(rules.options(a))  # each pair of halves once: β before ψ


def test_listed_only():
    """With 'listed' only the variants of pieces.json are in the tree"""
    rules = _rules(steroid='listed', carotenoid='listed')
    assert rules.count(Assembly(family='carotenoid')) == 72
    a = _replay(rules, ['steroid', 'lithocholic'])
    assert list(rules.options(a)) == ['acid', 'glycine', 'taurine']
    assert 'acid' in list(rules.options(_replay(rules, ['steroid', 'deoxycholic'])))
    assert not rules.contains(Lipid(core='ST 24:2;O4;G;S'))
    assert _rules().contains(Lipid(core='ST 24:2;O4;G;S'))


def test_contains_and_names():
    """Lipids with family cores are found in the tree, generated steroid names are read as LIPID MAPS names"""
    rules = _rules()
    for name in ('SE 29:1/16:0', 'SE 27:1/18:1', 'ST 24:1;O5;G/18:1', 'ST 28:1;O;Hex;FA 16:0'):
        lipid = Lipid.parse(name)
        assert core_family(lipid.core) == 'steroid', name
        assert rules.contains(lipid), name
    assert Lipid.parse('SE 27:1/18:1').core == 'CE'
    assert Lipid.parse('\u03b2,\u03b2-carotene').core == 'beta-Carotene'
    generated = next(c for c, v in GENERATED_CORES.items() if v.backbone == 'carotenoid')
    assert rules.contains(Lipid(core=generated))
    assert core_infos()[generated].group == 'carotenoids'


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
