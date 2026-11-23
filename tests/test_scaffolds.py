"""
Backbones with named sites (structures/backbones.py) and the cores of pieces.json that are
variants of them.

    pytest tests/test_scaffolds.py
    python -m tests.test_scaffolds
"""
import itertools

from rdkit import Chem

from LipidCalculator.structures.pieces import CORE_VARIANTS, core_with_sites, piece_smiles
from LipidCalculator.structures.backbones import BACKBONES, CoreVariant
from LipidCalculator.structures.placeholders import CHAIN_PLACEHOLDERS


def _all_variants() -> list[CoreVariant]:
    out = []
    for name, backbone in BACKBONES.items():
        for combination in itertools.product(*(site.variants for site in backbone.sites.values())):
            out.append(CoreVariant.from_json(name, dict(zip(backbone.sites, combination))))
    return out


def test_chain_order():
    """The chain placeholders appear in the SMILES in the order of the chain sites"""
    for variant in _all_variants():
        mol = Chem.MolFromSmiles(variant.smiles())
        assert mol is not None, variant
        placeholders = [a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in CHAIN_PLACEHOLDERS]
        expected = [BACKBONES[variant.backbone].sites[site].placeholder for site, _ in variant.sites]
        assert placeholders == expected, f'{variant}: {placeholders}, expected {expected}'


def test_cores():
    """The cores of pieces.json are found by their variants and built from them"""
    assert CORE_VARIANTS, 'no core of pieces.json is given as a variant of a backbone'
    for core, variant in CORE_VARIANTS.items():
        assert core_with_sites(variant.backbone, **dict(variant.sites)) == core, core
        assert piece_smiles(core) == variant.smiles(), core


def test_invalid():
    for backbone, sites in (('glycerol', {'sn1': 'acyl'}), ('glycerol', {'sn1': 'acyl', 'sn2': 'sphingosine'}),
                            ('sphingoid', {'base': 'sphingosine', 'N': 'alkyl'})):
        try:
            CoreVariant.from_json(backbone, sites)
        except ValueError:
            continue
        raise AssertionError(f'{backbone} {sites} was accepted')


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
