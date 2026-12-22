"""
Backbones with named sites (structures/backbones.py) and the cores of pieces.json that are
variants of them.

    pytest tests/test_scaffolds.py
    python -m tests.test_scaffolds
"""
import itertools

from rdkit import Chem

from LipidCalculator.structures.pieces import CORE_VARIANTS, GENERATED_CORES, core_with_sites, piece_smiles
from LipidCalculator.structures.backbones import BACKBONES, CoreVariant
from LipidCalculator.structures.placeholders import CHAIN_PLACEHOLDERS


def _all_variants() -> list[CoreVariant]:
    out = []
    for name, backbone in BACKBONES.items():
        for combination in itertools.product(*(site.variants for site in backbone.sites.values())):
            sites = dict(zip(backbone.sites, combination))
            if backbone.is_allowed(sites):
                out.append(CoreVariant.from_json(name, sites))
    return out


def test_chain_order():
    """The chain placeholders appear in the SMILES in the order of the chain sites"""
    for variant in _all_variants():
        mol = Chem.MolFromSmiles(variant.smiles())
        assert mol is not None, variant
        placeholders = [a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in CHAIN_PLACEHOLDERS]
        expected = [BACKBONES[variant.backbone].sites[site].placeholder for site in variant.chain_site_names()]
        assert placeholders == expected, f'{variant}: {placeholders}, expected {expected}'


def test_cores():
    """The cores of pieces.json are found by their variants and built from them"""
    assert CORE_VARIANTS, 'no core of pieces.json is given as a variant of a backbone'
    for core, variant in CORE_VARIANTS.items():
        assert core_with_sites(variant.backbone, **dict(variant.sites)) == core, core
        assert piece_smiles(core) == variant.smiles(), core


def test_steroid_names():
    """The steroid cores of pieces.json are named like their LIPID MAPS shorthand (except the aliases)"""
    from LipidCalculator.structures.core_names import steroid_name
    # CE: cholesteryl ester; ST 24:2;O3;S (MS-DIAL) has 4 O: 3-O-sulfate, 7-oxo and the carboxylic acid
    aliases = {'CE': 'SE 27:1', 'ST 24:2;O3;S': 'ST 24:2;O4;S'}
    steroids = {core: v for core, v in CORE_VARIANTS.items() if v.backbone == 'steroid' and core not in GENERATED_CORES}
    assert len(steroids) == 30
    for core, variant in steroids.items():
        assert steroid_name(dict(variant.sites)) == aliases.get(core, core), core


def test_steroid_stereo():
    """The nuclei and side chains have the natural configuration (InChIKeys of cholesterol, the phytosterols and the
    bile acids)"""
    expected = {
        ('sterol', 'cholesterol'): 'HVYWMOMLDIMFJA-DPAQBDIFSA-N',
        ('sterol', 'campesterol'): 'SGNBVLSWZMBQTH-PODYLUTMSA-N',
        ('sterol', 'sitosterol'): 'KZJWDPNRJALLNS-VJSFXXLFSA-N',
        ('sterol', 'stigmasterol'): 'HCXVJBMSMIARIN-PHZDYDNGSA-N',
        ('lithocholic', 'acid'): 'SMEROWZSTRWXGI-HVATVPOCSA-N',
        ('cholic', 'acid'): 'BHQCQFFYRZLCQQ-OELDTZBJSA-N',
    }
    from LipidCalculator.structures.backbones import STEROID_NUCLEI, STEROID_SIDE_CHAINS
    for (nucleus, side), key in expected.items():
        smiles = STEROID_NUCLEI[nucleus].smiles.format(o3='', side=STEROID_SIDE_CHAINS[side].smiles)
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)) == key, (nucleus, side)


def test_carotenoid_halves():
    """Halves are named by their attributes, every carotenoid of the backbone has its own name, the listed ones are
    built from two halves"""
    from LipidCalculator.structures.backbones import CAROTENOID_HALVES
    from LipidCalculator.structures.core_names import carotenoid_half_name, carotenoid_name
    for name, half in CAROTENOID_HALVES.items():
        assert carotenoid_half_name(half.attributes) == name
        assert half.smiles.startswith('C/'), name  # rooted at C15, bond to C14 written with /
    names = [carotenoid_name([CAROTENOID_HALVES[a].attributes, CAROTENOID_HALVES[b].attributes])
             for a, b in itertools.combinations_with_replacement(CAROTENOID_HALVES, 2)]
    assert len(names) == len(set(names))
    assert sum(v.backbone == 'carotenoid' and c not in GENERATED_CORES for c, v in CORE_VARIANTS.items()) == 72
    lycopene = CORE_VARIANTS['Lycopene']
    assert carotenoid_name([CAROTENOID_HALVES[v].attributes for _, v in lycopene.sites]) == '\u03c8,\u03c8-carotene'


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
