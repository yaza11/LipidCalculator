"""
Isoprenoid cores built from isoprene units (structures/isoprenoid/cores.py): the ArchLips cores
stored as specs, the modifications of whole cores and isoprenoid chains on other pieces.

    pytest tests/test_isoprenoid.py
    python -m tests.test_isoprenoid
"""
from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_core_specs, CORE_NAME, \
    UNSATURATION
from LipidCalculator.structures.isoprenoid.cores import ISOPRENOID_SPEC_RE, isoprenoid_spec_mol, \
    add_core_modifications, parse_isoprenoid_spec, format_isoprenoid_spec
from LipidCalculator.structures.isoprenoid.recognize import recognize_smiles
from LipidCalculator.structures.lipid import Lipid
from LipidCalculator.structures.placeholders import remove_placeholder_atoms

# ArchLips isomers with one kind of modification (e.g. Di-uns-GDGT-2a, not Di-uns-OH-...) that add_core_modifications
# reproduces from the unmodified isomer (at least, as measured when CORE_MODIFICATION_SITES was chosen)
REPRODUCED: dict[str, int] = {'uns': 32, 'oh': 35, 'homo': 40}
# formulas of lipids whose isoprenoid chains are given in their names
FORMULAS: dict[str, str] = {
    'Archaeol(20:0(OH)_25:0)': 'C48H98O4', 'PE-Archaeol(25:3_20:1)': 'C50H96NO6P', 'MK(7:7)': 'C46H64O2',
    'MK(4:2(OH))': 'C31H44O3', 'CoQ10': 'C59H90O4', 'DGD-PA(0:0_20:1_20:3_25:1)': 'C83H155O18P',
    'BDTQ(5:1)': 'C33H48O2S2', 'Di-uns-GDGT-0': 'C86H168O6', 'OH-GDGT-1': 'C86H170O7',
}


def _structure(spec: str) -> str:
    from rdkit import Chem
    mol = remove_placeholder_atoms(isoprenoid_spec_mol(spec))
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


def test_spec_notation():
    """Specs are written as they are read"""
    for spec in list(archlips_core_specs().values())[::7]:
        if ISOPRENOID_SPEC_RE.fullmatch(spec):
            assert format_isoprenoid_spec(*parse_isoprenoid_spec(spec)) == spec, spec


def test_describe_round_trip():
    """Describing the structure of a spec gives a spec of the same structure"""
    for name, spec in list(archlips_core_specs().items())[::11]:
        if ISOPRENOID_SPEC_RE.fullmatch(spec):
            assert _structure(recognize_smiles(_structure(spec))) == _structure(spec), name


def test_core_modifications_reproduce_archlips():
    specs = archlips_core_specs()
    reproduced = dict.fromkeys(REPRODUCED, 0)
    for name, spec in specs.items():
        m = CORE_NAME.fullmatch(name)
        if not m or not ISOPRENOID_SPEC_RE.fullmatch(spec) or sum(bool(m[k]) for k in REPRODUCED) != 1:
            continue
        base = specs.get(f"{m['family']}-{m['rings']}{m['isomer']}")
        if base is None or not ISOPRENOID_SPEC_RE.fullmatch(base):
            continue
        kind = next(k for k in REPRODUCED if m[k])
        n = {'uns': lambda: UNSATURATION[m['uns']], 'oh': lambda: int(m['oh'][0]) if m['oh'][0].isdigit() else 1,
             'homo': lambda: int(m['homo'][5]) if m['homo'][5].isdigit() else 1}[kind]()
        try:
            built = add_core_modifications(base, **{{'uns': 'double_bonds', 'oh': 'hydroxy', 'homo': 'methyls'}[kind]: n})
        except ValueError:
            continue
        reproduced[kind] += _structure(built) == _structure(spec)
    assert all(reproduced[k] >= REPRODUCED[k] for k in REPRODUCED), f'reproduced {reproduced}, expected {REPRODUCED}'


def test_isoprenoid_chains():
    wrong = {name: Lipid.parse(name).formula for name in FORMULAS if Lipid.parse(name).formula != FORMULAS[name]}
    assert not wrong, f'formulas {wrong}, expected {FORMULAS}'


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
