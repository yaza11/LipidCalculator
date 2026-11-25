"""
Core lipids (without head groups) of the ArchLips archaeal lipid library (Zheng et al., Nat. Commun. 2025,
doi:10.1038/s41467-025-67286-3) under their ArchLips names, e.g. GDGT-2a, OH-GMGT-1, Di-uns-GDGT-0a.

ArchLips labels regioisomers (positions of rings, hydroxyl groups, double bonds) by suffixes (GDGT-2a, GDGT-2b,
2OH-GDD-2_3), which are only defined by its structures. The structures are stored in archlips_cores.json as cores built
from isoprene units with the positions of their modifications (isoprenoid/cores.py, e.g. GDGT-2a is
GDGT(40:0(cp7)_40:0(cp7'))), structures that cannot be described like this as SMILES. They can be used as core pieces:
head groups bond to the free primary OH groups, those of the polyols first, then those at chain ends.

The table is created from the ArchLips spectral library (msp, Zenodo doi:10.5281/zenodo.16040382) with build_table
(structures recognized by isoprenoid/recognize.py). Like its source it is licensed under CC BY-NC 4.0, unlike the code
(see structures/data/NOTICE.txt).

    python -m LipidCalculator.structures.isoprenoid.archlips_cores path/to/Archlips_Full_spectral_library.msp
        [path/to/archlips_cores.json]
"""
import json
import os
import re
from functools import lru_cache

from LipidCalculator.structures.isoprenoid.cores import is_isoprenoid_spec, isoprenoid_spec_mol, \
    isoprenoid_spec_smiles
from LipidCalculator.structures.placeholders import add_head_placeholder, placeholder_smiles

PATH_TABLE: str = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data',
                               'archlips_cores.json')
UNSATURATION: dict[str, int] = {'Mono': 1, 'Di': 2, 'Tri': 3, 'Tetra': 4, 'Penta': 5, 'Hexa': 6, 'Hepta': 7, 'Octa': 8}
# ArchLips cores with a structure that is not used: GDGT-Cren is antiparallel, crenarchaeol has parallel glycerols
# (Holzheimer et al. 2021), ArchLips names map to the pieces.json piece GDGT5 instead
EXCLUDED: set[str] = {'GDGT-Cren'}
TETRAETHER_FAMILIES: list[str] = ['GDGT', 'BDGT', 'PDGT', 'GDD', 'BDD', 'PDD', 'GTGT', 'GMGT']
# e.g. Di-uns-Homo-Me-OH-GDGT-2a: unsaturation, methylation, hydroxylation, family, number of rings and isomer
CORE_NAME = re.compile(
    r'(?:(?P<uns>' + '|'.join(UNSATURATION) + r')-uns-)?(?P<homo>Homo-\d?Me-)?(?P<oh>\d?OH-)?'
    r'(?P<family>' + '|'.join(TETRAETHER_FAMILIES) + r')-(?P<rings>\d|[Cc]ren)(?P<isomer>[a-z]?(?:_\d+)?)'
)
# tetraether pieces of pieces.json, e.g. GDGT0, GDD-Cren, GDGT5' (antiparallel regioisomer of crenarchaeol)
TETRAETHER_PIECE = re.compile(r'(?P<family>' + '|'.join(TETRAETHER_FAMILIES) + r')-?(?P<rings>\d|Cren)(?P<prime>\'?)')


@lru_cache(maxsize=None)
def archlips_core_specs() -> dict[str, str]:
    """ArchLips core name -> spec of isoprenoid/cores.py (or SMILES for the cores that cannot be built from units)"""
    if not os.path.exists(PATH_TABLE):
        return {}
    with open(PATH_TABLE, encoding='utf-8') as f:
        return json.load(f)


def _canonical(mol) -> str:
    from rdkit import Chem
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


@lru_cache(maxsize=None)
def archlips_cores() -> dict[str, str]:
    """ArchLips core name -> canonical SMILES without stereochemistry (free OH groups, no placeholders)"""
    from LipidCalculator.structures.placeholders import remove_placeholder_atoms
    return {name: _canonical(remove_placeholder_atoms(isoprenoid_spec_mol(spec))) if is_isoprenoid_spec(spec) else spec
            for name, spec in archlips_core_specs().items()}


def is_archlips_core(name: str) -> bool:
    return name in archlips_core_specs()


@lru_cache(maxsize=None)
def archlips_core_smiles(name: str) -> str:
    """SMILES with Fr placeholders (marked by atom map numbers) at the free primary OH groups, those of the polyols
    first (head groups), then those at chain ends (GDDs)"""
    spec = archlips_core_specs()[name]
    if is_isoprenoid_spec(spec):
        return isoprenoid_spec_smiles(spec)
    return _placeholders_at_primary_oh(spec)


def _placeholders_at_primary_oh(smiles: str) -> str:
    """Fr placeholders at the free primary OH groups of a structure: those of the polyols first, then those at chain
    ends, in the order of the atoms"""
    from rdkit import Chem

    mol = Chem.RWMol(Chem.MolFromSmiles(smiles))

    def is_polyol_oh(o) -> bool:
        # O-CH2-CH(-O-chain): sn-1 of glycerol, C1 of butanetriol/pentanetriol
        c = o.GetNeighbors()[0]
        return any(nb.GetSymbol() == 'C' and any(o2.GetSymbol() == 'O' and o2.GetDegree() == 2
                                                 for o2 in nb.GetNeighbors())
                   for nb in c.GetNeighbors() if nb.GetIdx() != o.GetIdx())

    primary_ohs = [a for a in mol.GetAtoms() if a.GetSymbol() == 'O' and a.GetDegree() == 1
                   and a.GetNeighbors()[0].GetSymbol() == 'C' and a.GetNeighbors()[0].GetTotalNumHs() == 2]
    primary_ohs.sort(key=lambda o: (not is_polyol_oh(o), o.GetIdx()))
    for k, o in enumerate(primary_ohs, 1):
        add_head_placeholder(mol, o.GetIdx(), k)
    out = mol.GetMol()
    Chem.SanitizeMol(out)
    return placeholder_smiles(out)


def _rings(rings: str) -> str:
    """Number of rings, crenarchaeols (4 cyclopentane and 1 cyclohexane rings) have 5"""
    return '5' if rings.lower() == 'cren' else rings


@lru_cache(maxsize=None)
def tetraether_isomers() -> dict[tuple[str, str], list[str]]:
    """(family, rings) --> unmodified ArchLips cores (the regioisomers) and core pieces with other structures (e.g.
    GDGT5' with a parallel glycerol), e.g. ('GDGT', '5') --> [GDGT-5a, GDGT-5b, GDGT-Cren, GDGT5, GDGT5'] (cached, do
    not modify)"""
    import warnings
    from rdkit import Chem
    from LipidCalculator.structures.build import build_lipid
    from LipidCalculator.structures.pieces import ABBREVIATIONS, GROUPS

    out: dict[tuple[str, str], list[str]] = {}
    for name in archlips_cores():
        m = CORE_NAME.fullmatch(name)
        if m and not (m['uns'] or m['homo'] or m['oh']):
            out.setdefault((m['family'], _rings(m['rings'])), []).append(name)
    out = {key: sorted(names) for key, names in out.items()}
    for piece in (p for p, group in zip(ABBREVIATIONS, GROUPS) if group == 'core lipids'):
        if (key := tetraether_of(piece)) is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            mol = build_lipid([piece])
        Chem.RemoveStereochemistry(mol)
        if Chem.MolToSmiles(mol) not in {archlips_cores()[name] for name in out.get(key, []) if is_archlips_core(name)}:
            out.setdefault(key, []).append(piece)
    return out


def tetraether_of(core: str) -> tuple[str, str] | None:
    """(family, rings) of an unmodified tetraether core, e.g. GDGT2 --> (GDGT, 2), GDGT-Cren --> (GDGT, 5)"""
    if is_archlips_core(core):
        m = CORE_NAME.fullmatch(core)
        if m['uns'] or m['homo'] or m['oh']:
            return None
        return m['family'], _rings(m['rings'])
    if m := TETRAETHER_PIECE.fullmatch(core):
        return m['family'], _rings(m['rings'])
    return None


def tetraether_piece(family: str, rings: str) -> str | None:
    """Core piece of pieces.json for a tetraether family and number of rings"""
    from LipidCalculator.structures.pieces import ABBREVIATIONS

    for piece in (f'{family}{rings}', f'{family}-Cren' if rings == '5' else None):
        if piece in ABBREVIATIONS:
            return piece
    return None


def tetraether_rings(family: str) -> list[str]:
    """Numbers of rings of a tetraether family with an ArchLips core or a core piece"""
    rings = {r for f, r in tetraether_isomers() if f == family}
    rings |= {r for r in map(str, range(9)) if tetraether_piece(family, r)}
    return sorted(rings, key=int)


# ---------------------------------------------------------------------------------------------------------------------
# import from the ArchLips spectral library
# ---------------------------------------------------------------------------------------------------------------------
def smiles_to_isoprenoid_spec(smiles: str) -> str:
    """Spec of isoprenoid/cores.py that builds the structure (verified), the SMILES if there is none"""
    from rdkit import Chem
    from LipidCalculator.structures.placeholders import remove_placeholder_atoms
    from LipidCalculator.structures.isoprenoid.recognize import NotRecognized, recognize_smiles

    try:
        spec = recognize_smiles(smiles)
    except NotRecognized:
        return smiles
    rebuilt = _canonical(remove_placeholder_atoms(isoprenoid_spec_mol(spec)))
    return spec if rebuilt == _canonical(Chem.MolFromSmiles(smiles)) else smiles


def build_table(path_msp: str, path_out: str = PATH_TABLE) -> dict[str, str]:
    """Collect the head-group-free tetraether cores of an ArchLips msp library as specs of isoprenoid/cores.py (SMILES
    for those that cannot be built from isoprene units)"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    # the order in which the polyols take head groups (heads=..., determined from the IPLs of the library, see
    # isoprenoid.cores.CoreOptions) is kept for the cores whose structure did not change
    previous = archlips_core_specs()
    table: dict[str, str] = {}
    name = None
    with open(path_msp, encoding='utf-8', errors='replace') as f:
        for line in f:
            key, _, value = line.partition(':')
            key = key.strip().lower()
            if key == 'name':
                name = value.strip()
            elif key == 'smiles' and name and name not in table and CORE_NAME.fullmatch(name) \
                    and name not in EXCLUDED:
                table[name] = smiles_to_isoprenoid_spec(_canonical(Chem.MolFromSmiles(value.strip())))
                old = previous.get(name, '')
                if (m := re.fullmatch(r'(.+);(heads=[\d,]+)\)', old)) and m[1] + ')' == table[name]:
                    table[name] = old
    with open(path_out, 'w', encoding='utf-8') as f:
        json.dump(dict(sorted(table.items())), f, indent=1)
    for cached in (archlips_core_specs, archlips_cores, archlips_core_smiles):
        cached.cache_clear()
    return table


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Create the table of ArchLips cores from the ArchLips spectral library')
    parser.add_argument('msp', help='ArchLips spectral library, e.g. Archlips_Full_spectral_library.msp')
    parser.add_argument('out', nargs='?', default=PATH_TABLE, help='output table (default: structures/data)')
    args = parser.parse_args()
    print(f'{len(build_table(args.msp, args.out))} cores written to {args.out}')
