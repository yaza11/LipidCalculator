"""
Pieces of intact polar lipids (head groups, functional groups, cores, quinones, carotenoids) loaded from
compound_groups/package.json, with their abbreviations, groups and SMILES (with placeholder atoms, see
PLACEHOLDER_ELEMENTS).
"""
import os
import json

import pandas as pd

from dataclasses import dataclass

from LipidCalculator.compound_groups.intact_polar_lipids.isoprenoid_blocks import block_core_smiles, \
    parse_isoprenoid_chains, attach_isoprenoid_chains
from LipidCalculator.compound_groups.intact_polar_lipids.scaffolds import CoreVariant


def smiles_to_formula(smiles):
    """Molecular formula of a SMILES, None if it cannot be parsed"""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return rdMolDescriptors.CalcMolFormula(mol)


PLACEHOLDER_ELEMENTS: list[str] = ['Fr', 'Cs', 'Rb']
# placeholder at which head groups are attached
HEAD_PLACEHOLDER: str = 'Fr'
# placeholders at which chains are attached
CHAIN_PLACEHOLDERS: tuple[str, ...] = ('Cs', 'Rb')

# groups of package.json whose members are head groups (at most two per molecule)
HEAD_GROUPS: tuple[str, ...] = ('head groups', 'functional groups')
# groups whose members can serve as the core of a molecule (exactly one per molecule)
CORE_GROUPS: tuple[str, ...] = ('core lipids', 'quinones', 'carotenoids')


def implicit_chain(mol, placeholder_idx: int) -> tuple[int, int]:
    """
    Carbon atoms and C=C double bonds of a chain that are contained in the piece: all carbons connected to the chain
    placeholder through C-C bonds, e.g. the carbonyl carbon of an acyl chain (1, 0) or C1-C5 of sphingosine (5, 1).
    Chain lengths (lipid shorthand) include these carbons.
    """
    from rdkit import Chem

    start = mol.GetAtomWithIdx(placeholder_idx).GetNeighbors()[0]
    carbons: list[int] = []
    previous, current = placeholder_idx, start
    while current is not None and current.GetSymbol() == 'C':
        assert not current.IsInRing(), f'chain placeholder is connected to a ring carbon'
        carbons.append(current.GetIdx())
        following = [n for n in current.GetNeighbors()
                     if n.GetSymbol() == 'C' and n.GetIdx() not in (previous, *carbons)]
        assert len(following) <= 1, f'carbons at the chain placeholder are branched'
        previous, current = current.GetIdx(), (following[0] if following else None)
    n_double_bonds = sum(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetBeginAtomIdx() in carbons and bond.GetEndAtomIdx() in carbons
        for bond in mol.GetBonds()
    )
    return len(carbons), n_double_bonds


def chain_targets(smiles: str) -> list[tuple[int, int]]:
    """implicit_chain (carbons, double bonds) of each chain placeholder of the piece, in SMILES order"""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return [implicit_chain(mol, a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() in CHAIN_PLACEHOLDERS]


def n_head_attachments(smiles: str) -> int:
    """Attachment points for head groups (Fr placeholders) of the piece"""
    from rdkit import Chem

    return sum(a.GetSymbol() == HEAD_PLACEHOLDER for a in Chem.MolFromSmiles(smiles).GetAtoms())


path_file_blocks = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'package.json')
with open(path_file_blocks, 'r', encoding='utf-8') as f:
    IPL_PIECES: dict[str, str | list] = json.load(f)

ABBREVIATIONS: list[str] = []
GROUPS: list[str] = []
# cores given as variants of a backbone (see scaffolds.py), their SMILES is built from it
CORE_VARIANTS: dict[str, CoreVariant] = {}
# cores built from isoprene units: abbreviation -> spec of isoprenoid_blocks
BLOCK_SPECS: dict[str, str] = {}


@dataclass(frozen=True)
class IsoprenoidTemplate:
    """A piece with isoprenoid chains (quinones, dimeric archaeols): SMILES with the sites [*:k] of the chains, the
    default chains (notation of ArchLips, in isoprene units for quinones) and the carbons missing at the head of the
    chains (BDTQ is bonded at C3 of its chain)"""
    template: str
    isoprenoid_chains: str
    in_units: bool = False
    chain_head_removed: int = 0

    def smiles(self, chains: str | None = None) -> str:
        """SMILES with the chains (default chains if None), e.g. '7:7' for quinones"""
        from dataclasses import replace
        blocks = parse_isoprenoid_chains(chains or self.isoprenoid_chains, in_units=self.in_units)
        if self.chain_head_removed:
            blocks = [replace(b, n_carbons=b.n_carbons - self.chain_head_removed) if b.n_carbons else b
                      for b in blocks]
        return attach_isoprenoid_chains(self.template, blocks)


# pieces with isoprenoid chains: abbreviation -> template
ISOPRENOID_TEMPLATES: dict[str, IsoprenoidTemplate] = {}
_entries = []
for name_type, members in IPL_PIECES.items():
    if name_type == 'group':
        continue
    for struct in members:
        if 'backbone' in struct:
            CORE_VARIANTS[struct['abbreviation']] = CoreVariant.from_json(struct['backbone'], struct['sites'])
            struct['SMILES'] = CORE_VARIANTS[struct['abbreviation']].smiles()
        elif 'block' in struct:
            # isoprenoid core built from isoprene units (isoprenoid_blocks.py)
            BLOCK_SPECS[struct['abbreviation']] = struct['block']
            struct['SMILES'] = block_core_smiles(struct['block'])
        elif 'template' in struct:
            # piece with isoprenoid chains built from isoprene units
            ISOPRENOID_TEMPLATES[struct['abbreviation']] = IsoprenoidTemplate(
                struct['template'], struct['isoprenoid_chains'], struct.get('chain_notation') == 'isoprene units',
                struct.get('chain_head_removed', 0))
            struct['SMILES'] = ISOPRENOID_TEMPLATES[struct['abbreviation']].smiles()
        ABBREVIATIONS.append(struct['abbreviation'])
        GROUPS.append(name_type)
        _entries.append(struct | dict(group=name_type))
DATA_FRAME_IPL_PIECES = pd.DataFrame(_entries)

ABBREVIATION_TO_GROUP: dict[str, str] = dict(zip(ABBREVIATIONS, GROUPS))


def _implicit_chains() -> dict[tuple[str, str], tuple[int, int]]:
    """implicit_chain for every chain placeholder of every piece, keyed by (abbreviation, placeholder symbol)"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')

    out = {}
    for entry in _entries:
        if not any(f'[{p}]' in entry['SMILES'] for p in CHAIN_PLACEHOLDERS):
            continue
        mol = Chem.MolFromSmiles(entry['SMILES'])
        for atom in mol.GetAtoms():
            if atom.GetSymbol() in CHAIN_PLACEHOLDERS:
                out[(entry['abbreviation'], atom.GetSymbol())] = implicit_chain(mol, atom.GetIdx())
    return out


# carbons of chains contained in the pieces for the chain placeholders, e.g. ('CER', 'Rb'): (5, 1)
CORE_IMPLICIT_CHAIN: dict[tuple[str, str], tuple[int, int]] = _implicit_chains()

# cores for which isoprenoid chains are specified in isoprene units instead of carbon atoms (e.g. MK(7:7))
CHAINS_IN_ISOPRENE_UNITS: set[str] = {
    e['abbreviation'] for e in _entries if e.get('chain_notation') == 'isoprene units'
}


def get_entry_by_abbreviation(name: str) -> pd.DataFrame:
    """Row of DATA_FRAME_IPL_PIECES (as a one-row DataFrame) of the piece with the abbreviation, the abbreviation
    must be unique"""
    match = DATA_FRAME_IPL_PIECES.abbreviation == name
    assert match.sum() == 1, f'got {match.sum()} matches for {name}'
    return DATA_FRAME_IPL_PIECES.loc[match, :]


_SMILES: dict[str, str] = {e['abbreviation']: e['SMILES'] for e in _entries}
assert len(_SMILES) == len(_entries), 'abbreviations of package.json must be unique'


def get_smiles(name: str) -> str:
    """SMILES (with placeholders) of the piece with the abbreviation"""
    return _SMILES[name]


def cores_of(backbone: str) -> list[str]:
    """Cores that are variants of the backbone (scaffolds.BACKBONES), e.g. 'glycerol' --> ['DAG', 'DEG', 'AEG']"""
    return [core for core, variant in CORE_VARIANTS.items() if variant.backbone == backbone]


def find_core(backbone: str, **sites: str) -> str:
    """Core with the variants of the sites, e.g. find_core('glycerol', sn1='alkyl', sn2='acyl') --> 'AEG'"""
    wanted = CoreVariant.from_json(backbone, sites)
    found = [core for core, variant in CORE_VARIANTS.items() if variant == wanted]
    if not found:
        raise KeyError(f'no core in package.json is {backbone} with {sites}')
    return found[0]


def pieces_of(groups: tuple[str, ...]) -> dict[str, str]:
    """abbreviation -> SMILES of the pieces in the groups (e.g. HEAD_GROUPS), in the order of package.json"""
    return {e['abbreviation']: e['SMILES'] for g in groups for e in IPL_PIECES[g]}


if __name__ == '__main__':
    DATA_FRAME_IPL_PIECES.loc[:, 'formula'] = DATA_FRAME_IPL_PIECES.SMILES.apply(smiles_to_formula)

    print(get_entry_by_abbreviation('DAG'))
    print(get_smiles('DAG'))
