"""
Pieces of intact polar lipids (head groups, functional groups, cores, quinones, carotenoids) loaded from
structures/data/pieces.json, with their abbreviations, groups and SMILES (with placeholder atoms, see
PLACEHOLDER_ELEMENTS).

Core families: the variants of the structural backbones (steroids, carotenoids, CORE_FAMILIES) are one family each.
Pieces.json lists some of them; the others are generated (GENERATED_CORES, named by core_names.variant_name) and can
be used like the listed pieces (ABBREVIATIONS, piece_smiles, ...), but are not in PIECES_BY_GROUP. CORE_ALIASES maps
the generated names of listed variants to their abbreviation (e.g. SE 27:1 -> CE).
"""
import os
import json
from functools import lru_cache

import pandas as pd

from dataclasses import dataclass

from rdkit import RDLogger

from LipidCalculator.structures.isoprenoid.cores import isoprenoid_spec_smiles, \
    parse_isoprenoid_chains, attach_isoprenoid_chains
from LipidCalculator.structures.backbones import BACKBONES, CoreVariant
from LipidCalculator.structures.placeholders import chain_placeholders


def smiles_to_formula(smiles):
    """Molecular formula of a SMILES, None if it cannot be parsed"""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return rdMolDescriptors.CalcMolFormula(mol)


# groups of pieces.json whose members are head groups (at most two per molecule)
HEAD_GROUPS: tuple[str, ...] = ('head groups', 'functional groups')
# groups whose members can serve as the core of a molecule (exactly one per molecule)
CORE_GROUPS: tuple[str, ...] = ('core lipids', 'quinones', 'carotenoids')
# classes of the cores (core_class) for selection lists
CORE_CLASS_NAMES: tuple[str, ...] = ('Lipid cores', 'Sterols', 'Quinones', 'Carotenoids')
# families of cores: backbone -> group of pieces.json of its cores
CORE_FAMILIES: dict[str, str] = {'steroid': 'core lipids', 'carotenoid': 'carotenoids'}
CORE_FAMILY_LABELS: dict[str, str] = {
    'steroid': 'Steroids: sterol esters, sterol sulfates, acyl steryl glycosides, bile acids',
    'carotenoid': 'Carotenoids: two halves (end groups)',
}


PIECES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'pieces.json')
with open(PIECES_PATH, 'r', encoding='utf-8') as f:
    PIECES_BY_GROUP: dict[str, str | list] = json.load(f)

ABBREVIATIONS: list[str] = []
GROUPS: list[str] = []
# cores given as variants of a backbone (see backbones.py), their SMILES is built from it
CORE_VARIANTS: dict[str, CoreVariant] = {}
# cores built from isoprene units: abbreviation -> spec of isoprenoid/cores.py
ISOPRENOID_SPECS: dict[str, str] = {}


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
for name_type, members in PIECES_BY_GROUP.items():
    if name_type == 'group':
        continue
    for struct in members:
        if 'backbone' in struct:
            CORE_VARIANTS[struct['abbreviation']] = CoreVariant.from_json(struct['backbone'], struct['sites'])
            struct['SMILES'] = CORE_VARIANTS[struct['abbreviation']].smiles()
        elif 'block' in struct:
            # isoprenoid core built from isoprene units (isoprenoid/cores.py)
            ISOPRENOID_SPECS[struct['abbreviation']] = struct['block']
            struct['SMILES'] = isoprenoid_spec_smiles(struct['block'])
        elif 'template' in struct:
            # piece with isoprenoid chains built from isoprene units
            ISOPRENOID_TEMPLATES[struct['abbreviation']] = IsoprenoidTemplate(
                struct['template'], struct['isoprenoid_chains'], struct.get('chain_notation') == 'isoprene units',
                struct.get('chain_head_removed', 0))
            struct['SMILES'] = ISOPRENOID_TEMPLATES[struct['abbreviation']].smiles()
        ABBREVIATIONS.append(struct['abbreviation'])
        GROUPS.append(name_type)
        _entries.append(struct | dict(group=name_type))

# the variants of the core families that pieces.json does not list
GENERATED_CORES: dict[str, CoreVariant] = {}
# generated name of a listed variant -> its abbreviation
CORE_ALIASES: dict[str, str] = {}


def _generate_family_cores() -> None:
    import itertools
    from LipidCalculator.structures.core_names import variant_name
    listed = {variant: name for name, variant in CORE_VARIANTS.items()}
    for backbone, group in CORE_FAMILIES.items():
        sites = BACKBONES[backbone].sites
        for combination in itertools.product(*(site.variants for site in sites.values())):
            chosen = dict(zip(sites, combination))
            if not BACKBONES[backbone].is_allowed(chosen):
                continue
            variant = CoreVariant.from_json(backbone, chosen)
            name = variant_name(variant)
            if variant in listed:
                if name != listed[variant]:
                    CORE_ALIASES[name] = listed[variant]
                continue
            if name in CORE_VARIANTS or name in GENERATED_CORES or name in ABBREVIATIONS:
                raise ValueError(f'generated name {name} of {variant} is not unique')
            GENERATED_CORES[name] = variant
            ABBREVIATIONS.append(name)
            GROUPS.append(group)
            _entries.append(dict(abbreviation=name, name=name, SMILES=variant.smiles(), group=group, generated=True))
    CORE_VARIANTS.update(GENERATED_CORES)


_generate_family_cores()
PIECES_TABLE = pd.DataFrame(_entries)
PIECES_TABLE['generated'] = PIECES_TABLE['generated'].eq(True)

ABBREVIATION_TO_GROUP: dict[str, str] = dict(zip(ABBREVIATIONS, GROUPS))

# RDKit messages are silenced for the whole package once the pieces are loaded
RDLogger.DisableLog('rdApp.*')


# cores for which isoprenoid chains are specified in isoprene units instead of carbon atoms (e.g. MK(7:7))
CHAINS_IN_ISOPRENE_UNITS: set[str] = {
    e['abbreviation'] for e in _entries if e.get('chain_notation') == 'isoprene units'
}


def piece_entry(name: str) -> pd.DataFrame:
    """Row of PIECES_TABLE (as a one-row DataFrame) of the piece with the abbreviation, the abbreviation
    must be unique"""
    match = PIECES_TABLE.abbreviation == name
    assert match.sum() == 1, f'got {match.sum()} matches for {name}'
    return PIECES_TABLE.loc[match, :]


_SMILES: dict[str, str] = {e['abbreviation']: e['SMILES'] for e in _entries}
assert len(_SMILES) == len(_entries), 'abbreviations of pieces.json must be unique'


def piece_smiles(name: str) -> str:
    """SMILES (with placeholders) of the piece with the abbreviation"""
    return _SMILES[name]


def backbone_cores(backbone: str) -> list[str]:
    """Cores that are variants of the backbone (backbones.BACKBONES), e.g. 'glycerol' --> ['DAG', 'DEG', 'AEG']"""
    return [core for core, variant in CORE_VARIANTS.items() if variant.backbone == backbone]


_CORE_OF_VARIANT: dict[CoreVariant, str] = {}
for _core, _variant in CORE_VARIANTS.items():
    _CORE_OF_VARIANT.setdefault(_variant, _core)


def core_with_sites(backbone: str, **sites: str) -> str:
    """Core with the variants of the sites, e.g. core_with_sites('glycerol', sn1='alkyl', sn2='acyl') --> 'AEG'
    (listed or generated)"""
    wanted = CoreVariant.from_json(backbone, sites)
    if wanted not in _CORE_OF_VARIANT:
        raise KeyError(f'no core in pieces.json is {backbone} with {sites}')
    return _CORE_OF_VARIANT[wanted]


def core_family(core: str) -> str | None:
    """Family (backbone of CORE_FAMILIES) of a core, None for cores without a family"""
    variant = CORE_VARIANTS.get(core)
    return variant.backbone if variant is not None and variant.backbone in CORE_FAMILIES else None


def family_cores(family: str, listed_only: bool = False) -> list[str]:
    """Cores of a family: those of pieces.json first, then the generated ones"""
    listed = [core for core, variant in CORE_VARIANTS.items()
              if variant.backbone == family and core not in GENERATED_CORES]
    return listed if listed_only else listed + [c for c, v in GENERATED_CORES.items() if v.backbone == family]


def resolve_core_alias(name: str) -> str:
    """The abbreviation of a core given by the generated name of a listed variant (e.g. SE 27:1 -> CE), else name"""
    return CORE_ALIASES.get(name, name)


def pieces_in_groups(groups: tuple[str, ...]) -> dict[str, str]:
    """abbreviation -> SMILES of the pieces in the groups (e.g. HEAD_GROUPS), in the order of pieces.json"""
    return {e['abbreviation']: e['SMILES'] for g in groups for e in PIECES_BY_GROUP[g]}


@lru_cache(maxsize=None)
def takes_chains(piece: str) -> bool:
    """Whether chains can be attached to the piece (core or head group with chain placeholders)"""
    return piece in ABBREVIATIONS and bool(chain_placeholders(piece_smiles(piece)))


def core_class(core: str) -> str:
    """Class of a core or core family (CORE_CLASS_NAMES): Quinones, Carotenoids, Sterols (the steroid family), Lipid
    cores for the others"""
    if core in CORE_FAMILIES:
        return 'Sterols' if core == 'steroid' else CORE_FAMILIES[core].capitalize()
    group = ABBREVIATION_TO_GROUP.get(core)
    if group in ('quinones', 'carotenoids'):
        return group.capitalize()
    return 'Sterols' if core_family(core) == 'steroid' else 'Lipid cores'


if __name__ == '__main__':
    PIECES_TABLE.loc[:, 'formula'] = PIECES_TABLE.SMILES.apply(smiles_to_formula)

    print(piece_entry('DAG'))
    print(piece_smiles('DAG'))
