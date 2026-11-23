"""
Vocabulary of the naming conventions: the names each convention gives to building blocks and combinations of them.

The structure of a lipid is defined by its building blocks (structures/data/pieces.json, isoprenoid/cores.py), this
module only attaches names to them, at the level of the tree of building blocks at which a convention names them:
- HEADS: head groups (ArchLips spells some of them differently, e.g. 1G is Gly)
- CORES: cores (ArchLips quinones and dimeric archaeols)
- CLASSES: head groups on a backbone, e.g. PC on glycerol is the LIPID MAPS class PC (and its lyso form LPC)
- TRIVIAL: whole lipids, e.g. Archaeol, given as a name in another convention

The grammar of the conventions (how a class name and its chains are written, e.g. PC 16:0_18:1 or
PG-Archaeol(20:0_20:0)) is in the modules of the conventions (lipidmaps.py, archlips.py, ...), they derive their
lookup tables from this vocabulary.

For all entries: the first name is the one that is written, all names are read.
"""
from dataclasses import dataclass

from LipidCalculator.structures.pieces import backbone_cores
from LipidCalculator.structures.backbones import BACKBONES as SCAFFOLDS


# ---------------------------------------------------------------------------------------------------------------------
# head groups
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HeadNames:
    head: str  # abbreviation (pieces.json)
    archlips: tuple[str, ...]


# head groups whose ArchLips names are not their abbreviation (all others are the same)
HEADS: tuple[HeadNames, ...] = (
    HeadNames('1G', ('Gly',)),
    HeadNames('2G', ('2Gly',)),
    HeadNames('3G', ('3Gly',)),
    HeadNames('P', ('PA',)),
    HeadNames('TMHS', ('BL',)),
    HeadNames('Ac-2Gly', ('Ac-2Gly', 'AC-2Gly')),
)


# ---------------------------------------------------------------------------------------------------------------------
# cores
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CoreNames:
    core: str  # abbreviation (pieces.json)
    kind: str  # 'quinone' (side chain in isoprene units, e.g. MK(7:7)) or 'dimer' (dimeric archaeol)
    archlips: tuple[str, ...]


CORES: tuple[CoreNames, ...] = (
    # quinones
    CoreNames('MK', 'quinone', ('MK',)),
    CoreNames('DMK', 'quinone', ('DMK',)),
    CoreNames('MMK', 'quinone', ('MMK',)),
    CoreNames('MTK', 'quinone', ('MTK',)),
    CoreNames('BDTQ', 'quinone', ('BDTQ',)),
    CoreNames('CQ', 'quinone', ('CQ',)),
    CoreNames('UQ', 'quinone', ('UQ',)),
    CoreNames('MP', 'quinone', ('MP',)),
    CoreNames('SQ-quinone', 'quinone', ('SQ',)),  # SQ is the sulfoquinovose head group
    CoreNames('PQ', 'quinone', ('PQ',)),
    # cardiolipin analogues and other dimeric archaeols, chains like archaeol, e.g. DGD-PA(20:0_20:0_20:0_20:0)
    CoreNames('S-TeGD-PA', 'dimer', ('S-TeGD-PA',)),
    CoreNames('TeGD-PA', 'dimer', ('TeGD-PA',)),
    CoreNames('S-TGD-PA', 'dimer', ('S-TGD-PA',)),
    CoreNames('S-DGD-PA', 'dimer', ('S-DGD-PA',)),
    CoreNames('S-MGD-PA', 'dimer', ('S-MGD-PA',)),
    CoreNames('TGD-PA', 'dimer', ('TGD-PA',)),
    CoreNames('DGD-PA', 'dimer', ('DGD-PA',)),
    CoreNames('MGD-PA', 'dimer', ('MGD-PA',)),
    CoreNames('BPG', 'dimer', ('BPG',)),
    CoreNames('PGPGP', 'dimer', ('PGPGP',)),
)


# ---------------------------------------------------------------------------------------------------------------------
# lipid classes: head groups on a backbone
# ---------------------------------------------------------------------------------------------------------------------
# backbones (backbones.py) and the cores (pieces.json) that are variants of them, e.g. glycerol: DAG, AEG, DEG (archaeol,
# AR, is a glycerol core too, but built from isoprenoid chains), sphingoid: CER, DHCER, PCER
CORES_BY_BACKBONE: dict[str, tuple[str, ...]] = {backbone: tuple(backbone_cores(backbone)) for backbone in SCAFFOLDS}


@dataclass(frozen=True)
class ClassNames:
    """
    backbone: key of CORES_BY_BACKBONE or the abbreviation of a core with chains (e.g. CE)
    heads: head groups on the backbone
    lipidmaps: LIPID MAPS/ MS-DIAL class names (each is read, the first one is written if write is set)
    aliases: other spellings that are read as the first name
    lyso: class of the lyso form (empty sn-2 position)
    n_chains: chains of the molecular species (e.g. 3 for TG, whose third chain is on the Acyl head group)
    write: whether lipids are named with this class (classes that are only read: their names need a grammar that is
        not implemented for writing, e.g. BMP, CL)
    """
    backbone: str
    heads: tuple[str, ...]
    lipidmaps: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    lyso: str | None = None
    n_chains: int = 2
    write: bool = True


CLASSES: tuple[ClassNames, ...] = (
    # glycero(phospho)lipids, LMSD spellings first, MS-DIAL and Goslin spellings after them
    ClassNames('glycerol', (), ('DG',), lyso='MG'),
    ClassNames('glycerol', ('PC',), ('PC',), lyso='LPC'),
    ClassNames('glycerol', ('PE',), ('PE',), lyso='LPE'),
    ClassNames('glycerol', ('PS',), ('PS',), lyso='LPS'),
    ClassNames('glycerol', ('PG',), ('PG',), lyso='LPG'),
    ClassNames('glycerol', ('PI',), ('PI',), lyso='LPI'),
    ClassNames('glycerol', ('P',), ('PA',), lyso='LPA'),
    ClassNames('glycerol', ('PMeOH',), ('PMeOH',)),  # MS-DIAL (not in LMSD)
    ClassNames('glycerol', ('PEth',), ('PEth', 'PEtOH', 'PEt')),
    ClassNames('glycerol', ('PME',), ('PE-NMe',)),
    ClassNames('glycerol', ('PDME',), ('PE-NMe2',)),
    ClassNames('glycerol', ('1G',), ('MGDG',)),
    ClassNames('glycerol', ('2G',), ('DGDG',)),
    ClassNames('glycerol', ('SQ',), ('SQDG',)),
    ClassNames('glycerol', ('TMHS',), ('DGTS',), lyso='LDGTS'),
    ClassNames('glycerol', ('GluA',), ('DGGA',)),  # MS-DIAL (not in LMSD)
    ClassNames('glycerol', ('DGCC',), ('DGCC',), lyso='LDGCC'),
    ClassNames('glycerol', ('Acyl',), ('TG',), n_chains=3),
    ClassNames('glycerol', ('APG',), ('HBMP',), write=False),
    ClassNames('glycerol', ('APG',), ('BMP',), aliases=('LBPA',), write=False),  # sn-1 of the core glycerol free
    ClassNames('glycerol', ('AGluA',), ('ADGGA',), write=False),
    ClassNames('glycerol', ('PGPA',), ('CL',), write=False),
    # sphingolipids
    ClassNames('sphingoid', (), ('Cer',)),
    ClassNames('sphingoid', ('PC',), ('SM',)),
    ClassNames('sphingoid', ('1G',), ('HexCer',)),
    ClassNames('sphingoid', ('2G',), ('Hex2Cer',)),
    ClassNames('sphingoid', ('3G',), ('Hex3Cer',)),
    ClassNames('sphingoid', ('Sulfo-Gly',), ('SHexCer',)),
    ClassNames('sphingoid', ('P',), ('CerP',)),
    ClassNames('sphingoid', ('GM3',), ('NeuAcHex2Cer', 'GM3', 'Hex2NeuAcCer')),
    ClassNames('sphingoid', ('PI',), ('IPC', 'PI-Cer')),
    ClassNames('sphingoid', ('AHex',), ('AHexCer',), write=False),
    ClassNames('sphingoid', (), ('SPB',), write=False),  # sphingoid base without N-acyl chain
    ClassNames('sphingoid', (), ('SL',), write=False),  # sulfonolipids (core SL)
    # one or two chains on a fixed skeleton (the backbone is the core)
    ClassNames('CE', (), ('CE',), write=False),
    ClassNames('CAR', (), ('CAR',), write=False),
    ClassNames('VAE', (), ('VAE',), write=False),
    ClassNames('NAE', (), ('NAE',), write=False),
    ClassNames('NAGly', (), ('NAGly',), write=False),
    ClassNames('NAGlySer', (), ('NAGlySer',), write=False),
    ClassNames('OL', (), ('NAOrn',), write=False),
)


# ---------------------------------------------------------------------------------------------------------------------
# trivial names of whole lipids
# ---------------------------------------------------------------------------------------------------------------------
# trivial name -> (convention, name), the first trivial name of a structure is written
TRIVIAL: dict[str, tuple[str, str]] = {
    # diethers
    'Archaeol': ('archlips', 'Archaeol(20:0_20:0)'),
    'Hydroxyarchaeol': ('archlips', 'Archaeol(20:0(OH)_20:0)'),
    'OH-Archaeol': ('archlips', 'Archaeol(20:0(OH)_20:0)'),
    'Dihydroxyarchaeol': ('archlips', 'Archaeol(20:0(OH)_20:0(OH))'),
    'Extended archaeol': ('archlips', 'Archaeol(20:0_25:0)'),
    'C20-C25 archaeol': ('archlips', 'Archaeol(20:0_25:0)'),
    'Macrocyclic archaeol': ('lipidcalculator', 'MAR(40:0)'),
    # tetraethers
    'Caldarchaeol': ('archlips', 'GDGT-0'),
    'Crenarchaeol': ('archlips', 'GDGT-Cren'),
    # hydrocarbons
    'Phytane': ('lipidcalculator', 'HT(20:0)'),
    'Pristane': ('lipidcalculator', 'HT(19:0)'),
    'Norpristane': ('lipidcalculator', 'HT(18:0)'),
    'Farnesane': ('lipidcalculator', 'HT(15:0)'),
    'Biphytane': ('lipidcalculator', 'HH(40:0)'),
    'Squalane': ('lipidcalculator', 'TT(30:0)'),
    'Lycopane': ('lipidcalculator', 'TT(40:0)'),
    'Crocetane': ('lipidcalculator', 'TT(20:0)'),
    'PMI': ('lipidcalculator', 'TT(25:0)'),
    '2,6,10,15,19-Pentamethylicosane': ('lipidcalculator', 'TT(25:0)'),
}


# ---------------------------------------------------------------------------------------------------------------------
# lookup tables
# ---------------------------------------------------------------------------------------------------------------------
def archlips_heads() -> dict[str, str]:
    """ArchLips head group name -> abbreviation, for the names that differ"""
    return {name: e.head for e in HEADS for name in e.archlips if name != e.head}


def archlips_head_names() -> dict[str, str]:
    """abbreviation -> ArchLips head group name, for the names that differ"""
    return {e.head: e.archlips[0] for e in HEADS if e.archlips[0] != e.head}


def archlips_core_names(kind: str) -> dict[str, str]:
    """ArchLips core name -> abbreviation of the cores of the kind ('quinone', 'dimer')"""
    return {name: e.core for e in CORES if e.kind == kind for name in e.archlips}


def classes(backbone: str) -> list[ClassNames]:
    return [e for e in CLASSES if e.backbone == backbone]


def class_heads(backbone: str) -> dict[str, list[str]]:
    """LIPID MAPS class (and lyso class) -> head groups, of the classes on the backbone"""
    out = {}
    for e in classes(backbone):
        out.update({name: list(e.heads) for name in e.lipidmaps})
        if e.lyso:
            out[e.lyso] = list(e.heads)
    return out


def class_names(backbone: str) -> dict[str | None, str]:
    """head group (None without) -> LIPID MAPS class that is written, of the classes on the backbone"""
    return {(e.heads[0] if e.heads else None): e.lipidmaps[0] for e in classes(backbone) if e.write}


def lyso_classes() -> dict[str, str]:
    """LIPID MAPS class -> class of its lyso form"""
    return {e.lipidmaps[0]: e.lyso for e in CLASSES if e.lyso}


def chain_counts() -> dict[str, int]:
    """LIPID MAPS class -> number of chains of the molecular species, if not two"""
    return {e.lipidmaps[0]: e.n_chains for e in CLASSES if e.write and e.n_chains != 2}


def class_aliases() -> dict[str, str]:
    """other spelling -> LIPID MAPS class"""
    return {alias: e.lipidmaps[0] for e in CLASSES for alias in e.aliases}


def skeleton_classes() -> dict[str, str]:
    """LIPID MAPS class -> core, for the classes whose backbone is a core (chains on a fixed skeleton)"""
    return {name: e.backbone for e in CLASSES if e.backbone not in CORES_BY_BACKBONE for name in e.lipidmaps}
