"""
LIPID MAPS shorthand notation (Liebisch et al., J. Lipid Res. 2020, doi:10.1194/jlr.S120001025), which is also used by
RefMet and MS-DIAL, the standard for bacterial and eukaryotic lipids:
- glycero(phospho)lipids: <class> <sum composition> (species level, e.g. PC 34:1) or <class> <chain>_<chain>
  (molecular species, e.g. PC 16:0_18:1), ether lipids with O- (PC O-16:0_18:1, species PC O-34:1), dialkyl lipids
  with dO- at the species level (archaeol: DG dO-40:0, hydroxyarchaeol: DG dO-40:0;O)
- sphingolipids: <class> <sphingoid base>;O2/<N-acyl chain>, e.g. Cer 18:1;O2/16:0
"""
import re
from functools import lru_cache
from dataclasses import replace

from LipidCalculator.compound_groups.intact_polar_lipids.chains import Chain
from LipidCalculator.compound_groups.intact_polar_lipids.isoprenoid_blocks import is_block_core, parse_block_core
from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import ABBREVIATION_TO_GROUP, CORE_GROUPS, \
    CORE_VARIANTS, chain_targets, cores_of, find_core, get_smiles
from LipidCalculator.compound_groups.intact_polar_lipids.scaffolds import BACKBONES, SPHINGOID_BASES, SphingoidBase
from LipidCalculator.nomenclature import vocabulary
from LipidCalculator.nomenclature.lipid import Lipid, NotSupported

# lookup tables of the class names (see vocabulary.CLASSES)
# reading: class (LIPID MAPS, MS-DIAL, Goslin spellings) -> head groups on DAG/AEG (ether lipids), heads with chains
# (Acyl, APG, ...) take further chains
MSDIAL_GLYCERO: dict[str, list[str]] = vocabulary.class_heads('glycerol')
# other spellings of classes -> the class above
CLASS_ALIASES: dict[str, str] = vocabulary.class_aliases()
# lyso lipids get an empty chain at sn-2
MSDIAL_LYSO: set[str] = set(vocabulary.lyso_classes().values())
# class -> head groups on the ceramide core
MSDIAL_SPHINGO: dict[str, list[str]] = vocabulary.class_heads('sphingoid')
# class with one or two chains on a fixed skeleton -> core
MSDIAL_ACYL: dict[str, str] = vocabulary.skeleton_classes()
CHAIN: str = r'\d+:\d+(?:;(?:\(\d+OH\)|\d*O))*'
# positions (and geometry) of double bonds after a chain, e.g. 20:5(5Z,8Z,11Z,14Z,17Z)
DOUBLE_BOND_POSITIONS = re.compile(r'(\d+:\d+)\((?:\d+[EZ]?,)*\d+[EZ]?\)')
# chains of glycerolipids, oxidized chains (hydroxyl groups) in LIPID MAPS (;O, ;O2) or MS-DIAL notation (;2O)
GLYCERO_CHAIN: str = r'\d+:\d+(?:;(?:\(\d+OH\)|\d*O\d*))*'

# writing: head group (single, None without) -> class of glycero(phospho)lipids and sphingolipids
GLYCERO_CLASS: dict[str | None, str] = vocabulary.class_names('glycerol')
SPHINGO_CLASS: dict[str | None, str] = vocabulary.class_names('sphingoid')
# number of chains of the molecular species (if not two)
GLYCERO_N_CHAINS: dict[str, int] = vocabulary.chain_counts()
# class -> class of its lyso form
LYSO_CLASS: dict[str, str] = vocabulary.lyso_classes()
# glycerol cores (DAG, AEG, DEG)
GLYCEROL_CORES: list[str] = cores_of('glycerol')
# sphingoid cores (CER, DHCER, PCER) -> oxygens of the sphingoid base in the name (;O2, ;O3)
SPHINGO_CORES: dict[str, str] = {
    core: f'O{SPHINGOID_BASES[CORE_VARIANTS[core].variant("base")].n_oxygens}' for core in cores_of('sphingoid')
}
# empty chain (lyso lipids, sphingoid bases)
EMPTY: Chain = Chain(0, 0)


def glycerol_core(sn1: str = 'acyl', sn2: str = 'acyl') -> str:
    """Glycerol core with the linkages (scaffolds.LINKAGES) of the chains, e.g. ('alkyl', 'acyl') --> AEG"""
    return find_core('glycerol', sn1=sn1, sn2=sn2)


def sphingoid_base(core: str) -> SphingoidBase:
    return SPHINGOID_BASES[CORE_VARIANTS[core].variant('base')]


@lru_cache(maxsize=None)
def sphingoid_base_double_bonds(core: str) -> int:
    """Double bonds of the sphingoid base that the core contains (1 for the 4E double bond of sphingosine)"""
    return chain_targets(get_smiles(core))[BACKBONES['sphingoid'].chain_sites.index('base')][1]


@lru_cache(maxsize=None)
def sphingoid_core(n_oxygens: int, double_bonds: int, cls: str) -> str:
    """Core for a sphingoid base with n_oxygens and double_bonds: the sphingoid base with the most double bonds that
    fit (2O: sphingosine, sphinganine without double bond, 3O: phytosphingosine)"""
    if cls == 'SL':
        return 'SL'
    candidates = [core for core in SPHINGO_CORES if sphingoid_base(core).n_oxygens == n_oxygens
                  and sphingoid_base_double_bonds(core) <= double_bonds]
    if not candidates:
        raise NotSupported(f'sphingoid base with {n_oxygens} O')
    return max(candidates, key=sphingoid_base_double_bonds)


def split_sphingoid_sum(n: int, double_bonds: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Sum composition of sphingoid base and N-acyl chain: any valid split gives the same formula, 18 carbons (less
    for short totals) for the sphingoid base with at most one double bond, the remaining double bonds in the N-acyl
    chain if they fit"""
    n_sph = 18 if n >= 20 else max(6, n - 2)
    n_acyl = n - n_sph
    db_sph = min(double_bonds, 1)
    db_acyl = min(double_bonds - db_sph, max(n_acyl - 2, 0))
    return (n_sph, double_bonds - db_acyl), (n_acyl, db_acyl)


def sphingoid_species(core: str, n: int, double_bonds: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Sphingoid base and N-acyl chain of a sum composition on a sphingoid core, written so that the name is read back
    as this core: split_sphingoid_sum, but if that sphingoid base would be read as another core (e.g. 18:1;O2 is
    sphingosine, not sphinganine), the sphingoid base keeps the double bonds of the core and the others go to the
    N-acyl chain; None if they do not fit there"""
    (n_sph, db_sph), (n_acyl, db_acyl) = split_sphingoid_sum(n, double_bonds)
    if sphingoid_core(sphingoid_base(core).n_oxygens, db_sph, '') != core:
        db_sph = sphingoid_base_double_bonds(core)
        db_acyl = double_bonds - db_sph
        if db_acyl > max(n_acyl - 2, 0):
            return None
    return (n_sph, db_sph), (n_acyl, db_acyl)


def lipid_from_pieces(names: list[str], kwargs: dict, family: str) -> Lipid:
    """Heads before the core, chains after it"""
    groups = [ABBREVIATION_TO_GROUP.get(n) for n in names]
    # index of the core
    i_core = next(i for i, g in enumerate(groups) if g in CORE_GROUPS)
    return Lipid(heads=tuple(names[:i_core]), core=names[i_core], chains=tuple(names[i_core + 1:]),
                 core_chains=kwargs.get('core_chains'), core_double_bonds=kwargs.get('core_double_bonds', 0),
                 family=family)


def _oxygen_groups(chains) -> set[str]:
    """Oxygens written as ;O/;2O (without position) do not say which functional group they are (hydroxyl, oxo,
    ester to another chain), see levels.py"""
    return {'oxygen functional groups'} if any(c.hydroxy for c in chains) else set()


def _read_chain(chain: str) -> Chain:
    """Chain in LIPID MAPS (18:1;O2) or MS-DIAL (18:1;2O) notation"""
    try:
        return Chain.from_lipidmaps(chain)
    except ValueError as e:
        raise NotSupported(str(e)) from None


def parse(name: str) -> Lipid:
    """
    parse a name into building blocks a and return a Lipid instance

    Building blocks for names in LIPID MAPS/MS-DIAL notation, e.g. PC 16:0_18:1, Cer 18:1;2O/16:0;(2OH),
    TG 16:0_18:1_18:2, TG 54:3, TG 18:1;O_16:0_18:0, TG 52:3;O2

    Positions and geometry of double bonds (e.g. 18:1(9Z)) are dropped, the building blocks do not define them.
    """
    name = DOUBLE_BOND_POSITIONS.sub(r'\1', name)
    if m := re.fullmatch(r'CoQ(\d+)', name):
        return Lipid(core='UQ', core_chains=f'{m[1]}:{m[1]}', family='MS-DIAL CoQ')
    # capture groups cls and rest (separated by space)
    m = re.fullmatch(r'(?P<cls>[A-Za-z0-9-]+) (?P<rest>.+)', name.strip())
    if m is None:
        raise NotSupported('unknown lipid type')
    cls, rest = CLASS_ALIASES.get(m['cls'], m['cls']), m['rest']
    if '(d' in rest:
        raise NotSupported('isotope labelled standard')
    family = f'MS-DIAL {cls}'
    if cls in MSDIAL_GLYCERO:
        rest = re.sub(r'-SN\d$', '', rest)
        if m := re.fullmatch(r'dO-(\d+):(\d+)(?:;O(\d?))?', rest):
            # dialkyl glycerols: isoprenoid ones are archaeols (the LIPID MAPS notation for archaeol)
            if (int(m[1]), int(m[2])) != (40, 0):
                return Lipid(tuple(MSDIAL_GLYCERO[cls]), glycerol_core('alkyl', 'alkyl'), (f'C{m[1]}:{m[2]}',),
                             family=family)
            n_oh = int(m[3] or 1) if m.group(0).count(';O') else 0
            return Lipid(heads=tuple(MSDIAL_GLYCERO[cls]), core='AR',
                         core_chains=['20:0_20:0', '20:0(OH)_20:0', '20:0(OH)_20:0(OH)'][n_oh], family='archaeol')
        # molecular species with _ (positions unknown) or / (sn-positions known, e.g. TG 16:0/18:1/18:2)
        c = GLYCERO_CHAIN
        if not re.fullmatch(rf'(?:[OP]-)?{c}(?:([_/]){c}(?:\1{c})*)?', rest):
            raise NotSupported(f'unknown {cls} notation')
        ether: bool = rest.startswith(('O-', 'P-'))
        chains = [_read_chain(c) for c in re.split('[_/]', rest[2:] if ether else rest)]
        if rest.startswith('P-'):
            # plasmalogen: vinyl ether, so one more double bond in the ether chain
            chains[0] = replace(chains[0], double_bonds=chains[0].double_bonds + 1)
        if cls in ('CL', 'BMP') and any(c.is_modified for c in chains):
            raise NotSupported(f'oxidized chains of {cls}')
        # a sum composition (single chain) is split over all chain positions when building
        if cls == 'CL' and len(chains) == 2:
            # CL 34:1_36:2: compositions of the two phosphatidyl units, each split into two chains
            chains = [part for c in chains for part in c.split(2)]
        elif cls == 'BMP' and len(chains) == 1:
            # one acyl chain on each glycerol, so a sum composition is split here
            chains = chains[0].split(2)
        unspecified = _oxygen_groups(chains)
        if '/' not in rest and len({str(c) for c in chains}) > 1:
            unspecified.add('sn positions')
        if len(re.split('[_/]', rest)) < len(chains):
            unspecified |= {'chain distribution', 'sn positions'}  # sum compositions split above
        if cls in MSDIAL_LYSO:
            unspecified.add('sn positions')  # LPC 18:1: the chain may be at sn-1 or sn-2
            chains += [EMPTY]
        elif cls == 'BMP':
            # sn-1 of the core glycerol is free
            chains = [EMPTY] + chains
        return Lipid(heads=tuple(MSDIAL_GLYCERO[cls]), core=glycerol_core('alkyl' if ether else 'acyl'),
                     chains=tuple(map(str, chains)), family=family, unspecified=frozenset(unspecified))
    if cls in MSDIAL_SPHINGO:
        heads = list(MSDIAL_SPHINGO[cls])
        extra = []
        # acyl chain on the head group (AHexCer) or at the 3-OH (acyl sphingomyelin)
        if a := re.match(r'\(O-(' + CHAIN + r')\)', rest):
            extra, rest = [_read_chain(a[1])], rest[a.end():]
        if a := re.search(r'\(FA (' + CHAIN + r')\)$', rest):
            extra, rest = [_read_chain(a[1])], rest[:a.start()]
            heads.append('Acyl')
        s = re.fullmatch(r'(\d+):(\d+);(\d?)O(\d?)(?:/(' + CHAIN + r'))?', rest)
        if s is None:
            raise NotSupported(f'unknown {cls} notation')
        # both MS-DIAL (18:1;2O) and LIPID MAPS (18:1;O2) notation
        n, db, n_oxygens = int(s[1]), int(s[2]), int(s[3] or s[4] or 1)
        unspecified = _oxygen_groups(extra)
        if cls == 'SPB':
            acyl = EMPTY
        elif s[5]:
            acyl = _read_chain(s[5])
        else:
            (n, db), (n_acyl, db_acyl) = split_sphingoid_sum(n, db)
            acyl = Chain(n_acyl, db_acyl)
            unspecified.add('chain distribution')  # the split into sphingoid base and N-acyl chain is a representative
        unspecified |= _oxygen_groups([acyl])
        core = sphingoid_core(n_oxygens, db, cls)
        return Lipid(tuple(heads), core, tuple(map(str, (Chain(n, db), acyl, *extra))), family=family,
                     unspecified=frozenset(unspecified))
    if cls in MSDIAL_ACYL:
        if not re.fullmatch(CHAIN + r'(?:/' + CHAIN + r')?', rest):
            raise NotSupported(f'unknown {cls} notation')
        chains = [_read_chain(c) for c in rest.split('/')]
        # N-acyl amino acids with an esterified hydroxy fatty acid: the name does not give the position of the ester
        unspecified = _oxygen_groups(chains) | ({'oxygen functional groups'} if len(chains) > 1 else set())
        return Lipid(core=MSDIAL_ACYL[cls], chains=tuple(map(str, chains)), family=family,
                     unspecified=frozenset(unspecified))
    if cls in ('SE', 'ST'):
        # sterol (ester) skeletons are cores named like the database without the acyl chain
        if (s := re.fullmatch(r'(?P<key>.+?)(?:/|;FA )(?P<chain>' + CHAIN + r')', name)) \
                and ABBREVIATION_TO_GROUP.get(s['key']) in CORE_GROUPS:
            return Lipid(core=s['key'], chains=(str(_read_chain(s['chain'])),), family=family)
        if ABBREVIATION_TO_GROUP.get(name) in CORE_GROUPS:
            return Lipid(core=name, family=family)
        # e.g. names of other conventions with a chain after a space (SE 28:1 18:1)
        raise NotSupported(f'unknown sterol {name}')
    raise NotSupported(f'MS-DIAL class {cls}')


# ---------- formatting ----------
def _archaeol_dialkyl(lipid: Lipid) -> str | None:
    """Sum composition of archaeol cores in LIPID MAPS notation, e.g. dO-40:0;O, None if it cannot be written"""
    from LipidCalculator.nomenclature.archlips import _archaeol_chains
    chains = _archaeol_chains(lipid)
    if chains is None or '(Me)' in chains:
        return None
    n = db = n_oh = 0
    for chain in chains.split('_'):
        m = re.fullmatch(r'(\d+):(\d+)(\(OH\))?', chain)
        if m is None:
            return None
        n, db, n_oh = n + int(m[1]), db + int(m[2]), n_oh + bool(m[3])
    return f'dO-{n}:{db}' + ({0: '', 1: ';O'}.get(n_oh, f';O{n_oh}'))


def name(lipid: Lipid) -> str | None:
    """LIPID MAPS shorthand at the level the building blocks define (sum composition for a single chain, molecular
    species for two chains), None for lipids without LIPID MAPS shorthand"""
    if len(lipid.heads) > 1:
        return None
    head = lipid.heads[0] if lipid.heads else None
    core = lipid.core
    try:
        all_chains = [Chain.parse(c) for c in lipid.chains]
    except ValueError:  # chains the building blocks cannot build
        return None
    chains = all_chains
    if core in GLYCEROL_CORES or core == 'AR' or (is_block_core(core) and parse_block_core(core)[0] == 'AR'):
        if head not in GLYCERO_CLASS:
            return None
        cls = GLYCERO_CLASS[head]
        if core not in GLYCEROL_CORES:
            composition = _archaeol_dialkyl(lipid)
            return None if composition is None else f'{cls} {composition}'
        # O- for ether chains, chains on head groups (e.g. the third chain of TG) are acyl chains
        core_prefixes = [linkage.lipidmaps_prefix for linkage in CORE_VARIANTS[core].chain_variants()]
        prefixes = core_prefixes + [''] * (len(chains) - len(core_prefixes))
        if any(c.is_empty for c in chains):
            if cls not in LYSO_CLASS:
                return None
            cls = LYSO_CLASS[cls]
            prefixes, chains = [p for p, c in zip(prefixes, chains) if not c.is_empty], \
                [c for c in chains if not c.is_empty]
        if not chains:
            return None
        if len(chains) not in (1, GLYCERO_N_CHAINS.get(cls, 2)):
            return None
        if len(chains) == 1:
            # sum composition (of all chain sites, or the only chain of a lyso lipid): O- with one, dO- with two ether
            # chains, the positions of hydroxyl groups are not given
            n_ether = sum(map(bool, core_prefixes if len(all_chains) == 1 else prefixes))
            return f'{cls} {["", "O-", "dO-"][n_ether]}{sum(chains, EMPTY).lipidmaps()}'
        return f'{cls} ' + '_'.join(p + c.lipidmaps() for p, c in zip(prefixes, chains))
    if core in SPHINGO_CORES:
        if head not in SPHINGO_CLASS or len(chains) != 2:
            return None
        sph, acyl = chains
        return f'{SPHINGO_CLASS[head]} {sph.lipidmaps()};{SPHINGO_CORES[core]}/{acyl.lipidmaps()}'
    return None
