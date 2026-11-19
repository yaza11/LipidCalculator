"""
Create an SQLite database (atlas) that contains IPL compounds with the following information
- names in different conventions (standard, pieces, blocks, ArchLips, LIPID MAPS, trivial, if applicable)
- mass
- formula (and element counts)
- properties: DBE, AI, AI_mod, Kendrick mass, Kendrick mass defect
- SMILES
- InChI and InChIKey
- other sources (entries of the reference library: ArchLips, MS-DIAL, MSMS-Public, MP1)
- references (literature given by the reference library)

COMPOUNDS
=========
All combinations of heads and cores (package.json) within the limits of AtlasSettings:
- cores with chain attachment points (DAG, DEG, AEG, CER, DGTS, CAR, CE, ...): without head group and, if the core can
  take one, with every head group, chains as sum compositions (e.g. PC 34:1), per chain between chain_carbons and
  with up to max_chain_double_bonds (and at most (carbons - 4) / 3 double bonds per chain, methylene-interrupted).
  The sum composition is split over the attachment points like ipl_automatic_bonds does, sphingolipids are given with
  an 18 carbon sphingoid base (lipidmaps.split_sphingoid_sum), so their names are at the species level
- archaeol (AR): every head group, isoprenoid chains of archaeol_chains carbons with 0 to (carbons / 5) double bonds
  each, hydroxyl groups of archaeol_hydroxy
- tetraethers (cores with two attachment points but no chains, e.g. GDGT0, BDGT2, GMGT1, GDD0): every head group,
  the core modifications of tetraether_double_bonds x tetraether_hydroxy x tetraether_methyls; the unmodified cores are
  also combined with a second head group (tetraether_second_heads, the ones that occur in the ArchLips library)
- quinones: isoprenoid side chains of quinone_units isoprene units with 0 to all of them unsaturated
- all other cores (carotenoids, cardiolipin analogues, ...) as they are, with every head group if they can take one
Combinations that cannot be built (e.g. hydroxyl group on a fully unsaturated chain) are listed in the table failures.

TABLES
======
- compounds: one row per compound (name_pieces is unique), sources/ references summarize the library matches
- library_entries: the entries of the reference library that match a compound (by name or InChIKey connectivity)
- library_matches: compound_id, library_id and the kind of match:
    'inchikey'              same InChIKey connectivity block (first 14 characters, stereochemistry ignored)
    'name'                  same name (any convention, case insensitive)
    'name (sum composition)' the library entry is a species of the compound, e.g. PC 16:0_18:1 for PC 34:1
    'name (isomer)'         the library entry is a regioisomer of the ArchLips name, e.g. GDGT-2a for GDGT-2
- lmsd_entries: the records of the LIPID MAPS Structure Database that match a compound (classification, cross
  references, organisms, citations, see compound_groups/lmsd.py)
- lmsd_matches: compound_id, lm_id and the kind of match:
    'inchikey'              same InChIKey connectivity block
    'sum composition'       the LIPID MAPS name of the compound is the sum composition of the record (Goslin)
  the compounds table summarizes them: name_goslin (LIPID MAPS name normalized by Goslin, in Goslin's spelling),
  lm_abbreviation (sum composition as in LMSD, Goslin's spelling for compounds without match),
  lm_category/lm_main_class/lm_sub_class with lm_class_source ('inchikey', 'sum composition' or, for compounds
  without match, 'inferred (lipid class)' or 'inferred (head groups)' from the matched compounds of the same lipid
  class or the same head groups in the same category; tetraethers by a rule on their head groups, 'rule (head
  groups)', see tetraether_class; otherwise empty),
  lm_taxonomy (NCBI taxonomy IDs) and lm_citations (PubMed IDs) of the records with the same structure
- failures: combinations that could not be built, with the error
- settings: the settings used to create the atlas

    python -m LipidCalculator.compound_groups.intact_polar_lipids.create_atlas atlas.db [--library lib.sqlite]
"""
import argparse
import itertools
import json
import logging
import multiprocessing
import os
import re
import sqlite3
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from functools import lru_cache
from datetime import datetime
from typing import Iterator

from rdkit import Chem, RDLogger
from tqdm import tqdm

from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import IPL_PIECES, CHAIN_PLACEHOLDERS, \
    implicit_chain
from LipidCalculator.compound_groups.kendrick_mass_defects import KENDRICK_FACTOR
from LipidCalculator.compound_groups.lmsd import FIELDS, LMSD
from LipidCalculator.nomenclature import Lipid, all_names
from LipidCalculator.nomenclature.archlips import TETRAETHER_PIECE
from LipidCalculator.nomenclature.canonical import core_equivalent, head_aliases
from LipidCalculator.nomenclature.lipidmaps import SPHINGO_CORES, split_sphingoid_sum
from LipidCalculator.nomenclature.shorthand import normalize as normalize_shorthand

logger = logging.getLogger(__name__)

# used for lookups: spectral library (msIO database) with ArchLips, MP1, MS-DIAL and MSMS-Public entries
REFERENCE_LIBRARY: str = r"C:\Users\Yannick Zander\Downloads\library_arch_mp1_msdial_jul.sqlite"
# LIPID MAPS Structure Database (SDF download), see compound_groups/lmsd.py
LMSD_PATH: str = r"C:\Users\Yannick Zander\Downloads\LMSD_sdf\LMSD_sdf\LMSD.sdf"

GROUPS_HEADS: tuple[str, ...] = ('head groups', 'functional groups')
GROUPS_CORES: tuple[str, ...] = ('core lipids', 'quinones', 'carotenoids')
NAME_CONVENTIONS: tuple[str, ...] = ('standard', 'pieces', 'blocks', 'archlips', 'lipidmaps', 'trivial')
TETRAETHER_FAMILIES: str = 'gdgt|bdgt|pdgt|gdd|bdd|pdd|gtgt|gmgt'


@dataclass(frozen=True)
class AtlasSettings:
    """Limits of the combinations (see the module docstring)"""
    # chains of cores with attachment points, per chain
    chain_carbons: tuple[int, int] = (12, 24)
    max_chain_double_bonds: int = 6
    # hydroxyl groups (without position) of the sum composition
    chain_hydroxy: tuple[int, ...] = (0,)
    # archaeol: carbons of the isoprenoid chains and hydroxyl groups
    archaeol_chains: tuple[int, ...] = (20, 25)
    archaeol_hydroxy: tuple[int, ...] = (0, 1)
    # tetraethers: modifications of the biphytanyl chains
    tetraether_double_bonds: tuple[int, ...] = (0, 1, 2)
    tetraether_hydroxy: tuple[int, ...] = (0, 1)
    tetraether_methyls: tuple[int, ...] = (0,)
    # second head groups (other glycerol) of the unmodified tetraethers, those of the ArchLips library
    tetraether_second_heads: tuple[str, ...] = (
        '1G', '2G', 'P', 'PG', 'PE', 'PS', 'PGly', 'Gly-PG', 'MeO', 'Sulfo-2Gly', 'NAcGly', 'NGly', 'GluA', 'G-2Gly',
        'Calditol'
    )
    # quinones: isoprene units of the side chain
    quinone_units: tuple[int, int] = (1, 14)
    # head groups, all of package.json if None
    heads: tuple[str, ...] | None = None


# ---------------------------------------------------------------------------------------------------------------------
# combinations
# ---------------------------------------------------------------------------------------------------------------------
def _chain_targets(smiles: str) -> list[tuple[int, int]]:
    """Carbons and double bonds of the chain contained in the piece for each chain attachment point"""
    mol = Chem.MolFromSmiles(smiles)
    return [implicit_chain(mol, a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() in CHAIN_PLACEHOLDERS]


def _n_attachments(smiles: str) -> int:
    """Attachment points for head groups"""
    return sum(a.GetSymbol() == 'Fr' for a in Chem.MolFromSmiles(smiles).GetAtoms())


def _sum_chain(carbons: int, double_bonds: int, hydroxy: int) -> str:
    return f'C{carbons}:{double_bonds}' + {0: '', 1: ';O'}.get(hydroxy, f';{hydroxy}O')


def _sum_compositions(n_chains: int, settings: AtlasSettings, min_double_bonds: int = 0
                      ) -> Iterator[tuple[int, int, int]]:
    """carbons, double bonds and hydroxyl groups of all chains together, at least the double bonds of the pieces"""
    c_min, c_max = settings.chain_carbons
    for carbons in range(n_chains * c_min, n_chains * c_max + 1):
        max_db = min(n_chains * settings.max_chain_double_bonds, (carbons - 4 * n_chains) // 3)
        for double_bonds in range(min_double_bonds, max_db + 1):
            for hydroxy in settings.chain_hydroxy:
                yield carbons, double_bonds, hydroxy


def _chain_lipids(heads: tuple[str, ...], core: str, targets: list[tuple[int, int]], settings: AtlasSettings
                  ) -> Iterator[Lipid]:
    """targets: carbons and double bonds contained in the pieces for each chain attachment point"""
    n_chains = len(targets)
    for carbons, double_bonds, hydroxy in _sum_compositions(n_chains, settings, sum(db for _, db in targets)):
        if core in SPHINGO_CORES and n_chains == 2:
            # sphingoid base and N-acyl chain like LIPID MAPS names (e.g. Cer 18:1;O2/16:0)
            (c_sph, db_sph), (c_acyl, db_acyl) = split_sphingoid_sum(carbons, double_bonds)
            if core == 'DHCER':
                # sphinganine has no double bond (LIPID MAPS names with 18:1 are parsed as CER)
                db_sph, db_acyl = 0, double_bonds
                if db_acyl > max(c_acyl - 2, 0):
                    continue
            chains = (_sum_chain(c_sph, db_sph, 0), _sum_chain(c_acyl, db_acyl, hydroxy))
        else:
            chains = (_sum_chain(carbons, double_bonds, hydroxy),)
        yield Lipid(heads, core, chains)


def _archaeol_chains(settings: AtlasSettings) -> Iterator[str]:
    """e.g. 20:0_20:0, 20:0_25:1, ..., each chain with up to one double bond per isoprene unit"""
    chains = [(c, db) for c in settings.archaeol_chains for db in range(c // 5 + 1)]
    for (c1, db1), (c2, db2) in itertools.combinations_with_replacement(chains, 2):
        yield f'{c1}:{db1}_{c2}:{db2}'


def _core_supports(core: str, double_bonds: int = 0, hydroxy: int = 0, methyls: int = 0,
                   core_chains: str | None = None) -> bool:
    """Whether the modifications can be applied to the core (e.g. not to cores without biphytanyl chains or hydroxyl
    groups on unsaturated chains)"""
    try:
        Lipid((), core, core_chains=core_chains, core_double_bonds=double_bonds, core_hydroxy=hydroxy,
              core_methyls=methyls).mol()
        return True
    except Exception:
        return False


@lru_cache(maxsize=None)
def _is_symmetric(core: str) -> bool:
    """Whether swapping two (different) head groups gives the same molecule"""
    try:
        return Chem.MolToInchiKey(Lipid(('PG', '1G'), core).mol()) == \
            Chem.MolToInchiKey(Lipid(('1G', 'PG'), core).mol())
    except Exception:
        return False


def iter_lipids(settings: AtlasSettings = AtlasSettings()) -> Iterator[tuple[str, Lipid]]:
    """(category, lipid) of all combinations"""
    heads: list[str] = list(settings.heads) if settings.heads is not None else \
        [e['abbreviation'] for g in GROUPS_HEADS for e in IPL_PIECES[g]]
    heads = [h for h in heads if h not in head_aliases()]
    head_smiles: dict[str, str] = {e['abbreviation']: e['SMILES'] for g in GROUPS_HEADS for e in IPL_PIECES[g]}
    head_targets: dict[str, list[tuple[int, int]]] = {h: _chain_targets(head_smiles[h]) for h in heads}
    # head groups with chains (Acyl, AHex, ...) only on cores with chains, otherwise their chain would stay empty
    heads_without_chains = [h for h in heads if not head_targets[h]]
    second_heads = [head_aliases().get(h, h) for h in settings.tetraether_second_heads if h in head_smiles]
    second_heads = [h for h in dict.fromkeys(second_heads) if not _chain_targets(head_smiles[h])]

    for group in GROUPS_CORES:
        for entry in IPL_PIECES[group]:
            core, smiles = entry['abbreviation'], entry['SMILES']
            if core_equivalent(core):  # a head group on another core (e.g. DGTS = TMHS DAG)
                continue
            core_targets = _chain_targets(smiles)
            n_attachments = _n_attachments(smiles)
            usable = heads if core_targets else heads_without_chains
            head_options: list[tuple[str, ...]] = [()] + ([(h,) for h in usable] if n_attachments else [])

            if core_targets:
                for hs in head_options:
                    targets = core_targets + [t for h in hs for t in head_targets[h]]
                    for lipid in _chain_lipids(hs, core, targets, settings):
                        yield 'chain lipids', lipid
            elif core == 'AR':
                variants = [(chains, oh) for chains in _archaeol_chains(settings) for oh in settings.archaeol_hydroxy
                            if not oh or _core_supports(core, hydroxy=oh, core_chains=chains)]
                for hs in head_options:
                    for chains, oh in variants:
                        yield 'archaeols', Lipid(hs, core, core_chains=chains, core_hydroxy=oh)
            elif n_attachments >= 2 and TETRAETHER_PIECE.fullmatch(core):
                modifications = itertools.product(settings.tetraether_double_bonds, settings.tetraether_hydroxy,
                                                  settings.tetraether_methyls)
                for db, oh, me in modifications:
                    if (db, oh, me) != (0, 0, 0) and not _core_supports(core, db, oh, me):
                        continue
                    for hs in head_options:
                        yield 'tetraethers', Lipid(hs, core, core_double_bonds=db, core_hydroxy=oh,
                                                   core_methyls=me)
                # unmodified cores with two head groups
                symmetric = _is_symmetric(core)
                for h1, h2 in itertools.product(usable, second_heads):
                    # swapped head groups are the same molecule on symmetric cores (e.g. GDGT0)
                    if symmetric and h1 in second_heads and second_heads.index(h1) > second_heads.index(h2):
                        continue
                    yield 'tetraethers', Lipid((h1, h2), core)
            elif group == 'quinones':
                u_min, u_max = settings.quinone_units
                for units in range(u_min, u_max + 1):
                    for db in range(units + 1):
                        yield 'quinones', Lipid((), core, core_chains=f'{units}:{db}')
            else:
                for hs in head_options:
                    yield group, Lipid(hs, core)


# ---------------------------------------------------------------------------------------------------------------------
# compound properties
# ---------------------------------------------------------------------------------------------------------------------
def _quiet() -> None:
    """Silence RDKit and the warnings of the IPL generation (also in the worker processes)"""
    RDLogger.DisableLog('rdApp.*')
    logging.disable(logging.WARNING)
    warnings.simplefilter('ignore')


def _species_fallback(lipid: Lipid) -> Lipid:
    """Split a sum composition so that every chain contains at least the carbons and double bonds of its piece (the
    even split of ipl_automatic_bonds may put a double bond of the core into the wrong chain)"""
    from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import _parse_chain, _spread
    from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import get_smiles

    targets = [t for piece in (lipid.core, *lipid.heads) for t in _chain_targets(get_smiles(piece))]
    carbons, double_bonds, modifications = _parse_chain(lipid.chains[0])
    n_oh = sum(int(m.group(1) or 1) for m in re.finditer(r';(\d*)O(?=;|$)', modifications))
    n = len(targets)
    min_db = [db for _, db in targets]
    dbs = [a + b for a, b in zip(min_db, _spread(double_bonds - sum(min_db), n))]
    return Lipid(lipid.heads, lipid.core, tuple(_sum_chain(c, db, oh) for c, db, oh in
                                                zip(_spread(carbons, n), dbs, _spread(n_oh, n))))


def _nominal_mass(composition: Counter) -> int:
    table = Chem.GetPeriodicTable()
    return sum(table.GetMostCommonIsotope(el) * n for el, n in composition.items())


def aromaticity_index(c: Counter, modified: bool = False) -> float:
    """AI (or AI_mod with half of the O) of Koch & Dittmar (2006), 0 if not defined"""
    o = c['O'] / 2 if modified else c['O']
    numerator = 1 + c['C'] - o - c['S'] - c['H'] / 2
    denominator = c['C'] - o - c['S'] - c['N'] - c['P']
    return round(numerator / denominator, 4) if numerator > 0 and denominator > 0 else 0.


def compound_row(category: str, lipid: Lipid) -> dict:
    """All properties of the lipid for the compounds table"""
    try:
        mol = lipid.mol()
    except AssertionError:
        if len(lipid.chains) != 1:
            raise
        lipid = _species_fallback(lipid)
        mol = lipid.mol()
    try:
        names = all_names(lipid)
    except Exception as e:  # all lipids have a pieces name, the other conventions are optional
        logger.info(f'names of {lipid} failed: {e}')
        from LipidCalculator.nomenclature import pieces
        names = {'standard': pieces.name(lipid), 'pieces': pieces.name(lipid)}

    comp = Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms())
    mass = float(lipid.mass)
    km = mass * KENDRICK_FACTOR
    inchi = Chem.MolToInchi(mol)
    row = {f'name_{k}': names.get(k) for k in NAME_CONVENTIONS}
    row.update(
        category=category,
        lipid_class='-'.join([*lipid.heads, lipid.core]),
        heads=' '.join(lipid.heads) or None,
        core=lipid.core,
        chains=' '.join(lipid.chains) or None,
        core_chains=lipid.core_chains,
        core_double_bonds=lipid.core_double_bonds,
        core_hydroxy=lipid.core_hydroxy,
        core_methyls=lipid.core_methyls,
        formula=lipid.formula,
        mass=round(float(mass), 6),
        charge=Chem.GetFormalCharge(mol),
        **{el: comp[el] for el in 'CHNOPS'},
        other_elements=json.dumps({el: n for el, n in comp.items() if el not in 'CHNOPS'}) or None,
        DBE=comp['C'] - comp['H'] / 2 + (comp['N'] + comp['P']) / 2 + 1,
        AI=aromaticity_index(comp),
        AI_mod=aromaticity_index(comp, modified=True),
        KM=round(km, 6),
        KMD=round(round(km) - km, 6),
        KMD_nominal=round(_nominal_mass(comp) - km, 6),
        smiles=Chem.MolToSmiles(mol),
        inchi=inchi,
        inchikey=Chem.InchiToInchiKey(inchi) if inchi else None,
    )
    if row['other_elements'] == '{}':
        row['other_elements'] = None
    return row


def _build(job: tuple[str, Lipid]) -> tuple[bool, dict]:
    """Worker: (True, row) or (False, failure)"""
    category, lipid = job
    try:
        return True, compound_row(category, lipid)
    except Exception as e:
        from LipidCalculator.nomenclature import pieces
        return False, dict(category=category, pieces=pieces.name(lipid), error=f'{type(e).__name__}: {e}'[:500])


# ---------------------------------------------------------------------------------------------------------------------
# reference library
# ---------------------------------------------------------------------------------------------------------------------
_CHAINS_IN_PARENTHESES = re.compile(r'^([^ ()]+)\((\d+:\d+(?:[/_]\d+:\d+)+)\)$')
_DOUBLE_BOND_POSITIONS = re.compile(r'\((?:\d+[EZ]?,?)+\)')
_SPECIES = re.compile(r'^(.+?) ?((?:\d+:\d+[/_])+\d+:\d+)$')
_ISOMER = re.compile(rf'^(.*(?:{TETRAETHER_FAMILIES})-(?:\d|cren))[a-z]$')


def normalize_name(name: str) -> str:
    """Case insensitive, chain separators / and _ are equal, PE-DAG(16:0/18:1) is PE-DAG 16:0/18:1, MS-DIAL ;2O is
    ;O2, double bond positions (9Z) are removed"""
    name = _DOUBLE_BOND_POSITIONS.sub('', name.strip())
    name = re.sub(r';(\d+)O\b', r';O\1', name)
    if m := _CHAINS_IN_PARENTHESES.match(name):
        name = f'{m[1]} {m[2]}'
    return re.sub(r'\s+', ' ', name).replace('/', '_').lower()


def library_name_keys(name: str) -> list[tuple[str, str]]:
    """(normalized name, match type) of a library name, e.g. 'PE-DAG 34:1; [M+H]+; PE-DAG(16:0/18:1)' or
    'GDGT-2a[M+1]'"""
    name = re.sub(r'\[M\+1]$', '', name or '')
    keys = []
    for part in name.split(';' + ' '):
        if not part or part.startswith('['):  # adduct
            continue
        key = normalize_name(part)
        keys.append((key, 'name'))
        if m := _SPECIES.match(key):  # sum composition of the species
            chains = [tuple(map(int, c.split(':'))) for c in m[2].split('_')]
            keys.append((f'{m[1]} {sum(c for c, _ in chains)}:{sum(db for _, db in chains)}',
                         'name (sum composition)'))
        if m := _ISOMER.match(key):
            keys.append((m[1], 'name (isomer)'))
    return keys


def source_label(annotation_type: str | None, reference: str | None) -> str:
    t = annotation_type or ''
    if t.startswith('Archlips'):
        return 'ArchLips'
    if t.startswith('MSDIAL'):
        return 'MS-DIAL'
    if t.startswith('MSMS-Public'):
        origin = re.search(r'origin=(.+)$', reference or '')
        return f'MSMS-Public ({origin[1].strip()})' if origin else 'MSMS-Public'
    return f'MP1 ({t})'


def clean_reference(reference: str | None) -> str | None:
    """Literature references only (no isotope ratios, spectrum IDs or remarks on in-silico spectra)"""
    if not reference or reference == 'None' or reference.startswith(('[M+1]/[M] ratio', 'theoretical MS2', 'DB#=')):
        return None
    return reference.strip()


class ReferenceLibrary:
    """Entries of the reference library indexed by normalized names and InChIKey connectivity blocks"""
    COLUMNS: tuple[str, ...] = ('id', 'name', 'source', 'annotation_type', 'reference', 'adduct', 'mz',
                                'inchikey_block')

    def __init__(self, path: str):
        self.path = path
        self.entries: dict[int, tuple] = {}
        self.by_name: dict[str, list[tuple[int, str]]] = defaultdict(list)
        self.by_inchikey: dict[str, list[int]] = defaultdict(list)
        self._load()

    def _load(self) -> None:
        query = ('SELECT c.feature_id, c.name_sirius, c.inchi, m.annotation_type, m.annotation_source, '
                 'm.adduct_metaboscape, m.mz_meas FROM compound_candidate c '
                 'JOIN metaboscape_features m ON m.feature_id = c.feature_id')
        blocks: dict[str, str | None] = {}
        with sqlite3.connect(f'file:{self.path}?mode=ro', uri=True) as con:
            n = con.execute('SELECT count(*) FROM compound_candidate').fetchone()[0]
            for fid, name, inchi, a_type, a_source, adduct, mz in tqdm(con.execute(query), total=n,
                                                                      desc='reading reference library'):
                if inchi and inchi not in blocks:
                    key = Chem.InchiToInchiKey(inchi if inchi.startswith('InChI=') else 'InChI=' + inchi)
                    blocks[inchi] = key.split('-')[0] if key else None
                block = blocks.get(inchi) if inchi else None
                self.entries[fid] = (fid, name, source_label(a_type, a_source), a_type, clean_reference(a_source),
                                     adduct, mz, block)
                for key, kind in library_name_keys(name):
                    self.by_name[key].append((fid, kind))
                if block:
                    self.by_inchikey[block].append(fid)

    def matches(self, names: list[str], inchikey: str | None) -> dict[int, str]:
        """library id -> match type, InChIKey matches before name matches before sum composition/ isomer matches"""
        out: dict[int, str] = {}
        if inchikey:
            for fid in self.by_inchikey.get(inchikey.split('-')[0], ()):
                out[fid] = 'inchikey'
        keys = {normalize_name(n) for n in names if n}
        for key in keys:
            for fid, kind in self.by_name.get(key, ()):
                if fid not in out or (out[fid] != 'inchikey' and kind == 'name'):
                    out[fid] = kind
        return out


# ---------------------------------------------------------------------------------------------------------------------
# database
# ---------------------------------------------------------------------------------------------------------------------
COMPOUND_COLUMNS: dict[str, str] = {
    **{f'name_{k}': 'TEXT' for k in NAME_CONVENTIONS},
    'category': 'TEXT', 'lipid_class': 'TEXT', 'heads': 'TEXT', 'core': 'TEXT', 'chains': 'TEXT',
    'core_chains': 'TEXT', 'core_double_bonds': 'INTEGER', 'core_hydroxy': 'INTEGER', 'core_methyls': 'INTEGER',
    'formula': 'TEXT', 'mass': 'REAL', 'charge': 'INTEGER', **{el: 'INTEGER' for el in 'CHNOPS'},
    'other_elements': 'TEXT', 'DBE': 'REAL', 'AI': 'REAL', 'AI_mod': 'REAL', 'KM': 'REAL', 'KMD': 'REAL',
    'KMD_nominal': 'REAL', 'smiles': 'TEXT', 'inchi': 'TEXT', 'inchikey': 'TEXT', 'sources': 'TEXT',
    'refs': 'TEXT',
    # LIPID MAPS: name in the current shorthand notation (Goslin) and as sum composition (like the LMSD abbreviation),
    # classification (and where it comes from), organisms (NCBI taxonomy IDs) and citations (PubMed IDs) of the
    # LMSD records with the same structure
    'name_goslin': 'TEXT', 'lm_abbreviation': 'TEXT', 'lm_category': 'TEXT', 'lm_main_class': 'TEXT',
    'lm_sub_class': 'TEXT', 'lm_class_source': 'TEXT', 'lm_taxonomy': 'TEXT', 'lm_citations': 'TEXT',
}
LMSD_COLUMNS: tuple[str, ...] = tuple(FIELDS.values())
SCHEMA: str = f"""
CREATE TABLE IF NOT EXISTS compounds (
    id INTEGER PRIMARY KEY,
    {', '.join(f'{k} {v}' for k, v in COMPOUND_COLUMNS.items())},
    UNIQUE (name_pieces)
);
CREATE INDEX IF NOT EXISTS idx_compounds_mass ON compounds (mass);
CREATE INDEX IF NOT EXISTS idx_compounds_formula ON compounds (formula);
CREATE INDEX IF NOT EXISTS idx_compounds_name ON compounds (name_standard);
CREATE INDEX IF NOT EXISTS idx_compounds_inchikey ON compounds (inchikey);
CREATE TABLE IF NOT EXISTS failures (category TEXT, pieces TEXT UNIQUE, error TEXT);
CREATE TABLE IF NOT EXISTS library_entries (
    id INTEGER PRIMARY KEY, name TEXT, source TEXT, annotation_type TEXT, reference TEXT, adduct TEXT, mz REAL,
    inchikey_block TEXT
);
CREATE TABLE IF NOT EXISTS library_matches (
    compound_id INTEGER REFERENCES compounds (id), library_id INTEGER REFERENCES library_entries (id),
    match_type TEXT, PRIMARY KEY (compound_id, library_id)
);
CREATE INDEX IF NOT EXISTS idx_library_matches_library ON library_matches (library_id);
CREATE TABLE IF NOT EXISTS lmsd_entries (
    {', '.join(f'{c} TEXT' if c != 'exact_mass' else f'{c} REAL' for c in LMSD_COLUMNS)},
    PRIMARY KEY (lm_id)
);
CREATE TABLE IF NOT EXISTS lmsd_matches (
    compound_id INTEGER REFERENCES compounds (id), lm_id TEXT REFERENCES lmsd_entries (lm_id), match_type TEXT,
    PRIMARY KEY (compound_id, lm_id)
);
CREATE INDEX IF NOT EXISTS idx_lmsd_matches_lm_id ON lmsd_matches (lm_id);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""


def _insert(con: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if not rows:
        return
    columns = list(rows[0])
    con.executemany(f'INSERT OR IGNORE INTO {table} ({", ".join(columns)}) VALUES ({", ".join("?" * len(columns))})',
                    [tuple(r[c] for c in columns) for r in rows])


def generate_compounds(con: sqlite3.Connection, settings: AtlasSettings, n_workers: int, limit: int | None = None,
                       batch_size: int = 2000) -> None:
    """Build all combinations that are not in the database yet and write them"""
    from LipidCalculator.nomenclature import pieces
    done = {r[0] for r in con.execute('SELECT name_pieces FROM compounds UNION SELECT pieces FROM failures')}
    jobs = {}
    for cat, lipid in iter_lipids(settings):  # pieces are canonical (Lipid), so equal lipids have the same name
        if (key := pieces.name(lipid)) not in done:
            jobs.setdefault(key, (cat, lipid))
    jobs = list(jobs.values())
    jobs = jobs[:limit] if limit is not None else jobs
    print(f'{len(jobs)} compounds to build ({len(done)} done before), {Counter(c for c, _ in jobs)}')

    rows, failures = [], []

    def flush():
        _insert(con, 'compounds', rows)
        _insert(con, 'failures', failures)
        con.commit()
        rows.clear()
        failures.clear()

    results = map(_build, jobs) if n_workers <= 1 else None
    pool = multiprocessing.Pool(n_workers, initializer=_quiet) if n_workers > 1 else None
    try:
        if pool is not None:
            results = pool.imap_unordered(_build, jobs, chunksize=32)
        for ok, row in tqdm(results, total=len(jobs), desc='building compounds'):
            (rows if ok else failures).append(row)
            if len(rows) + len(failures) >= batch_size:
                flush()
        flush()
    finally:
        if pool is not None:
            pool.terminate()


def _migrate(con: sqlite3.Connection) -> None:
    """Add the columns of COMPOUND_COLUMNS that an atlas of an earlier version lacks"""
    existing = {r[1] for r in con.execute('PRAGMA table_info(compounds)')}
    for column, kind in COMPOUND_COLUMNS.items():
        if column not in existing:
            con.execute(f'ALTER TABLE compounds ADD COLUMN {column} {kind}')


def match_library(con: sqlite3.Connection, library: ReferenceLibrary) -> None:
    """(Re)write library_entries and library_matches"""
    con.execute('DELETE FROM library_matches')
    con.execute('DELETE FROM library_entries')
    name_columns = ', '.join(f'name_{k}' for k in NAME_CONVENTIONS)
    compounds = con.execute(f'SELECT id, inchikey, {name_columns} FROM compounds').fetchall()
    used: set[int] = set()
    matches = []
    for cid, inchikey, *names in tqdm(compounds, desc='matching reference library'):
        found = library.matches(names, inchikey)
        matches.extend((cid, fid, kind) for fid, kind in found.items())
        used.update(found)
    con.executemany(f'INSERT INTO library_entries VALUES ({", ".join("?" * len(ReferenceLibrary.COLUMNS))})',
                    [library.entries[fid] for fid in sorted(used)])
    con.executemany('INSERT INTO library_matches VALUES (?, ?, ?)', matches)
    con.commit()
    print(f'{len({m[0] for m in matches})} of {len(compounds)} compounds found in the library '
          f'({len(used)} library entries)')


def _join(values, sep: str = '; ') -> str | None:
    out = sorted({v for value in values if value for v in value.split('; ')}, key=lambda v: (len(v), v))
    return sep.join(out) or None


def _backbone(core: str, category: str) -> str:
    """Backbone of the core for the inference of LIPID MAPS classes: glycerol (DAG, DEG, AEG), sphingoid base (CER,
    DHCER, PCER), tetraethers, otherwise the core itself"""
    if core in ('DAG', 'DEG', 'AEG'):
        return 'glycerol'
    if core in SPHINGO_CORES:
        return 'sphingoid base'
    return 'tetraethers' if category == 'tetraethers' else core


# LIPID MAPS classes of tetraethers (category, main class, sub class) as in LMSD
TETRAETHER_CLASSES: dict[str, tuple[str, str, str | None]] = {
    'bare': ('Glycerolipids [GL]', 'Diradylglycerols [GL02]', 'Di-glycerol tetraethers [GL0205]'),
    'glycan': ('Glycerolipids [GL]', 'Diradylglycerols [GL02]', 'Di-glycerol tetraether glycans [GL0206]'),
    'phospho': ('Glycerophospholipids [GP]', 'Di-glycerol tetraether phospholipids (caldarchaeols) [GP18]', None),
    'nonitol phospho': ('Glycerophospholipids [GP]', 'Glycerol-nonitol tetraether phospholipids [GP19]', None),
}


@lru_cache(maxsize=None)
def _head_type(head: str) -> str | None:
    """'phospho' (contains P), 'calditol', 'glycan' (sugar: ring with an O) or None"""
    smiles = next(e['SMILES'] for g in GROUPS_HEADS for e in IPL_PIECES[g] if e['abbreviation'] == head)
    mol = Chem.MolFromSmiles(smiles)
    if any(a.GetSymbol() == 'P' for a in mol.GetAtoms()):
        return 'phospho'
    if 'Calditol' in head:
        return 'calditol'
    rings = mol.GetRingInfo().AtomRings()
    if any(any(mol.GetAtomWithIdx(i).GetSymbol() == 'O' for i in ring) for ring in rings):
        return 'glycan'
    return None


def tetraether_class(heads: str | None) -> tuple[str, str, str | None] | None:
    """LIPID MAPS class of a tetraether by its head groups (space separated), like the records of LMSD: without head
    group GL0205, a phosphate GP18 (GP19 with calditol, the nonitol of GDNTs), otherwise a sugar or calditol GL0206,
    None if the head groups are neither (e.g. MeO, Ac, amines)"""
    if not heads:
        return TETRAETHER_CLASSES['bare']
    types = {_head_type(h) for h in heads.split()}
    if 'phospho' in types:
        return TETRAETHER_CLASSES['nonitol phospho' if 'calditol' in types else 'phospho']
    if types & {'glycan', 'calditol'}:
        return TETRAETHER_CLASSES['glycan']
    return None


def match_lmsd(con: sqlite3.Connection, lmsd: LMSD) -> None:
    """(Re)write lmsd_entries and lmsd_matches and the LIPID MAPS columns of the compounds: the names in shorthand
    notation, the classification of the matched LMSD records (by structure, otherwise by sum composition, otherwise
    the most frequent classification of the matched compounds of the same lipid class or head groups), organisms and
    citations of the records with the same structure"""
    con.execute('DELETE FROM lmsd_matches')
    con.execute('DELETE FROM lmsd_entries')
    compounds = con.execute('SELECT id, inchikey, name_lipidmaps, lipid_class, heads, core, category FROM compounds'
                            ).fetchall()
    used: set[str] = set()
    matches, updates = [], {}
    for cid, inchikey, name, lipid_class, heads, core, category in tqdm(compounds, desc='matching LIPID MAPS (LMSD)'):
        found = lmsd.matches(inchikey, name)
        matches.extend((cid, lm_id, kind) for lm_id, kind in found.items())
        used.update(found)
        by_structure = [i for i, kind in found.items() if kind == 'inchikey']
        source = 'inchikey' if by_structure else 'sum composition' if found else None
        # sum composition as LMSD writes it, Goslin's spelling for lipids that are not in LMSD
        abbreviations = Counter(lmsd.entries[i]['abbreviation'] for i in found if lmsd.entries[i]['abbreviation'])
        updates[cid] = dict(
            name_goslin=normalize_shorthand(name) if name else None,
            lm_abbreviation=abbreviations.most_common(1)[0][0] if abbreviations else
            normalize_shorthand(name, 'species') if name else None,
            **dict(zip(('lm_category', 'lm_main_class', 'lm_sub_class'),
                       lmsd.classification(by_structure or list(found)))),
            lm_class_source=source,
            lm_taxonomy=_join(lmsd.entries[i]['taxonomy'] for i in by_structure),
            lm_citations=_join(lmsd.entries[i]['citation'] for i in by_structure),
            _lipid_class=lipid_class, _heads=(heads, _backbone(core, category)),
        )
    # compounds without matches: the most frequent classification of the matched compounds of the same lipid class,
    # otherwise of the same head groups on the same backbone (glycerol, sphingoid base, tetraether, ...), there
    # without the sub class, which depends on the core (diacyl/alkyl, dihydro, ...), except for tetraethers; not by the
    # core alone, the head group decides the class (e.g. 2Gly-Archaeol is not a glycerophosphocholine)
    for key, label in (('_lipid_class', 'inferred (lipid class)'), ('_heads', 'inferred (head groups)')):
        counts: dict[str, Counter] = defaultdict(Counter)
        for u in updates.values():
            if u['lm_class_source'] in ('inchikey', 'sum composition'):
                counts[u[key]][(u['lm_category'], u['lm_main_class'], u['lm_sub_class'])] += 1
        for u in updates.values():
            if u['lm_class_source'] is None and counts.get(u[key]):
                category, main_class, sub_class = counts[u[key]].most_common(1)[0][0]
                if key == '_heads' and u[key][1] != 'tetraethers':
                    sub_class = None
                u.update(lm_category=category, lm_main_class=main_class, lm_sub_class=sub_class,
                         lm_class_source=label)
    # tetraethers that are still unclassified (LMSD has only a few): by the head groups, like LMSD classifies them
    for u in updates.values():
        if u['lm_class_source'] is None and u['_heads'][1] == 'tetraethers' \
                and (classification := tetraether_class(u['_heads'][0])) is not None:
            u.update(zip(('lm_category', 'lm_main_class', 'lm_sub_class'), classification),
                     lm_class_source='rule (head groups)')
    columns = [c for c in next(iter(updates.values()), {}) if not c.startswith('_')]
    con.executemany(f'UPDATE compounds SET {", ".join(f"{c} = ?" for c in columns)} WHERE id = ?',
                    [(*(u[c] for c in columns), cid) for cid, u in updates.items()])
    placeholders = ", ".join("?" * len(LMSD_COLUMNS))
    con.executemany(f'INSERT INTO lmsd_entries ({", ".join(LMSD_COLUMNS)}) VALUES ({placeholders})',
                    [tuple(lmsd.entries[i].get(c) for c in LMSD_COLUMNS) for i in sorted(used)])
    con.executemany('INSERT INTO lmsd_matches VALUES (?, ?, ?)', matches)
    con.commit()
    sources = Counter(u['lm_class_source'] for u in updates.values())
    print(f'LIPID MAPS: {len({m[0] for m in matches})} of {len(compounds)} compounds matched ({len(used)} LMSD '
          f'records), classification from {dict(sources)}')


def summarize_sources(con: sqlite3.Connection) -> None:
    """sources (reference library sources and LIPID MAPS) and refs (literature of the library) of the compounds"""
    sources: dict[int, set[str]] = defaultdict(set)
    refs: dict[int, set[str]] = defaultdict(set)
    for cid, source, reference in con.execute(
            'SELECT m.compound_id, e.source, e.reference FROM library_matches m '
            'JOIN library_entries e ON e.id = m.library_id'):
        sources[cid].add(source)
        if reference:
            refs[cid].add(reference)
    for cid, kind in con.execute('SELECT DISTINCT compound_id, match_type FROM lmsd_matches'):
        sources[cid].add('LIPID MAPS' if kind == 'inchikey' else 'LIPID MAPS (sum composition)')
    con.execute('UPDATE compounds SET sources = NULL, refs = NULL')
    con.executemany('UPDATE compounds SET sources = ?, refs = ? WHERE id = ?',
                    [('; '.join(sorted(sources[cid])), ' | '.join(sorted(refs[cid])) or None, cid)
                     for cid in sources])
    con.commit()


def create_atlas(path_db: str, settings: AtlasSettings = AtlasSettings(), library: str | None = REFERENCE_LIBRARY,
                 lmsd: str | None = LMSD_PATH, n_workers: int | None = None, overwrite: bool = False,
                 limit: int | None = None) -> None:
    """
    Create (or complete) the atlas at path_db. An existing atlas is completed with the missing combinations (e.g.
    after an interruption or with extended settings), unless overwrite is set. The library and LIPID MAPS matches are
    rewritten.

    library: msIO database of the reference library (None: no lookups)
    lmsd: SDF of the LIPID MAPS Structure Database (None: no LIPID MAPS information)
    n_workers: processes for building the compounds (default: all CPUs but one)
    limit: build at most this many compounds (for testing)
    """
    if overwrite and os.path.exists(path_db):
        os.remove(path_db)
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 1)
    _quiet()
    with sqlite3.connect(path_db) as con:
        con.executescript(SCHEMA)
        _migrate(con)
        generate_compounds(con, settings, n_workers, limit)
        if library is not None:
            match_library(con, ReferenceLibrary(library))
        if lmsd is not None:
            match_lmsd(con, LMSD(lmsd))
        summarize_sources(con)
        con.executemany('INSERT OR REPLACE INTO settings VALUES (?, ?)', [
            ('settings', json.dumps(asdict(settings))),
            ('library', library or ''),
            ('lmsd', lmsd or ''),
            ('created', datetime.now().isoformat(timespec='seconds')),
        ])
        con.commit()
        n_compounds = con.execute('SELECT count(*) FROM compounds').fetchone()[0]
        n_failures = con.execute('SELECT count(*) FROM failures').fetchone()[0]
    print(f'atlas with {n_compounds} compounds ({n_failures} combinations not buildable) written to '
                   f'{os.path.abspath(path_db)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path_db', nargs='?', default=r'C:\Users\Yannick Zander\Downloads\temp_maspim\atlas.db')
    parser.add_argument('--library', default=REFERENCE_LIBRARY, help='reference library (msIO sqlite database)')
    parser.add_argument('--no-library', action='store_true', help='skip the lookups in the reference library')
    parser.add_argument('--lmsd', default=LMSD_PATH, help='LIPID MAPS Structure Database (SDF)')
    parser.add_argument('--no-lmsd', action='store_true', help='skip the LIPID MAPS information')
    parser.add_argument('--workers', type=int, default=None, help='processes (default: CPUs - 1)')
    parser.add_argument('--overwrite', action='store_true', help='start from scratch instead of completing the atlas')
    parser.add_argument('--limit', type=int, default=None, help='build at most this many compounds (testing)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    create_atlas(args.path_db, library=None if args.no_library else args.library,
                 lmsd=None if args.no_lmsd else args.lmsd, n_workers=args.workers,
                 overwrite=args.overwrite, limit=args.limit)
