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
All combinations of cores, head groups and chains that the rules of assembly_rules.json allow (see assembly.py; the
categories are those of the families of the rules):
- cores with fatty chain sites (DAG, DEG, AEG, CER, CAR, CE, ...): without head group and with every head group,
  chains as sum compositions (e.g. PC 34:1), per chain 12-24 carbons with up to 6 double bonds (methylene-interrupted).
  The sum composition is split over the chain sites like build_lipid does, sphingolipids are given with an 18
  carbon sphingoid base (lipidmaps.split_sphingoid_sum), so their names are at the species level
- archaeols: every head group, isoprenoid chains of 20 or 25 carbons with up to one double bond per isoprene unit,
  0 or 1 hydroxyl group
- tetraethers (GDGT, BDGT, PDGT, GMGT, GTGT, GDD, BDD, PDD with the ring patterns of pieces.json): every head group,
  modifications of the whole core (0-2 double bonds, 0-1 hydroxyl group); the unmodified cores are also combined with
  a second head group (the ones that occur in the ArchLips library)
- quinones: side chains of 1-14 isoprene units with 0 to all of them unsaturated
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
  references, organisms, citations, see databases/lmsd.py)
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
- settings: the rules used to create the atlas, the library, LMSD and the date

    python -m LipidCalculator.databases.atlas atlas.db [--library lib.sqlite]
"""
import argparse
import json
import logging
import multiprocessing
import os
import re
import sqlite3
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime
from typing import Iterator

from rdkit import Chem, RDLogger
from tqdm import tqdm

from LipidCalculator.structures.isoprenoid.archlips_cores import TETRAETHER_FAMILIES
from LipidCalculator.structures.assembly import RULES_FILE, AssemblyRules
from LipidCalculator.structures.chains import Chain, spread
from LipidCalculator.structures.pieces import HEAD_GROUPS, chain_placeholders, \
    pieces_in_groups, piece_smiles
from LipidCalculator.analysis.kendrick import kendrick_mass, kendrick_mass_defect, nominal_mass
from LipidCalculator.databases.lmsd import FIELDS, LMSD
from LipidCalculator.nomenclature import all_names
from LipidCalculator.nomenclature.conventions import archlips, lipidmaps
from LipidCalculator.structures.lipid import Lipid
from LipidCalculator.nomenclature.conventions.archlips import head_abbreviation
from LipidCalculator.structures.lipid import NotSupported
from LipidCalculator.nomenclature.conventions.goslin import normalize as normalize_shorthand
from LipidCalculator.nomenclature.vocabulary import CORES_BY_BACKBONE

logger = logging.getLogger(__name__)

# used for lookups: spectral library (msIO database) with ArchLips, MP1, MS-DIAL and MSMS-Public entries, and the
# LIPID MAPS Structure Database (SDF download, see databases/lmsd.py); the environment variables (also used by
# the tests in tests/) take precedence over the defaults
REFERENCE_LIBRARY_PATH: str = os.environ.get(
    'LIPIDCALCULATOR_TEST_DB', r"C:\Users\Yannick Zander\Downloads\library_arch_mp1_msdial_jul.sqlite")
LMSD_PATH: str = os.environ.get('LIPIDCALCULATOR_LMSD', r"C:\Users\Yannick Zander\Downloads\LMSD_sdf\LMSD_sdf\LMSD.sdf")

NAME_CONVENTIONS: tuple[str, ...] = ('standard', 'pieces', 'blocks', 'archlips', 'lipidmaps', 'trivial')


# ---------------------------------------------------------------------------------------------------------------------
# combinations
# ---------------------------------------------------------------------------------------------------------------------
def iter_lipids(rules: AssemblyRules | None = None) -> Iterator[tuple[str, Lipid]]:
    """(category, lipid) of all combinations that the rules allow (assembly_rules.json, see assembly.py)"""
    yield from (rules or AssemblyRules.load()).walk()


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
    even split of build_lipid may put a double bond of the core into the wrong chain)"""
    targets = [t for piece in (lipid.core, *lipid.heads) for t in chain_placeholders(piece_smiles(piece))]
    chain = Chain.parse(lipid.chains[0])
    n = len(targets)
    min_db = [db for _, db in targets]
    dbs = [a + b for a, b in zip(min_db, spread(chain.double_bonds - sum(min_db), n))]
    return Lipid(lipid.heads, lipid.core, tuple(str(Chain(c, db, hydroxy=oh)) for c, db, oh in
                                                zip(spread(chain.carbons, n), dbs, spread(chain.hydroxy, n))))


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
        from LipidCalculator.nomenclature.conventions import piece_list
        names = {'standard': piece_list.format(lipid), 'pieces': piece_list.format(lipid)}

    comp = Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms())
    mass = float(lipid.mass)
    km = float(kendrick_mass(mass))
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
        KMD=round(float(kendrick_mass_defect(km)), 6),
        KMD_nominal=round(nominal_mass(dict(comp)) - km, 6),
        smiles=Chem.MolToSmiles(mol),
        inchi=inchi,
        inchikey=Chem.InchiToInchiKey(inchi) if inchi else None,
    )
    if row['other_elements'] == '{}':
        row['other_elements'] = None
    row.update(open_aspects=None, representative_aspects=None)
    try:
        from LipidCalculator.structures import comparison_levels
        row['open_aspects'] = ', '.join(sorted(comparison_levels.open_aspects(lipid))) or None
        row['representative_aspects'] = json.dumps(comparison_levels.representative_aspects(lipid)) or None
    except Exception as e:
        logger.info(f'aspects of {lipid} failed: {e}')
    return row


def _build(job: tuple[str, Lipid, str | None]) -> tuple[bool, dict]:
    """Worker: (True, row) or (False, failure)"""
    category, lipid, attested = job
    try:
        return True, compound_row(category, lipid) | dict(attested_sources=attested)
    except Exception as e:
        from LipidCalculator.nomenclature.conventions import piece_list
        return False, dict(category=category, pieces=piece_list.format(lipid), error=f'{type(e).__name__}: {e}'[:500])


# ---------------------------------------------------------------------------------------------------------------------
# reference library
# ---------------------------------------------------------------------------------------------------------------------
_CHAINS_IN_PARENTHESES = re.compile(r'^([^ ()]+)\((\d+:\d+(?:[/_]\d+:\d+)+)\)$')
_DOUBLE_BOND_POSITIONS = re.compile(r'\((?:\d+[EZ]?,?)+\)')
_SPECIES = re.compile(r'^(.+?) ?((?:\d+:\d+[/_])+\d+:\d+)$')
_ISOMER = re.compile(rf'^(.*(?:{"|".join(TETRAETHER_FAMILIES).lower()})-(?:\d|cren))[a-z]$')


def library_match_key(name: str) -> str:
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
        key = library_match_key(part)
        keys.append((key, 'name'))
        if m := _SPECIES.match(key):  # sum composition of the species
            chains = [tuple(map(int, c.split(':'))) for c in m[2].split('_')]
            keys.append((f'{m[1]} {sum(c for c, _ in chains)}:{sum(db for _, db in chains)}',
                         'name (sum composition)'))
        if m := _ISOMER.match(key):
            keys.append((m[1], 'name (isomer)'))
    return keys


# names created with LipidCalculator, e.g. 'PG-DAG 37:3; [M+NH4]+; PG-DAG(11:0/26:3)'
LIPIDCALCULATOR_NAME_RE = re.compile(r'^(?P<head>[\w-]+?)-(?P<core>DAG|AEG|DEG)\s(?P<n>\d+):(?P<db>\d+);\s*\[[^\]]*\][+-]?'
                            r'(?:;\s*[\w-]+\((?P<n1>\d+):(?P<db1>\d+)/(?P<n2>\d+):(?P<db2>\d+)\))?$')


def parse_library_name(name: str) -> Lipid:
    """Lipid of a database name (ArchLips names, MS-DIAL names or names generated with LipidCalculator), raises
    NotSupported"""
    # isotopologues have the same formula
    name = re.sub(r'\[M\+\d\]$', '', name)
    # e.g. 'MK8:8; [M+NH4]+; MK(8:8)', the last part is the lipid name
    if (m := re.fullmatch(r'[^;]+;\s*\[[^\]]*\][+-]?;\s*(?P<lipid>[^;]+)', name)) and not LIPIDCALCULATOR_NAME_RE.match(name):
        name = m['lipid'].strip()
    if m := LIPIDCALCULATOR_NAME_RE.match(name):
        heads = () if m['head'] == 'C' else (head_abbreviation(m['head']),)
        if m['n1'] is not None:
            chains = (f'C{m["n1"]}:{m["db1"]}', f'C{m["n2"]}:{m["db2"]}')
        else:
            chains = (f'C{m["n"]}:{m["db"]}',)
        return Lipid(heads, m['core'], chains, parsed_as='LipidCalculator')
    try:
        return archlips.parse(name)
    except NotSupported:
        return lipidmaps.parse(name)


def library_source(annotation_type: str | None, reference: str | None) -> str:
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
                self.entries[fid] = (fid, name, library_source(a_type, a_source), a_type, clean_reference(a_source),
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
        keys = {library_match_key(n) for n in names if n}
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
    # aspects of the structure that the name leaves open and those that are only representative (aspect -> reason, see
    # structures/comparison_levels.py), sources that attest the combination (see attestation.py)
    'open_aspects': 'TEXT', 'representative_aspects': 'TEXT', 'attested_sources': 'TEXT',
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


def _attested_sources(rules: AssemblyRules, lipids: list[Lipid]) -> list[str | None]:
    """Sources (comma separated) of the attested path of each lipid, None if it is not attested or no attestation is
    available"""
    from LipidCalculator.structures.attestation import ATTESTATION_FILE, Attestation,         AttestedRules, assembly_path
    if isinstance(rules, AttestedRules):
        attestation = rules.attestation
    elif os.path.exists(ATTESTATION_FILE):
        attestation = Attestation.load()
    else:
        return [None] * len(lipids)
    if attestation.chain_mode != rules.chain_mode:
        return [None] * len(lipids)
    plain = AssemblyRules(rules.data, rules.chain_mode)
    out = []
    for lipid in lipids:
        path = assembly_path(plain, lipid)
        found = None if isinstance(path, str) else attestation.paths.get(path)
        out.append(', '.join(sorted(found)) if found else None)
    return out


def build_compounds(con: sqlite3.Connection, rules: AssemblyRules, n_workers: int, limit: int | None = None,
                       batch_size: int = 2000) -> None:
    """Build all combinations that are not in the database yet and write them"""
    from LipidCalculator.nomenclature.conventions import piece_list
    done = {r[0] for r in con.execute('SELECT name_pieces FROM compounds UNION SELECT pieces FROM failures')}
    jobs = {}
    for cat, lipid in iter_lipids(rules):  # pieces are canonical (Lipid), so equal lipids have the same name
        if (key := piece_list.format(lipid)) not in done:
            jobs.setdefault(key, (cat, lipid))
    jobs = list(jobs.values())
    jobs = jobs[:limit] if limit is not None else jobs
    # the sources that attest each compound (see attestation.py), if the attested combinations are available
    attested = _attested_sources(rules, [lipid for _, lipid in jobs])
    jobs = [(cat, lipid, src) for (cat, lipid), src in zip(jobs, attested)]
    print(f'{len(jobs)} compounds to build ({len(done)} done before), {Counter(c for c, _, _ in jobs)}')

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
    DHCER, PCER), see vocabulary.CORES_BY_BACKBONE, tetraethers, otherwise the core itself"""
    # return backbone type if core is one of the entries of that backbone or None
    if backbone := next(
            (b for b, cores in CORES_BY_BACKBONE.items() if core in cores), None
    ):
        return backbone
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
    smiles = pieces_in_groups(HEAD_GROUPS)[head]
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


def build_atlas(path_db: str, rules: AssemblyRules | None = None, library: str | None = REFERENCE_LIBRARY_PATH,
                 lmsd: str | None = LMSD_PATH, n_workers: int | None = None, overwrite: bool = False,
                 limit: int | None = None) -> None:
    """
    Create (or complete) the atlas at path_db. An existing atlas is completed with the missing combinations (e.g.
    after an interruption or with extended rules), unless overwrite is set. The library and LIPID MAPS matches are
    rewritten.

    rules: which pieces are combined (default: assembly_rules.json)
    library: msIO database of the reference library (None: no lookups)
    lmsd: SDF of the LIPID MAPS Structure Database (None: no LIPID MAPS information)
    n_workers: processes for building the compounds (default: all CPUs but one)
    limit: build at most this many compounds (for testing)
    """
    if overwrite and os.path.exists(path_db):
        os.remove(path_db)
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 1)
    rules = rules or AssemblyRules.load()
    _quiet()
    with sqlite3.connect(path_db) as con:
        con.executescript(SCHEMA)
        _migrate(con)
        build_compounds(con, rules, n_workers, limit)
        if library is not None:
            match_library(con, ReferenceLibrary(library))
        if lmsd is not None:
            match_lmsd(con, LMSD(lmsd))
        summarize_sources(con)
        con.executemany('INSERT OR REPLACE INTO settings VALUES (?, ?)', [
            ('rules', json.dumps(rules.data)),
            ('attestation', json.dumps(dict(sources=sorted(rules.sources) if rules.sources else 'all',
                                            relax=sorted(rules.relax))) if hasattr(rules, 'relax') else 'none'),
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
    parser.add_argument('--rules', default=RULES_FILE, help='rules of the combinations (see assembly.py)')
    parser.add_argument('--attested', action='store_true',
                        help='only attested combinations (strict mode, see attestation.py)')
    parser.add_argument('--sources', nargs='+', default=None,
                        help='sources that attest a combination (default: all), e.g. LMSD MSMS-Public')
    parser.add_argument('--relax', nargs='+', default=(), choices=('heads', 'chains', 'modifications'),
                        help='with --attested: these steps from the rules (relaxed mode)')
    parser.add_argument('--library', default=REFERENCE_LIBRARY_PATH, help='reference library (msIO sqlite database)')
    parser.add_argument('--no-library', action='store_true', help='skip the lookups in the reference library')
    parser.add_argument('--lmsd', default=LMSD_PATH, help='LIPID MAPS Structure Database (SDF)')
    parser.add_argument('--no-lmsd', action='store_true', help='skip the LIPID MAPS information')
    parser.add_argument('--workers', type=int, default=None, help='processes (default: CPUs - 1)')
    parser.add_argument('--overwrite', action='store_true', help='start from scratch instead of completing the atlas')
    parser.add_argument('--limit', type=int, default=None, help='build at most this many compounds (testing)')
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(message)s')
    rules = AssemblyRules.load(args.rules)
    if args.attested:
        from LipidCalculator.structures.attestation import Attestation, AttestedRules
        rules = AttestedRules(rules, Attestation.load(), sources=args.sources, relax=args.relax)
    build_atlas(args.path_db, rules, library=None if args.no_library else args.library,
                 lmsd=None if args.no_lmsd else args.lmsd, n_workers=args.workers,
                 overwrite=args.overwrite, limit=args.limit)
