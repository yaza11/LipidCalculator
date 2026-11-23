"""Reference library of the atlas (msIO sqlite database, e.g. ArchLips, MS-DIAL, MP1): its names parsed to building
blocks and matched to the atlas by InChIKey and name."""
import os
import re
import sqlite3
from collections import defaultdict

from rdkit import Chem
from tqdm import tqdm

from LipidCalculator.nomenclature.conventions import archlips, lipidmaps
from LipidCalculator.nomenclature.conventions.archlips import head_abbreviation
from LipidCalculator.structures.isoprenoid.archlips_cores import TETRAETHER_FAMILIES
from LipidCalculator.structures.lipid import Lipid, NotSupported

# used for lookups: spectral library (msIO database) with ArchLips, MP1, MS-DIAL and MSMS-Public entries, and the
# LIPID MAPS Structure Database (SDF download, see databases/lmsd.py); the environment variables (also used by
# the tests in tests/) take precedence over the defaults
REFERENCE_LIBRARY_PATH: str = os.environ.get(
    'LIPIDCALCULATOR_TEST_DB', r"C:\Users\Yannick Zander\Downloads\library_arch_mp1_msdial_jul.sqlite")

# names in the library
_CHAINS_IN_PARENTHESES = re.compile(r'^([^ ()]+)\((\d+:\d+(?:[/_]\d+:\d+)+)\)$')
_DOUBLE_BOND_POSITIONS = re.compile(r'\((?:\d+[EZ]?,?)+\)')
_SPECIES = re.compile(r'^(.+?) ?((?:\d+:\d+[/_])+\d+:\d+)$')
_ISOMER = re.compile(rf'^(.*(?:{"|".join(TETRAETHER_FAMILIES).lower()})-(?:\d|cren))[a-z]$')

# names created with LipidCalculator, e.g. 'PG-DAG 37:3; [M+NH4]+; PG-DAG(11:0/26:3)'
LIPIDCALCULATOR_NAME_RE = re.compile(r'^(?P<head>[\w-]+?)-(?P<core>DAG|AEG|DEG)\s(?P<n>\d+):(?P<db>\d+);\s*\[[^\]]*\][+-]?'
                            r'(?:;\s*[\w-]+\((?P<n1>\d+):(?P<db1>\d+)/(?P<n2>\d+):(?P<db2>\d+)\))?$')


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
