"""
LIPID MAPS Structure Database (LMSD, Conroy et al., Nucleic Acids Res. 2024, doi:10.1093/nar/gkad896), read from the
SDF download (https://www.lipidmaps.org/databases/lmsd/download, CC BY 4.0, free account required).

Each record has the LIPID MAPS ID, names, the classification (category, main class, sub class, level 4), the sum
composition in shorthand notation (ABBREVIATION, e.g. PC 34:1, Cer 34:1;O2), cross references (PubChem, ChEBI, HMDB,
KEGG, SwissLipids, LipidBank), the organisms it was reported from (NCBI taxonomy IDs) and citations (PubMed IDs).

Lipids are matched
- by structure: same InChIKey connectivity block (first 14 characters, stereochemistry and double bond geometry
  are ignored), match type 'inchikey'
- by sum composition: the LIPID MAPS name of the lipid and the ABBREVIATION of the record are the same species
  (compared with Goslin, see nomenclature/conventions/goslin.py), match type 'sum composition', e.g. PC 34:1 is matched with
  PC 16:0/18:1(9Z), PC 18:1(11Z)/16:0, ...
Lipids without match are classified like the matched lipids of the same lipid class or head groups (infer_classes),
tetraethers by their head groups (tetraether_class).
"""
import re
from collections import Counter, defaultdict
from functools import lru_cache

from rdkit import Chem

from LipidCalculator.structures.pieces import HEAD_GROUPS, pieces_in_groups
from LipidCalculator.nomenclature.conventions.goslin import shorthand_key
from LipidCalculator.nomenclature.vocabulary import CORES_BY_BACKBONE

# SDF field -> column
FIELDS: dict[str, str] = {
    'LM_ID': 'lm_id', 'COMMON_NAME': 'common_name', 'SYSTEMATIC_NAME': 'systematic_name',
    'ABBREVIATION': 'abbreviation', 'SYNONYMS': 'synonyms', 'CATEGORY': 'category', 'MAIN_CLASS': 'main_class',
    'SUB_CLASS': 'sub_class', 'CLASS_LEVEL4': 'class_level4', 'FORMULA': 'formula', 'EXACT_MASS': 'exact_mass',
    'INCHI_KEY': 'inchikey', 'PUBCHEM_CID': 'pubchem_cid', 'CHEBI_ID': 'chebi_id', 'HMDB_ID': 'hmdb_id',
    'KEGG_ID': 'kegg_id', 'SWISSLIPIDS_ID': 'swisslipids_id', 'LIPIDBANK_ID': 'lipidbank_id',
    'TAXONOMY': 'taxonomy', 'CITATION': 'citation',
}
CLASS_LEVELS: tuple[str, ...] = ('category', 'main_class', 'sub_class')
_FIELD = re.compile(r'^> +<([^>]+)>[^\n]*\n(.*?)(?:\n\n|\n?$)', re.M | re.S)


def candidate_names(record: dict) -> list[tuple[str, str]]:
    """(kind, name) to try: common name, abbreviation, synonyms"""
    out = [('common name', record.get('common_name')), ('abbreviation', record.get('abbreviation'))]
    out += [('synonym', s.strip()) for s in (record.get('synonyms') or '').split(';')]
    seen, unique = set(), []
    for kind, name in out:
        if name and name not in seen:
            seen.add(name)
            unique.append((kind, name))
    return unique


def read_sdf(path: str) -> list[dict]:
    """Data fields of the records (molblocks are skipped), '-' (missing) is None"""
    records = []
    with open(path, encoding='utf-8', errors='replace') as f:
        block: list[str] = []
        for line in f:
            if line.startswith('$$$$'):
                records.append(_record(''.join(block)))
                block = []
            else:
                block.append(line)
    return [r for r in records if r.get('lm_id')]


def _record(text: str) -> dict:
    data = text[text.find('\n> ') + 1:] if '\n> ' in text else ''
    out = {}
    for key, value in _FIELD.findall(data):
        if key in FIELDS:
            value = value.strip()
            out[FIELDS[key]] = None if value in ('', '-') else value
    if out.get('exact_mass') is not None:
        out['exact_mass'] = float(out['exact_mass'])
    return out


class LMSD:
    """LMSD records indexed by InChIKey connectivity block and sum composition (Goslin species key)"""

    def __init__(self, path: str):
        self.path = path
        self.entries: dict[str, dict] = {r['lm_id']: r for r in read_sdf(path)}
        self.by_inchikey: dict[str, list[str]] = defaultdict(list)
        self.by_species: dict[str, list[str]] = defaultdict(list)
        for lm_id, r in self.entries.items():
            if r.get('inchikey'):
                self.by_inchikey[r['inchikey'].split('-')[0]].append(lm_id)
            if r.get('abbreviation'):
                self.by_species[shorthand_key(r['abbreviation'])].append(lm_id)

    def matches(self, inchikey: str | None, lipidmaps_name: str | None) -> dict[str, str]:
        """LIPID MAPS ID -> match type ('inchikey' before 'sum composition')"""
        out: dict[str, str] = {}
        if inchikey:
            out.update({lm_id: 'inchikey' for lm_id in self.by_inchikey.get(inchikey.split('-')[0], ())})
        if lipidmaps_name:
            for lm_id in self.by_species.get(shorthand_key(lipidmaps_name), ()):
                out.setdefault(lm_id, 'sum composition')
        return out

    def classification(self, lm_ids) -> tuple[str | None, ...]:
        """Most frequent classification (category, main class, sub class) of the records"""
        counts = Counter(tuple(self.entries[i].get(level) for level in CLASS_LEVELS) for i in lm_ids)
        return counts.most_common(1)[0][0] if counts else (None,) * len(CLASS_LEVELS)


# ---------------------------------------------------------------------------------------------------------------------
# classification of compounds without match
# ---------------------------------------------------------------------------------------------------------------------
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


def infer_classes(annotations: dict[int, dict], compounds: dict[int, tuple[str, str | None, str, str]]) -> None:
    """Classification of the compounds without LMSD match (lm_class_source None) in the LIPID MAPS columns of the
    compounds (id -> lm_category, lm_main_class, lm_sub_class, lm_class_source, ..., changed in place), by their
    lipid class, head groups (space separated or None), core and category (id -> tuple)"""
    # the most frequent classification of the matched compounds of the same lipid class, otherwise of the same head
    # groups on the same backbone (glycerol, sphingoid base, tetraether, ...), there without the sub class, which
    # depends on the core (diacyl/alkyl, dihydro, ...), except for tetraethers; not by the core alone, the head group
    # decides the class (e.g. 2Gly-Archaeol is not a glycerophosphocholine)
    keys = {cid: (lipid_class, (heads, _backbone(core, category)))
            for cid, (lipid_class, heads, core, category) in compounds.items()}
    for level, label in enumerate(('inferred (lipid class)', 'inferred (head groups)')):
        counts: dict[str, Counter] = defaultdict(Counter)
        for cid, u in annotations.items():
            if u['lm_class_source'] in ('inchikey', 'sum composition'):
                counts[keys[cid][level]][(u['lm_category'], u['lm_main_class'], u['lm_sub_class'])] += 1
        for cid, u in annotations.items():
            key = keys[cid][level]
            if u['lm_class_source'] is None and counts.get(key):
                category, main_class, sub_class = counts[key].most_common(1)[0][0]
                if level == 1 and key[1] != 'tetraethers':
                    sub_class = None
                u.update(lm_category=category, lm_main_class=main_class, lm_sub_class=sub_class,
                         lm_class_source=label)
    # tetraethers that are still unclassified (LMSD has only a few): by the head groups, like LMSD classifies them
    for cid, u in annotations.items():
        heads, backbone = keys[cid][1]
        if u['lm_class_source'] is None and backbone == 'tetraethers' \
                and (classification := tetraether_class(heads)) is not None:
            u.update(zip(('lm_category', 'lm_main_class', 'lm_sub_class'), classification),
                     lm_class_source='rule (head groups)')
