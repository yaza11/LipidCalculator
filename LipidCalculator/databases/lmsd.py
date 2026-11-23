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
"""
import re
from collections import Counter, defaultdict

from LipidCalculator.nomenclature.conventions.goslin import shorthand_key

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
