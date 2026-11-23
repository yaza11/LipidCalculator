"""
Structures of a lipid library compared at the level their names define (structures/comparison_levels.py): a library structure
and the one built from its name must agree in everything the name defines, positions the name leaves open (e.g. double
bonds of PC 16:0_18:1, ring placement of GDGT-2) may differ, the library and the builder each draw one representative.

Each entry gets the finest level at which both structures agree and the level its name requires. An entry fails if
they do not agree at the required level, unless the difference is a known divergence (KNOWN_DIVERGENCES: the library
and the building blocks draw a structure differently on purpose, e.g. crenarchaeol with parallel glycerols).

Usage as script (runs in parallel, writes a csv with one row per entry):
    python -m tests.test_structure_levels path/to/library.sqlite [--workers 8] [--sample 5000]
The exit code is 1 if an entry fails.

Usage with pytest: the examples below always, a random library sample if LIPIDCALCULATOR_TEST_DB is set.
"""
import argparse
import os
import re
import sqlite3
import sys
import warnings
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem, RDLogger

from LipidCalculator.structures import comparison_levels as levels
from LipidCalculator.structures.lipid import Lipid, NotSupported
from tests.test_ipl_library import DB_ENV_VARIABLE
from LipidCalculator.databases.reference_library import parse_library_name

PYTEST_SAMPLE_SIZE: int = 2000
# (pattern of library names, source, reason): differences that are known and intended
KNOWN_DIVERGENCES: list[tuple[str, str, str]] = [
    (r'^SHexCer ', 'MS-DIAL', 'sulfatides carry the sulfate at C-3 of galactose, the head group piece Sulfo-Gly of '
                              'pieces.json (ArchLips) at C-6: SHexCer needs its own head group piece'),
    (r'^Hex[23]Cer ', 'MS-DIAL', 'MS-DIAL draws the sugars 1->4 linked (lactosylceramide), the head group pieces 2G/3G '
                                 'of pieces.json (ArchLips) are 1->6 linked: these classes need their own pieces'),
    (r'^PC 16:0/24:4\(', 'MSMS-Public', 'the library structure is PC 16:0/20:4 (C44H80NO8P), not the C48 lipid of '
                                       'its name'),
    (r'^Gly-BPG\(', 'ArchLips', 'the ArchLips structure draws the hexose with a free anomeric OH and the CH2OH at C-4, '
                                'unlike the Gly head group of all other ArchLips lipids'),
]


def _known_divergence(name: str, source: str) -> str | None:
    return next((reason for pattern, src, reason in KNOWN_DIVERGENCES
                 if src == source and re.search(pattern, name)), None)


# ---------- comparison ----------
def check_entry(entry: tuple[str, str, str]) -> dict:
    """Compare the library structure of an entry (source, name, SMILES) with the one built from its name"""
    source, name, smiles = entry
    row = dict(source=source, name=name)
    reference = Chem.MolFromSmiles(smiles) if smiles else None
    if reference is None:
        return row | dict(status='invalid library structure')
    try:
        lipid = parse_library_name(name)
    except NotSupported:
        return row | dict(status='not supported')
    except Exception as e:
        return row | dict(status=f'not supported ({type(e).__name__})')
    row['pieces'] = ' '.join(lipid.pieces())
    try:
        ok, common, required = levels.matches_reference(lipid, reference)
    except Exception as e:
        return row | dict(status='build error', error=f'{type(e).__name__}: {e}'[:200])
    row |= dict(common_level=common, required_level=required, open=', '.join(sorted(levels.open_aspects(lipid))))
    if ok:
        return row | dict(status='agrees')
    if reason := _known_divergence(name, source):
        return row | dict(status='known divergence', reason=reason)
    return row | dict(status='differs')


def load_entries(path: str) -> list[tuple[str, str, str]]:
    """Distinct (source, name, SMILES) of a lipid library database"""
    from LipidCalculator.databases.reference_library import library_source
    con = sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)
    try:
        rows = con.execute('SELECT DISTINCT m.annotation_type, m.annotation_source, c.name_sirius, c.smiles '
                           'FROM compound_candidate c JOIN metaboscape_features m ON m.feature_id = c.feature_id '
                           'WHERE c.name_sirius IS NOT NULL').fetchall()
    finally:
        con.close()
    return sorted({(library_source(t, s).split(' (')[0], name, smiles) for t, s, name, smiles in rows})


def _init_worker() -> None:
    warnings.simplefilter('ignore')
    RDLogger.DisableLog('rdApp.*')


def run(path: str, workers: int | None = None, sample: int | None = None, seed: int = 0) -> pd.DataFrame:
    entries = load_entries(path)
    if sample is not None and sample < len(entries):
        entries = pd.Series(entries).sample(sample, random_state=seed).tolist()
    with Pool(workers or max(1, (os.cpu_count() or 2) - 1), initializer=_init_worker) as pool:
        return pd.DataFrame(pool.map(check_entry, entries, chunksize=200))


def summarize(results: pd.DataFrame) -> str:
    lines = ['status:', results.status.value_counts().to_string(), '']
    built = results[results.status.isin(['agrees', 'differs', 'known divergence'])]
    if len(built):
        table = pd.crosstab([built.source, built.required_level], built.common_level.fillna('none'))
        lines += ['finest common level by required level:', table.to_string(), '']
    failed = results[results.status.isin(['differs', 'build error'])]
    if len(failed):
        lines += [f'failures ({len(failed)}), e.g.:', failed.reindex(
            columns=['source', 'name', 'required_level', 'common_level', 'open', 'error']).head(30).to_string(
            index=False)]
    return '\n'.join(lines)


# ---------- pytest ----------
# (name, SMILES drawn differently from the builder, the level at which they must agree)
EXAMPLES: list[tuple[str, str, str]] = [
    # double bonds elsewhere in the chains: open in the name
    ('Cer 18:1;O2/18:1', 'CCCCCCCCCCCCC/C=C/C(O)C(CO)NC(=O)CCCCCCC/C=C\\CCCCCCCC', 'double bond positions open'),
    # sn positions swapped: open with _
    ('PE 18:1_16:0', 'CCCCCCCCCCCCCCCC(=O)OCC(COP(O)(=O)OCCN)OC(=O)CCCCCCCC=CCCCCCCCC', 'counts'),
]


def test_required_levels():
    assert levels.required_level(Lipid.parse('GDGT-0')) == 'structure'
    assert levels.required_level(Lipid.parse('GDGT-2a')) == 'structure'  # modeled regioisomer of ArchLips
    assert levels.required_level(Lipid.parse('2Gly-GDGT-2')) == 'counts'  # ring placement open
    assert levels.required_level(Lipid.parse('Mono-uns-GDGT-2a')) == 'double bond positions open'
    assert levels.required_level(Lipid.parse('OH-GDGT-0')) == 'double bond and hydroxyl positions open'
    assert levels.required_level(Lipid.parse('PC 34:1')) == 'counts'  # sum composition
    assert levels.required_level(Lipid.parse('PC 16:0/18:1')) == 'double bond positions open'
    assert levels.required_level(Lipid.parse('PC 16:0_18:1')) == 'counts'  # sn positions open
    assert levels.required_level(Lipid.parse('SM 34:1;O2')) == 'counts'  # split into base and N-acyl chain
    assert levels.required_level(Lipid.parse('NAGly 10:0/10:0')) == 'counts'  # position of the ester
    assert levels.required_level(Lipid.parse('Cer 18:1;O2/16:0')) == 'structure'
    assert levels.required_level(Lipid.parse('MK(7:7)')) == 'structure'
    assert levels.required_level(Lipid.parse('MK(8:7)')) == 'double bond positions open'


def test_examples():
    for name, smiles, level in EXAMPLES:
        ok, common, required = levels.matches_reference(Lipid.parse(name), Chem.MolFromSmiles(smiles))
        assert ok and required == level, (name, common, required)


def test_representative_aspects():
    # the methyl positions of Homo-Me-GDGTs are drawn but undetermined in the literature
    assert 'methyl positions' in levels.representative_aspects(Lipid.parse('Homo-Me-GDGT-4a'))
    # GDGT-0 has no ring placement to be uncertain about
    assert 'ring placement' not in levels.representative_aspects(Lipid.parse('GDGT-0'))


def test_library_sample():
    path = os.environ.get(DB_ENV_VARIABLE)
    if not path or not os.path.exists(path):
        import pytest
        pytest.skip(f'set {DB_ENV_VARIABLE} to the path of the lipid library database')
    results = run(path, workers=min(8, os.cpu_count()), sample=PYTEST_SAMPLE_SIZE)
    assert not (results.status == 'differs').any(), summarize(results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('database', nargs='?', default=os.environ.get(DB_ENV_VARIABLE))
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--sample', type=int, default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='structure_levels_test.csv')
    args = parser.parse_args(argv)
    if not args.database:
        parser.error(f'provide the database path or set {DB_ENV_VARIABLE}')
    results = run(args.database, args.workers, args.sample, args.seed)
    results.to_csv(args.out, index=False)
    print(summarize(results))
    print(f'results written to {args.out}')
    return 1 if (results.status == 'differs').any() else 0


if __name__ == '__main__':
    if len(sys.argv) > 1:
        sys.exit(main())
    failed = 0
    for test_name, test in list(globals().items()):
        if test_name.startswith('test_') and test_name != 'test_library_sample' and callable(test):
            try:
                test()
                print(f'passed  {test_name}')
            except AssertionError as error:
                failed += 1
                print(f'FAILED  {test_name}\n{error}')
    sys.exit(1 if failed else 0)
