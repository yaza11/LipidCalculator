"""
Build the lipids of the LIPID MAPS Structure Database (LMSD, SDF download, see databases/lmsd.py) from their
names with Lipid.parse and compare them with the records on the sum formula and the structure (InChIKey
connectivity block, stereochemistry and double bond geometry ignored).

For each record the names are tried in the order common name, abbreviation (sum composition), synonyms, the first one
that can be parsed and built is used. Structures can only agree if the name defines them (e.g. positions of double
bonds, which the building blocks place evenly along the chains), so the formula is the main criterion; a formula
mismatch means that a name is parsed wrongly.

Usage as script (runs in parallel, writes a csv with one row per record):
    python -m tests.test_lmsd path/to/LMSD.sdf [--workers 8] [--sample 5000] [--out lmsd.csv]
The exit code is 1 if a formula does not match.

Usage with pytest (random sample, skipped if the SDF is not available):
    set LIPIDCALCULATOR_LMSD=path/to/LMSD.sdf
    pytest tests/test_lmsd.py
"""
import argparse
import logging
import os
import sys
import time
import warnings
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem, RDLogger

from LipidCalculator.databases.lmsd import candidate_names, read_sdf
from tests.test_ipl_library import normalized_formula

LMSD_ENV_VARIABLE: str = 'LIPIDCALCULATOR_LMSD'
# statuses of records that could be built (see _status)
BUILT: tuple[str, ...] = ('match', 'match (charge state)', 'LMSD inconsistent', 'formula mismatch')
PYTEST_SAMPLE_SIZE: int = 2000


def _status(lipid, name: str, f_db: str) -> str:
    """'match', 'match (charge state)' (e.g. acylcarnitines: the cation, LMSD has the zwitterion),
    'LMSD inconsistent' (the formula that Goslin computes for the name is ours, the structure of the record is another
    one) or 'formula mismatch' (the name is parsed wrongly)"""
    from LipidCalculator.nomenclature.conventions.goslin import sum_formula
    f_lib = normalized_formula(lipid.formula)
    if f_lib == f_db:
        return 'match'
    charge = lipid.composition.charge
    if charge:
        neutral = lipid.composition.composition.copy()
        neutral['H'] = neutral.get('H', 0) - charge
        if ''.join(f'{el}{n}' for el, n in sorted(neutral.items()) if el not in ('+', '-') and n) == f_db:
            return 'match (charge state)'
    goslin = sum_formula(name)
    if goslin is not None and normalized_formula(goslin) == f_lib:
        return 'LMSD inconsistent'
    return 'formula mismatch'


# records with a wrong structure in LMSD that Goslin cannot recognize
KNOWN_LMSD_ERRORS: dict[str, str] = {
    'LMGL02050006': 'GDGT-4 is C86H164O6 (GDGT-0 C86H172O6 with four rings), LMSD has C85H162O6',
}


def check_record(record: dict) -> dict:
    """Parse and build the lipid of an LMSD record and compare it"""
    from LipidCalculator.structures.lipid import Lipid

    row = dict(lm_id=record['lm_id'], common_name=record.get('common_name'),
               abbreviation=record.get('abbreviation'), category=record.get('category'),
               main_class=record.get('main_class'), formula_db=record.get('formula'))
    f_db = normalized_formula(record['formula']) if record.get('formula') else None
    if f_db is None:
        return row | dict(status='invalid database formula')
    error = None
    for kind, name in candidate_names(record):
        try:
            lipid = Lipid.parse(name)
        except Exception:
            continue
        try:
            mol = lipid.mol()
        except Exception as e:
            error = error or f'{name}: {type(e).__name__}: {e}'[:200]
            continue
        row.update(name_used=name, name_kind=kind, pieces=' '.join(lipid.pieces()), name_lib=lipid.name,
                   formula_lib=lipid.formula)
        row['status'] = 'LMSD inconsistent' if record['lm_id'] in KNOWN_LMSD_ERRORS else _status(lipid, name, f_db)
        inchikey = record.get('inchikey')
        row['same_structure'] = None if not inchikey else \
            Chem.MolToInchiKey(mol).split('-')[0] == inchikey.split('-')[0]
        return row
    return row | (dict(status='build error', error=error) if error else dict(status='not supported'))


def _init_worker() -> None:
    warnings.simplefilter('ignore')
    RDLogger.DisableLog('rdApp.*')
    logging.disable(logging.WARNING)


def run(path: str, workers: int = None, sample: int = None, seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Check all (or a random sample of) records in parallel, one row per record"""
    t0 = time.time()
    records = read_sdf(path)
    if sample is not None and sample < len(records):
        records = pd.Series(records).sample(sample, random_state=seed).tolist()
    workers = workers or max(os.cpu_count() - 1, 1)
    if verbose:
        print(f'checking {len(records)} LMSD records with {workers} workers')
    rows = []
    with Pool(workers, initializer=_init_worker) as pool:
        for i, row in enumerate(pool.imap_unordered(check_record, records, chunksize=100), start=1):
            rows.append(row)
            if verbose and i % 10_000 == 0:
                print(f'{i} / {len(records)} ({time.time() - t0:.0f} s)', flush=True)
    if verbose:
        print(f'done in {time.time() - t0:.0f} s')
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> str:
    built = results.status.isin(BUILT)
    match = results.status.str.startswith('match')
    table = results.assign(built=built, match=match,
                           same_structure=results.get('same_structure') == True).groupby(  # noqa: E712
        'main_class').agg(records=('status', 'size'), built=('built', 'sum'), formula_match=('match', 'sum'),
                          same_structure=('same_structure', 'sum'))
    table = table.sort_values('records', ascending=False)
    category = results.assign(built=built, match=match).groupby('category').agg(
        records=('status', 'size'), built=('built', 'sum'), formula_match=('match', 'sum'))
    lines = ['status:', results.status.value_counts().to_string(), '', 'per category:', category.to_string(), '',
             'per main class (40 largest):', table.head(40).to_string(), '']
    failed = results[results.status == 'formula mismatch']
    if len(failed):
        columns = ['lm_id', 'name_used', 'pieces', 'formula_db', 'formula_lib']
        lines += [f'formula mismatch ({len(failed)}), e.g.:', failed[columns].head(30).to_string(index=False), '']
    return '\n'.join(lines)


def failures(results: pd.DataFrame) -> pd.DataFrame:
    """Records whose name is parsed to a lipid with another formula"""
    return results[results.status == 'formula mismatch']


# ---------- pytest ----------
def test_lmsd_sample():
    path = os.environ.get(LMSD_ENV_VARIABLE)
    if not path or not os.path.exists(path):
        import pytest
        pytest.skip(f'set {LMSD_ENV_VARIABLE} to the path of the LMSD SDF')
    results = run(path, workers=min(8, os.cpu_count()), sample=PYTEST_SAMPLE_SIZE, verbose=False)
    failed = failures(results)
    assert failed.empty, summarize(failed)


def main(argv: list[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('sdf', nargs='?', default=os.environ.get(LMSD_ENV_VARIABLE),
                        help=f'path to the LMSD SDF, default: environment variable {LMSD_ENV_VARIABLE}')
    parser.add_argument('--workers', type=int, default=None, help='number of processes (default: CPUs - 1)')
    parser.add_argument('--sample', type=int, default=None, help='check only a random sample of this size')
    parser.add_argument('--seed', type=int, default=0, help='random seed for the sample')
    parser.add_argument('--out', default='lmsd_test.csv', help='csv file with one row per record')
    args = parser.parse_args(argv)
    if not args.sdf:
        parser.error(f'provide the SDF path or set {LMSD_ENV_VARIABLE}')
    results = run(args.sdf, workers=args.workers, sample=args.sample, seed=args.seed)
    results.to_csv(args.out, index=False)
    print(summarize(results))
    print(f'results written to {args.out}')
    return 1 if len(failures(results)) else 0


if __name__ == '__main__':
    sys.exit(main())
