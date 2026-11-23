"""
Build all lipids of a lipid library database (e.g. library_arch_mp1_msdial_jul.sqlite) with ipl_automatic_bonds and
compare them with the database on the sum formula and the structure (canonical SMILES without stereochemistry).

The names of the database (archaeal library, MS-DIAL library and names generated with LipidCalculator) are mapped to
building blocks by `recipe`. Formulas have to match exactly, structures can differ by conventions (e.g. positions of
double bonds in acyl chains, sugar linkages or the isomer chosen for merged ring isomers of GDGTs).

Usage as script (runs in parallel, writes a csv with one row per lipid):
    python -m tests.test_ipl_library path/to/library.sqlite [--workers 8] [--sample 5000]
        [--out results.csv]
The exit code is 1 if a formula does not match or a supported lipid cannot be built.

Usage with pytest (random sample, skipped if the database is not available):
    set LIPIDCALCULATOR_TEST_DB=path/to/library.sqlite
    pytest tests/test_ipl_library.py
"""
import argparse
import os
import re
import sqlite3
import sys
import time
import warnings
from multiprocessing import Pool

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from LipidCalculator import CompoundDict
from LipidCalculator.structures.build import ipl_automatic_bonds
from LipidCalculator.databases.atlas import GENERATED_NAME, library_lipid  # noqa: F401
from LipidCalculator.structures.lipid import NotSupported

DB_ENV_VARIABLE: str = 'LIPIDCALCULATOR_TEST_DB'
PYTEST_SAMPLE_SIZE: int = 2000

# ---------- mapping of database names to building blocks (atlas.library_lipid) ----------
def recipe(name: str) -> tuple[list[str], dict, str]:
    """Names and keyword arguments for ipl_automatic_bonds and the family of a database name (see library_lipid)"""
    lipid = library_lipid(name)
    return lipid.pieces(), lipid.build_kwargs(), lipid.family


# ---------- comparison ----------
def normalized_formula(formula: str) -> str | None:
    """Formula independent of the order of elements and of charges, None if it cannot be parsed"""
    try:
        composition = CompoundDict(re.sub(r'\d*[+-]$', '', formula.strip())).composition
    except Exception:
        return None
    return ''.join(f'{el}{n}' for el, n in sorted(composition.items()) if el not in ('+', '-') and n != 0)


def canonical_smiles(mol: Chem.Mol) -> str:
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def check_entry(entry: tuple[str, str, str | None]) -> dict:
    """Build the lipid of a database entry (name, formula, SMILES) and compare it"""
    name, formula, smiles = entry
    row = dict(name=name, formula_db=formula)
    f_db = normalized_formula(formula) if isinstance(formula, str) else None
    if f_db is None:
        return row | dict(status='invalid database formula')
    try:
        names, kwargs, row['family'] = recipe(name)
    except NotSupported as e:
        return row | dict(status=f'not supported: {e}')
    except Exception as e:
        return row | dict(status=f'not supported: could not parse name ({type(e).__name__})')
    row['pieces'] = ' '.join(names)
    row['options'] = str(kwargs) if kwargs else ''
    try:
        mol = ipl_automatic_bonds(names, **kwargs)
    except Exception as e:
        return row | dict(status='build error', error=f'{type(e).__name__}: {e}'[:200])
    row['formula_lib'] = re.sub(r'[+-]\d*$', '', rdMolDescriptors.CalcMolFormula(mol))
    row['status'] = 'match' if normalized_formula(row['formula_lib']) == f_db else 'formula mismatch'
    row['smiles_lib'] = Chem.MolToSmiles(mol)
    db_mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles not in ('', '-1') else None
    row['same_structure'] = None if db_mol is None else canonical_smiles(mol) == canonical_smiles(db_mol)
    return row


def _init_worker() -> None:
    warnings.simplefilter('ignore')
    RDLogger.DisableLog('rdApp.*')


def load_database(path: str) -> pd.DataFrame:
    """Unique lipid names with formula and SMILES of a lipid library database"""
    con = sqlite3.connect(f'file:{os.path.abspath(path)}?mode=ro', uri=True)
    try:
        df = pd.read_sql(
            'select c.name_sirius as name, m.formula_metaboscape as formula, c.smiles as smiles '
            'from metaboscape_features m join compound_candidate c on c.feature_id = m.feature_id',
            con
        )
    finally:
        con.close()
    return df[df.name.notna()].drop_duplicates('name').reset_index(drop=True)


def run(path: str, workers: int = None, sample: int = None, seed: int = 0, verbose: bool = True) -> pd.DataFrame:
    """Check all (or a random sample of) entries of the database in parallel, one row per lipid"""
    t0 = time.time()
    df = load_database(path)
    if sample is not None and sample < len(df):
        df = df.sample(sample, random_state=seed)
    entries = list(zip(df.name, df.formula, df.smiles))
    workers = workers or max(os.cpu_count() - 1, 1)
    if verbose:
        print(f'checking {len(entries)} lipids with {workers} workers')
    rows = []
    with Pool(workers, initializer=_init_worker) as pool:
        for i, row in enumerate(pool.imap_unordered(check_entry, entries, chunksize=200), start=1):
            rows.append(row)
            if verbose and i % 50_000 == 0:
                print(f'{i} / {len(entries)} ({time.time() - t0:.0f} s)', flush=True)
    results = pd.DataFrame(rows)
    if verbose:
        print(f'done in {time.time() - t0:.0f} s')
    return results


def summarize(results: pd.DataFrame) -> str:
    lines = ['status:', results.status.value_counts().head(15).to_string(), '']
    built = results[results.status.isin(['match', 'formula mismatch'])]
    if len(built):
        table = built.groupby('family').agg(
            built=('status', 'size'),
            formula_match=('status', lambda s: (s == 'match').sum()),
            with_db_smiles=('same_structure', lambda s: s.notna().sum()),
            same_structure=('same_structure', lambda s: (s == True).sum()),  # noqa: E712
        )
        lines += ['per family:', table.to_string(), '']
    for status in ('formula mismatch', 'build error'):
        failed = results[results.status == status]
        if len(failed):
            columns = ['name', 'pieces', 'formula_db', 'formula_lib', 'error']
            lines += [f'{status} ({len(failed)}), e.g.:',
                      failed.reindex(columns=columns).head(20).to_string(index=False), '']
    return '\n'.join(lines)


def failures(results: pd.DataFrame) -> pd.DataFrame:
    """Lipids that should be supported but have a wrong formula or cannot be built"""
    return results[results.status.isin(['formula mismatch', 'build error'])]


# ---------- pytest ----------
def test_ipl_library_sample():
    path = os.environ.get(DB_ENV_VARIABLE)
    if not path or not os.path.exists(path):
        import pytest
        pytest.skip(f'set {DB_ENV_VARIABLE} to the path of the lipid library database')
    results = run(path, workers=min(8, os.cpu_count()), sample=PYTEST_SAMPLE_SIZE, verbose=False)
    failed = failures(results)
    assert failed.empty, summarize(failed)


def main(argv: list[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('database', nargs='?', default=os.environ.get(DB_ENV_VARIABLE),
                        help=f'path to the lipid library (sqlite), default: environment variable {DB_ENV_VARIABLE}')
    parser.add_argument('--workers', type=int, default=None, help='number of processes (default: CPUs - 1)')
    parser.add_argument('--sample', type=int, default=None, help='check only a random sample of this size')
    parser.add_argument('--seed', type=int, default=0, help='random seed for the sample')
    parser.add_argument('--out', default='ipl_library_test.csv', help='csv file with one row per lipid')
    args = parser.parse_args(argv)
    if not args.database:
        parser.error(f'provide the database path or set {DB_ENV_VARIABLE}')

    results = run(args.database, workers=args.workers, sample=args.sample, seed=args.seed)
    results.to_csv(args.out, index=False)
    print(summarize(results))
    print(f'results written to {args.out}')
    return 1 if len(failures(results)) else 0


if __name__ == '__main__':
    sys.exit(main())
    