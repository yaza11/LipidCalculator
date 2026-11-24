"""
Kendrick masses and mass defects (CH2 base) of formulas, and of all lipid classes that can be built from the pieces in
pieces.json (see kendrick_overview.py for the plots and tables).

- every core lipid, quinone and carotenoid on its own, and every head (or functional) group on every core with an
  attachment point, built with saturated reference chains (C16:0, the sphingoid base with its double bond). Within a
  class the KMD does not depend on the chain length (CH2 series), see KMD_SHIFTS for other changes
- the ArchLips tetraether cores (isomers grouped by formula), bare and with every head group, here the formula
  change of the head group (determined on archaeol) is added to the core formula instead of building the molecules
- KMD is round(KM) - KM, 'KMD (nominal)' is nominal mass - KM, which does not wrap around at 0.5 (use it to compare
  classes of heavy lipids)
- permanently charged lipids (e.g. acylcarnitines) are given as the ion, without adducts
"""
import logging
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem

from LipidCalculator.chemistry.adduct import Adduct
from LipidCalculator.chemistry.composition import Composition, hill_formula
from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_cores
from LipidCalculator.structures.chains import Chain
from LipidCalculator.structures.build import build_lipid
from LipidCalculator.structures.pieces import PIECES_BY_GROUP, CORE_GROUPS, HEAD_GROUPS, pieces_in_groups
from LipidCalculator.structures.lipid import Lipid
from LipidCalculator.structures.placeholders import chain_placeholders, n_head_attachments

KENDRICK_FACTOR: float = 14.0 / Composition('CH2').mass

ADDUCTS: dict[str, Adduct] = {name: Adduct(name) for name in ('[M+H]+', '[M+NH4]+', '[M+Na]+', '[M-H]-')}

# formula changes within a class, their KMD shifts are given by kmd_shift
KMD_SHIFTS: dict[str, str] = {
    '+CH2 (chain length, methyl)': 'CH2',
    '+C=C, ring or isoprene unit (-H2)': '-H2',
    '+OH (+O)': 'O',
    '+hexose (C6H10O5)': 'C6H10O5',
    '+HPO3': 'HPO3',
    '+SO3': 'SO3',
}

# ---------------------------------------------------------------------------------------------------------------------
# Kendrick masses
# ---------------------------------------------------------------------------------------------------------------------
def nominal_mass(composition) -> int:
    """Nominal mass (most common isotopes) of anything Composition.from_any accepts"""
    table = Chem.GetPeriodicTable()
    return sum(table.GetMostCommonIsotope(el) * n for el, n in Composition.from_any(composition).atoms.items())


def kendrick_factor(base: str = 'CH2') -> float:
    """nominal mass / exact mass of the base unit, e.g. 14 / 14.01565 for CH2"""
    return nominal_mass(base) / Composition(base).mass


def kendrick_mass(mass, base: str = 'CH2'):
    return mass * (KENDRICK_FACTOR if base == 'CH2' else kendrick_factor(base))


def rebase(df: pd.DataFrame, base: str = 'CH2') -> pd.DataFrame:
    """KM, KMD and KMD (nominal) for another base unit, from the CH2 based columns KM and KMD (nominal): the nominal
    mass (KM + KMD (nominal)) does not depend on the base unit"""
    if base == 'CH2':
        return df
    nominal = np.round(df.KM + df['KMD (nominal)'])
    km = kendrick_mass(df.KM / KENDRICK_FACTOR, base)
    return df.assign(KM=km, KMD=kendrick_mass_defect(km), **{'KMD (nominal)': nominal - km})


def kendrick_mass_defect(km):
    """round(KM) - KM (works on numbers, arrays and Series)"""
    return np.round(km) - km


def kmd_shift(change: str) -> float:
    """KMD (nominal) change caused by a formula change"""
    return nominal_mass(change) - kendrick_mass(Composition(change).mass)


def aromaticity_index(c: Counter, modified: bool = False) -> float:
    """AI (or AI_mod with half of the O) of Koch & Dittmar (2006), 0 if not defined"""
    o = c['O'] / 2 if modified else c['O']
    numerator = 1 + c['C'] - o - c['S'] - c['H'] / 2
    denominator = c['C'] - o - c['S'] - c['N'] - c['P']
    return round(numerator / denominator, 4) if numerator > 0 and denominator > 0 else 0.


def formula_properties(composition, mass: float) -> dict:
    """DBE (Composition.DBE), AI, AI_mod, nominal mass, KM, KMD and KMD (nominal) (not rounded) of anything
    Composition.from_any accepts, the Kendrick mass of the given mass (e.g. the m/z of an ion)"""
    composition = Composition.from_any(composition)
    atoms = Counter(composition.atoms)
    km = kendrick_mass(mass)
    nominal = nominal_mass(composition)
    return {'DBE': composition.DBE, 'AI': aromaticity_index(atoms), 'AI_mod': aromaticity_index(atoms, modified=True),
            'nominal mass': nominal, 'KM': km, 'KMD': kendrick_mass_defect(km), 'KMD (nominal)': nominal - km}


def kmd_row(composition: Composition, **meta) -> dict:
    """Formula, masses and KMDs of the neutral (or permanently charged) lipid and its adducts"""
    charge = composition.charge
    m = composition.mz if charge else composition.mass
    props = formula_properties(composition, m)
    row = dict(meta, charge=charge, formula=hill_formula(composition), DBE=props['DBE'], mass=round(m, 6),
               KM=round(props['KM'], 6), KMD=round(props['KMD'], 5))
    row['nominal mass'] = props['nominal mass']
    row['KMD (nominal)'] = round(props['KMD (nominal)'], 5)
    for name, adduct in ADDUCTS.items():
        mz = None if charge else adduct.mz(composition)  # permanently charged: M is already the ion
        row[f'm/z {name}'] = None if mz is None else round(mz, 6)
        row[f'KMD {name}'] = None if mz is None else round(kendrick_mass_defect(kendrick_mass(mz)), 5)
    return row

# ---------------------------------------------------------------------------------------------------------------------
# generated lipid classes
# ---------------------------------------------------------------------------------------------------------------------
def _reference_chains(targets: list[tuple[int, int]]) -> list[str]:
    """Saturated chains (apart from double bonds in the piece), C16 or C18 for sphingoid bases"""
    return [str(Chain(max(16 if n_c < 2 else 18, n_c + 1), n_db)) for n_c, n_db in targets]


def _standard_name(head: str, core: str, chains: list[str]) -> str:
    """Standard name of the reference lipid (e.g. TG 16:0_16:0_16:0 for the Acyl head on DAG), '' if it fails"""
    try:
        return Lipid((head,) if head else (), core, tuple(chains)).name
    except Exception:
        return ''


def class_kmds() -> tuple[pd.DataFrame, pd.DataFrame]:
    """KMDs of all cores and head-core combinations, and the combinations that could not be built"""
    heads = list(pieces_in_groups(HEAD_GROUPS).items())
    rows, failures = [], []
    for group in CORE_GROUPS:
        for entry in PIECES_BY_GROUP[group]:
            core, core_smiles = entry['abbreviation'], entry['SMILES']
            options = [('', None)] + (heads if n_head_attachments(core_smiles) else [])
            for head, head_smiles in options:
                targets = chain_placeholders(core_smiles) + (chain_placeholders(head_smiles) if head_smiles else [])
                chains = _reference_chains(targets)
                names = ([head] if head else []) + [core] + chains
                try:
                    mol = build_lipid(names, split_chain=False, sort_chains=False)
                except Exception as e:
                    failures.append(dict(head=head, core=core, pieces=' '.join(names), error=str(e)[:200]))
                    continue
                rows.append(kmd_row(Composition.from_mol(mol), group=group, head=head, core=core,
                                    n_chains=len(chains), reference=' '.join(names),
                                    name=_standard_name(head, core, chains)))
    return pd.DataFrame(rows), pd.DataFrame(failures)


def head_increments(classes: pd.DataFrame, core: str = 'AR') -> dict[str, Composition]:
    """Formula change caused by each head group, determined on the given core"""
    on_core = classes[classes.core == core].set_index('head').formula
    base = Composition(on_core[''])
    return {head: Composition(formula) - base for head, formula in on_core.items() if head}


def archlips_classes(increments: dict[str, Composition]) -> pd.DataFrame:
    """KMDs of the ArchLips cores (isomers grouped by formula), bare and with each head group"""
    by_formula: dict[str, list[str]] = defaultdict(list)
    for name, smiles in archlips_cores().items():
        mol = Chem.MolFromSmiles(smiles.replace('[Fr]', '[H]'))
        if mol is None:
            logging.warning(f'could not parse SMILES of ArchLips core {name}')
            continue
        by_formula[hill_formula(Composition.from_mol(mol))].append(name)
    rows = []
    for formula, names in by_formula.items():
        names = sorted(names)
        listed = ', '.join(names[:6]) + (f' (+{len(names) - 6})' if len(names) > 6 else '')
        core = Composition(formula)
        for head in ['', *increments]:
            rows.append(kmd_row(core + increments[head] if head else core, head=head, archlips_cores=listed,
                                n_isomers=len(names)))
    return pd.DataFrame(rows)
