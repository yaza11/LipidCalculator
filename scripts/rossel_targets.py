"""
building look-up table for target molecules from Rossel paper
https://www.sciencedirect.com/science/article/pii/S0146638008000715?via%3Dihub#app1

Only using compounds with >= 10 %
Only using 2G-GDGTs before the first >> in ring distribution (so 3 and 2)

Writes the table as a pickle and the input file for cfm-id (see PATH_TABLE and PATH_CFMID_INPUT).
"""
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Mol, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds, \
    remove_placeholder_atoms, get_struct
from LipidCalculator.rdkit.util import mol_from_str

PATH_TABLE = r'C:\Users\Yannick Zander\Nextcloud2\Promotion\T-GUAYMAS\from_lipid_calculator\rossel_target_compounds.pickle'
PATH_CFMID_INPUT = r"C:\Users\Yannick Zander\cfmid\in.txt"

ANME1 = 'ANME-1'
ANME2 = 'ANME-2'
ANME3 = 'ANME-3'
BNME1 = 'bacterial ANME-1'
BNME2 = 'bacterial ANME-2'
BNME3 = 'bacterial ANME-3'

ANME12 = ANME1 + ' & ' + ANME2
BNME12 = BNME1 + ' & ' + BNME2

# use only compounds with >= 10 % as cut-off
organism_to_targets: dict[str, list[str]] = {
    ANME1: ['2G GDGT3', '2G GDGT2'],
    BNME1: ['PE DEG C30:0', 'PE DAG C33:2', 'PE AEG C33:2', 'PE DEG C31:1', 'PE DAG C35:2', 'PE AEG C35:2',
            'PE DAG C32:2', 'PE AEG C32:2'],
    ANME12: ['PG AR', '2G GDGT3', '2G GDGT2', 'P AR'],
    BNME12: ['PE DAG C31:2', 'PE AEG C31:2', 'PE DEG C32:1', 'PE AEG C31:1', 'PE DAG C31:1'],
    ANME2: ['PG OH-AR', 'PE OH-AR', 'PI OH-AR', 'PS OH-AR', 'PG AR', '2G AR'],
    BNME2: ['PE DAG C32:2', 'PE AEG C32:2', 'PG DAG C34:2', 'PG AEG C34:2'],
    ANME3: ['PG OH-AR', 'PS OH-AR'],
    BNME3: ['PDME DAG C32:2', 'PDME AEG C32:2', 'PE DAG C32:2', 'PE AEG C32:2', 'PDME DAG C34:2', 'PDME AEG C34:2']
}

e = 5.485799090441e-4
adduct_masses: dict[str, float] = {
    'M+': -e,
    '[M + H]+': 1.007825 - e,
    '[M + NH4]+': 18.034374 - e,
    '[M + K]+': 38.963708 - e,
    '[M + Na]+': 22.989770 - e,
}

# TODO: workaround for now, head and core are not being split correctly (O should be part of headgroup)
mO = 15.994915


def build(names: list[str]) -> Mol:
    """ipl_automatic_bonds that also accepts hydroxylated cores, e.g. OH-AR (AR with a hydroxyl group at C3)"""
    core_hydroxy = 0
    pieces = []
    for name in names:
        if name.startswith('OH-'):
            name, core_hydroxy = name[3:], 1
        pieces.append(name)
    return ipl_automatic_bonds(pieces, core_hydroxy=core_hydroxy)


def main() -> pd.DataFrame:
    targets_to_organisms: dict[str, set[str]] = {}
    for org, targets in organism_to_targets.items():
        for target in targets:
            targets_to_organisms.setdefault(target, set()).update(org.split(' & '))

    entries: list[dict] = []
    smiles: dict[str, str] = {}
    for target, organisms in targets_to_organisms.items():
        names = target.split()
        mol = build(names)
        head = remove_placeholder_atoms(mol_from_str(get_struct(names[0])))
        core = build(names[1:])

        smiles[target] = Chem.MolToSmiles(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mass = ExactMolWt(mol)
        # head and core masses for MS2 identification through characteristic head group loss
        head_mass = ExactMolWt(head) + mO
        core_mass = ExactMolWt(core) - mO - 1.007825
        for ion_type, ion_mass in adduct_masses.items():
            entries.append(dict(
                name=target,
                smiles=smiles[target],
                formula=formula,
                M=round(mass, 4),
                mz=round(mass + ion_mass, 4),
                ion_type=ion_type,
                head_M=head_mass,
                core_M=core_mass,
                organisms=organisms
            ))

    df = pd.DataFrame(entries)
    df.to_pickle(PATH_TABLE)

    # cfm-id input
    with open(PATH_CFMID_INPUT, 'w') as f:
        for target, smi in smiles.items():
            f.write(f'{target.replace(" ", "-")} {smi}\n')
    return df


if __name__ == '__main__':
    main()
