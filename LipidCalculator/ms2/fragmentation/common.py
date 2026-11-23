"""Shared parts of the cleavage mechanisms (alpha.py, inductive.py, sigma.py)."""
from rdkit import Chem
from rdkit.Chem import AddHs, Mol
from rdkit.Chem.rdmolops import SanitizeMol

from LipidCalculator.chemistry.mol_utils import add_one_h_for_atom

PERIODIC_TABLE = Chem.GetPeriodicTable()
SUPPORTED_HETEROATOMS = {
    'O', 'N', 'P', 'S'
}
SUPPORTED_HETEROATOM_NUMS = set(PERIODIC_TABLE.GetAtomicNumber(atom_abbr) for atom_abbr in SUPPORTED_HETEROATOMS)


def two_fragments(rw_mol: Chem.RWMol) -> list[Mol]:
    """The two fragments of a molecule after one bond was removed, with explicit H atoms"""
    frags = Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=True)
    assert len(frags) == 2
    return [AddHs(f) for f in frags]


# SIMPLIFY: bug, add_one_h_for_atom is applied to the original mol on every pass and its result is discarded (only
#  the last added H survives, the radical count is reset anyway); only used by the demo in sigma.py
def post_cleavage_fill_radicals_with_h(mol: Mol):
    rw_mol = Chem.RWMol(mol)
    for atm in rw_mol.GetAtoms():
        n_hs_missing = atm.GetNumRadicalElectrons()
        if n_hs_missing == 0:
            continue
        print('Radicals before:', n_hs_missing)
        for _ in range(n_hs_missing):
            rw_mol, _ = add_one_h_for_atom(mol, atm.GetIdx())
        atm.SetNumRadicalElectrons(0)
        print('Radicals after:', atm.GetNumRadicalElectrons())
    mol_new = rw_mol.GetMol()
    SanitizeMol(mol_new)
    return mol_new
