from rdkit import Chem
from rdkit.Chem import Mol, Atom, AddHs, BondType

from LipidCalculator.ms2.fragmentation.common import SUPPORTED_HETEROATOMS
from LipidCalculator.drawing.plotting import plot_mol_with_indices
from LipidCalculator.chemistry.mol_utils import has_explicit_hs

SUPPORTED_OTHER_ATOMS = SUPPORTED_HETEROATOMS.copy()
SUPPORTED_OTHER_ATOMS.add('C')


def find_inductive_cleavage_positions(mol: Chem.Mol) -> list[tuple[int, int]]:
    # need heteroatom with charge
    # need atom with single bond to heteroatom
    assert has_explicit_hs(mol)
    possible_inductive_cleavage_positions: list[tuple[int, int]] = []
    for atom in mol.GetAtoms():
        if (atom.GetFormalCharge() <= 0) or (atom.GetSymbol() not in SUPPORTED_HETEROATOMS):
            continue
        for atom_nghbr in atom.GetNeighbors():
            if atom_nghbr.GetSymbol() not in SUPPORTED_OTHER_ATOMS:
                continue
            if atom_nghbr.GetFormalCharge() != 0:
                continue
            if mol.GetBondBetweenAtoms(atom_nghbr.GetIdx(), atom.GetIdx()).GetBondType() != BondType.SINGLE:
                continue
            possible_inductive_cleavage_positions.append((atom_nghbr.GetIdx(), atom.GetIdx()))
    return possible_inductive_cleavage_positions


def cleave_inductive(
        mol: Mol, other_atom_idx: int, hetero_atom_idx: int, plts: bool = False
) -> list[Mol]:
    """
    Split molecules at the specified indices. Assumes that atom 1 is a C and
    atom 2 a heteroatom. Heteroatom will get H atom bonded and a formal charge
    (in reality, it is assumed that heteroatom was protonated before cleavage)

    The other part (with the heteroatom) is considered the neutral loss
    """
    assert has_explicit_hs(mol)
    # Clone the molecule
    rw_mol = Chem.RWMol(Mol(mol))

    # Ensure atom1 is carbon, atom2 is heteroatom
    c_atom: Atom = rw_mol.GetAtomWithIdx(other_atom_idx)
    assert c_atom.GetSymbol() in SUPPORTED_OTHER_ATOMS, \
        f'idx provided for {other_atom_idx=} should be in {SUPPORTED_OTHER_ATOMS} but is {c_atom.GetSymbol()}'

    hetero_atom: Atom = rw_mol.GetAtomWithIdx(hetero_atom_idx)
    assert hetero_atom.GetSymbol() in SUPPORTED_HETEROATOMS, \
        f'Heteroatom of type {hetero_atom.GetSymbol()} not supported (only {SUPPORTED_HETEROATOMS} are supported)'
    assert hetero_atom.GetFormalCharge() > 0, f'Formal charge of heteroatom should be greater than 0'

    # heteroatom gains an electron from the double bond
    hetero_atom.SetFormalCharge(hetero_atom.GetFormalCharge() - 1)
    # C atom gives one electron
    c_atom.SetFormalCharge(c_atom.GetFormalCharge() + 1)
    # Remove the bond
    rw_mol.RemoveBond(c_atom.GetIdx(), hetero_atom.GetIdx())

    if plts:
        plot_mol_with_indices([rw_mol])

    # Sanitize before fragmenting
    Chem.SanitizeMol(rw_mol)

    # Get fragments as separate Mols
    frags = Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=True)
    assert len(frags) == 2
    return [AddHs(f) for f in frags]


if __name__ == "__main__":
    # this is the exact result from https://en.wikipedia.org/wiki/Fragmentation_(mass_spectrometry)
    # mol = AddHs(Chem.MolFromSmiles('CC[O+]CC'))
    mol = AddHs(Chem.MolFromSmiles('[OH3+]'))
    # draw with indices
    plot_mol_with_indices(mol, remove_hs=False)

    print(find_inductive_cleavage_positions(mol))

    frags = cleave_inductive(mol, 1, 2)
    plot_mol_with_indices(frags, remove_hs=False)
