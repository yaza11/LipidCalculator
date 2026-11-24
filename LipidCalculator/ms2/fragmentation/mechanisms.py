"""Cleavage mechanisms on molecules with explicit H atoms: alpha, inductive and sigma cleavage.

Each mechanism has a finder (find_*_cleavage_positions, the atom index pairs it applies to) and a cleaver (cleave_*,
the two fragments after the cleavage at such a pair).
"""
from rdkit import Chem
from rdkit.Chem import Mol, Atom, AddHs, BondType

from LipidCalculator.chemistry.mol_utils import bump_bond_order, has_explicit_hs

PERIODIC_TABLE = Chem.GetPeriodicTable()
SUPPORTED_HETEROATOMS = {
    'O', 'N', 'P', 'S'
}
SUPPORTED_HETEROATOM_NUMS = set(PERIODIC_TABLE.GetAtomicNumber(atom_abbr) for atom_abbr in SUPPORTED_HETEROATOMS)

SUPPORTED_OTHER_ATOMS = SUPPORTED_HETEROATOMS.copy()
SUPPORTED_OTHER_ATOMS.add('C')


def two_fragments(rw_mol: Chem.RWMol) -> list[Mol]:
    """The two fragments of a molecule after one bond was removed, with explicit H atoms"""
    frags = Chem.GetMolFrags(rw_mol, asMols=True, sanitizeFrags=True)
    assert len(frags) == 2
    return [AddHs(f) for f in frags]


# alpha cleavage: radical on functional group initiates sigma bond cleavage on alpha carbon
def find_alpha_cleavage_positions(mol: Chem.Mol) -> list[tuple[int, int]]:
    # need heteroatom with radical and charge
    # need alpha carbon next to it
    # need another carbon next to alpha carbon
    assert has_explicit_hs(mol)

    possible_alpha_cleavage_positions: list[tuple[int, int]] = []
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        # atom with charge must be heteroatom with radical
        if (atom.GetNumRadicalElectrons() == 0) or (atom.GetFormalCharge() <= 0) or (
                atom.GetSymbol() not in SUPPORTED_HETEROATOMS):
            continue
        # next atom must be C atom
        for atom_c in atom.GetNeighbors():
            if atom_c.GetSymbol() != 'C':
                continue
            # atom after that must be C atom as well
            for atom_acc in atom_c.GetNeighbors():
                # exclude the first atom (shouldn't be necessary since the
                # start atom is a heteroatom
                # if (atom_acc_idx := atom_acc.GetIdx()) == atom_idx:
                #     continue
                if atom_acc.GetSymbol() == 'C':
                    possible_alpha_cleavage_positions.append(
                        (atom_idx, atom_acc.GetIdx())
                    )

    return possible_alpha_cleavage_positions


def cleave_alpha(
        mol: Mol,
        atom_charged_radical_idx: int,
        atom_accepting_radical_idx: int
):
    assert has_explicit_hs(mol)

    rw_mol = Chem.RWMol(Mol(mol))

    atom_charged_radical = rw_mol.GetAtomWithIdx(atom_charged_radical_idx)
    atom_accepting_radical = rw_mol.GetAtomWithIdx(atom_accepting_radical_idx)
    assert atom_charged_radical.GetNumRadicalElectrons() > 0, \
        'Atom should have radical'
    assert atom_charged_radical.GetSymbol() in SUPPORTED_HETEROATOMS
    assert atom_charged_radical.GetFormalCharge() > 0

    # determine index of alpha carbon
    # alpha Carbon is between charged radical and atom accepting the radical
    idcs_neighbours_charged: set[int] = set(nbr.GetIdx() for nbr in atom_charged_radical.GetNeighbors())
    idcs_neighbours_acceptor: set[int] = set(nbr.GetIdx() for nbr in atom_accepting_radical.GetNeighbors())
    idcs_shared: list[int] = sorted(idcs_neighbours_charged & idcs_neighbours_acceptor)

    assert len(idcs_shared) == 1, \
        f'Assuming exactly one atom is bonded to the atoms with specified indices, found {len(idcs_shared)}'
    atom_alpha_carbon: Atom = rw_mol.GetAtomWithIdx(idcs_shared[0])
    atom_alpha_carbon_idx = atom_alpha_carbon.GetIdx()

    # radical moves from functional group to one of the carbon atoms bonded to the alpha Carbon
    atom_charged_radical.SetNumRadicalElectrons(atom_charged_radical.GetNumRadicalElectrons() - 1)
    atom_accepting_radical.SetNumRadicalElectrons(atom_accepting_radical.GetNumRadicalElectrons() + 1)
    # bond between accepting and alpha breaks
    rw_mol.RemoveBond(atom_accepting_radical_idx, atom_alpha_carbon_idx)
    # bond order between charged radical and carbon increases
    bump_bond_order(rw_mol, atom_alpha_carbon_idx, atom_charged_radical_idx)

    Chem.SanitizeMol(rw_mol)
    return two_fragments(rw_mol)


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


def cleave_inductive(mol: Mol, other_atom_idx: int, hetero_atom_idx: int) -> list[Mol]:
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

    Chem.SanitizeMol(rw_mol)
    return two_fragments(rw_mol)


def find_sigma_cleavage_positions(mol: Chem.Mol) -> list[tuple[int, int]]:
    # need charged and uncharged atom
    assert has_explicit_hs(mol)
    possible_sigma_cleavage_positions = []
    for atom in mol.GetAtoms():
        atom_idx = atom.GetIdx()
        if atom.GetFormalCharge() == 0:
            continue
        for atom_b in atom.GetNeighbors():
            if atom_b.GetFormalCharge() != 0:
                continue
            if mol.GetBondBetweenAtoms(atom_idx, atom_b.GetIdx()).GetBondType() != BondType.SINGLE:
                continue
            possible_sigma_cleavage_positions.append((atom_idx, atom_b.GetIdx()))
    return possible_sigma_cleavage_positions


def cleave_sigma(mol, charged_atom_idx, neutral_atom_idx) -> list[Mol]:
    """Break sigma bond between two atoms. It is assumed that one atom is
    charged (otherwise we would not care about this bond in the fragment formation).
    """
    assert has_explicit_hs(mol)
    # Clone the molecule
    rw_mol = Chem.RWMol(Mol(mol))

    charged_atom: Atom = rw_mol.GetAtomWithIdx(charged_atom_idx)
    # assert charged_atom.GetNumRadicalElectrons() > 0, 'charged atom must have a radical'
    neutral_atom: Atom = rw_mol.GetAtomWithIdx(neutral_atom_idx)

    charged_atom.SetNumRadicalElectrons(charged_atom.GetNumRadicalElectrons() + 1)
    neutral_atom.SetNumRadicalElectrons(neutral_atom.GetNumRadicalElectrons() + 1)

    # Remove the bond
    rw_mol.RemoveBond(charged_atom_idx, neutral_atom_idx)

    return two_fragments(rw_mol)
