"""Placeholder atoms of the pieces: Fr marks where a head group is bonded, Cs and Rb mark chain sites (the chain
carbons next to them are part of the piece)."""
from rdkit import Chem
from rdkit.Chem.rdchem import Mol

# placeholder at which head groups are attached
HEAD_PLACEHOLDER: str = 'Fr'

# placeholders at which chains are attached
CHAIN_PLACEHOLDERS: tuple[str, ...] = ('Cs', 'Rb')

PLACEHOLDER_ELEMENTS: list[str] = ['Fr', 'Cs', 'Rb']


def n_head_attachments(smiles: str) -> int:
    """Attachment points for head groups (Fr placeholders) of the piece"""
    return sum(a.GetSymbol() == HEAD_PLACEHOLDER for a in Chem.MolFromSmiles(smiles).GetAtoms())


def chain_placeholders(smiles: str) -> list[tuple[int, int]]:
    """chain_in_piece (carbons, double bonds) of each chain placeholder of the piece, in SMILES order"""
    mol = Chem.MolFromSmiles(smiles)
    return [chain_in_piece(mol, a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() in CHAIN_PLACEHOLDERS]


def chain_in_piece(mol, placeholder_idx: int) -> tuple[int, int]:
    """
    Carbon atoms and C=C double bonds of a chain that are contained in the piece: all carbons connected to the chain
    placeholder through C-C bonds, e.g. the carbonyl carbon of an acyl chain (1, 0) or C1-C5 of sphingosine (5, 1).
    Chain lengths (lipid shorthand) include these carbons.
    """
    start = mol.GetAtomWithIdx(placeholder_idx).GetNeighbors()[0]
    carbons: list[int] = []
    previous, current = placeholder_idx, start
    while current is not None and current.GetSymbol() == 'C':
        assert not current.IsInRing(), f'chain placeholder is connected to a ring carbon'
        carbons.append(current.GetIdx())
        following = [n for n in current.GetNeighbors()
                     if n.GetSymbol() == 'C' and n.GetIdx() not in (previous, *carbons)]
        assert len(following) <= 1, f'carbons at the chain placeholder are branched'
        previous, current = current.GetIdx(), (following[0] if following else None)
    n_double_bonds = sum(
        bond.GetBondType() == Chem.BondType.DOUBLE
        and bond.GetBeginAtomIdx() in carbons and bond.GetEndAtomIdx() in carbons
        for bond in mol.GetBonds()
    )
    return len(carbons), n_double_bonds


def add_head_placeholder(rw: Chem.RWMol, o: int, map_number: int) -> None:
    """Bond a head group placeholder (Fr, marked by the atom map number) to the O atom with index o"""
    fr = rw.AddAtom(Chem.Atom(87))
    rw.GetAtomWithIdx(fr).SetAtomMapNum(map_number)
    rw.AddBond(o, fr, Chem.BondType.SINGLE)


def placeholder_smiles(mol: Mol) -> str:
    """SMILES of a molecule with head group placeholders: rdkit writes the O bonded to Fr as [O], which would keep no H
    once the placeholder is removed (only for molecules without charged or radical O atoms)"""
    return Chem.MolToSmiles(mol).replace('[O]', 'O')


def remove_placeholder_atoms(mol: Mol) -> Mol:
    """Remove atoms that are being used as placeholders."""
    edmol: Chem.EditableMol = Chem.EditableMol(mol)
    atoms_to_remove = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() in PLACEHOLDER_ELEMENTS]
    # Remove in reverse order to avoid index shift
    for idx in sorted(atoms_to_remove, reverse=True):
        edmol.RemoveAtom(idx)
    return Chem.RemoveHs(edmol.GetMol())
