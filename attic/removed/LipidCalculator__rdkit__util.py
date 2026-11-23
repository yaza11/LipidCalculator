# Removed from LipidCalculator/rdkit/util.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def remove_one_h_for_atom(mol: Mol, idx: int, copy: bool = True) -> Mol:
    assert check_hs_treated_as_neighbors(mol)
    rw_mol = optional_copy_rwmol(mol, copy=copy)

    atom = rw_mol.GetAtomWithIndex(idx)
    assert get_num_hs(atom) > 0
    for at in atom.GetNeighbors():
        if at.GetSymbol() == "H":
            jdx = at.GetIdx()
            break
    rw_mol.RemoveAtom(jdx)
    return rw_mol.GetMol()
