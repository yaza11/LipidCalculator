# Removed from LipidCalculator/adduct/util.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def add_h_plus_for_atom(mol: Mol, atom_idx: int, charge_at_hetero: bool, copy: bool = True):
    assert check_hs_treated_as_neighbors(mol)
    rw_mol = optional_copy_rwmol(mol, copy=copy)

    at = rw_mol.GetAtomWithIdx(atom_idx)
    h_idx = add_one_h_for_atom(rw_mol, atom_idx)
    if charge_at_hetero:
        at.SetFormalCharge(at.GetFormalCharge() + 1)
    else:
        rw_mol.GetAtomWithIdx(h_idx).SetFormalCharge(1)

    mol_result = rw_mol.GetMol()
    return mol_result


def _check_idx_available(
        available_indices: list[int], idx: int
) -> int:
    ...


def _test_adducts():
    mol = AddHs(Chem.MolFromSmiles('CCOCCO'))
    for add in SUPPORTED_ADDUCT_TYPES + ['M+']:
        mols_with_add = get_mol_with_adduct(mol, add, return_mode='all')
        for mol_with_add in mols_with_add:
            mol_cleaned = Mol(mol_with_add)
            Chem.SanitizeMol(mol_cleaned)

            # this does not yield the same molecule for H+ adducts!
            mol_red = RemoveHs(mol_with_add)

            f = CalcMolFormula(mol_with_add)
            f_cleaned = CalcMolFormula(mol_cleaned)
            f_red = CalcMolFormula(mol_red)

            fig, axs = plt.subplots(nrows=3)
            mplt_mol(mol_with_add, ax=axs[0], remove_hs=False)
            axs[0].set_title(f'{add}, formula: {f}')
            mplt_mol(mol_cleaned, ax=axs[1], remove_hs=False)
            axs[1].set_title(f'cleaned, formula: {f_cleaned}')
            mplt_mol(mol_red, ax=axs[2], remove_hs=False)
            axs[2].set_title(f'reduced, formula: {f_red}')
            plt.show()
            # check that cleaning does not add/remove H atoms
            cd_explicit = CompoundDict(f)
            cd_cleaned = CompoundDict(f_cleaned)
            assert cd_explicit == cd_cleaned, f'{f} != {f_cleaned} for {add}'


def _test_find_bond_locations():
    mol = AddHs(Chem.MolFromSmiles('CCOCCO'))
    assert find_available_bond_locations_for_adduct(mol) == [2, 5]


def _test_m_plus():
    fig, axs = plt.subplots(nrows=2)
    mol = AddHs(Chem.MolFromSmiles('CCOCCO'))
    mol_plus = _increase_formal_charge(mol, return_mode='index', idx=2)
    plt_indices_bond(mol, ax=axs[0])
    plt_indices_bond(mol_plus, ax=axs[1])
    plt.show()


def test_charge_transfer():
    mol = AddHs(Chem.MolFromSmiles('CCOCCO'))
    mol_with_add = get_mol_with_adduct(mol, add='M+', return_mode='index', idx=2)
    mol_with_add_merged = steal_pos_charge_from_adduct(mol_with_add, keep_h=True, plts=False)
    mol_with_charge = swap_charge_h_hetero(mol_with_add_merged, heteroatom_idx=2, from_hetero=True)

    fig, axs = plt.subplots(nrows=2, ncols=2)
    plt_indices_bond(mol, ax=axs[0, 0], remove_hs=False)
    plt_indices_bond(mol_with_add, ax=axs[0, 1], remove_hs=False)
    plt_indices_bond(mol_with_add_merged, ax=axs[1, 0], remove_hs=False)
    plt_indices_bond(mol_with_charge, ax=axs[1, 1], remove_hs=False)
    plt.show()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    _test_adducts()

    """
    from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds

    name = 'PG DAG C32:0'
    mol = ipl_automatic_bonds(name.split(), plts=False, idx_plt=False, split_chain=False)
    plt_indices_bond(mol)

    adduct_pos = find_available_bond_locations_for_adduct(mol)
    print(adduct_pos)
    """
    pass
