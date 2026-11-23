# Removed from LipidCalculator/rdkit/cleaving/generate_fragments.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def test_inductive_cleavage_simple():
    smiles = "CCOCC"  # Contains O, N (heteroatoms)
    mol: Mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    plt_indices_bond([mol])
    frags = get_inductively_cleaved(mol, 1, 2, plts=True)


def testing_get_comp(adduct_pos: Literal['head', 'chain'], plts=False):
    from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds

    if adduct_pos == 'head':
        adduct_idx = 10
    elif adduct_pos == 'chain':
        adduct_idx = 14
    else:
        raise ValueError('adduct_pos must be "head" or "chain"')

    name = 'PC DAG C15:0 C15:0'
    mol = ipl_automatic_bonds(name.split(), plts=False, idx_plt=False, split_chain=False)

    mol_with_adduct = get_mol_with_adduct(mol, add='[M+NH4]+', return_mode='index', idx=adduct_idx)
    if plts:
        plt_indices_bond(mol_with_adduct)

    return mol_with_adduct


def test_inductive_cleavage_head():
    mol_with_adduct = testing_get_comp(adduct_pos='head', plts=False)
    mol_with_h_plus = steal_pos_charge_from_adduct(mol_with_adduct, keep_h=True, plts=False)
    plt_indices_bond(mol_with_h_plus)
    pos = _find_cleavage_positions(mol_with_h_plus)
    assert (11, 10) in pos['INDUCTIVE']

    cleaved = get_inductively_cleaved(mol_with_h_plus, 11, 10)
    plt_indices_bond(cleaved)

    # cleave at OP
    cleaved = get_inductively_cleaved(mol_with_h_plus, 7, 10)
    plt_indices_bond(cleaved)


def test_inductive_cleavage_chain():
    mol_with_adduct = testing_get_comp(adduct_pos='chain', plts=False)
    mol_with_h_plus = steal_pos_charge_from_adduct(mol_with_adduct, keep_h=True, plts=False)
    plt_indices_bond(mol_with_h_plus)

    pos = _find_cleavage_positions(mol_with_h_plus)
    assert (15, 14) in pos['INDUCTIVE']

    cleaved = get_inductively_cleaved(mol_with_h_plus, 15, 14)
    plt_indices_bond(cleaved)


def test_sanitize_remove_hs():
    # sanitize does not make H atoms that are neighbors implicit
    name = 'PI AR'
    mol = ipl_automatic_bonds(name.split(), plts=False, idx_plt=False, split_chain=False)

    mol_ = AddHs(mol)
    plt_indices_bond(mol_, remove_hs=False)

    mol__ = RWMol(Mol(mol_))
    mol___ = mol__.GetMol()
    Chem.SanitizeMol(mol___)

    plt_indices_bond(mol___, remove_hs=False)


def test_charge_movement():
    from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds
    adduct_type = '[M+NH4]+'
    name = 'PI OH-AR'
    keep_h = True

    fig, axs = plt.subplots(2, 2)

    _mol = ipl_automatic_bonds(name.split(), plts=False, idx_plt=False, split_chain=False)
    mol = AddHs(_mol)
    plt_indices_bond(mol, ax=axs[0, 0], remove_hs=False)
    axs[0, 0].set_title(name)

    _adduct_positions: list[int] = find_available_bond_locations_for_adduct(mol)
    _mol_with_adduct = get_mol_with_adduct(
        mol, add=adduct_type, return_mode='index', idx=_adduct_positions[0]
    )
    plt_indices_bond(_mol_with_adduct, ax=axs[0, 1], remove_hs=False)
    axs[0, 1].set_title(f'{name} with {adduct_type}')

    _mol_with_h_plus = steal_pos_charge_from_adduct(
        _mol_with_adduct, keep_h=keep_h, plts=False
    )
    plt_indices_bond(_mol_with_h_plus, ax=axs[1, 0], remove_hs=False)
    axs[1, 0].set_title(f'{name} with charge stolen from {adduct_type} (H was {'' if keep_h else 'not '}kept)')

    other_positions = find_available_bond_locations_for_adduct(_mol_with_h_plus)
    charge_pos = _find_movable_charges(_mol_with_h_plus, charge_type='positive', as_h_plus=keep_h)
    _mol_with_charge_relocated = _move_charge(
        _mol_with_h_plus, charge_pos[0], other_positions[0], as_h_plus=keep_h)
    plt_indices_bond(_mol_with_charge_relocated, ax=axs[1, 1], remove_hs=False, res_pixels=5000)
    axs[1, 1].set_title(
        f'charge moved from {charge_pos[0]} to {other_positions[0]} (H was {'' if keep_h else 'not '}kept)')
    # print(Chem.GetMolFrags(_mol_with_charge_relocated, asMols=True))
    plt.show()


if __name__ == "__main__":
    # TODO: beta-H rearrangement: need O[H+]CC, H jumps from further C to O, bond between OC is broken, double bond between CC
    pass
    # test_charge_movement()
    # test_inductive_cleavage_head()
    # test_inductive_cleavage_chain()

    from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds

    name = 'PE DAG C17:0 C16:1'
    mol = ipl_automatic_bonds(
        name.split(), plts=True, idx_plt=False, split_chain=False
    )
    mol = AddHs(mol)
    plt_indices_bond(mol)

    # plt.show()
    # plt.pause(1)
    #
    # adduct_pos = int(input('Adduct position: '))
    #
    mol_with_adduct = get_mol_with_adduct(
        mol, add='[M+NH4]+', return_mode='index', idx=14)
    mol_with_h_plus = steal_pos_charge_from_adduct(
        mol_with_adduct, keep_h=False, plts=False)
    plt_indices_bond(mol_with_h_plus)
    #
    # print(ExactMolWt(mol_with_h_plus))
    # print(rdMolDescriptors.CalcMolFormula(mol_with_h_plus))

    pos = _find_cleavage_positions(mol_with_h_plus, cleavage_types=['ALPHA'])

    for p in pos['ALPHA']:
        # frags = get_inductively_cleaved(mol_with_h_plus, *p)
        frags = get_alpha_cleaved(mol_with_h_plus, *p)
        for frag in frags:
            f = Fragment(frag)
            print(p, f.formula, f.mass)
        # frags = get_sigma_cleaved(mol_with_h_plus, *p)
        fig, ax = plt.subplots()
        plt_indices_bond(frags, ax=ax, remove_hs=True)
        _figure_wait_until_pressed(fig)

    # frag = Fragment(mol=mol_with_h_plus)
    # frag.get_child_fragments(only_inductive=False)

    # print(Chem.MolToSmiles(mol))
    # M = ExactMolWt(mol_with_adduct)
    # f = rdMolDescriptors.CalcMolFormula(mol)

    logger.setLevel(logging.INFO)

    tree = FragmentTree(
        mol,
        adduct_type='[M+H]+',
        max_recursion_depth=2,
        allow_charge_relocation=True,
        cleavage_types=['INDUCTIVE', 'ALPHA'],
    )
    # tree.plot_ions()
    fig = tree.plot_ms2(add_struct_plots=True, res_pixels_child=500)
