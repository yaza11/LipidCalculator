"""
Build intact polar lipids (and other lipids) from pieces: head groups, a core and chains.

CONVENTIONS for IPL naming
==========================
- IPLs are built from head groups, a core/ backbone and chains, given by name (e.g. 'PE DAG C16:0 C18:1')
- an IPL does not have to have all of those parts, but it needs exactly one core
- the pieces (except chains) are defined in compound_groups/package.json (see pieces_from_json.py), its groups are
    - head groups and functional groups (e.g. 1G, 2G, PC, PE, PG, PI, SQ, P), at most two per molecule (HEAD_GROUPS)
    - cores: core lipids (e.g. DAG, DEG, AEG, CER, DGTS, AR, GDGT0, ...), quinones and carotenoids (CORE_GROUPS)
- cores can also be
    - isoprenoid cores built from isoprene units, e.g. GDGT(40:0_40:0(2cp)) or AR(20:0_25:0)
      (see isoprenoid_blocks.py)
    - tetraether cores of the ArchLips library, e.g. GDGT-2a (see archlips_cores.py)
- placeholder atoms mark where pieces are bonded
    - Fr: head groups, the core provides the O at its attachment points, head groups bond to it with their own atom
      (e.g. P of phospholipids or the anomeric C of sugars). Cores with two attachment points (e.g. GDGTs) can take
      two head groups, atom map numbers on the Fr atoms set their order
    - Cs, Rb: chains, at the core first, then at the head groups (e.g. acylated sugars)
- chains are acyclic carbon chains, e.g. C18:1, C18:1;(2OH), C24:0;O (notation and structure: see chains.py)
    - C0:0 is an empty chain (e.g. lyso lipids), the chain carbons contained in the piece are removed as well
    - if only one chain is given for a piece with several chain attachment points, the chain is treated as a sum
      composition and split over all of them (remainders on the last chains)
- C atoms (and C=C double bonds) of a chain that are contained in the piece (e.g. the carbonyl carbon of acyl chains,
  C1-C5 of sphingosine) count to the chain length (lipid shorthand notation)
- cores without Cs/ Rb placeholders (e.g. AR, GDGTs) can not be connected to chains, their isoprenoid chains are
  given by core_chains, core_double_bonds, core_hydroxy and core_methyls of ipl_automatic_bonds instead, which are
  placed when the core is built from isoprene units (see isoprenoid_blocks.py)
"""
import logging
from typing import Iterable

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.rdchem import Mol, Atom

from LipidCalculator.compound_groups.intact_polar_lipids.chains import CHAIN_PLACEHOLDER, Chain, is_chain
from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import PLACEHOLDER_ELEMENTS, \
    HEAD_PLACEHOLDER, get_smiles, ABBREVIATION_TO_GROUP, ABBREVIATIONS, HEAD_GROUPS, CORE_GROUPS, \
    CHAIN_PLACEHOLDERS, BLOCK_SPECS, ISOPRENOID_TEMPLATES, implicit_chain
from LipidCalculator.compound_groups.intact_polar_lipids.isoprenoid_blocks import is_block_core, block_core_smiles, \
    add_core_modifications, format_block_core, format_isoprenoid_chains, parse_block_spec, parse_isoprenoid_chains, \
    CORE_TYPES
from LipidCalculator.compound_groups.intact_polar_lipids.archlips_cores import is_archlips_core, archlips_core_smiles, \
    archlips_core_specs

from LipidCalculator.rdkit.util import add_indices, mol_from_str, get_combined

logger = logging.getLogger(__name__)

# atom property marking the attachment point of an empty chain (C0:0), value: carbons of the chain in the piece
EMPTY_CHAIN_PROP = 'empty_chain'
EMPTY_CHAIN_STRICT_PROP = 'empty_chain_strict'
# atom properties with the piece an atom of a built molecule comes from: role (head1, head2, core, chain) and name
PIECE_ROLE_PROP = 'ipl_role'
PIECE_NAME_PROP = 'ipl_piece'


def _show(mol: Mol) -> None:
    import matplotlib.pyplot as plt
    from LipidCalculator.rdkit.plotting import mplt_mol
    mplt_mol(mol)
    plt.show()


def _combine_molecules_at_positions(
        mols_or_combo: Iterable[Mol] | Mol,
        bond_positions: Iterable[tuple[int | str, int | str]]
) -> Mol:
    """
    Combine molecules with single bonds at given atoms. Can either provide the index
    (from plt_indices_bond) or placeholder atoms (if they are unique). Raises ValueError if a bond cannot be formed.

    following https://asteeves.github.io/blog/2015/01/14/editing-in-rdkit/
    """

    def is_bond_atom(combo: Mol, mol_pos: int | str) -> bool:
        """If pos refers to placeholder, mol_is_bond_atom must be False, otherwise True"""
        atom_type: str = mol_pos if isinstance(mol_pos, str) else combo.GetAtomWithIdx(mol_pos).GetSymbol()
        # if the atom type is one of the placeholders, the molecule position cannot refer to the bond atom
        return not (atom_type in PLACEHOLDER_ELEMENTS)

    def get_bond_atom_for_placeholder(combo: Mol, idx: int) -> Atom:
        """Get the atom that is bonded to the placeholder"""
        neighbours: list[Atom] = combo.GetAtomWithIdx(idx).GetNeighbors()
        if len(neighbours) != 1:
            raise ValueError('placeholder has more than one bond, please specify atom at which to bond by index')
        return neighbours[0]

    def get_placeholder_for_bond_atom(combo: Mol, idx: int) -> Atom | None:
        """Find the placeholder atom for an atom specified by its index"""
        placeholders: list[Atom] = [n for n in combo.GetAtomWithIdx(idx).GetNeighbors()
                                    if n.GetSymbol() in PLACEHOLDER_ELEMENTS]
        if len(placeholders) > 1:
            raise ValueError(f'expected one or no placeholder item for atom with index {idx}')
        return placeholders[0] if placeholders else None

    def get_bond_atom(combo: Mol, mol_pos: int | str) -> tuple[int, int | None]:
        """Determine indices of bond and placeholder atoms from inputs. Placeholder index may be missing."""
        if isinstance(mol_pos, str):  # placeholder provided by symbol
            if mol_pos not in PLACEHOLDER_ELEMENTS:
                raise ValueError(f'atom {mol_pos} is not a placeholder')
            placeholders: list[Atom] = [atom for atom in combo.GetAtoms() if atom.GetSymbol() == mol_pos]
            if len(placeholders) != 1:
                raise ValueError(f'expected to find exactly 1 {mol_pos} atom, but found {len(placeholders)}')
            placeholder_idx: int = placeholders[0].GetIdx()
            return get_bond_atom_for_placeholder(combo, placeholder_idx).GetIdx(), placeholder_idx
        if is_bond_atom(combo, mol_pos):  # bond atom given, find placeholder
            placeholder: Atom | None = get_placeholder_for_bond_atom(combo, mol_pos)
            return mol_pos, (placeholder.GetIdx() if placeholder is not None else None)
        # idx of placeholder given, find bond atom
        return get_bond_atom_for_placeholder(combo, mol_pos).GetIdx(), mol_pos

    combo = mols_or_combo if isinstance(mols_or_combo, Mol) else get_combined(mols_or_combo)
    em = Chem.EditableMol(combo)
    # form bonds between pairs of provided indices/ atoms (R1-Fr Rb-R2 --> R1-R2), then remove the placeholders
    placeholders_to_remove: list[int] = []
    for mol1_position, mol2_position in bond_positions:
        try:
            idx1, placeholder1 = get_bond_atom(combo, mol1_position)
            idx2, placeholder2 = get_bond_atom(combo, mol2_position)
        except ValueError as e:
            raise ValueError(f'bond between {mol1_position, mol2_position} could not be formed: {e}') from None
        placeholders_to_remove.extend(p for p in (placeholder1, placeholder2) if p is not None)
        em.AddBond(idx1, idx2, order=Chem.BondType.SINGLE)

    for ph_idx in sorted(placeholders_to_remove, reverse=True):
        em.RemoveAtom(ph_idx)

    return em.GetMol()


def _remove_empty_chain_atoms(mol: Mol) -> Mol:
    """For empty chains (C0:0, e.g. lyso lipids, or attachment points without chain), also remove the chain carbon
    contained in the piece (e.g. the carbonyl carbon of an acyl chain), so that it keeps an OH (or NH2) instead of a
    formyl group"""
    marked = [a for a in mol.GetAtoms() if a.HasProp(EMPTY_CHAIN_PROP)]
    if not marked:
        return mol
    rw = Chem.RWMol(mol)
    to_remove: set[int] = set()
    for placeholder in marked:
        n_carbons = placeholder.GetIntProp(EMPTY_CHAIN_PROP)
        if n_carbons == 0:
            continue
        if n_carbons > 1:
            # explicitly requested empty chains must be removable, otherwise only the placeholder is removed
            assert not placeholder.GetBoolProp(EMPTY_CHAIN_STRICT_PROP), \
                f'the chain at {placeholder.GetSymbol()} cannot be empty, the piece contains {n_carbons} of its carbons'
            continue
        carbon = placeholder.GetNeighbors()[0]
        to_remove.add(carbon.GetIdx())
        for bond in carbon.GetBonds():
            other = bond.GetOtherAtom(carbon)
            if other.GetSymbol() == 'O' and bond.GetBondType() == Chem.BondType.DOUBLE:
                to_remove.add(other.GetIdx())
            elif other.GetIdx() != placeholder.GetIdx():
                # gets an H instead of the chain
                rw.GetAtomWithIdx(other.GetIdx()).SetNoImplicit(False)
    for idx in sorted(to_remove, reverse=True):
        rw.RemoveAtom(idx)
    return rw.GetMol()


def remove_placeholder_atoms(mol: Mol) -> Mol:
    """Remove atoms that are being used as placeholders."""
    edmol: Chem.EditableMol = Chem.EditableMol(mol)
    atoms_to_remove = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetSymbol() in PLACEHOLDER_ELEMENTS]
    # Remove in reverse order to avoid index shift
    for idx in sorted(atoms_to_remove, reverse=True):
        edmol.RemoveAtom(idx)
    return Chem.RemoveHs(edmol.GetMol())


def get_struct(inpt: str | tuple[int, int]) -> str:
    """SMILES (with placeholders) of a chain (str, e.g. 'C18:1;(2OH)', or tuple (length, double bonds)), an
    isoprenoid core built from isoprene units (e.g. GDGT(40:0_40:0(2cp))), an ArchLips core (e.g. GDGT-2a) or the
    name of an IPL piece. Raises KeyError if the name is unknown."""
    if not isinstance(inpt, str):
        assert len(inpt) == 2
        return Chain(*inpt).smiles()
    if is_chain(inpt):
        return Chain.parse(inpt).smiles()
    if is_block_core(inpt):
        # isoprenoid core build from isoprene units, e.g. GDGT(40:0_40:0(2cp)) or AR(20:0_25:0)
        return block_core_smiles(inpt)
    if inpt in ABBREVIATIONS:
        return get_smiles(inpt)
    if is_archlips_core(inpt):
        # tetraether core of the ArchLips library, e.g. GDGT-2a
        return archlips_core_smiles(inpt)
    raise KeyError(f'structure with name {inpt} not found')


def isoprenoid_spec(name: str) -> str | None:
    """Spec of isoprenoid_blocks of a core: the name itself (e.g. GDGT(40:0_40:0(2cp))), a preset of package.json (e.g.
    GDGT0) or an ArchLips core (e.g. GDGT-2a); None for other cores"""
    if is_block_core(name):
        return name
    if name in BLOCK_SPECS:
        return BLOCK_SPECS[name]
    spec = archlips_core_specs().get(name)
    return spec if spec is not None and is_block_core(spec) else None


def isoprenoid_core_smiles(core: str, core_chains: str | None = None, double_bonds: int = 0, hydroxy: int = 0,
                           methyls: int = 0) -> str | None:
    """SMILES of a core with its isoprenoid chains (core_chains, e.g. '20:1_25:0(OH)' for archaeols, in isoprene units
    for quinones, e.g. '7:7') and the modifications of the whole core (isoprenoid_blocks.add_core_modifications), None
    if neither is given; raises ValueError for cores that cannot take them"""
    if not (core_chains or double_bonds or hydroxy or methyls):
        return None
    if core in ISOPRENOID_TEMPLATES:
        if double_bonds or hydroxy or methyls:
            raise ValueError(f'{core} takes modifications only in its chains (core_chains)')
        return ISOPRENOID_TEMPLATES[core].smiles(core_chains)
    spec = isoprenoid_spec(core)
    if spec is None:
        raise ValueError(f'{core} is not built from isoprene units, its chains cannot be modified')
    if core_chains:
        core_type, chains, options = parse_block_spec(spec)
        new = parse_isoprenoid_chains(core_chains)
        if len(new) != len(chains):
            raise ValueError(f'{core} has {len(chains)} isoprenoid chain(s), got {len(new)} ({core_chains})')
        spec = format_block_core(core_type, new, options)
    return block_core_smiles(add_core_modifications(spec, double_bonds=double_bonds, hydroxy=hydroxy, methyls=methyls))


def default_isoprenoid_chains(core: str) -> str:
    """Isoprenoid chains of a core that core_chains replaces (notation of ArchLips, in isoprene units for quinones),
    e.g. '20:0_20:0' for AR, '3:0' for MK, empty for cores without them (tetraethers are modified by core_double_bonds,
    core_hydroxy and core_methyls instead)"""
    if core in ISOPRENOID_TEMPLATES:
        return ISOPRENOID_TEMPLATES[core].isoprenoid_chains
    spec = isoprenoid_spec(core)
    if spec is None:
        return ''
    core_type, chains, _ = parse_block_spec(spec)
    if any(layout.kind != 'single' for layout in CORE_TYPES[core_type].chains):
        return ''
    return format_isoprenoid_chains(chains)


def max_core_modifications(core: str, kind: str) -> int:
    """How many modifications of the whole core of a kind ('double_bonds', 'hydroxy', 'methyls') fit into the core
    (see isoprenoid_blocks.add_core_modifications), 0 for cores not built from isoprene units"""
    spec = isoprenoid_spec(core)
    if spec is None:
        return 0
    n = 0
    while True:
        try:
            add_core_modifications(spec, **{kind: n + 1})
        except ValueError:
            return n
        n += 1


def piece_group(name: str) -> str | None:
    """'chain', the group of package.json (HEAD_GROUPS, CORE_GROUPS), 'core lipids' for isoprenoid and ArchLips cores,
    None if unknown"""
    if is_chain(name):
        return 'chain'
    if name in ABBREVIATION_TO_GROUP:
        return ABBREVIATION_TO_GROUP[name]
    return 'core lipids' if is_block_core(name) or is_archlips_core(name) else None


def get_bonds_interactively(mols: Iterable[Mol]) -> list[tuple[int, int]]:
    """Draw a molecule with atom indices and ask for bonds between indices"""
    from LipidCalculator.rdkit.plotting import plt_indices_bond
    plt_indices_bond(mols)
    bond_positions = []
    while True:
        inpt = input('Specify indices with gap inbetween: ')
        if inpt == '':
            break
        if inpt.count(' ') != 1:
            print('indices must be separated by space')
            continue
        p1, p2 = inpt.split(' ')
        if not p1.isnumeric() or not p2.isnumeric():
            print('indices must be whole numbers')
            continue
        bond_positions.append((int(p1), int(p2)))
        print('current bonds:', bond_positions)
    return bond_positions


def _assert_no_peroxide(mol: Mol, names: list[str]) -> None:
    """The core provides the O at its attachment points, head groups bond with their own atom (e.g. P or the anomeric
    C), so O-O bonds point to a piece that does not follow this convention"""
    if mol.HasSubstructMatch(Chem.MolFromSmarts('[O]-[O]')):
        raise ValueError(f'combining {names} gives an O-O bond, head groups must not contain the O they are bonded '
                         f'through (the core provides it)')


def ipl_automatic_bonds(
        names: Iterable[str],
        split_chain: bool = True,
        sort_chains: bool = True,
        plts=False,
        idx_plt: bool = False,
        core_chains: str | None = None,
        core_double_bonds: int | None = None,
        core_hydroxy: int | None = None,
        core_methyls: int | None = None
) -> Mol:
    """
    Attempt to form bonds between pieces automatically by identifying piece types and placeholders (see the module
    docstring for the conventions).

    names: exactly one core, at most two head/ functional groups and chains (e.g. ['PE', 'DAG', 'C16:0', 'C18:1']).
    The core provides the O at its attachment points (Fr), head groups bond to it with their own atom (e.g. P of
    phospholipids or the anomeric C of sugars). Cores with two attachment points (e.g. GDGTs) can take two head groups,
    the first one is bonded to the first attachment point.

    Chains are attached to the chain placeholders (Cs, Rb) of the core, then of the head groups, in the order in which
    they are given. Attachment points without chain stay empty (like C0:0), the carbons of a chain that are contained
    in a piece (connected to its placeholder through C-C bonds, e.g. the carbonyl carbon of acyl chains) count to the
    chain length.

    split_chain: if a single chain is given for several attachment points, treat it as a sum composition and split it
        over all of them (e.g. PE DAG C34:2 --> C17:1, C17:1)
    sort_chains: for two chains at the core without modifications, put the longer chain at the attachment point that
        contains more of its carbons
    plts: plot the final molecule
    idx_plt: plot the pieces with atom indices before bonding them
    core_chains: isoprenoid chains of the core, e.g. '20:1_25:0' for archaeols (in isoprene units for quinones)
    core_double_bonds: number of double bonds in the biphytanyl chains of tetraethers
    core_hydroxy: number of hydroxyl groups at C3 of the ether-bound isoprenoid chains
    core_methyls: number of additional methyl groups at C13 of the biphytanyl chains
    (see isoprenoid_blocks.py for the core_* options)

    Atoms of the returned molecule carry the role (PIECE_ROLE_PROP: head1, head2, core, chain) and name
    (PIECE_NAME_PROP) of the piece they come from.
    """
    names: list[str] = list(names)
    groups: list[str | None] = [piece_group(name) for name in names]
    assert None not in groups, \
        f'cannot use name(s) {[n for n, g in zip(names, groups) if g is None]} because they are not associated with a group'
    cores: list[str] = [name for name, group in zip(names, groups) if group in CORE_GROUPS]
    assert len(cores) == 1, f'automatic bonding only works with exactly one core unit but got {dict(zip(names, groups))}'
    core: str = cores[0]
    assert sum(g in HEAD_GROUPS for g in groups) <= 2, \
        'automatic bonding only works with at most two functional or head group units'

    # isoprenoid chains and the modifications of the whole core are given to the core when it is built
    core_structure = isoprenoid_core_smiles(core, core_chains, core_double_bonds or 0, core_hydroxy or 0,
                                            core_methyls or 0)

    # pieces (core and head groups) in the order of names, chains are added later
    piece_names: list[str] = [name for name, group in zip(names, groups) if group != 'chain']
    piece_groups: list[str] = [group for group in groups if group != 'chain']
    mols: list[Mol] = [mol_from_str(core_structure if name == core and core_structure else get_struct(name))
                       for name in piece_names]
    core_piece: int = piece_names.index(core)
    head_pieces: list[int] = [i for i, g in enumerate(piece_groups) if g in HEAD_GROUPS]

    # attachment points of chains: core first, then head groups, in the order of the placeholders in the SMILES
    targets: list[tuple[int, int, str]] = [
        (i, atom.GetIdx(), atom.GetSymbol())
        for i in [core_piece] + head_pieces
        for atom in mols[i].GetAtoms() if atom.GetSymbol() in CHAIN_PLACEHOLDERS
    ]

    chains: list[Chain] = [Chain.parse(name) for name, group in zip(names, groups) if group == 'chain']
    if split_chain and len(chains) == 1 and len(targets) >= 2:
        # sum composition, split over all attachment points
        logger.info(f'splitting chain: {chains[0]}')
        chains = chains[0].split(len(targets))
        logger.info(f'new chains: {list(map(str, chains))}')
    assert len(chains) <= len(targets), \
        f'{"-".join(piece_names)} can take at most {len(targets)} chain(s), got {len(chains)}'
    # some pieces contain parts of the chain (e.g. the carbonyl carbon), the chain lengths include those
    corrections: list[tuple[int, int]] = [implicit_chain(mols[i], idx) for i, idx, _ in targets]
    # chains with modifications are given at their positions and are not sorted
    if sort_chains and (len(chains) == 2) and (targets[0][0] == targets[1][0] == core_piece) \
            and not any(chain.is_modified for chain in chains):
        # longest chain first, combined with the bigger correction
        if chains[1].carbons > chains[0].carbons:
            chains.reverse()
        if corrections[1][0] > corrections[0][0]:
            targets[:2], corrections[:2] = targets[1::-1], corrections[1::-1]
    logger.info(f'chains {chains} at {targets} with corrections {corrections}')

    def _global(piece: int, idx: int) -> int:
        return sum(m.GetNumAtoms() for m in mols[:piece]) + idx

    # head groups take the free attachment points of the core in order
    bond_pairs: list[tuple[int, int]] = []
    # atom map numbers on the placeholders set the order (cores build from isoprene units), otherwise the SMILES order
    core_attachments: list[int] = [a.GetIdx() for a in sorted(
        (a for a in mols[core_piece].GetAtoms() if a.GetSymbol() == HEAD_PLACEHOLDER), key=lambda a: a.GetAtomMapNum())]
    for i in head_pieces:
        assert core_attachments, f'core {core} has no free attachment point left for {piece_names[i]}'
        head_attachment = next(a.GetIdx() for a in mols[i].GetAtoms() if a.GetSymbol() == HEAD_PLACEHOLDER)
        bond_pairs.append((_global(i, head_attachment), _global(core_piece, core_attachments.pop(0))))

    # chains
    for k, ((i, idx, _), (n_core_c, n_core_db)) in enumerate(zip(targets, corrections)):
        if k >= len(chains) or chains[k].is_empty:
            # no chain: carbons of the chain in the piece are removed later
            atom = mols[i].GetAtomWithIdx(idx)
            atom.SetIntProp(EMPTY_CHAIN_PROP, n_core_c)
            atom.SetBoolProp(EMPTY_CHAIN_STRICT_PROP, k < len(chains))
            continue
        chain = chains[k]
        assert chain.carbons >= n_core_c, \
            f'chain {chain} is shorter than the {n_core_c} carbon atom(s) included in {piece_names[i]}'
        assert chain.double_bonds >= n_core_db, f'chain {chain} has less double bonds than included in {piece_names[i]}'
        mols.append(mol_from_str(chain.smiles(n_core_c, n_core_db)))
        chain_placeholder = next(a.GetIdx() for a in mols[-1].GetAtoms() if a.GetSymbol() == CHAIN_PLACEHOLDER)
        bond_pairs.append((_global(len(mols) - 1, chain_placeholder), _global(i, idx)))

    if idx_plt:
        _show(add_indices(get_combined(mols)))

    # mark the atoms with the piece they come from (e.g. to collapse head groups in depictions)
    for i, piece_mol in enumerate(mols):
        if i >= len(piece_names):
            role, piece = 'chain', 'chain'
        elif i == core_piece:
            role, piece = 'core', piece_names[i]
        else:
            role, piece = f'head{head_pieces.index(i) + 1}', piece_names[i]
        for atom in piece_mol.GetAtoms():
            atom.SetProp(PIECE_ROLE_PROP, role)
            atom.SetProp(PIECE_NAME_PROP, piece)

    mol = _combine_molecules_at_positions(mols, bond_positions=bond_pairs)
    mol = _remove_empty_chain_atoms(mol)
    mol = remove_placeholder_atoms(mol)
    _assert_no_peroxide(mol, names)

    # atom map numbers only mark the attachment points in the pieces
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)

    logger.info(f'successfully build molecule with formula {rdMolDescriptors.CalcMolFormula(mol)}')

    if plts:
        _show(mol)

    Chem.SanitizeMol(mol)
    return mol


def interactively_build_molecule(plts: bool = False, always_manual=False) -> Mol:
    """Ask for the pieces (and, if automatic bonding fails or always_manual is set, for the bonds) on the console"""
    print('enter your building blocks separated by ","')
    print(f'options: {ABBREVIATIONS}')
    print('to specify a chain, specify the number of C atoms and double bonds like this: "C30:5"')
    structs: str = input("blocks:")
    if structs == '':
        return Mol()

    if not always_manual:
        try:
            return ipl_automatic_bonds(structs.split(','), plts=plts)
        except Exception as e:
            print('automatic structure pairing failed:', e)
            print('enter bonds manually')

    mols = [mol_from_str(get_struct(block)) for block in structs.split(',')]
    mol = _combine_molecules_at_positions(mols, get_bonds_interactively(mols))
    mol = remove_placeholder_atoms(mol)
    logger.info(f'successfully build molecule with formula {rdMolDescriptors.CalcMolFormula(mol)}')

    if plts:
        _show(mol)

    return mol


if __name__ == '__main__':
    from rdkit.Chem.Descriptors import ExactMolWt

    molecule = interactively_build_molecule(plts=True)
    print(Chem.MolToSmiles(molecule))
    print(rdMolDescriptors.CalcMolFormula(molecule))
    print(ExactMolWt(molecule))
