"""
Build intact polar lipids (and other lipids) from pieces: head groups, a core and chains.

CONVENTIONS for IPL naming
==========================
- IPLs are built from head groups, a core/ backbone and chains, given by name (e.g. 'PE DAG C16:0 C18:1')
- an IPL does not have to have all of those parts, but it needs exactly one core
- the pieces (except chains) are defined in structures/data/pieces.json (see pieces.py), its groups are
    - head groups and functional groups (e.g. 1G, 2G, PC, PE, PG, PI, SQ, P), at most two per molecule (HEAD_GROUPS)
    - cores: core lipids (e.g. DAG, DEG, AEG, CER, DGTS, AR, GDGT0, ...), quinones and carotenoids (CORE_GROUPS)
- cores can also be
    - isoprenoid cores built from isoprene units, e.g. GDGT(40:0_40:0(2cp)) or AR(20:0_25:0)
      (see isoprenoid/cores.py)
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
  given by core_chains, core_double_bonds, core_hydroxy and core_methyls of build_lipid instead, which are
  placed when the core is built from isoprene units (see isoprenoid/cores.py)
"""
import logging
from functools import lru_cache
from typing import Iterable

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.rdchem import Mol, Atom

from LipidCalculator.structures.chains import CHAIN_PLACEHOLDER, Chain, is_chain
from LipidCalculator.structures.pieces import piece_smiles, ABBREVIATION_TO_GROUP, ABBREVIATIONS, HEAD_GROUPS, \
    CORE_GROUPS
from LipidCalculator.structures.isoprenoid.cores import is_isoprenoid_spec, isoprenoid_spec_smiles
from LipidCalculator.structures.isoprenoid.archlips_cores import is_archlips_core, archlips_core_smiles

from LipidCalculator.chemistry.mol_utils import mol_from_str, combine_mols
from LipidCalculator.structures.isoprenoid.resolve import isoprenoid_core_smiles
from LipidCalculator.structures.placeholders import CHAIN_PLACEHOLDERS, HEAD_PLACEHOLDER, chain_in_piece, \
    n_head_attachments, remove_placeholder_atoms

logger = logging.getLogger(__name__)

# atom property marking the attachment point of an empty chain (C0:0), value: carbons of the chain in the piece
EMPTY_CHAIN_PROP = 'empty_chain'
EMPTY_CHAIN_STRICT_PROP = 'empty_chain_strict'
# atom properties with the piece an atom of a built molecule comes from: role (head1, head2, core, chain) and name
PIECE_ROLE_PROP = 'ipl_role'
PIECE_NAME_PROP = 'ipl_piece'


def _bond_at_placeholders(mols: list[Mol], placeholder_pairs: list[tuple[int, int]]) -> Mol:
    """Combine molecules, bond the neighbours of each pair of placeholders (atom indices in the combined molecule) with
    a single bond (R1-Fr Fr-R2 --> R1-R2) and remove the placeholders. Raises ValueError if a bond cannot be formed."""
    combo = combine_mols(mols)
    em = Chem.EditableMol(combo)

    def neighbour(placeholder: int) -> int:
        neighbours: list[Atom] = combo.GetAtomWithIdx(placeholder).GetNeighbors()
        if len(neighbours) != 1:
            raise ValueError('placeholder has more than one bond, please specify atom at which to bond by index')
        return neighbours[0].GetIdx()

    for placeholder1, placeholder2 in placeholder_pairs:
        try:
            idx1, idx2 = neighbour(placeholder1), neighbour(placeholder2)
        except ValueError as e:
            raise ValueError(f'bond between {placeholder1, placeholder2} could not be formed: {e}') from None
        em.AddBond(idx1, idx2, order=Chem.BondType.SINGLE)

    for placeholder in sorted((p for pair in placeholder_pairs for p in pair), reverse=True):
        em.RemoveAtom(placeholder)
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


def smiles_of(name: str | tuple[int, int]) -> str:
    """SMILES (with placeholders) of a chain (str, e.g. 'C18:1;(2OH)', or tuple (length, double bonds)), an
    isoprenoid core built from isoprene units (e.g. GDGT(40:0_40:0(2cp))), an ArchLips core (e.g. GDGT-2a) or the
    name of an IPL piece. Raises KeyError if the name is unknown."""
    if not isinstance(name, str):
        assert len(name) == 2
        return Chain(*name).smiles()
    if is_chain(name):
        return Chain.parse(name).smiles()
    if is_isoprenoid_spec(name):
        # isoprenoid core build from isoprene units, e.g. GDGT(40:0_40:0(2cp)) or AR(20:0_25:0)
        return isoprenoid_spec_smiles(name)
    if name in ABBREVIATIONS:
        return piece_smiles(name)
    if is_archlips_core(name):
        # tetraether core of the ArchLips library, e.g. GDGT-2a
        return archlips_core_smiles(name)
    raise KeyError(f'structure with name {name} not found')


@lru_cache(maxsize=None)
def n_head_sites(name: str) -> int:
    """Number of head groups the piece (smiles_of) takes (head group placeholders), 0 if unknown"""
    try:
        return n_head_attachments(smiles_of(name))
    except Exception:
        return 0


@lru_cache(maxsize=None)
def piece_mass(name: str) -> float:
    """Monoisotopic mass of a piece (smiles_of) without placeholders, inf if unknown"""
    try:
        return rdMolDescriptors.CalcExactMolWt(remove_placeholder_atoms(mol_from_str(smiles_of(name))))
    except Exception:
        return float('inf')


def piece_group(name: str) -> str | None:
    """'chain', the group of pieces.json (HEAD_GROUPS, CORE_GROUPS), 'core lipids' for isoprenoid and ArchLips cores,
    None if unknown"""
    if is_chain(name):
        return 'chain'
    if name in ABBREVIATION_TO_GROUP:
        return ABBREVIATION_TO_GROUP[name]
    return 'core lipids' if is_isoprenoid_spec(name) or is_archlips_core(name) else None


def _assert_no_peroxide(mol: Mol, names: list[str]) -> None:
    """The core provides the O at its attachment points, head groups bond with their own atom (e.g. P or the anomeric
    C), so O-O bonds point to a piece that does not follow this convention"""
    if mol.HasSubstructMatch(Chem.MolFromSmarts('[O]-[O]')):
        raise ValueError(f'combining {names} gives an O-O bond, head groups must not contain the O they are bonded '
                         f'through (the core provides it)')


def _offset(mols: list[Mol], piece: int) -> int:
    """Index of the first atom of mols[piece] in the combined molecule"""
    return sum(m.GetNumAtoms() for m in mols[:piece])


def _load_pieces(
        names: list[str],
        groups: list[str],
        core_chains: str | None,
        core_double_bonds: int,
        core_hydroxy: int,
        core_methyls: int
) -> tuple[list[str], list[Mol], int, list[int]]:
    """Names and molecules of the pieces (core and head groups, in the order of names), index of the core and of the
    head groups in them. Builds isoprenoid cores with their chains and modifications."""
    assert None not in groups, \
        f'cannot use name(s) {[n for n, g in zip(names, groups) if g is None]} because they are not associated ' \
        f'with a group'
    cores: list[str] = [name for name, group in zip(names, groups) if group in CORE_GROUPS]
    assert len(cores) == 1, \
        f'automatic bonding only works with exactly one core unit but got {dict(zip(names, groups))}'
    core: str = cores[0]
    assert sum(g in HEAD_GROUPS for g in groups) <= 2, \
        'automatic bonding only works with at most two functional or head group units'

    # isoprenoid chains and the modifications of the whole core are given to the core when it is built
    core_structure = isoprenoid_core_smiles(core, core_chains, core_double_bonds, core_hydroxy, core_methyls)

    piece_names: list[str] = [name for name, group in zip(names, groups) if group != 'chain']
    piece_groups: list[str] = [group for group in groups if group != 'chain']
    mols: list[Mol] = [mol_from_str(core_structure if name == core and core_structure else smiles_of(name))
                       for name in piece_names]
    head_pieces: list[int] = [i for i, g in enumerate(piece_groups) if g in HEAD_GROUPS]
    return piece_names, mols, piece_names.index(core), head_pieces


def _chain_sites(
        mols: list[Mol],
        piece_names: list[str],
        core_piece: int,
        head_pieces: list[int],
        chains: list[Chain],
        split_chain: bool,
        sort_chains: bool
) -> tuple[list[Chain], list[tuple[int, int, str]], list[tuple[int, int]]]:
    """Chains (split if a sum composition), their attachment points (piece, placeholder index, symbol) and the
    corrections (carbons, double bonds of the chain contained in the piece) of the attachment points, in the same
    order"""
    # attachment points of chains: core first, then head groups, in the order of the placeholders in the SMILES
    targets: list[tuple[int, int, str]] = [
        (i, atom.GetIdx(), atom.GetSymbol()) for i in [core_piece] + head_pieces
        for atom in mols[i].GetAtoms() if atom.GetSymbol() in CHAIN_PLACEHOLDERS
    ]
    if split_chain and len(chains) == 1 and len(targets) >= 2:
        # sum composition, split over all attachment points
        logger.info(f'splitting chain: {chains[0]}')
        chains = chains[0].split(len(targets))
        logger.info(f'new chains: {list(map(str, chains))}')
    assert len(chains) <= len(targets), \
        f'{"-".join(piece_names)} can take at most {len(targets)} chain(s), got {len(chains)}'
    # some pieces contain parts of the chain (e.g. the carbonyl carbon), the chain lengths include those
    corrections: list[tuple[int, int]] = [chain_in_piece(mols[i], idx) for i, idx, _ in targets]
    # chains with modifications are given at their positions and are not sorted
    if sort_chains and (len(chains) == 2) and (targets[0][0] == targets[1][0] == core_piece) \
            and not any(chain.is_modified for chain in chains):
        # longest chain first, combined with the bigger correction
        if chains[1].carbons > chains[0].carbons:
            chains.reverse()
        if corrections[1][0] > corrections[0][0]:
            targets[:2], corrections[:2] = targets[1::-1], corrections[1::-1]
    logger.info(f'chains {chains} at {targets} with corrections {corrections}')
    return chains, targets, corrections


def _bond_heads(
        mols: list[Mol],
        piece_names: list[str],
        core_piece: int,
        head_pieces: list[int]
) -> list[tuple[int, int]]:
    """Placeholder pairs bonding the head groups to the free attachment points of the core, in order"""
    # atom map numbers on the placeholders set the order (cores build from isoprene units), otherwise the SMILES order
    core_attachments: list[int] = [a.GetIdx() for a in sorted(
        (a for a in mols[core_piece].GetAtoms() if a.GetSymbol() == HEAD_PLACEHOLDER), key=lambda a: a.GetAtomMapNum())]
    pairs: list[tuple[int, int]] = []
    for i in head_pieces:
        assert core_attachments, \
            f'core {piece_names[core_piece]} has no free attachment point left for {piece_names[i]}'
        head_attachment = next(a.GetIdx() for a in mols[i].GetAtoms() if a.GetSymbol() == HEAD_PLACEHOLDER)
        pairs.append((_offset(mols, i) + head_attachment, _offset(mols, core_piece) + core_attachments.pop(0)))
    return pairs


def _bond_chains(
        mols: list[Mol],
        piece_names: list[str],
        chains: list[Chain],
        targets: list[tuple[int, int, str]],
        corrections: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Append the chain molecules to mols, placeholder pairs bonding them to their attachment points. Attachment points
    without chain are marked (EMPTY_CHAIN_PROP) to remove the carbons of the chain in the piece later."""
    pairs: list[tuple[int, int]] = []
    for k, ((i, idx, _), (n_core_c, n_core_db)) in enumerate(zip(targets, corrections)):
        if k >= len(chains) or chains[k].is_empty:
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
        pairs.append((_offset(mols, len(mols) - 1) + chain_placeholder, _offset(mols, i) + idx))
    return pairs


def _tag_pieces(mols: list[Mol], piece_names: list[str], core_piece: int, head_pieces: list[int]) -> None:
    """Mark the atoms with the role and name of the piece they come from (e.g. to collapse head groups in depictions),
    pieces after piece_names are chains"""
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


def build_lipid(
        names: Iterable[str],
        split_chain: bool = True,
        sort_chains: bool = True,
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
    core_chains: isoprenoid chains of the core, e.g. '20:1_25:0' for archaeols (in isoprene units for quinones)
    core_double_bonds: number of double bonds in the biphytanyl chains of tetraethers
    core_hydroxy: number of hydroxyl groups at C3 of the ether-bound isoprenoid chains
    core_methyls: number of additional methyl groups at C13 of the biphytanyl chains
    (see isoprenoid/cores.py for the core_* options)

    Atoms of the returned molecule carry the role (PIECE_ROLE_PROP: head1, head2, core, chain) and name
    (PIECE_NAME_PROP) of the piece they come from.
    """
    names: list[str] = list(names)
    groups: list[str | None] = [piece_group(name) for name in names]
    piece_names, mols, core_piece, head_pieces = _load_pieces(
        names, groups, core_chains, core_double_bonds or 0, core_hydroxy or 0, core_methyls or 0)
    chains: list[Chain] = [Chain.parse(name) for name, group in zip(names, groups) if group == 'chain']
    chains, targets, corrections = _chain_sites(mols, piece_names, core_piece, head_pieces, chains, split_chain,
                                                sort_chains)
    bond_pairs = _bond_heads(mols, piece_names, core_piece, head_pieces)
    bond_pairs += _bond_chains(mols, piece_names, chains, targets, corrections)
    _tag_pieces(mols, piece_names, core_piece, head_pieces)

    mol = _bond_at_placeholders(mols, bond_pairs)
    mol = _remove_empty_chain_atoms(mol)
    mol = remove_placeholder_atoms(mol)
    _assert_no_peroxide(mol, names)

    # atom map numbers only mark the attachment points in the pieces
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)

    logger.info(f'successfully build molecule with formula {rdMolDescriptors.CalcMolFormula(mol)}')
    Chem.SanitizeMol(mol)
    return mol
