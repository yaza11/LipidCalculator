"""Use alpha/induced cleavages (breakage of carbon-carbon bonds next to
heteroatoms) to predict fragments."""
from typing import Literal, Iterable, Callable

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from rdkit import Chem
from rdkit.Chem import Mol, rdMolDescriptors, inchi, GetFormalCharge, RWMol, Atom, AddHs
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdmolops import SanitizeMol

from LipidCalculator import Composition
from LipidCalculator.ms2.adduct_placement import get_mol_with_adduct, find_available_bond_locations_for_adduct, \
    transfer_charge_from_adduct

from LipidCalculator.ms2.fragmentation.alpha import find_alpha_cleavage_positions, cleave_alpha
from LipidCalculator.ms2.fragmentation.inductive import cleave_inductive, find_inductive_cleavage_positions
from LipidCalculator.ms2.fragmentation.sigma import find_sigma_cleavage_positions, cleave_sigma
from LipidCalculator.drawing.plotting import mol_to_img, plot_mol_with_indices
import logging

from LipidCalculator.chemistry.mol_utils import has_explicit_hs

logger = logging.getLogger(__name__)

# SIMPLIFY: replace the DEBUG_* switches (which open figures and wait for a key press) and the plts arguments by logging
DEBUG_SPLITTING = False
DEBUG_IONS = False
DEBUG_CHARGE_MOVEMENT = False

CLEAVAGE_TYPES = ['SIGMA', 'INDUCTIVE', 'ALPHA']
CleavageType: type = Literal[*CLEAVAGE_TYPES]

ChargeType: type = Literal['neutral', 'positive', 'negative']

PERIODIC_TABLE = Chem.GetPeriodicTable()

CLEAVAGE_TYPE_TO_FINDER: dict[CleavageType, Callable[[Mol], list[tuple[int, int]]]] = {
    'SIGMA': find_sigma_cleavage_positions,
    'INDUCTIVE': find_inductive_cleavage_positions,
    'ALPHA': find_alpha_cleavage_positions
}


def _find_cleavage_positions(
        mol: Mol, cleavage_types: list[CleavageType]
) -> dict[CleavageType, tuple[int, int]]:
    out = {ct: CLEAVAGE_TYPE_TO_FINDER[ct](mol) for ct in cleavage_types}
    return out


def _group_by_charge_sign(fragments: Iterable['Fragment']) -> dict[ChargeType, list['Fragment']]:
    """Split an iterable of fragments into neutral, positive and negative ones"""
    out: dict[ChargeType, list['Fragment']] = {'neutral': [], 'positive': [], 'negative': []}
    for frag in fragments:
        if (c := frag.charge) == 0:
            out['neutral'].append(frag)
        elif c > 0:
            out['positive'].append(frag)
        else:
            out['negative'].append(frag)
    return out


def merge_fragments_by_formula(frags: Iterable['Fragment']) -> list['Fragment']:
    """Bin Fragments with the same formula"""
    frags_binned: list[Fragment] = []
    formulas_plot: list[Composition] = []
    for frag in frags:
        if (composition := Composition(frag.formula)) not in formulas_plot:
            frags_binned.append(frag.copy())
            formulas_plot.append(composition)
        else:
            idx = formulas_plot.index(composition)
            frag_plot = frags_binned[idx]
            frag_plot.probability += frag.probability
            frag_plot.recursion_depth = min(
                frag_plot.recursion_depth, frag.recursion_depth
            )
    # rescale
    _max = max([f.probability for f in frags_binned])
    for f in frags_binned:
        f.probability /= _max

    return frags_binned


def plot_ms2_prediction(
        fragments: list['Fragment'],
        as_negative: bool = False,
        res_pixels_child=1000,
        add_struct_plots: bool = True,
        ax: plt.Axes = None
) -> plt.Axes:
    """Draw the original molecule, the generated fragments and the fragment pattern."""
    if ax is None:
        _, ax = plt.subplots()

    if len(fragments) == 0:
        print('No fragments to plot')
        return ax

    is_neutral: bool = fragments[0].charge == 0
    assert all([(f.charge == 0) is is_neutral for f in fragments]), \
        'all fragments must either be neutral or positive'

    def x_getter(frag: Fragment) -> float:
        if is_neutral:
            return frag.mass
        return frag.mz

    # combine fragments with the same formula
    # add probabilities, use lower recursion
    frags_plot = merge_fragments_by_formula(fragments)

    ct_to_color = {
        None: 'blue',
        'INDUCTIVE': 'red',
        'ALPHA': 'green',
        'SIGMA': 'yellow',
    }
    linestyles = ['solid', 'dashed', 'dotted']

    tr = ax.get_xaxis_transform()
    for i, frag in enumerate(frags_plot):
        x = x_getter(frag)
        ymin = 0
        ymax = frag.probability
        if as_negative:
            ymin, ymax = -ymax, ymin
        ax.vlines(x, ymin=ymin, ymax=ymax, color=ct_to_color.get(frag.cleavage_type, 'k'),
                  linestyles=linestyles[frag.recursion_depth % len(linestyles)])

        # add annotations
        # TODO: use absolute position and respect negative
        p = (x, np.random.random() * .8 + .1)
        lbl_mz = f'{x:.4f}'
        if (ct := frag.cleavage_type) is None:
            cleave_type_ann = ''
        elif ct == 'INDUCTIVE':
            cleave_type_ann = 'I'
        elif ct == 'ALPHA':
            cleave_type_ann = r'$\alpha$'
        elif ct == 'SIGMA':
            cleave_type_ann = r'$\sigma$'
        else:
            raise NotImplementedError
        txt = f'{frag.formula}\n({cleave_type_ann}, {lbl_mz})'
        ax.text(x, ymin if as_negative else ymax, txt, rotation=45)
        # only add structure for more than 5 atoms
        composition = Composition(frag.formula)
        num_non_h = sum([v for k, v in composition.composition.items() if k not in ('H', '+', '-')])
        if (not add_struct_plots) or (num_non_h <= 3):
            continue
        ax.plot(*p, transform=tr, marker='o', c='r')
        inset_ax = inset_axes(ax, width=2, height=2, loc='center',
                              bbox_to_anchor=p,
                              bbox_transform=tr,
                              borderpad=0)
        frag_img = mol_to_img(mol=frag.mol, res_pixels=res_pixels_child)
        inset_ax.imshow(frag_img)
        inset_ax.axis('off')

    ax.set_xlabel(f'fragment {'mass' if is_neutral else 'm/z'} in Da')
    return ax


def _find_movable_charges(mol: Mol, charge_type: ChargeType, as_h_plus: bool, plts=False) -> list[int]:
    """Find atoms whose formal charge can be removed"""

    def _is_charge_right(atm: Atom) -> bool:
        if charge_type == 'positive':
            return atm.GetFormalCharge() == 1
        elif charge_type == 'negative':
            return atm.GetFormalCharge() == -1
        else:
            raise ValueError

    def _is_charge_movable(atm: Atom) -> bool:
        """This is only the case if there is an h atom or a radical"""
        # TODO: is this really required
        if as_h_plus:
            return _find_movable_h_for_atom(mol, atm.GetIdx()) is not None
        else:
            return atm.GetNumRadicalElectrons() > 0

    candidates: list[int] = []
    for idx, atom in enumerate(mol.GetAtoms()):
        if _is_charge_right(atom) and _is_charge_movable(atom):
            candidates.append(idx)
    if plts:
        plot_mol_with_indices(mol)
        print(f'identified the following positions as movable: {candidates}')
    return candidates


def _find_movable_h_for_atom(mol, idx_atom: int) -> int | None:
    atom = mol.GetAtomWithIdx(idx_atom)
    for pot_h in atom.GetNeighbors():
        if pot_h.GetSymbol() != 'H':
            continue
        if pot_h.GetFormalCharge() != 0:
            continue
        if pot_h.GetNumRadicalElectrons() != 0:
            continue
        return pot_h.GetIdx()
    return None


def _move_charge(mol: Mol, idx_start, idx_end, as_h_plus: bool):
    rw_mol = RWMol(Mol(mol))

    atom_with_charge = rw_mol.GetAtomWithIdx(idx_start)
    atom_getting_charge = rw_mol.GetAtomWithIdx(idx_end)

    # remove charge
    c = atom_with_charge.GetFormalCharge()
    atom_with_charge.SetFormalCharge(0)
    # we also need to account for radicals since removing a charge will also
    # remove or create a radical electron
    if not as_h_plus:
        old_num_radicals = atom_with_charge.GetNumRadicalElectrons() % 2
        atom_with_charge.SetNumRadicalElectrons((old_num_radicals + 1) % 2)
    # add charge
    atom_getting_charge.SetFormalCharge(c)
    if not as_h_plus:
        old_num_radicals = atom_getting_charge.GetNumRadicalElectrons() % 2
        atom_getting_charge.SetNumRadicalElectrons((old_num_radicals + 1) % 2)

    if as_h_plus:
        assert (h_idx := _find_movable_h_for_atom(mol, idx_start)) is not None, \
            f'cannot remove H atom on atom with idx {idx_start}'
        # print(f'removing bond between {atom_with_charge.GetIdx(), h_idx}')
        rw_mol.RemoveBond(atom_with_charge.GetIdx(), h_idx)
        # print(f'adding bond between {atom_getting_charge.GetIdx(), h_idx}')
        rw_mol.AddBond(atom_getting_charge.GetIdx(), h_idx, order=Chem.BondType.SINGLE)
        # print([at.GetIdx() for at in atom_getting_charge.GetNeighbors()])
    mol = rw_mol.GetMol()
    SanitizeMol(mol)

    if as_h_plus:
        # for PI AR it looks like there is no bond after all, but seems to be a drawing bug
        assert mol.GetBondBetweenAtoms(atom_getting_charge.GetIdx(), h_idx).GetBondType() == Chem.BondType.SINGLE
    return mol


def _figure_wait_until_pressed(fig):
    plt.show(block=False)
    print("Press any key or click in the plot window to continue (don't close the figure!)...")
    plt.waitforbuttonpress()  # waits indefinitely for a key press or mouse click
    plt.close(fig)


class Fragment:
    _inchkey: str = None
    mol: Mol = None
    recursion_depth: int = None
    _mass: float = None
    _charge: float = None
    _charge_type: ChargeType = None
    allow_charge_relocation: bool = None

    _mz: float = None
    _formula: str = None
    probability: float = None

    cleavage_type: CleavageType = None
    cleavage_pos_in_parent: tuple[int, int] = None
    _child_fragments: list['Fragment'] = None
    _max_recursion_depth: int = None

    def __init__(
            self,
            mol: Mol,
            recursion_depth: int = 0,
            probability: float = 1,
            cleavage_type: CleavageType = None,
            cleavage_pos_in_parent: tuple[int, int] = None,
            allow_charge_relocation: bool = True,
            charge_movement_as_h_plus: bool = False,
    ):
        assert allow_charge_relocation is not None
        if not has_explicit_hs(mol):
            print('this molecule does not conform with the explicit H rule:')
            plot_mol_with_indices(mol, remove_hs=False)
            plt.show()
        assert has_explicit_hs(mol)
        self.mol = mol
        self.recursion_depth = recursion_depth
        self.probability = probability
        self.cleavage_type = cleavage_type
        self.cleavage_pos_in_parent = cleavage_pos_in_parent
        self.allow_charge_relocation = allow_charge_relocation
        self.charge_movement_as_h_plus = charge_movement_as_h_plus

    @property
    def inchkey(self):
        if self._inchkey is None:
            self._inchkey = inchi.MolToInchiKey(mol=self.mol)
        return self._inchkey

    @property
    def mass(self):
        if self._mass is None:
            self._mass = ExactMolWt(self.mol)
        return self._mass

    @property
    def charge(self):
        if self._charge is None:
            self._charge = Chem.GetFormalCharge(self.mol)
        return self._charge

    @property
    def mz(self):
        if self._mz is None:
            self._mz = self.mass / self.charge if self.charge != 0 else np.nan
        return self._mz

    @property
    def formula(self):
        if self._formula is None:
            self._formula = rdMolDescriptors.CalcMolFormula(self.mol)
        return self._formula

    def copy(self):
        return Fragment(
            mol=Mol(self.mol),
            recursion_depth=self.recursion_depth,
            probability=self.probability,
            cleavage_type=self.cleavage_type,
            cleavage_pos_in_parent=self.cleavage_pos_in_parent,
            allow_charge_relocation=self.allow_charge_relocation,
        )

    # SIMPLIFY: about 110 lines; the if-chain over the cleavage types duplicates CLEAVAGE_TYPE_TO_FINDER, use one {type:
    #   (finder, cleaver)} table and move the charge relocation into its own function
    def _set_child_fragments(
            self, cleavage_types: list[CleavageType], max_recursion_depth: int
    ):
        self._max_recursion_depth = max_recursion_depth

        # keep track of fragments
        _inchkeys = set()
        self._child_fragments: list['Fragment'] = []

        # maximum recursion depth reached
        if self.recursion_depth >= max_recursion_depth:
            return

        cleavage_pos: dict[CleavageType, list[tuple[int, int]]] = (
            _find_cleavage_positions(self.mol, cleavage_types)
        )

        for cleavage_type, positions in cleavage_pos.items():
            if cleavage_type == 'SIGMA':
                split_func = cleave_sigma
            elif cleavage_type == 'ALPHA':
                split_func = cleave_alpha
            elif cleavage_type == 'INDUCTIVE':
                split_func = cleave_inductive
            else:
                raise ValueError(f'Unknown cleavage type: {cleavage_type}')
            for position in positions:
                logger.info(f'splitting at {position} with {cleavage_type} for {self}')
                try:
                    parts: tuple[Mol, Mol] = split_func(self.mol, *position)
                    if DEBUG_SPLITTING:
                        fig, axs = plt.subplots(nrows=2)
                        plot_mol_with_indices(self.mol, ax=axs[0])
                        plot_mol_with_indices(parts, ax=axs[1])
                        fig.suptitle(
                            f'Splitting of molecule at {position} with {cleavage_type}'
                        )
                        _figure_wait_until_pressed(fig)

                except Exception as e:
                    print(e)
                    continue
                for part in parts:
                    frag: Fragment = Fragment(
                        mol=part,
                        recursion_depth=self.recursion_depth + 1,
                        cleavage_type=cleavage_type,
                        cleavage_pos_in_parent=position,
                        probability=self.probability * .8,
                        allow_charge_relocation=self.allow_charge_relocation
                    )
                    # this either enters the recursion or returns immediately
                    if frag.inchkey in _inchkeys:
                        continue
                    _inchkeys.add(frag.inchkey)
                    self._child_fragments.append(frag)
                    if frag.charge == 0:
                        continue
                    frag._set_child_fragments(
                        max_recursion_depth=max_recursion_depth,
                        cleavage_types=cleavage_types
                    )
                    # for now only positive is supported
                    assert self.allow_charge_relocation is not None
                    if not self.allow_charge_relocation:
                        logger.info('skipping charge relocation')
                        continue
                    else:
                        logger.info('not skipping charge relocation')
                    movable_charges = _find_movable_charges(
                        frag.mol,
                        charge_type='positive',
                        as_h_plus=False
                    )
                    logger.info(f'found {len(movable_charges)} possible other charge position(s) at {movable_charges}')
                    assert len(movable_charges) <= 1, \
                        'not expecting and cannot handle multiple movable charges'
                    if len(movable_charges) == 0:
                        continue
                    for idx_charge in movable_charges:
                        idcs_destination = find_available_bond_locations_for_adduct(frag.mol)
                        logger.info(f'possible target idcs for the charge are {idcs_destination}')
                        for idx_destination in idcs_destination:
                            if DEBUG_CHARGE_MOVEMENT:
                                fig, axs = plt.subplots(nrows=2)
                                fig.suptitle(
                                    f'Charge moved from {idx_charge} to {idx_destination} (as H+={self.charge_movement_as_h_plus})')
                                plot_mol_with_indices(frag.mol, ax=axs[0], remove_hs=False)
                            mol_with_moved_charge: Mol = _move_charge(
                                frag.mol,
                                idx_charge,
                                idx_destination,
                                as_h_plus=self.charge_movement_as_h_plus
                            )
                            if DEBUG_CHARGE_MOVEMENT:
                                plot_mol_with_indices(mol_with_moved_charge, ax=axs[1], remove_hs=False)
                                _figure_wait_until_pressed(fig)

                            frag_charged: Fragment = Fragment(
                                mol=mol_with_moved_charge,
                                recursion_depth=self.recursion_depth + 1,
                                cleavage_type=cleavage_type,
                                probability=self.probability * .8 ** 2,
                                allow_charge_relocation=self.allow_charge_relocation
                            )
                            frag_charged._set_child_fragments(
                                max_recursion_depth=max_recursion_depth,
                                cleavage_types=cleavage_types
                            )
                            # need to link modified fragments to this fragment,
                            # even though the composition is almost the same
                            self._child_fragments.append(frag_charged)

    def get_child_fragments(
            self, cleavage_types: list[CleavageType], max_recursion_depth: int = 1,
    ):
        if (self._child_fragments is None) or (self._max_recursion_depth != max_recursion_depth):
            logger.info(f'setting child fragments to {max_recursion_depth}')
            self._set_child_fragments(cleavage_types, max_recursion_depth)
        return self._child_fragments

    def get_all_fragments(self, **kwargs) -> list['Fragment']:
        logger.info(f'getting all child fragments for fragment {self}')
        frags: list[Fragment] = []
        visited: set[str] = set()

        # Ensure at least one layer of children is computed
        stack = list(self.get_child_fragments(**kwargs))

        while stack:
            frag = stack.pop()
            ik = frag.inchkey
            if ik in visited:
                continue
            visited.add(ik)
            frags.append(frag)

            # Only traverse already generated children (do not force generation here)
            if frag._child_fragments is not None:
                stack.extend(frag._child_fragments)
        logger.info(f'got {len(frags)} child fragments for fragment {self}')
        return frags


class FragmentTree:
    root: Fragment = None
    max_recursion_depth: int = None
    only_inductive: bool = None
    _ions: list[Fragment] = None
    _ion_location_and_types: list[tuple[int, str, bool]] = None

    allow_charge_relocation: bool = None
    cleavage_types: list[CleavageType] = None

    def __init__(
            self,
            mol: Mol,
            adduct_type: str,
            max_recursion_depth: int = 1,
            cleavage_types: list[CleavageType] = None,
            allow_charge_relocation: bool = True
    ):
        assert allow_charge_relocation is not None
        self.mol = AddHs(mol)  # we are always treating Hs explicitly, only removed for plotting
        self.allow_charge_relocation = allow_charge_relocation
        if GetFormalCharge(mol) == 0:
            logger.info('creating fragment tree from charged molecule')
            self._set_ions(adduct_type)
        else:
            logger.info('creating fragment tree from non-charged molecule')
            self._ions = [
                Fragment(
                    mol=mol,
                    allow_charge_relocation=allow_charge_relocation
                )
            ]
            logger.info(f'created {len(self._ions)} fragments')

        self.max_recursion_depth = max_recursion_depth

        if cleavage_types is None:
            cleavage_types = CLEAVAGE_TYPES.copy()
        else:
            assert all([ct in CLEAVAGE_TYPES for ct in cleavage_types])
        self.cleavage_types: list[CleavageType] = cleavage_types

    def _set_ions(self, adduct_type: str):
        """
        Add adducts to all neutral heteroatoms and simulate stripping away the
        adduct, attempting to one time
        keep and another time remove the H (only if adduct contains H)
        """
        _keep_hs = [False]
        if 'H' in adduct_type:
            _keep_hs.append(True)

        _adduct_positions: list[int] = find_available_bond_locations_for_adduct(self.mol)
        self._ions: list[Fragment] = []
        self._ion_location_and_types: list[tuple[int, str, bool]] = []

        for _adduct_pos in _adduct_positions:
            _mol_with_adduct = get_mol_with_adduct(
                self.mol, add=adduct_type, return_mode='index', idx=_adduct_pos
            )
            for _keep_h in _keep_hs:
                if adduct_type == 'M+':  # nothing to steal from
                    _mol_with_h_plus = _mol_with_adduct
                else:
                    _mol_with_h_plus = transfer_charge_from_adduct(
                        _mol_with_adduct, keep_h=_keep_h, plts=False
                    )
                self._ions.append(
                    Fragment(
                        mol=_mol_with_h_plus,
                        allow_charge_relocation=self.allow_charge_relocation,
                        charge_movement_as_h_plus=_keep_h
                    )
                )
                self._ion_location_and_types.append(
                    (_adduct_pos, adduct_type, _keep_h)
                )

        if DEBUG_IONS:
            self.plot_ions()

    def plot_ions(self):
        if self._ion_location_and_types is None:
            positions = ['unknown']
            types = ['unknown']
            keep_hs = ['unknown']
        else:
            positions = [t[0] for t in self._ion_location_and_types]
            types = [t[1] for t in self._ion_location_and_types]
            keep_hs = [t[2] for t in self._ion_location_and_types]
        for _ion, _pos, _type, _keep_h in zip(self._ions, positions, types, keep_hs):
            fig, ax = plt.subplots()
            plot_mol_with_indices(_ion.mol, ax=ax)
            fig.suptitle(
                f'Ion with {_type} adduct at idx {_pos} (H was {'' if _keep_h else 'not '}kept, m/z={_ion.mz:.4f}, f={_ion.formula})')
            if DEBUG_IONS:
                _figure_wait_until_pressed(fig)

    def get_all_fragments(self) -> list[Fragment]:
        logger.info('getting all fragments')
        fragments: list[Fragment] = []
        for parent_ion in self._ions:
            fragments.append(parent_ion)
            fragments.extend(
                parent_ion.get_all_fragments(
                    max_recursion_depth=self.max_recursion_depth,
                    cleavage_types=self.cleavage_types
                )
            )
        logger.info(f'got {len(fragments)} fragments')
        return fragments

    def plot_ms2(self, fig=None, res_pixels_parent=5000, **kwargs):
        if fig is None:
            fig, axs = plt.subplots(nrows=3)
        else:
            axs = fig.get_axes()
            assert len(axs) >= 3

        img = mol_to_img(self.mol, res_pixels=res_pixels_parent)
        axs[0].imshow(img)
        axs[0].axis('off')

        frags = self.get_all_fragments()
        frags_sorted: dict[ChargeType, list[Fragment]] = (
            _group_by_charge_sign(frags))

        plot_ms2_prediction(fragments=frags_sorted['positive'], ax=axs[1], **kwargs)
        axs[1].set_title('Positive fragments')
        plot_ms2_prediction(fragments=frags_sorted['neutral'], ax=axs[2], **kwargs)
        axs[2].set_title('Neutral fragments')

        # equal scaling for axes
        xmin1, xmax1 = axs[1].get_xlim()
        xmin2, xmax2 = axs[2].get_xlim()
        xmin = min(xmin1, xmin2)
        xmax = max(xmax1, xmax2)
        span = xmax - xmin
        for i in [1, 2]:
            axs[i].set_xlim((xmin - .05 * span, xmax + .05 * span))

        return fig


def _fragments(mol: Mol, adduct_type: str, charge_sign: str, **kwargs) -> list[Fragment]:
    tree = FragmentTree(mol, adduct_type=adduct_type, **kwargs)
    return _group_by_charge_sign(tree.get_all_fragments())[charge_sign]


def predict_ms2(mol: Mol, adduct_type: str, **kwargs) -> list[Fragment]:
    """Predict characteristic fragments (positive ions) for a given molecule with specified adduct type"""
    return _fragments(mol, adduct_type, 'positive', **kwargs)


def predict_losses(mol: Mol, adduct_type: str, **kwargs) -> list[Fragment]:
    """Predict the neutral losses for a given molecule with specified adduct type"""
    return _fragments(mol, adduct_type, 'neutral', **kwargs)


    # plot_mol_with_indices([mol])
    # cleavage_pos = find_cleavage_bonds(mol)
    # split_bond_add_H(mol, 4, 1, plts=True, is_inductive=False)
    # split_bond_add_H(mol, 2, 3, plts=True)
    # frags = get_fragments(mol, max_recursion_depth=max_recursion_depth)

    # ms = predict_ms2(mol=mol, max_recursion_depth=max_recursion_depth)

    # mol = Chem.MolFromSmiles(smiles)

    # split_bond_add_H(mol, 19, 20, plts=True)

    # frags = get_fragments(mol, max_recursion_depth=0)
    # pos = [t[0] for t in frags]
    # neut = [t[1] for t in frags]
    #
    # c = [Chem.GetFormalCharge(frag) for frag in pos]
    # n = [Chem.GetFormalCharge(frag) for frag in neut]
    #
    # m_pos = [ExactMolWt(frag) for frag in pos]
    # m_neut = [ExactMolWt(frag) for frag in neut]

    # plot_mol(neut[0])

    # fig, axs = plot_ms2_prediction(mol, ms)
    # fig.suptitle(f'MS2 prediction for {name}\n({f}, {M=:.4f})')
    # plt.show()
