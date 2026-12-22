"""GUI for constructing intact polar lipids (IPLs): step by step from head groups, cores, chains and modifications
without constraints or along the assembly rules or attested combinations, isoprenoid cores from isoprene units, and
batches (target lists)."""
# noinspection PyUnresolvedReferences
import LipidCalculator.gui._gui_log  # noqa: F401  (must stay first)
import re
import threading
import warnings
import tkinter as tk
from itertools import islice, product
from tkinter import ttk, filedialog, messagebox
from typing import Callable, Iterator

import pandas as pd
from PIL import ImageTk
from rdkit import Chem
from rdkit.Chem import Mol, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

from LipidCalculator import Adduct
from LipidCalculator.structures.build import build_lipid, piece_mass, smiles_of
from LipidCalculator.structures.isoprenoid.cores import (
    CORE_TYPES, DEFAULT_CARBONS, ISOPRENE_CARBONS, IsoprenoidChain, format_isoprenoid_spec, is_isoprenoid_spec
)
from LipidCalculator.structures.backbones import BACKBONES
from LipidCalculator.structures.pieces import (
    PIECES_TABLE, CORE_GROUPS, CORE_CLASS_NAMES, ABBREVIATIONS, CORE_FAMILIES, CORE_FAMILY_LABELS, CORE_VARIANTS,
    core_class, core_family, family_cores, takes_chains
)
from LipidCalculator.drawing.depiction import DepictionOptions, draw as draw_lipid
from LipidCalculator.chemistry.mol_utils import mol_from_str
from LipidCalculator.structures.isoprenoid.archlips_cores import (
    TETRAETHER_FAMILIES, is_archlips_core, tetraether_of, tetraether_piece
)
from LipidCalculator.structures.lipid import Lipid
from LipidCalculator.structures.series import ipl_series
from LipidCalculator.nomenclature.conventions.lipidcalculator import ipl_name
from LipidCalculator.gui.common import (
    PAD, ADDUCTS, ResultTable, SearchCombobox, SendTargets, add_labeled, hill_formula, run_in_thread, send_buttons,
    show_error
)
from LipidCalculator.gui.ms2 import DEFAULT_ADDUCT, FragmentPanel
from LipidCalculator.gui.assembly import AssemblyStepper, attested_by, complete_below, is_complete, \
    modifications_label, value_label
from LipidCalculator.structures.assembly import Assembly, AssemblyRules
from LipidCalculator.structures.isoprenoid.resolve import default_isoprenoid_chains, takes_core_double_bonds
from LipidCalculator.structures.placeholders import remove_placeholder_atoms

NO_HEAD: str = '(none)'
# structures that can be drawn in the build tab
VIEWS: list[str] = ['Molecule', 'Head group', 'Head group 2', 'Core']
SEP: str = ' – '
DEFAULT_BATCH_ADDUCTS: list[str] = ['[M+H]+', '[M+NH4]+', '[M+Na]+']


def _piece_labels(groups: list[str]) -> list[str]:
    df = PIECES_TABLE[PIECES_TABLE.group.isin(groups) & ~PIECES_TABLE.generated]
    return [abbr if pd.isna(name) or name == abbr else f'{abbr}{SEP}{name}'
            for abbr, name in zip(df.abbreviation, df.name)]


HEAD_LABELS: list[str] = [NO_HEAD] + _piece_labels(['head groups', 'functional groups'])


def _core_labels(groups: list[str] = CORE_GROUPS) -> list[str]:
    """Cores (and quinones, carotenoids), tetraethers by family (the number of rings and isomer are chosen
    separately), the variants of a core family (steroids, carotenoids) as the family (the variants are chosen
    separately)"""
    out = []
    for label in _piece_labels(groups):
        tetraether = tetraether_of(abbreviation(label))
        family = core_family(abbreviation(label))
        if family is not None:
            family_label = f'{family}{SEP}{CORE_FAMILY_LABELS[family]}'
        elif tetraether is not None:
            family_label = f'{tetraether[0]}{SEP}{CORE_TYPES[tetraether[0]].description}'
        else:
            out.append(label)
            continue
        if family_label not in out:
            out.append(family_label)
    return out


def abbreviation(label: str) -> str | None:
    abbr = label.split(SEP)[0]
    return None if abbr == NO_HEAD else abbr


def _mass(abbr: str) -> float:
    """Monoisotopic mass of a building block (tetraether families: the core without rings)"""
    if abbr in TETRAETHER_FAMILIES:
        abbr = tetraether_piece(abbr, '0') or f'{abbr}-0'
    if abbr in CORE_FAMILIES:
        abbr = family_cores(abbr, listed_only=True)[0]
    return piece_mass(abbr)


def _by_mass(labels: list[str]) -> list[str]:
    return sorted(labels, key=lambda label: _mass(abbreviation(label)))


HEAD_LABELS = [NO_HEAD] + _by_mass(HEAD_LABELS[1:])
_CORE_PIECE_LABELS: list[str] = _core_labels(['core lipids']) + _piece_labels(['quinones']) + \
    _core_labels(['carotenoids'])
# core lists by class (pieces.core_class), each sorted by mass
CORE_CLASSES: dict[str, list[str]] = {
    cls: _by_mass([label for label in _CORE_PIECE_LABELS if core_class(abbreviation(label)) == cls])
    for cls in CORE_CLASS_NAMES
}
CORE_LABELS: list[str] = [label for labels in CORE_CLASSES.values() for label in labels]
DEFAULT_CORE_LABEL: str = next(label for label in CORE_LABELS if abbreviation(label) == 'AR')


def _labeled(parent: tk.Misc, row: int, label: str, widget: tk.Widget, column: int = 0) -> tk.Widget:
    """add_labeled, the label is kept with the widget to hide both"""
    add_labeled(parent, row, label, widget, column=column)
    widget.label = parent.grid_slaves(row=row, column=column)[0]
    return widget


def _show(widget: tk.Widget, visible: bool) -> None:
    """Show or hide a gridded widget (and its label), hidden widgets keep their grid options"""
    for w in (widget, getattr(widget, 'label', None)):
        if w is not None:
            w.grid() if visible else w.grid_remove()
    widget.visible = visible


def _visible(widget: tk.Widget) -> bool:
    return getattr(widget, 'visible', True)


# SIMPLIFY (not done, would change results): Lipid(heads, core, chains, core_*).mol() builds with sort_chains=False and
#   split_chain only for one chain, and Lipid canonicalizes the building blocks (head group aliases, cores that are a
#   head group on another core, which changes the piece tags of the atoms) and raises NotSupported for head groups with
#   chains without a chain; build_ipl keeps the options of the GUI and the pieces as selected
def build_ipl(
        head: str | None,
        core: str,
        chains: list[str],
        split_chain: bool = True,
        sort_chains: bool = True,
        head2: str | None = None,
        core_chains: str | None = None,
        core_double_bonds: int = 0,
        core_hydroxy: int = 0,
        core_methyls: int = 0
) -> Mol:
    """Build an IPL, chains like C16:0 or C16:0;(2OH), chain lengths include the C atoms of the core (lipid
    shorthand), chains are attached to the core first, then to head groups with chains. head2 is bonded to the
    second attachment point of the core (e.g. other glycerol of GDGTs), core_chains sets the isoprenoid chains
    of the core (e.g. '20:1_25:0'), core_double_bonds the double bonds in the biphytanyl chains of tetraethers,
    core_hydroxy the hydroxyl groups at C3 of the isoprenoid chains, core_methyls the additional methyl groups at C13
    of the biphytanyl chains. The core can also be build from isoprene units, e.g. GDGT(40:0_40:0(2cp)) or
    AR(20:0_25:0)."""
    if is_isoprenoid_spec(core):
        if chains or core_chains or core_double_bonds:
            raise ValueError('cores build from isoprene units take no chains, set them in the core instead')
    elif core not in ABBREVIATIONS and not is_archlips_core(core):
        raise ValueError(f'unknown core {core}')
    for head_ in (head, head2):
        if head_ and head_ not in ABBREVIATIONS:
            raise ValueError(f'unknown head group {head_}')
    if chains and not any(takes_chains(p) for p in (head, head2, core) if p):
        raise ValueError(f'{core} cannot be connected to chains')
    if core_chains and not default_isoprenoid_chains(core):
        raise ValueError(f'core {core} has no isoprenoid chains')
    if core_double_bonds and not takes_core_double_bonds(core):
        raise ValueError(f'core {core} has no biphytanyl chains')
    names = [h for h in (head, head2) if h] + [core] + list(chains)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return build_lipid(
            names,
            split_chain=split_chain and len(chains) == 1,
            sort_chains=sort_chains,
            core_chains=core_chains or None,
            core_double_bonds=core_double_bonds or None,
            core_hydroxy=core_hydroxy or None,
            core_methyls=core_methyls or None
        )


def display_name(head: str | None, core: str, chains: list[str], head2: str | None = None,
                 core_chains: str | None = None, core_double_bonds: int = 0, core_hydroxy: int = 0,
                 core_methyls: int = 0) -> str:
    """Standardized name (ArchLips for archaeal lipids, LIPID MAPS shorthand for others), the LipidCalculator name of
    the building blocks if there is none"""
    modifications = dict(core_chains=core_chains, core_double_bonds=core_double_bonds, core_hydroxy=core_hydroxy,
                         core_methyls=core_methyls)
    if head or not head2:
        lipid = Lipid(tuple(h for h in (head, head2) if h), core, tuple(chains), **modifications)
        try:
            return lipid.name
        except Exception:
            pass
    return ipl_name(head, core, chains, head2=head2, **modifications)


class _StructureFrame(ttk.Frame):
    """Shows a built structure with its properties and adduct m/z values (subclasses build the inputs)."""

    def __init__(self, master, **kwargs):
        super().__init__(master, padding=PAD, **kwargs)
        self.name_var = tk.StringVar(self, value='')
        self.formula_var = tk.StringVar(self, value='')
        self.mass_var = tk.StringVar(self, value='')
        self.smiles_var = tk.StringVar(self, value='')
        self.mol: Mol | None = None
        self.lipid: Lipid | None = None  # the lipid shown, for its characteristic MS2 fragments
        self._fragment_adduct: str = DEFAULT_ADDUCT  # adduct of the fragments shown
        self._img = None
        self._photo = None
        # errors of the automatic build (e.g. while typing)
        self.status_var = tk.StringVar(self, value='')
        self._pending_build: str | None = None
        # drawing options (see LipidCalculator/drawing/depiction.py)
        self.straight_var = tk.BooleanVar(self, value=True)
        self.hide_heads_var = tk.BooleanVar(self, value=False)
        self.shorten_var = tk.BooleanVar(self, value=False)
        self.shorten_n_var = tk.IntVar(self, value=4)
        self.fixed_scale_var = tk.BooleanVar(self, value=False)
        for var in (self.straight_var, self.hide_heads_var, self.shorten_var, self.shorten_n_var,
                    self.fixed_scale_var):
            var.trace_add('write', lambda *_: self._draw())

    def build(self) -> None:
        raise NotImplementedError

    def _init_auto_build(self, variables: list[tk.Variable]) -> None:
        """Rebuild the molecule shortly after any of the variables changes"""
        for var in variables:
            var.trace_add('write', lambda *_: self._schedule_build())
        self._schedule_build(delay=0)

    def _schedule_build(self, delay: int = 300) -> None:
        """Build after delay ms without further changes"""
        if self._pending_build is not None:
            self.after_cancel(self._pending_build)
        self._pending_build = self.after(delay, self._auto_build)

    def _cancel_build(self) -> None:
        if self._pending_build is not None:
            self.after_cancel(self._pending_build)
            self._pending_build = None

    def _auto_build(self) -> None:
        self._pending_build = None
        self.build()

    def _build_status(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, textvariable=self.status_var, foreground='#b00020', justify='left',
                  wraplength=360).pack(anchor='w', pady=(0, PAD))

    def _build_properties(self, left: ttk.Frame) -> None:
        props = ttk.LabelFrame(left, text='Properties', padding=PAD)
        props.pack(fill='x')
        for row, (label, var) in enumerate([('Name', self.name_var), ('Formula', self.formula_var),
                                            ('Monoisotopic mass', self.mass_var), ('SMILES', self.smiles_var)]):
            add_labeled(props, row, label, ttk.Entry(props, textvariable=var, state='readonly', width=34))
        btns = ttk.Frame(props)
        btns.grid(row=4, column=0, columnspan=2, sticky='w', pady=PAD)
        ttk.Button(btns, text='Copy SMILES', command=self._copy_smiles).pack(side='left')
        ttk.Button(btns, text='Save image…', command=self._save_image).pack(side='left', padx=PAD)
        ttk.Button(btns, text='Save MOL…', command=self._save_mol).pack(side='left')

    def _build_output(self, send_targets: SendTargets | None) -> None:
        right = self.output_pane = ttk.PanedWindow(self, orient='vertical')
        right.grid(row=0, column=1, sticky='nsew')
        plot = ttk.Frame(right)
        toolbar = ttk.Frame(plot)
        toolbar.pack(fill='x', pady=(0, PAD))
        for text, var in (('Straight chains', self.straight_var), ('Hide head groups', self.hide_heads_var),
                          ('Shorten chains to', self.shorten_var)):
            ttk.Checkbutton(toolbar, text=text, variable=var).pack(side='left', padx=(0, PAD))
        ttk.Spinbox(toolbar, from_=1, to=30, textvariable=self.shorten_n_var, width=3).pack(side='left')
        ttk.Label(toolbar, text='C').pack(side='left', padx=(2, PAD * 2))
        ttk.Checkbutton(toolbar, text='Fixed scale', variable=self.fixed_scale_var).pack(side='left')
        self.canvas = tk.Canvas(plot, background='white', highlightthickness=0, height=320)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _: self._show_image())
        right.add(plot, weight=3)
        # adducts (left) and the characteristic MS2 fragments of the selected adduct (right)
        bottom = ttk.PanedWindow(right, orient='horizontal')
        self.table = ResultTable(bottom, ['Adduct', 'm/z'], height=6)
        bottom.add(self.table, weight=1)
        send_buttons(self.table.toolbar, send_targets, self._payload).pack(side='right')
        self.fragments = FragmentPanel(bottom, height=6)
        bottom.add(self.fragments, weight=3)
        right.add(bottom, weight=1)
        self.table.tree.bind('<<TreeviewSelect>>', lambda _: self._show_fragments())

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

    def depiction_options(self, pieces: bool = False) -> DepictionOptions:
        """Drawing options of the toolbar, building blocks have no head groups to hide"""
        try:
            n_keep = int(self.shorten_n_var.get()) if self.shorten_var.get() else 0
        except (tk.TclError, ValueError):
            n_keep = 0
        return DepictionOptions(straight_chains=self.straight_var.get(),
                                hide_heads=self.hide_heads_var.get() and not pieces,
                                shorten_chains=max(n_keep, 0), fixed_scale=self.fixed_scale_var.get())

    def _render(self, mol: Mol, pieces: bool = False):
        return draw_lipid(mol, self.depiction_options(pieces), size=(1200, 675))

    def _draw(self) -> None:
        """Draw the molecule with the options of the toolbar"""
        if self.mol is None:
            return
        self._img = self._render(self.mol)
        self._show_image()

    def show_mol(self, mol: Mol, name: str) -> None:
        self.mol = mol
        mass = ExactMolWt(mol)
        self.name_var.set(name)
        self.formula_var.set(rdMolDescriptors.CalcMolFormula(mol))
        self.mass_var.set(f'{mass:.5f}')
        self.smiles_var.set(Chem.MolToSmiles(mol))
        self.table.set_rows([(a, f'{Adduct(a).mass_to_mz(mass):.5f}') for a in ADDUCTS])
        self._draw()
        self._select_adduct(self._fragment_adduct)

    def _select_adduct(self, adduct: str) -> None:
        """Select the row of the adduct (shows its fragments), or show the fragments without selection"""
        for item in self.table.tree.get_children():
            if self.table.tree.item(item, 'values')[0] == adduct:
                self.table.tree.selection_set(item)
                self.table.tree.see(item)
                return
        self._show_fragments()

    def _show_fragments(self) -> None:
        row = self.table.selected_row()
        if row is not None:
            self._fragment_adduct = row['Adduct']
        self.fragments.show(self.lipid, self._fragment_adduct)

    def _show_image(self) -> None:
        if self._img is None:
            return
        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        img = self._img.copy()
        img.thumbnail((w, h))
        self._photo = ImageTk.PhotoImage(img, master=self.canvas)
        self.canvas.delete('all')
        self.canvas.create_image(w // 2, h // 2, image=self._photo, anchor='center')

    def _payload(self) -> dict | None:
        if self.mol is None:
            show_error(self, 'build an IPL first')
            return None
        row = self.table.selected_row()
        # formula from rdkit may contain charges (e.g. PC is zwitterionic), so remove them
        formula = hill_formula(re.sub(r'[+-]\d*$', '', self.formula_var.get()))
        payload = dict(formula=formula) if row is None else dict(formula=formula, adduct=row['Adduct'])
        if self.lipid is not None:
            payload['lipid'] = self.lipid
        return payload

    def _copy_smiles(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.smiles_var.get())

    def _save_image(self) -> None:
        if self._img is None:
            return
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), defaultextension='.png',
                                            initialfile=self.name_var.get().replace('/', '_').replace(':', '-'),
                                            filetypes=[('PNG', '*.png')])
        if path:
            self._img.save(path)

    def _save_mol(self) -> None:
        if self.mol is None:
            return
        path = filedialog.asksaveasfilename(parent=self.winfo_toplevel(), defaultextension='.mol',
                                            initialfile=self.name_var.get().replace('/', '_').replace(':', '-'),
                                            filetypes=[('MOL file', '*.mol')])
        if path:
            Chem.MolToMolFile(self.mol, path)


class AssemblyFrame(_StructureFrame):
    """Build a lipid step by step (core, head groups, chains, modifications): without constraints (any building blocks
    that fit), along the assembly rules or the attested combinations (strict or relaxed), see gui/assembly.py. Until
    the lipid is complete, the first lipid below the chosen steps is shown as an example. The molecule or one of its
    building blocks (with or without placeholders) is drawn."""

    def __init__(self, master, send_targets: SendTargets = None, **kwargs):
        super().__init__(master, **kwargs)
        # called with the state of the stepper (settings and steps) to generate all lipids below in the batch tab
        self.send_to_batch: Callable[[dict], None] | None = None
        self._job = 0
        # self.lipid: the lipid shown (complete or example)
        self.view_var = tk.StringVar(self, value=VIEWS[0])
        self.placeholders_var = tk.BooleanVar(self, value=True)
        self._build(send_targets)

    def _build(self, send_targets: SendTargets | None) -> None:
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky='nsw', padx=(0, PAD * 2))
        # on_change is set once the output widgets exist
        self.stepper = AssemblyStepper(left, model='unconstrained')
        self.stepper.pack(fill='x')
        row = ttk.Frame(left)
        row.pack(fill='x', pady=PAD)
        ttk.Label(row, text='Draw').pack(side='left')
        view_cb = ttk.Combobox(row, textvariable=self.view_var, values=VIEWS, state='readonly', width=13)
        view_cb.pack(side='left', padx=PAD)
        view_cb.bind('<<ComboboxSelected>>', lambda _: self._draw())
        ttk.Checkbutton(row, text='Placeholders', variable=self.placeholders_var,
                        command=self._draw).pack(side='left')
        ttk.Button(row, text='All below in batch →', command=self._send_to_batch).pack(side='right')
        self._build_status(left)
        self._build_properties(left)
        self._build_output(send_targets)
        names = ttk.LabelFrame(self.output_pane, text='Names and attestation', padding=PAD)
        self.names_text = tk.Text(names, height=5, wrap='none', relief='flat',
                                  background=self.winfo_toplevel().cget('background'))
        self.names_text.pack(fill='both', expand=True)
        self.names_text.configure(state='disabled')
        self.output_pane.add(names, weight=1)
        self.stepper.on_change = self._on_change
        self.status_var.set('Choose a core to start.')

    def build(self) -> None:
        self._on_change(self.stepper.rules, self.stepper.assembly)

    def _set_names(self, lines: list[str]) -> None:
        self.names_text.configure(state='normal')
        self.names_text.delete('1.0', 'end')
        self.names_text.insert('1.0', '\n'.join(lines))
        self.names_text.configure(state='disabled')

    def _on_change(self, rules: AssemblyRules, a: Assembly) -> None:
        """Build the complete lipid, or the first lipid below the chosen steps as an example (in the background, the
        search for a lipid below may take a moment)"""
        self._job += 1
        job, complete = self._job, is_complete(rules, a)
        if a.core is None:
            self._clear()
            self.status_var.set('Choose a core to start.')
            return
        self.status_var.set('' if complete else 'Building an example…')

        def compute():
            c = next(complete_below(rules, a), None)
            if c is None:
                return None
            lipid = rules.lipid(c)
            mol = lipid.mol()
            try:
                names = lipid.names
            except Exception as e:
                names = {'standard': f'(no name: {e})'}
            return lipid, mol, names, attested_by(lipid)

        def done(result):
            if job != self._job:
                return
            if result is None:
                self._clear()
                self.status_var.set('No lipid below these steps (not allowed by the tree).')
                return
            lipid, mol, names, sources = result
            name = names.get('standard') or lipid.name
            self.lipid = lipid
            self.show_mol(mol, name if complete else f'e.g. {name}')
            self._set_names([f'{convention}: {n}' for convention, n in names.items() if convention != 'standard']
                            + [f'attested by: {sources or "-"}'])
            self.status_var.set('' if complete else
                                'Incomplete: the structure is the first lipid below the chosen steps (example).')

        def failed(e):
            if job == self._job:
                self.status_var.set(f'Could not build: {e}')

        run_in_thread(self, compute, done, failed)

    def _draw(self) -> None:
        """Draw the molecule or the selected building block of the lipid shown (with or without its placeholders: Fr
        for the bonds to head groups, Cs and Rb for chains)"""
        view = self.view_var.get()
        if view == VIEWS[0] or self.lipid is None:
            super()._draw()
            return
        heads = self.lipid.heads
        piece = {'Head group': heads[0] if heads else None, 'Head group 2': heads[1] if len(heads) > 1 else None,
                 'Core': self.lipid.core}[view]
        if not piece:
            self.status_var.set(f'No {view.lower()} in this lipid')
            return
        try:
            mol = mol_from_str(smiles_of(piece))
        except Exception as e:
            self.status_var.set(f'Cannot draw {piece}: {e}')
            return
        if not self.placeholders_var.get():
            mol = remove_placeholder_atoms(mol)
        self._img = self._render(mol, pieces=True)
        self._show_image()

    def _clear(self) -> None:
        """No structure shown"""
        self.lipid = None
        self.mol, self._img = None, None
        for var in (self.name_var, self.formula_var, self.mass_var, self.smiles_var):
            var.set('')
        self.canvas.delete('all')
        self.table.set_rows([])
        self.fragments.clear()
        self._set_names([])

    def _send_to_batch(self) -> None:
        if self.send_to_batch is not None:
            self.send_to_batch(self.stepper.state())


BLOCK_CORE_TYPE_LABELS: list[str] =[f'{core_type}{SEP}{t.description}' for core_type, t in CORE_TYPES.items()]
MAX_BLOCK_CHAINS: int = max(len(t.chains) for t in CORE_TYPES.values())
# label, attribute of IsoprenoidChain, default, maximum
BLOCK_CHAIN_FIELDS: list[tuple[str, str, int, int]] = [
    ('C atoms', 'n_carbons', 40, 80),
    ('Cyclopentane rings', 'n_cyclopentanes', 0, 8),
    ('Cyclohexane rings', 'n_cyclohexanes', 0, 4),
    ('Hydroxyl groups', 'hydroxy', 0, 8),
    ('Double bonds', 'n_double_bonds', 0, 16),
]


class IsoprenoidBlocksFrame(_StructureFrame):
    """Build isoprenoid cores (tetraethers, diethers, hydrocarbons) with head groups from isoprene units."""

    def __init__(self, master, send_targets: SendTargets = None, **kwargs):
        super().__init__(master, **kwargs)
        self.type_var = tk.StringVar(self, value=BLOCK_CORE_TYPE_LABELS[0])
        self.head_var = tk.StringVar(self, value=NO_HEAD)
        self.head2_var = tk.StringVar(self, value=NO_HEAD)
        self.layout_hint_var = tk.StringVar(self, value='')
        # one variable per chain and field
        self.chain_vars: list[dict[str, tk.IntVar]] = [
            {attr: tk.IntVar(self, value=default) for _, attr, default, _ in BLOCK_CHAIN_FIELDS}
            for _ in range(MAX_BLOCK_CHAINS)
        ]
        self._build(send_targets)
        self._update_chain_state()
        self._init_auto_build([self.type_var, self.head_var, self.head2_var,
                               *(var for chain_vars in self.chain_vars for var in chain_vars.values())])

    def _build(self, send_targets: SendTargets | None) -> None:
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky='nsw', padx=(0, PAD * 2))

        inputs = ttk.LabelFrame(left, text='Building blocks', padding=PAD)
        inputs.pack(fill='x')
        type_cb = add_labeled(inputs, 0, 'Type', ttk.Combobox(inputs, textvariable=self.type_var, state='readonly',
                                                              values=BLOCK_CORE_TYPE_LABELS, width=34))
        type_cb.bind('<<ComboboxSelected>>', lambda _: self._update_chain_state(set_defaults=True))
        self.head_cbs: list[SearchCombobox] = [
            _labeled(inputs, row, label, SearchCombobox(inputs, textvariable=var, values=HEAD_LABELS, width=34))
            for row, (label, var) in enumerate([('Head group 1', self.head_var), ('Head group 2', self.head2_var)], 1)
        ]

        chains = ttk.LabelFrame(left, text='Chains', padding=PAD)
        chains.pack(fill='x', pady=PAD)
        ttk.Label(chains, textvariable=self.layout_hint_var, justify='left', wraplength=320).grid(
            row=0, column=0, columnspan=MAX_BLOCK_CHAINS + 1, sticky='w', padx=PAD)
        self.chain_headers: list[ttk.Label] = []
        for col in range(MAX_BLOCK_CHAINS):
            self.chain_headers.append(ttk.Label(chains, text=f'Chain {col + 1}'))
            self.chain_headers[-1].grid(row=1, column=col + 1, padx=PAD)
        # spinboxes per chain
        self.chain_spinboxes: list[list[ttk.Spinbox]] = [[] for _ in range(MAX_BLOCK_CHAINS)]
        for row, (label, attr, _, maximum) in enumerate(BLOCK_CHAIN_FIELDS, 2):
            ttk.Label(chains, text=label).grid(row=row, column=0, sticky='w', padx=PAD, pady=PAD)
            for k, chain_vars in enumerate(self.chain_vars):
                spinbox = ttk.Spinbox(chains, from_=0, to=maximum, textvariable=chain_vars[attr], width=5)
                spinbox.grid(row=row, column=k + 1, padx=PAD, pady=PAD)
                self.chain_spinboxes[k].append(spinbox)
        self.carbon_spinboxes: list[ttk.Spinbox] = [spinboxes[0] for spinboxes in self.chain_spinboxes]
        ttk.Label(
            chains, foreground='gray', justify='left', wraplength=320,
            text='5 C atoms per isoprene unit (only regular alkanes can be shortened, e.g. pristane HT(19:0)). '
                 'Positions are counted from C1 of each half (bonded to the ether O). Cyclopentane rings: C7 of the '
                 'first, C7 of the second half, then C3, C11. Cyclohexane rings: C11-C15 (crenarchaeol). Hydroxyl '
                 'groups: C3, then C7. Double bonds: Δ2, Δ6, ... alternating between the halves. Head group 1 bonds '
                 'to the first polyol, head group 2 to the second one (or to the free OH of the chains).'
        ).grid(row=len(BLOCK_CHAIN_FIELDS) + 2, column=0, columnspan=MAX_BLOCK_CHAINS + 1, sticky='w', padx=PAD)

        self._build_status(left)
        self._build_properties(left)
        self._build_output(send_targets)

    def _core_type(self) -> str:
        return abbreviation(self.type_var.get())

    def _update_chain_state(self, set_defaults: bool = False) -> None:
        core_type = self._core_type()
        layout = CORE_TYPES[core_type]
        n_chains = len(layout.chains)
        for k, (header, spinboxes) in enumerate(zip(self.chain_headers, self.chain_spinboxes)):
            for widget in (header, *spinboxes):
                _show(widget, k < n_chains)
        # only regular alkanes can be shortened by single C atoms
        for spinbox in self.carbon_spinboxes:
            spinbox.configure(increment=1 if core_type == 'HT' else ISOPRENE_CARBONS)
        if set_defaults:
            for chain_vars, chain_layout in zip(self.chain_vars, layout.chains):
                chain_vars['n_carbons'].set(DEFAULT_CARBONS[chain_layout.kind])
        # hydrocarbons take no head groups, cores with OH groups or polyols take up to two
        n_attachments = len(layout.polyols) + sum(a == 'OH' for c in layout.chains for a in c.anchors)
        for k, head_cb in enumerate(self.head_cbs):
            _show(head_cb, k < n_attachments)
        self.layout_hint_var.set(', '.join(f'{k + 1}: {c.description}' for k, c in enumerate(layout.chains)))

    def core_spec(self) -> str:
        """e.g. GDGT(40:0_40:0(2cp))"""
        core_type = self._core_type()
        try:
            chains = [IsoprenoidChain(**{attr: int(var.get()) for attr, var in chain_vars.items()})
                      for chain_vars in self.chain_vars[:len(CORE_TYPES[core_type].chains)]]
        except (tk.TclError, ValueError):
            raise ValueError('the chain properties must be whole numbers')
        return format_isoprenoid_spec(core_type, chains)

    def build(self) -> None:
        heads = [abbreviation(var.get()) if _visible(cb) else None
                 for var, cb in zip((self.head_var, self.head2_var), self.head_cbs)]
        try:
            core = self.core_spec()
            mol = build_ipl(heads[0], core, [], head2=heads[1])
        except Exception as e:
            self.status_var.set(f'Could not build: {e}')
            return
        self.status_var.set('')
        try:
            self.lipid = Lipid(tuple(h for h in heads if h), core)
        except Exception:
            self.lipid = None  # no fragments
        self.show_mol(mol, display_name(heads[0], core, [], head2=heads[1]))


BATCH_INPUTS: dict[str, str] = {'ranges': 'Building block ranges', 'tree': 'Assembly tree (rules or attested)'}
LARGE_BATCH: int = 20_000


class BatchIPLFrame(ttk.Frame):
    """Generate tables of IPLs (e.g. target lists): for ranges of chain compositions and core modifications, or all
    lipids below the chosen steps of the assembly tree (assembly rules, strict or relaxed attested combinations)."""

    def __init__(self, master, **kwargs):
        super().__init__(master, padding=PAD, **kwargs)
        self.input_var = tk.StringVar(self, value='ranges')
        self._cancel: threading.Event | None = None
        self._progress: dict = {}
        self.c_min_var = tk.StringVar(self, value='30')
        self.c_max_var = tk.StringVar(self, value='38')
        self.db_min_var = tk.StringVar(self, value='0')
        self.db_max_var = tk.StringVar(self, value='2')
        self.even_var = tk.BooleanVar(self, value=True)
        # series of isoprenoid cores: (min, max) per property
        self.iso_ranges: dict[str, tuple[tk.StringVar, tk.StringVar]] = {
            key: (tk.StringVar(self, value=lo), tk.StringVar(self, value=hi))
            for key, lo, hi in (('rings', '0', '8'), ('core_double_bonds', '0', '0'), ('core_hydroxy', '0', '0'),
                                ('core_methyls', '0', '0'), ('archaeol_db', '0', '0'))
        }
        self.all_isomers_var = tk.BooleanVar(self, value=False)
        self.archaeol_carbons_var = tk.StringVar(self, value='20, 25')
        self.status_var = tk.StringVar(self, value='Select head groups, cores and adducts, then press "Generate".')
        # cores are listed by class, the selection is kept when switching between classes
        self.core_class_var = tk.StringVar(self, value=core_class(abbreviation(DEFAULT_CORE_LABEL)))
        self._core_selection: set[str] = {abbreviation(DEFAULT_CORE_LABEL)}
        # core families: the variants chosen per site (list boxes) and whether only the cores of pieces.json are used
        self.variant_lbs: dict[str, dict[str, tk.Listbox]] = {}
        self.listed_only_vars: dict[str, tk.BooleanVar] = {f: tk.BooleanVar(self, value=True) for f in CORE_FAMILIES}
        self.family_count_vars: dict[str, tk.StringVar] = {f: tk.StringVar(self) for f in CORE_FAMILIES}
        self._build()
        self._update_sections()

    @staticmethod
    def _listbox(parent, values: list[str], selected: list[str], height: int = 10) -> tk.Listbox:
        frame = ttk.Frame(parent)
        lb = tk.Listbox(frame, selectmode='multiple', exportselection=False, height=height, width=30)
        sb = ttk.Scrollbar(frame, orient='vertical', command=lb.yview)
        lb.configure(yscrollcommand=sb.set)
        for idx, v in enumerate(values):
            lb.insert('end', v)
            if v.split(SEP)[0] in selected:
                lb.selection_set(idx)
        lb.pack(side='left', fill='both', expand=True)
        sb.pack(side='left', fill='y')
        frame.pack(fill='both', expand=True)
        return lb

    def _build(self) -> None:
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky='nsw', padx=(0, PAD * 2))
        radios = ttk.Frame(left)
        radios.grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, PAD))
        ttk.Label(radios, text='Input').pack(side='left', padx=(0, PAD))
        for key, label in BATCH_INPUTS.items():
            ttk.Radiobutton(radios, text=label, value=key, variable=self.input_var,
                            command=self._show_input).pack(side='left', padx=(0, PAD * 2))

        # input from ranges of building blocks
        self.ranges_frame = ranges_frame = ttk.Frame(left)
        lists = self.lists_frame = ttk.Frame(ranges_frame)
        lists.pack(fill='both', expand=True)
        for col, (title, attr, values, selected) in enumerate([
            ('Head groups', 'heads_lb', HEAD_LABELS, [NO_HEAD]),
            ('Cores', 'cores_lb', CORE_CLASSES[self.core_class_var.get()], self._core_selection),
        ]):
            lf = ttk.LabelFrame(lists, text=title, padding=PAD)
            lf.grid(row=0, column=col, sticky='nsew', padx=(0, PAD))
            if attr == 'cores_lb':
                class_cb = ttk.Combobox(lf, textvariable=self.core_class_var, values=list(CORE_CLASSES),
                                        state='readonly', width=28)
                class_cb.pack(fill='x', pady=(0, PAD))
                class_cb.bind('<<ComboboxSelected>>', lambda _: self._set_core_class())
            setattr(self, attr, self._listbox(lf, values, selected))
        self.cores_lb.bind('<<ListboxSelect>>', lambda _: (self._sync_core_selection(), self._update_sections()))
        lists.rowconfigure(0, weight=1)

        # input from the assembly tree: all lipids below the chosen steps
        self.tree_frame = ttk.Frame(left)
        self.stepper = AssemblyStepper(self.tree_frame)
        self.stepper.pack(fill='x')

        adducts = ttk.LabelFrame(left, text='Adducts', padding=PAD)
        adducts.grid(row=1, column=1, sticky='nsew')
        self.adducts_lb = self._listbox(adducts, ADDUCTS, DEFAULT_BATCH_ADDUCTS)
        left.rowconfigure(1, weight=1)

        ranges = self.chain_section = ttk.LabelFrame(ranges_frame, text='Total chain composition', padding=PAD)
        ranges.pack(fill='x', pady=PAD)
        for row, (label, v_min, v_max) in enumerate([('Carbon atoms', self.c_min_var, self.c_max_var),
                                                     ('Double bonds', self.db_min_var, self.db_max_var)]):
            frame = ttk.Frame(ranges)
            ttk.Entry(frame, textvariable=v_min, width=6).pack(side='left')
            ttk.Label(frame, text='to').pack(side='left', padx=PAD)
            ttk.Entry(frame, textvariable=v_max, width=6).pack(side='left')
            add_labeled(ranges, row, label, frame)
        ttk.Checkbutton(ranges, text='Even carbon numbers only', variable=self.even_var).grid(
            row=2, column=0, columnspan=2, sticky='w', padx=PAD)

        iso = self.isoprenoid_section = ttk.LabelFrame(ranges_frame, text='Isoprenoid cores (tetraethers, archaeol)',
                                                       padding=PAD)
        iso.pack(fill='x', pady=(0, PAD))
        for row, (label, key) in enumerate([('Rings (crenarchaeol: 5)', 'rings'),
                                            ('Biphytanyl double bonds', 'core_double_bonds'),
                                            ('Hydroxyl groups', 'core_hydroxy'), ('Extra methyl groups', 'core_methyls'),
                                            ('Archaeol double bonds per chain', 'archaeol_db')]):
            frame = ttk.Frame(iso)
            ttk.Entry(frame, textvariable=self.iso_ranges[key][0], width=6).pack(side='left')
            ttk.Label(frame, text='to').pack(side='left', padx=PAD)
            ttk.Entry(frame, textvariable=self.iso_ranges[key][1], width=6).pack(side='left')
            add_labeled(iso, row, label, frame)
        add_labeled(iso, 5, 'Archaeol chain C atoms', ttk.Entry(iso, textvariable=self.archaeol_carbons_var, width=14))
        ttk.Checkbutton(iso, text='All regioisomers (otherwise the first per number of rings)',
                        variable=self.all_isomers_var).grid(row=6, column=0, columnspan=2, sticky='w', padx=PAD)
        self.family_sections = {family: self._family_section(ranges_frame, family) for family in CORE_FAMILIES}

        self.run_button = ttk.Button(left, text='Generate', command=self.run)
        self.run_button.grid(row=2, column=0, columnspan=2, sticky='ew', pady=(PAD, 0))
        self._show_input()

        self.table = ResultTable(self, ['Name'])
        self.table.grid(row=0, column=1, sticky='nsew')
        ttk.Label(self, textvariable=self.status_var, foreground='gray').grid(
            row=1, column=0, columnspan=2, sticky='w', pady=(PAD, 0))
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

    def _family_section(self, parent, family: str) -> ttk.LabelFrame:
        """Variants of each site of a core family (all selected), only the cores of pieces.json or all combinations"""
        section = ttk.LabelFrame(parent, text=f'{family.capitalize()} variants', padding=PAD)
        sites = BACKBONES[family].sites
        lists = ttk.Frame(section)
        lists.pack(fill='both', expand=True)
        self.variant_lbs[family] = {}
        for col, (site, spec) in enumerate(sites.items()):
            frame = ttk.Frame(lists)
            frame.grid(row=0, column=col, sticky='nsew', padx=(0, PAD))
            lists.columnconfigure(col, weight=1)
            ttk.Label(frame, text=site.capitalize()).pack(anchor='w')
            labels = [value_label('variant', v, site) for v in spec.variants]
            lb = self._listbox(frame, labels, [v for v in spec.variants], height=min(8, len(labels)))
            lb.bind('<<ListboxSelect>>', lambda _, f=family: self._update_family_count(f))
            self.variant_lbs[family][site] = lb
        row = ttk.Frame(section)
        row.pack(fill='x', pady=(PAD, 0))
        ttk.Checkbutton(row, text='Only the compounds of pieces.json', variable=self.listed_only_vars[family],
                        command=lambda f=family: self._update_family_count(f)).pack(side='left')
        ttk.Label(row, textvariable=self.family_count_vars[family], foreground='gray').pack(side='right')
        self._update_family_count(family)
        return section

    def _family_cores(self, family: str) -> list[str]:
        """Cores of the family with the selected variants (sites with the same variants, the halves of carotenoids,
        match in either order)"""
        sites = BACKBONES[family].sites
        chosen = [{v.split(SEP)[0] for v in self._selected(self.variant_lbs[family][site])} for site in sites]
        interchangeable = len(sites) > 1 and len({id(s.variants) for s in sites.values()}) == 1

        def matches(variants: list[str]) -> bool:
            return all(v in c for v, c in zip(variants, chosen)) or \
                interchangeable and all(v in c for v, c in zip(reversed(variants), chosen))

        return [core for core in family_cores(family, listed_only=self.listed_only_vars[family].get())
                if matches([v for _, v in CORE_VARIANTS[core].sites])]

    def _update_family_count(self, family: str) -> None:
        self.family_count_vars[family].set(f'{len(self._family_cores(family)):,} cores')
        self._update_sections()

    @staticmethod
    def _selected(lb: tk.Listbox) -> list[str]:
        return [lb.get(i) for i in lb.curselection()]

    def _sync_core_selection(self) -> None:
        """Selection of the listed class into the selection of all classes"""
        listed = {abbreviation(self.cores_lb.get(i)) for i in range(self.cores_lb.size())}
        self._core_selection = (self._core_selection - listed) | {abbreviation(c) for c in self._selected(self.cores_lb)}

    def _set_core_class(self) -> None:
        self._sync_core_selection()
        self.cores_lb.delete(0, 'end')
        for idx, label in enumerate(CORE_CLASSES[self.core_class_var.get()]):
            self.cores_lb.insert('end', label)
            if abbreviation(label) in self._core_selection:
                self.cores_lb.selection_set(idx)

    def _selected_cores(self) -> list[str]:
        """Selected cores of all classes, in the order of the lists, core families as their cores with the selected
        variants"""
        if not hasattr(self, 'cores_lb'):
            return []  # while building
        self._sync_core_selection()
        out = []
        for label in CORE_LABELS:
            core = abbreviation(label)
            if core in self._core_selection:
                out += self._family_cores(core) if core in CORE_FAMILIES else [core]
        return out

    def _update_sections(self) -> None:
        """Show the ranges and variants that apply to the selected cores"""
        if not hasattr(self, 'family_sections') or len(self.family_sections) < len(CORE_FAMILIES):
            return  # while building
        self._sync_core_selection()
        cores = self._selected_cores()
        sections = [self.chain_section, self.isoprenoid_section, *self.family_sections.values()]
        for section in sections:
            section.pack_forget()
        visible = {self.chain_section: any(takes_chains(c) for c in cores),
                   self.isoprenoid_section: any(c in TETRAETHER_FAMILIES or c == 'AR' for c in cores)}
        visible |= {section: family in self._core_selection for family, section in self.family_sections.items()}
        for section in sections:
            if visible[section]:
                section.pack(fill='x', pady=(PAD, 0))

    def _show_input(self) -> None:
        """Show the inputs of the selected kind (ranges of building blocks or steps of the assembly tree)"""
        tree = self.input_var.get() == 'tree'
        (self.ranges_frame if tree else self.tree_frame).grid_remove()
        (self.tree_frame if tree else self.ranges_frame).grid(row=1, column=0, sticky='nsew', padx=(0, PAD))

    def set_tree(self, state: dict) -> None:
        """Generate from the assembly tree with the settings and steps of a stepper (see AssemblyStepper.state)"""
        self.input_var.set('tree')
        self._show_input()
        self.stepper.set_state(state)
        self.status_var.set('Steps taken from the Assembly tab, press "Generate" for all lipids below them.')

    def _read_inputs(self) -> dict:
        heads = [abbreviation(h) for h in self._selected(self.heads_lb)]
        cores = self._selected_cores()
        adducts = self._selected(self.adducts_lb)
        if not heads or not cores:
            raise ValueError('select at least one head group (or "(none)") and one core')
        try:
            c_range = range(int(self.c_min_var.get()), int(self.c_max_var.get()) + 1)
            db_range = range(int(self.db_min_var.get()), int(self.db_max_var.get()) + 1)
        except ValueError:
            raise ValueError('chain ranges must be whole numbers')
        chains = [f'C{c}:{db}' for c, db in product(c_range, db_range)
                  if (not self.even_var.get() or c % 2 == 0) and db <= c // 2]
        try:
            iso = {key: range(int(lo.get()), int(hi.get()) + 1) for key, (lo, hi) in self.iso_ranges.items()}
            archaeol_carbons = [int(c) for c in re.split(r'[,;\s]+', self.archaeol_carbons_var.get().strip()) if c]
        except ValueError:
            raise ValueError('the ranges of the isoprenoid cores must be whole numbers')
        return dict(heads=heads, cores=cores, adducts=adducts, chains=chains, iso=iso,
                    archaeol_carbons=archaeol_carbons, all_isomers=self.all_isomers_var.get())

    @staticmethod
    def _modifications(combo: dict) -> str:
        """e.g. '2 DB, 1 OH'"""
        return ', '.join(f'{combo[key]} {label}' for key, label in (('core_double_bonds', 'DB'), ('core_hydroxy', 'OH'),
                                                                    ('core_methyls', 'Me')) if combo.get(key))

    def run(self) -> None:
        """Generate the table, or stop a running generation"""
        if self._cancel is not None:
            self._cancel.set()
            return
        adducts = self._selected(self.adducts_lb)
        if self.input_var.get() == 'tree':
            self._run_tree(adducts)
        else:
            self._run_ranges(adducts)

    def _run_ranges(self, adduct_names: list[str]) -> None:
        try:
            params = self._read_inputs()
        except Exception as e:
            show_error(self, e)
            return
        combos = [combo for head, core in product(params['heads'], params['cores'])
                  for combo in ipl_series(head, core, params['chains'], params['iso'], params['archaeol_carbons'],
                                          params['all_isomers'])]
        if len(combos) > LARGE_BATCH and not self._confirm_large(f'{len(combos):,}'):
            return
        adducts = [Adduct(name) for name in adduct_names]

        def rows() -> Iterator[list | str]:
            for combo in combos:
                head, core, chains = combo['head'], combo['core'], combo['chains']
                modifications = {key: value for key, value in combo.items() if key not in ('head', 'core', 'chains')}
                name = display_name(head, core, chains, **modifications)
                try:
                    mol = build_ipl(head, core, chains, **modifications)
                except Exception:
                    yield name
                    continue
                mass = ExactMolWt(mol)
                yield ([name, head or '', core,
                        combo.get('core_chains') or '/'.join(chain[1:] for chain in chains),
                        self._modifications(combo), rdMolDescriptors.CalcMolFormula(mol), f'{mass:.5f}']
                       + [f'{a.mass_to_mz(mass):.5f}' for a in adducts]
                       + [Chem.MolToSmiles(mol)])

        columns = ['Name', 'Head', 'Core', 'Chains', 'Modifications', 'Formula', 'Mass'] + adduct_names + ['SMILES']
        widths = {'Name': 150, 'Head': 55, 'Core': 70, 'Chains': 80, 'Modifications': 90, 'Formula': 130,
                  'SMILES': 300}
        self._generate(rows, len(combos), columns, widths)

    def _run_tree(self, adduct_names: list[str]) -> None:
        rules, a = self.stepper.rules, self.stepper.assembly
        if rules is None or a.core is None and not messagebox.askyesno(
                'All lipids', 'No step chosen: generate all lipids of the tree?', parent=self.winfo_toplevel()):
            return
        adducts = [Adduct(name) for name in adduct_names]
        description = self.stepper.settings().describe()
        n = sum(1 for _ in islice(complete_below(rules, a), LARGE_BATCH + 1))
        if n == 0:
            show_error(self, 'no lipid below the chosen steps')
            return
        if n > LARGE_BATCH and not self._confirm_large(f'more than {LARGE_BATCH:,}'):
            return

        def rows() -> Iterator[list | str]:
            for complete in complete_below(rules, a):
                lipid = rules.lipid(complete)
                try:
                    name = lipid.name
                except Exception:
                    name = ' '.join(lipid.pieces())
                try:
                    mol = lipid.mol()
                except Exception:
                    yield name
                    continue
                mass = ExactMolWt(mol)
                chains = '_'.join(chain[1:] for chain in lipid.chains) or lipid.core_chains or ''
                mods = (lipid.core_double_bonds, lipid.core_hydroxy, lipid.core_methyls)
                yield ([name, rules.category(complete.core),'/'.join(lipid.heads), lipid.core, chains,
                        modifications_label(mods) if any(mods) else '', rdMolDescriptors.CalcMolFormula(mol),
                        f'{mass:.5f}']
                       + [f'{a.mass_to_mz(mass):.5f}' for a in adducts]
                       + [attested_by(lipid), Chem.MolToSmiles(mol)])

        columns = ['Name', 'Category', 'Head groups', 'Core', 'Chains', 'Modifications', 'Formula', 'Mass'] \
            + adduct_names + ['Attested by', 'SMILES']
        widths = {'Name': 150, 'Category': 90, 'Head groups': 70, 'Core': 70, 'Chains': 80, 'Modifications': 90,
                  'Formula': 130, 'Attested by': 110, 'SMILES': 300}
        self._generate(rows, n if n <= LARGE_BATCH else None, columns, widths, f' ({description})')

    def _confirm_large(self, n: str) -> bool:
        return messagebox.askyesno('Large batch', f'This generates {n} structures and may take a while (it can be '
                                                  f'stopped). Continue?', parent=self.winfo_toplevel())

    def _generate(self, rows: Callable[[], Iterator[list | str]], total: int | None, columns: list[str],
                  widths: dict[str, int], note: str = '') -> None:
        """Build the rows in the background (rows yields a row or the name of a lipid that could not be built), the
        button stops it (the rows built so far are shown)"""
        cancel = self._cancel = threading.Event()
        progress = self._progress = {'n': 0}

        def compute():
            out, failed = [], []
            for row in rows():
                if cancel.is_set():
                    break
                (failed if isinstance(row, str) else out).append(row)
                progress['n'] += 1
            return out, failed

        def finish():
            self._cancel = None
            self.run_button.configure(text='Generate')

        def done(result):
            out, failed = result
            finish()
            self.table.set_columns(columns, widths=widths)
            self.table.set_rows(out)
            msg = f'Generated {len(out):,} IPLs{note}.'
            if cancel.is_set():
                msg = 'Stopped. ' + msg
            if failed:
                msg += f' {len(failed)} combination(s) could not be built, e.g. {", ".join(failed[:3])}.'
            self.status_var.set(msg)

        def failed_cb(e):
            finish()
            show_error(self, e)

        def show_progress():
            if self._progress is progress and self._cancel is cancel:
                of = f' of {total:,}' if total else ''
                self.status_var.set(f'Building structures… {progress["n"]:,}{of}')
                self.after(300, show_progress)

        self.run_button.configure(text='Stop')
        show_progress()
        run_in_thread(self, compute, done, failed_cb)


class IPLBuilderFrame(ttk.Frame):
    """Combines single IPL construction and batch generation"""

    def __init__(self, master, send_targets: SendTargets = None, **kwargs):
        super().__init__(master, padding=PAD, **kwargs)
        nb = ttk.Notebook(self)
        nb.pack(fill='both', expand=True)
        self.assembly = AssemblyFrame(nb, send_targets=send_targets)
        self.blocks = IsoprenoidBlocksFrame(nb, send_targets=send_targets)
        self.batch = BatchIPLFrame(nb)
        nb.add(self.assembly, text='Build IPL')
        nb.add(self.blocks, text='Isoprenoid blocks')
        nb.add(self.batch, text='Batch / target list')

        def send_to_batch(state: dict) -> None:
            nb.select(self.batch)
            self.batch.set_tree(state)

        self.assembly.send_to_batch = send_to_batch


def main():
    from LipidCalculator.gui.common import run_standalone
    run_standalone(IPLBuilderFrame, 'IPL builder', geometry='1150x750')


if __name__ == '__main__':
    main()
