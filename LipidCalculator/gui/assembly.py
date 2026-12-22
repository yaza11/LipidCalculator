"""Step-by-step assembly of lipids along the tree of the assembly rules (structures/assembly.py), without constraints
(any building blocks that fit, structures/unconstrained.py), in strict mode (only attested combinations) or relaxed
modes (some steps from the rules, structures/attestation.py). Used by the Build and the Batch tabs of the IPL
builder."""
import threading
import tkinter as tk
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice
from tkinter import ttk
from typing import Callable, Iterator

import pandas as pd

from LipidCalculator.gui.common import PAD, SearchCombobox, run_in_thread
from LipidCalculator.structures.assembly import END, Assembly, AssemblyRules, Options, core_infos
from LipidCalculator.structures.isoprenoid.cores import CORE_TYPES
from LipidCalculator.structures.backbones import BACKBONES
from LipidCalculator.structures.pieces import PIECES_TABLE, CORE_FAMILIES, CORE_FAMILY_LABELS

SEP: str = ' – '
MODELS: dict[str, str] = {
    'unconstrained': 'Unconstrained',
    'rules': 'Assembly rules',
    'attested': 'Attested',
}
MODEL_HINTS: dict[str, str] = {
    'unconstrained': 'Any building blocks that fit together: all head groups, chains of any length (e.g. 70:3;O or, '
                     'per chain site, 18:1;(2OH)), any ring pattern of tetraethers (also as spec, e.g. '
                     '40:0_40:0(2cp)) and modifications of isoprenoid cores as far as they fit. The lists are '
                     'suggestions, type any other value and press Return.',
    'rules': 'All combinations the assembly rules allow (assembly_rules.json): per core family the allowed head '
             'groups, chain lengths and double bonds, and modifications of isoprenoid cores.',
    'attested': 'Strict: only combinations of core, head groups, chains and modifications found in the sources. '
                'Steps checked under "From the rules" offer what the assembly rules allow instead (relaxed), the '
                'other steps must still form an attested combination.',
}
CHAIN_MODES: dict[str, str | None] = {
    'as in the rules': None,
    'sum composition': 'sum',
    'per chain site': 'sites',
}
RELAX_LABELS: dict[str, str] = {'heads': 'head groups', 'chains': 'chains', 'modifications': 'modifications'}
# complete assemblies counted per background job at most (per-site chains give millions of lipids)
COUNT_BUDGET: int = 500_000


# ---------------------------------------------------------------------------------------------------------------------
# rules of the settings
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AssemblySettings:
    """Which tree to walk: the assembly rules (with a chain mode) or the attested combinations (sources, relaxed
    steps)"""
    model: str = 'rules'
    chain_mode: str | None = None
    sources: frozenset[str] | None = None  # None: all sources
    relax: frozenset[str] = frozenset()

    def describe(self) -> str:
        if self.model in ('rules', 'unconstrained'):
            mode = {None: '', 'sum': ', chains as sum composition', 'sites': ', chains per site'}[self.chain_mode]
            return f'{"assembly rules" if self.model == "rules" else "unconstrained"}{mode}'
        sources = 'all sources' if self.sources is None else ', '.join(sorted(self.sources))
        if not self.relax:
            return f'attested combinations (strict, {sources})'
        return f'attested combinations ({sources}), {", ".join(sorted(self.relax))} from the rules'


@lru_cache(maxsize=1)
def _base_rules() -> AssemblyRules:
    return AssemblyRules.load()


@lru_cache(maxsize=1)
def _attestation():
    from LipidCalculator.structures.attestation import Attestation
    return Attestation.load()


@lru_cache(maxsize=16)
def rules_for(settings: AssemblySettings) -> AssemblyRules:
    """The rules of the settings (cached, the attestation is loaded on first use)"""
    if settings.model == 'rules':
        return _base_rules().with_chain_mode(settings.chain_mode)
    if settings.model == 'unconstrained':
        from LipidCalculator.structures.unconstrained import UnconstrainedRules
        return UnconstrainedRules(_base_rules(), settings.chain_mode)
    from LipidCalculator.structures.attestation import AttestedRules
    return AttestedRules(_base_rules(), _attestation(), sources=settings.sources, relax=settings.relax)


def attestation_sources() -> dict[str, str]:
    from LipidCalculator.structures.attestation import SOURCES
    return SOURCES


def attested_by(lipid) -> str:
    """Sources that attest the combination of the lipid (comma separated), '' if none or no attestation is available"""
    from LipidCalculator.structures.attestation import assembly_path
    try:
        attestation = _attestation()
    except FileNotFoundError:
        return ''
    path = assembly_path(_base_rules(), lipid)
    found = None if isinstance(path, str) else attestation.paths.get(path)
    return ', '.join(sorted(found)) if found else ''


def replay(rules: AssemblyRules, path: list) -> tuple[Assembly, list]:
    """The assembly after the step values of path that the rules allow (the longest allowed prefix) and that prefix"""
    a, done = Assembly(), []
    for value in path:
        options = rules.options(a)
        if options is None or value not in options:
            break
        a = rules.add(a, options, value)
        done.append(value)
    return a, done


def complete_below(rules: AssemblyRules, a: Assembly) -> Iterator[Assembly]:
    """Complete and allowed assemblies below a (a itself if it is complete)"""
    # noinspection PyProtectedMember
    return rules._complete_assemblies(a)


def is_complete(rules: AssemblyRules, a: Assembly) -> bool:
    return a.core is not None and rules.options(a) is None


# ---------------------------------------------------------------------------------------------------------------------
# labels of the step values
# ---------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _piece_names() -> dict[str, str]:
    return {abbr: name for abbr, name in zip(PIECES_TABLE.abbreviation, PIECES_TABLE.name)
            if not pd.isna(name) and name != abbr}


def _variant_label(site: str | None, value: str) -> str:
    """Variant of a site of a core family with its description, e.g. 'sterol – cholest-5-en-3β-ol'"""
    for family in CORE_FAMILIES:
        variant = BACKBONES[family].sites.get(site, None)
        variant = variant and variant.variants.get(value)
        if variant is not None:
            label = getattr(variant, 'label', '')
            return f'{value}{SEP}{label}' if label and label != value else value
    return value


def _chain(chain: str) -> str:
    return chain[1:] if chain.startswith('C') and chain[1:2].isdigit() else chain


def modifications_label(mods) -> str:
    """e.g. '2 DB, 1 OH', 'none'"""
    db, oh, me = mods
    return ', '.join(f'{n} {label}' for n, label in ((db, 'DB'), (oh, 'OH'), (me, 'Me')) if n) or 'none'


def value_label(kind: str, value, site: str | None = None) -> str:
    """Label of a step value in the selection lists (site: of the step, for the variants of core families)"""
    if kind == 'core' and value in CORE_FAMILIES:
        return f'{value}{SEP}{CORE_FAMILY_LABELS[value]}'
    if kind == 'variant':
        return _variant_label(site, value)
    if kind == 'core':
        info = core_infos().get(value)
        if info is not None and info.kind == 'isoprenoid':
            return f'{value}{SEP}{CORE_TYPES[value].description}'
        return f'{value}{SEP}{_piece_names()[value]}' if value in _piece_names() else value
    if kind == 'head':
        if value is END:
            return '(end: no further head groups)'
        return f'{value}{SEP}{_piece_names()[value]}' if value in _piece_names() else value
    if kind == 'sum':
        return '/'.join(_chain(c) for c in value)
    if kind == 'chain':
        return _chain(value)
    if kind == 'presets':
        core, _, isomer = value.partition('|')
        return f'{core} (ArchLips isomer {isomer})' if isomer else core
    if kind == 'modifications':
        return modifications_label(value)
    return str(value)


def _unique(labels: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for label in labels:
        seen[label] = seen.get(label, 0) + 1
        out.append(label if seen[label] == 1 else f'{label} ({seen[label]})')
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the widget
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class _Step:
    options: Options
    values: list
    labels: list[str]
    var: tk.StringVar
    widgets: list[tk.Widget] = field(default_factory=list)
    counts: list[int | None] | None = None


class AssemblyStepper(ttk.Frame):
    """
    Choose the tree (assembly rules or attested combinations, see AssemblySettings) and walk it step by step: each
    step lists what the tree allows next (core, head groups, END, chains, modifications), choosing a value adds the next
    step; changing an earlier step drops the later ones. on_change(rules, assembly) is called after every change, the
    number of lipids below each value is counted in the background.
    """

    def __init__(self, master, on_change: Callable[[AssemblyRules, Assembly], None] | None = None,
                 model: str = 'rules', **kwargs):
        super().__init__(master, **kwargs)
        self.on_change = on_change
        self.model_var = tk.StringVar(self, value=model)
        self.chain_mode_var = tk.StringVar(self, value=list(CHAIN_MODES)[0])
        self.source_vars: dict[str, tk.BooleanVar] = {s: tk.BooleanVar(self, value=True)
                                                      for s in attestation_sources()}
        self.relax_vars: dict[str, tk.BooleanVar] = {k: tk.BooleanVar(self, value=False) for k in RELAX_LABELS}
        self.rule_var = tk.StringVar(self, value='')
        self.count_var = tk.StringVar(self, value='')
        self.rules: AssemblyRules | None = None
        self.assembly: Assembly = Assembly()
        self.path: list = []
        self.steps: list[_Step] = []
        self._job = 0  # generation of the background counts, older results are dropped
        self._cancel = threading.Event()
        self._build()
        self._apply_settings()

    # --- layout ---
    def _build(self) -> None:
        model = ttk.LabelFrame(self, text='Tree', padding=PAD)
        model.pack(fill='x')
        radios = ttk.Frame(model)
        radios.pack(anchor='w')
        for key, label in MODELS.items():
            ttk.Radiobutton(radios, text=label, value=key, variable=self.model_var,
                            command=self._apply_settings).pack(side='left', padx=(0, PAD * 2))

        self.rules_options = ttk.Frame(model)
        ttk.Label(self.rules_options, text='Chains').pack(side='left')
        cb = ttk.Combobox(self.rules_options, textvariable=self.chain_mode_var, values=list(CHAIN_MODES),
                          state='readonly', width=18)
        cb.pack(side='left', padx=PAD)
        cb.bind('<<ComboboxSelected>>', lambda _: self._apply_settings())

        self.attested_options = ttk.Frame(model)
        ttk.Label(self.attested_options, text='Sources').grid(row=0, column=0, sticky='nw', pady=(0, PAD))
        sources = ttk.Frame(self.attested_options)
        sources.grid(row=0, column=1, sticky='w', pady=(0, PAD))
        for k, (source, var) in enumerate(self.source_vars.items()):
            check = ttk.Checkbutton(sources, text=source, variable=var, command=self._apply_settings)
            check.grid(row=k // 3, column=k % 3, sticky='w', padx=(PAD, PAD * 2))
        ttk.Label(self.attested_options, text='From the rules').grid(row=1, column=0, sticky='w')
        relax = ttk.Frame(self.attested_options)
        relax.grid(row=1, column=1, sticky='w')
        for key, var in self.relax_vars.items():
            ttk.Checkbutton(relax, text=RELAX_LABELS[key], variable=var,
                            command=self._apply_settings).pack(side='left', padx=(PAD, PAD * 2))
        self.model_hint = ttk.Label(model, foreground='gray', justify='left', wraplength=380)
        self.model_hint.pack(anchor='w', pady=(PAD, 0))

        steps = ttk.LabelFrame(self, text='Steps', padding=PAD)
        steps.pack(fill='x', pady=(PAD, 0))
        self.steps_frame = ttk.Frame(steps)
        self.steps_frame.pack(fill='x')
        self.steps_frame.columnconfigure(1, weight=1)
        ttk.Label(steps, textvariable=self.rule_var, foreground='gray', justify='left', wraplength=380).pack(
            anchor='w', pady=(PAD, 0))
        bottom = ttk.Frame(steps)
        bottom.pack(fill='x', pady=(PAD, 0))
        ttk.Button(bottom, text='Back', command=self.back, width=8).pack(side='left')
        ttk.Button(bottom, text='Reset', command=self.reset, width=8).pack(side='left', padx=PAD)
        ttk.Label(bottom, textvariable=self.count_var).pack(side='left', padx=PAD)

    # --- settings ---
    def settings(self) -> AssemblySettings:
        if self.model_var.get() != 'attested':
            return AssemblySettings(self.model_var.get(), CHAIN_MODES[self.chain_mode_var.get()])
        sources = frozenset(s for s, var in self.source_vars.items() if var.get())
        return AssemblySettings('attested', None, None if len(sources) == len(self.source_vars) else sources,
                                frozenset(k for k, var in self.relax_vars.items() if var.get()))

    def _apply_settings(self) -> None:
        """New rules from the settings, the steps chosen so far are kept as far as the new rules allow them"""
        attested = self.model_var.get() == 'attested'
        self.rules_options.pack_forget()
        self.attested_options.pack_forget()
        (self.attested_options if attested else self.rules_options).pack(anchor='w', pady=(PAD, 0),
                                                                         before=self.model_hint)
        settings = self.settings()
        if attested and settings.sources is not None and not settings.sources:
            self.model_hint.configure(text='Select at least one source.')
            return
        try:
            self.rules = rules_for(settings)
        except Exception as e:  # e.g. attestation file missing
            self.model_hint.configure(text=f'Not available: {e}')
            self.model_var.set('rules')
            self._apply_settings()
            return
        self.model_hint.configure(text=MODEL_HINTS[settings.model])
        self.set_path(self.path, rebuild=True)

    @property
    def unconstrained(self) -> bool:
        return self.model_var.get() == 'unconstrained'

    def state(self) -> dict:
        """Settings and chosen steps (see set_state)"""
        return dict(settings=self.settings(), path=list(self.path))

    def set_state(self, state: dict) -> None:
        settings: AssemblySettings = state['settings']
        self.model_var.set(settings.model)
        self.chain_mode_var.set(next(k for k, v in CHAIN_MODES.items() if v == settings.chain_mode))
        for source, var in self.source_vars.items():
            var.set(settings.sources is None or source in settings.sources)
        for key, var in self.relax_vars.items():
            var.set(key in settings.relax)
        self.path = list(state['path'])
        self._apply_settings()

    # --- steps ---
    def set_path(self, path: list, rebuild: bool = False) -> None:
        """Replay the step values (as far as the rules allow) and show the steps. The rows of the steps whose previous
        steps are unchanged are kept (the options of a step depend only on them), unless rebuild (new rules)."""
        old = self.path
        self.assembly, self.path = replay(self.rules, path)
        same = 0
        while not rebuild and same < min(len(old), len(self.path)) and old[same] == self.path[same]:
            same += 1
        n_keep = 0 if rebuild else min(len(self.steps), same + 1)
        for step in self.steps[n_keep:]:
            for w in step.widgets:
                w.destroy()
        self.steps = self.steps[:n_keep]
        a = Assembly()
        for k, value in enumerate(self.path):
            options = self.rules.options(a)
            if k < n_keep:
                self._show_value(self.steps[k], value)
            else:
                self._add_step(options, value, chosen=True)
            a = self.rules.add(a, options, value)
        if (options := self.rules.options(a)) is not None:
            if len(self.steps) > len(self.path):
                self.steps[-1].var.set('')  # kept row, now open again
            else:
                self._add_step(options)
        self._changed()

    def _show_value(self, step: _Step, value) -> None:
        """Show the chosen value in the row of a step (a typed value is added to the list of the row)"""
        if value not in step.values:
            step.values.append(value)
            step.labels = _unique([value_label(step.options.kind, v, step.options.site) for v in step.values])
            if step.counts is not None:
                step.counts.append(None)
            step.widgets[1].all_values = self._display_labels(step)
            step.widgets[1].configure(values=step.widgets[1].all_values)
        step.var.set(self._display_labels(step)[step.values.index(value)])

    def _add_step(self, options: Options, value=None, chosen: bool = False) -> None:
        """A row for the step, with its value if it is chosen (the value END is None)"""
        values = list(options)
        if chosen and value not in values:  # a typed value
            values.append(value)
        labels = _unique([value_label(options.kind, v, options.site) for v in values])
        k = len(self.steps)
        var = tk.StringVar(self, value='')
        label = ttk.Label(self.steps_frame, text=options.site.capitalize())
        label.grid(row=k, column=0, sticky='w', padx=PAD, pady=2)
        cb = SearchCombobox(self.steps_frame, textvariable=var, values=labels, width=34,
                            free_text=options.parse is not None)
        cb.grid(row=k, column=1, sticky='ew', padx=PAD, pady=2)
        cb.bind('<<ComboboxSelected>>', lambda _, k=k: self._select(k))
        if chosen:
            var.set(labels[values.index(value)])
        self.steps.append(_Step(options, values, labels, var, [label, cb]))

    def _value(self, step: _Step, text: str):
        """The value of the text of a step: a listed label, the abbreviation of a listed piece, a typed value (steps
        with Options.parse) or the only label starting with the text; raises ValueError"""
        text = text.strip()
        labels = self._display_labels(step)
        if text in labels:
            return step.values[labels.index(text)]
        keys = [label.split(SEP)[0].split('  [')[0].strip().lower() for label in step.labels]
        if text.lower() in keys:
            return step.values[keys.index(text.lower())]
        if step.options.parse is not None:
            return step.options.parse(text)
        starting = [i for i, label in enumerate(step.labels) if label.lower().startswith(text.lower())]
        if len(starting) == 1:
            return step.values[starting[0]]
        raise ValueError(f'"{text}" is not one of the values of this step')

    def _select(self, k: int) -> None:
        step = self.steps[k]
        try:
            value = self._value(step, step.var.get())
        except ValueError as e:
            self.rule_var.set(str(e))
            return
        if value not in step.options:
            self.rule_var.set(f'"{step.var.get()}" does not fit here ({step.options.rule})')
            return
        if k < len(self.path) and self.path[k] == value:
            step.var.set(self._display_labels(step)[step.values.index(value)])
            return  # unchanged, the later steps stay
        self.set_path(self.path[:k] + [value])

    def back(self) -> None:
        self.set_path(self.path[:-1])

    def reset(self) -> None:
        self.set_path([])

    def _changed(self) -> None:
        last = self.steps[-1] if self.steps and len(self.steps) > len(self.path) else None
        self.rule_var.set(f'Next: {last.options.rule}' if last else 'Complete.')
        if last is not None:
            last.widgets[1].focus_set()
        self._count()
        if self.on_change is not None:
            self.on_change(self.rules, self.assembly)

    def complete(self) -> bool:
        return is_complete(self.rules, self.assembly)

    # --- counts of the lipids below each value of the open step ---
    def _display_labels(self, step: _Step) -> list[str]:
        if step.counts is None:
            return step.labels
        return [label if n is None else f'{label}  [{n:,}]' for label, n in zip(step.labels, step.counts)]

    def _count(self) -> None:
        self._cancel.set()
        self._cancel = cancel = threading.Event()
        self._job += 1
        job, rules, a = self._job, self.rules, self.assembly
        step = self.steps[-1] if len(self.steps) > len(self.path) else None
        # the callbacks hold no tk variables (they end up in reference cycles of run_in_thread, which the garbage
        # collector may release in the worker thread, where releasing a tk variable raises); the steps are unchanged
        # while the job is the current one
        options, values = (step.options, list(step.values)) if step is not None else (None, None)
        del step
        if self.unconstrained and options is not None:
            self.count_var.set('lists are suggestions')  # counting them says little and takes long
            return
        self.count_var.set('counting…')

        def compute():
            budget = COUNT_BUDGET
            if options is None:
                n = sum(1 for _ in complete_below(rules, a))
                return None, n, False
            counts: list[int | None] = []
            for value in values:
                if budget <= 0 or cancel.is_set():
                    counts.append(None)
                    continue
                n = sum(1 for _ in islice(complete_below(rules, rules.add(a, options, value)), budget + 1))
                budget -= n
                counts.append(n if budget >= 0 else None)
            return counts, sum(n for n in counts if n is not None), any(n is None for n in counts)

        def done(result):
            if job != self._job:
                return
            counts, total, partial = result
            if options is None:
                self.count_var.set('allowed' if total else 'not allowed by the tree')
                return
            step = self.steps[-1]
            step.counts = counts
            current = step.var.get()
            step.widgets[1].all_values = self._display_labels(step)
            step.widgets[1].configure(values=step.widgets[1].all_values)
            step.var.set(current)
            self.count_var.set(f'{"more than " if partial else ""}{total:,} lipid(s) below')

        run_in_thread(self, compute, done, lambda e: self.count_var.set(f'counting failed: {e}'))
