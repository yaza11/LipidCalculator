"""GUI for MS2 fragments of lipids: characteristic fragments of a lipid (rules of its class mined from spectral
libraries, see ms2/characteristic.py) and annotation of a measured peak list with fragments explained by its building
blocks (ms2/building_blocks.py)."""
# noinspection PyUnresolvedReferences
import LipidCalculator.gui._gui_log  # noqa: F401  (must stay first)
import re
import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd

from LipidCalculator import Adduct
from LipidCalculator.gui.common import (
    PAD, PlotCanvas, ResultTable, add_labeled, adduct_combobox, run_in_thread, show_error
)
from LipidCalculator.structures.lipid import Lipid

DEFAULT_ADDUCT: str = '[M+H]+'
EVIDENCE_HELP: str = ('evidence: measured = rule confirmed by measured library spectra, in silico = by in silico '
                      'spectra (ArchLips, MS-DIAL, MP1) only, rule only = no rules for this class (single cleavages)')

_NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def parse_peak_list(text: str) -> list[tuple[float, float]]:
    """Peaks (m/z, intensity) of a pasted peak list: one peak per line, m/z and intensity separated by spaces, tabs,
    commas or semicolons; lines without a number (headers) are skipped, a lone m/z gets the intensity 100"""
    peaks = []
    for line in text.splitlines():
        line = line.strip()
        if not line or not _NUMBER.match(line):
            continue
        fields = [f for f in re.split(r'[\s,;]+', line) if f]
        try:
            values = [float(f) for f in fields[:2]]
        except ValueError:
            continue
        if values[0] <= 0:
            continue
        peaks.append((values[0], values[1] if len(values) > 1 else 100.))
    return peaks


def _fmt(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    return f'{value:.{digits}f}'


def _class_of(lipid: Lipid) -> str:
    from LipidCalculator.ms2.characteristic import lipid_class
    try:
        return lipid_class(lipid)
    except Exception:
        return '?'


class FragmentPanel(ttk.Frame):
    """Characteristic fragments of a lipid with an adduct (table), computed in the background"""

    COLUMNS = ['m/z', 'Ion formula', 'Fragment', 'Exp. rel. int.', 'Frequency', 'Evidence']
    WIDTHS = {'m/z': 80, 'Ion formula': 110, 'Fragment': 320, 'Exp. rel. int.': 80, 'Frequency': 70, 'Evidence': 75}

    def __init__(self, master, height: int = 6, **kwargs):
        super().__init__(master, **kwargs)
        self.hydrocarbons_var = tk.BooleanVar(self, value=False)
        self.info_var = tk.StringVar(self, value='')
        self._job = 0
        self._shown: tuple[Lipid, str] | None = None
        header = ttk.Frame(self)
        header.pack(fill='x')
        ttk.Label(header, text='Characteristic fragments', font=('TkDefaultFont', 9, 'bold')).pack(side='left')
        ttk.Checkbutton(header, text='Chain hydrocarbon ions', variable=self.hydrocarbons_var,
                        command=self._refresh).pack(side='right')
        ttk.Label(self, textvariable=self.info_var, foreground='gray', justify='left').pack(anchor='w')
        self.table = ResultTable(self, self.COLUMNS, height=height)
        self.table.set_columns(self.COLUMNS, widths=self.WIDTHS)
        self.table.pack(fill='both', expand=True)

    def clear(self) -> None:
        self._job += 1
        self._shown = None
        self.info_var.set('')
        self.table.set_rows([])

    def _refresh(self) -> None:
        if self._shown is not None:
            self.show(*self._shown)

    def show(self, lipid: Lipid | None, adduct: str | None) -> None:
        if lipid is None:
            self.clear()
            return
        adduct = adduct or DEFAULT_ADDUCT
        self._job += 1
        job = self._job
        self._shown = (lipid, adduct)
        hydrocarbons = self.hydrocarbons_var.get()
        self.info_var.set(f'{adduct}: computing…')

        def compute():
            from LipidCalculator.ms2.characteristic import characteristic_fragments
            return _class_of(lipid), characteristic_fragments(lipid, adduct, hydrocarbon_ions=hydrocarbons)

        def done(result):
            if job != self._job:
                return
            cls, df = result
            self.table.set_rows([(f'{r.mz:.4f}', r.ion_formula, r.label, _fmt(r.expected_relative_intensity),
                                  _fmt(r.frequency), r.evidence) for r in df.itertuples()])
            evidence = ', '.join(f'{n} {e}' for e, n in df.evidence.value_counts().items()) if len(df) else 'none'
            self.info_var.set(f'{cls} {adduct}: {len(df)} fragment(s) ({evidence})')

        def failed(e):
            if job == self._job:
                self.table.set_rows([])
                self.info_var.set(f'{adduct}: no fragments ({e})')

        run_in_thread(self, compute, done, failed)


class MS2AnnotationFrame(ttk.Frame):
    """Characteristic fragments of a lipid and annotation of an MS2 peak list with fragments of its building blocks"""

    COLUMNS = ['m/z', 'Rel. int.', 'Ion formula', 'Fragment', 'Complexity', 'Error (mDa)', 'Characteristic',
               'Evidence']
    WIDTHS = {'m/z': 80, 'Rel. int.': 60, 'Ion formula': 110, 'Fragment': 320, 'Complexity': 70,
              'Error (mDa)': 75, 'Characteristic': 85, 'Evidence': 75}

    def __init__(self, master, **kwargs):
        super().__init__(master, padding=PAD * 2, **kwargs)
        self.name_var = tk.StringVar(self, value='PC 16:0_18:1')
        self.adduct_var = tk.StringVar(self, value=DEFAULT_ADDUCT)
        self.ppm_var = tk.StringVar(self, value='10')
        self.mda_var = tk.StringVar(self, value='5')
        self.min_rel_var = tk.StringVar(self, value='0.05')
        self.summary_var = tk.StringVar(self, value='')
        # lipid handed over by another tab (e.g. an isoprenoid core spec without a parseable name), used until the
        # name is edited
        self._received: Lipid | None = None
        self._setting_name = False
        self._job = 0
        self._build()
        self.name_var.trace_add('write', lambda *_: self._name_edited())

    def _build(self) -> None:
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky='nsw', padx=(0, PAD * 2))
        form = ttk.LabelFrame(left, text='Lipid', padding=PAD)
        form.pack(fill='x')
        entry = add_labeled(form, 0, 'Name', ttk.Entry(form, textvariable=self.name_var, width=30))
        entry.bind('<Return>', lambda _: self.annotate())
        cb = add_labeled(form, 1, 'Adduct', adduct_combobox(form, self.adduct_var, include_neutral=False))
        cb.bind('<<ComboboxSelected>>', lambda _: self.annotate())

        peaks = ttk.LabelFrame(left, text='MS2 peak list (m/z intensity)', padding=PAD)
        peaks.pack(fill='both', expand=True, pady=PAD)
        self.peaks_text = tk.Text(peaks, width=30, height=14, wrap='none')
        self.peaks_text.pack(fill='both', expand=True)
        ttk.Label(peaks, text='one peak per line, optional; empty: theoretical\nspectrum of the characteristic fragments',
                  foreground='gray', justify='left').pack(anchor='w')

        settings = ttk.LabelFrame(left, text='Matching', padding=PAD)
        settings.pack(fill='x')
        add_labeled(settings, 0, 'Tolerance', ttk.Entry(settings, textvariable=self.ppm_var, width=6), 'ppm')
        add_labeled(settings, 1, 'and at most', ttk.Entry(settings, textvariable=self.mda_var, width=6), 'mDa')
        add_labeled(settings, 2, 'Min. rel. intensity', ttk.Entry(settings, textvariable=self.min_rel_var, width=6))
        btns = ttk.Frame(left)
        btns.pack(fill='x', pady=PAD)
        ttk.Button(btns, text='Annotate', command=self.annotate).pack(side='left')
        ttk.Button(btns, text='Clear peaks', command=lambda: self.peaks_text.delete('1.0', 'end')).pack(
            side='left', padx=PAD)

        right = ttk.PanedWindow(self, orient='vertical')
        right.grid(row=0, column=1, sticky='nsew')
        self.plot = PlotCanvas(right, figsize=(6, 3))
        right.add(self.plot, weight=2)
        result = ttk.Frame(right)
        ttk.Label(result, textvariable=self.summary_var, justify='left').pack(anchor='w')
        self.table = ResultTable(result, self.COLUMNS, height=8)
        self.table.set_columns(self.COLUMNS, widths=self.WIDTHS)
        self.table.pack(fill='both', expand=True)
        right.add(result, weight=2)
        self.fragments = FragmentPanel(right, height=6)
        # the checkbox of the panel also applies to the annotation
        self.fragments.hydrocarbons_var.trace_add('write', lambda *_: self.annotate(fragments=False))
        right.add(self.fragments, weight=1)
        ttk.Label(self, text=EVIDENCE_HELP, foreground='gray', wraplength=900, justify='left').grid(
            row=1, column=0, columnspan=2, sticky='w', pady=(PAD, 0))

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

    def _name_edited(self) -> None:
        if not self._setting_name:
            self._received = None

    def set_input(self, payload: dict) -> None:
        lipid = payload.get('lipid')
        if lipid is not None:
            self._setting_name = True
            try:
                self.name_var.set(lipid if isinstance(lipid, str) else lipid.name)
            finally:
                self._setting_name = False
            self._received = lipid if isinstance(lipid, Lipid) else None
        if payload.get('adduct'):
            self.adduct_var.set(payload['adduct'])
        self.annotate()

    def lipid(self) -> Lipid:
        if self._received is not None:
            return self._received
        name = self.name_var.get().strip()
        if not name:
            raise ValueError('enter a lipid name')
        return Lipid.parse(name)

    def _settings(self) -> tuple[float, float, float]:
        try:
            return float(self.ppm_var.get()), float(self.mda_var.get()), float(self.min_rel_var.get())
        except ValueError:
            raise ValueError('tolerances and minimum relative intensity must be numbers')

    def annotate(self, fragments: bool = True) -> None:
        try:
            lipid = self.lipid()
            adduct = Adduct(self.adduct_var.get()).name
            ppm, mda, min_rel = self._settings()
        except Exception as e:
            show_error(self, e)
            return
        if fragments:
            self.fragments.show(lipid, adduct)
        peaks = parse_peak_list(self.peaks_text.get('1.0', 'end'))
        self._job += 1
        job = self._job
        hydrocarbons = self.fragments.hydrocarbons_var.get()
        if not peaks:
            self._show_theoretical(lipid, adduct, hydrocarbons, job)
            return
        self.summary_var.set('annotating…')

        def compute():
            from LipidCalculator.ms2.characteristic import annotate_peaks
            return annotate_peaks(lipid, adduct, peaks, ppm=ppm, mda=mda, min_rel_intensity=min_rel,
                                  hydrocarbon_ions=hydrocarbons)

        def done(df: pd.DataFrame):
            if job != self._job:
                return
            self.table.set_rows([
                (f'{r.mz:.4f}', f'{r.relative_intensity:.3f}', r.ion_formula, r.label,
                 '' if r.complexity is None or pd.isna(r.complexity) else int(r.complexity),
                 _fmt(r.error_mda), 'yes' if r.characteristic else '', r.evidence)
                for r in df.itertuples()])
            n_explained = int(df.ion_formula.notna().sum())
            self.summary_var.set(
                f'{lipid.name} ({_class_of(lipid)}) {adduct}: {n_explained} of {len(df)} peaks explained, '
                f'{df.attrs["explained_intensity"]:.0%} of the intensity; '
                f'{int(df.characteristic.sum())} characteristic for the class')
            self._plot(df, adduct)

        def failed(e):
            if job == self._job:
                self.summary_var.set(f'Could not annotate: {e}')

        run_in_thread(self, compute, done, failed)

    def _show_theoretical(self, lipid: Lipid, adduct: str, hydrocarbons: bool, job: int) -> None:
        """Without a peak list: theoretical spectrum of the characteristic fragments (expected relative intensities;
        fragments without a class rule, evidence "rule only", are drawn with a nominal height)"""
        self.summary_var.set('computing theoretical fragments…')

        def compute():
            from LipidCalculator.ms2.characteristic import characteristic_fragments
            return characteristic_fragments(lipid, adduct, hydrocarbon_ions=hydrocarbons)

        def done(df: pd.DataFrame):
            if job != self._job:
                return
            self.table.set_rows([
                (f'{r.mz:.4f}', _fmt(r.expected_relative_intensity, 3), r.ion_formula, r.label, '', '',
                 'yes' if r.evidence != 'rule only' else '', r.evidence)
                for r in df.itertuples()])
            self.summary_var.set(
                f'{lipid.name} ({_class_of(lipid)}) {adduct}: no peaks entered, theoretical spectrum of '
                f'{len(df)} characteristic fragment(s) (Rel. int. = expected relative intensity)')
            self._plot_theoretical(df)

        def failed(e):
            if job == self._job:
                self.table.set_rows([])
                self.summary_var.set(f'No theoretical fragments: {e}')
                self._plot(pd.DataFrame(), adduct)

        run_in_thread(self, compute, done, failed)

    def _plot_theoretical(self, df: pd.DataFrame) -> None:
        ax = self.plot.ax
        self.plot.clear()
        if not df.empty:
            known = df.expected_relative_intensity.notna()
            if known.any():
                ax.vlines(df.mz[known], 0, df.expected_relative_intensity[known], color='tab:red',
                          label='characteristic (expected intensity)')
            if (~known).any():
                ax.vlines(df.mz[~known], 0, .5, color='tab:orange', linestyles='dashed',
                          label='rule only (no intensity known)')
            heights = df.expected_relative_intensity.fillna(.5)
            for r, h in zip(df.itertuples(), heights):
                ax.annotate(r.ion_formula, (r.mz, h), textcoords='offset points', xytext=(0, 2), ha='center',
                            fontsize=7, rotation=90)
            ax.legend(loc='lower left', bbox_to_anchor=(0, 1.), ncols=2, fontsize=8, frameon=False)
            ax.set_ylim(0, 1.6)
            ax.set_xlim(0, df.mz.max() * 1.1)
        ax.set_xlabel('m/z')
        ax.set_ylabel('expected relative intensity')
        self.plot.draw()

    def _plot(self, df: pd.DataFrame, adduct: str) -> None:
        ax = self.plot.ax
        self.plot.clear()
        if not df.empty:
            explained = df.ion_formula.notna()
            characteristic = df.characteristic.astype(bool)
            for mask, color, label in ((~explained, 'lightgray', 'unexplained'),
                                       (explained & ~characteristic, 'tab:blue', 'explained'),
                                       (characteristic, 'tab:red', 'characteristic')):
                if mask.any():
                    ax.vlines(df.mz[mask], 0, df.relative_intensity[mask], color=color, label=label)
            for r in df[explained].itertuples():
                if r.relative_intensity >= .05:
                    ax.annotate(r.ion_formula, (r.mz, r.relative_intensity), textcoords='offset points',
                                xytext=(0, 2), ha='center', fontsize=7, rotation=90)
            # above the axes, so that it does not hide peaks
            ax.legend(loc='lower left', bbox_to_anchor=(0, 1.), ncols=3, fontsize=8, frameon=False)
            ax.set_ylim(0, 1.6)  # room for the vertical labels of the base peak
        ax.set_xlabel('m/z')
        ax.set_ylabel('relative intensity')
        self.plot.draw()


def main():
    from LipidCalculator.gui.common import run_standalone
    run_standalone(MS2AnnotationFrame, 'MS2 fragments', geometry='1200x780')


if __name__ == '__main__':
    main()
