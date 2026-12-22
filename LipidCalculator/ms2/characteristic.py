"""
Characteristic MS2 fragments of lipids: intense peaks of library spectra that are explained by simple fragmentation
(cleavage of the linkages between building blocks, see ms2/building_blocks.py), generalised to rules per lipid class
and adduct.

1. per compound (mine): the peaks of each library spectrum with at least min_rel_intensity of the base peak are
   explained by the simplest fragment of the lipid named by the entry (or stay unexplained)
2. per class (class_rules): the explanations are chain-independent rules (e.g. '[M+H]+ - PE head (+O+H)'), a rule is
   characteristic for a class and adduct if it explains an intense peak in at least min_frequency of the spectra with
   a median relative intensity of at least min_median_intensity
3. per species (characteristic_fragments): the characteristic rules of its class applied to any lipid

Library spectra are mostly in silico (ArchLips, MS-DIAL, MP1: rule-based, their intensities are given by the rules),
measured spectra (MSMS-Public) are counted separately (columns *_measured).

Command line:
    python -m LipidCalculator.ms2.characteristic library.sqlite --out-dir results [--sample 5000] [--workers 8]
"""
import argparse
import json
import logging
import os
import re
from collections import defaultdict
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

from LipidCalculator.chemistry.adduct import Adduct
from LipidCalculator.chemistry.composition import Composition
from LipidCalculator.logging_utils import quiet
from LipidCalculator.ms2.building_blocks import candidate_fragments, explain, Candidate, HYDROCARBON_RULE_PREFIX
from LipidCalculator.ms2.library_spectra import iter_spectra, LibrarySpectrum
from LipidCalculator.structures.lipid import Lipid

logger = logging.getLogger(__name__)

RULES_PATH: str = os.path.join(os.path.dirname(__file__), 'data', 'characteristic_fragments.json')

MIN_REL_INTENSITY: float = .1
MIN_FREQUENCY: float = .5
MIN_MEDIAN_INTENSITY: float = .2
MIN_SPECTRA: int = 3
FIXED_SHARE: float = .9
# fragments of dimeric archaeols (e.g. BPG, DGD-PA) need three cleavages
MAX_CLEAVAGES: int = 3
MAX_WATER: int = 2
# m/z of the in silico libraries (ArchLips, MS-DIAL, MP1) are calculated without the electron mass (fragments are on
# average 0.547 mDa above the ion m/z), they are compared after subtracting it
ELECTRON_MASS: float = 5.485799e-4
IN_SILICO_MZ_SHIFT: float = ELECTRON_MASS


def lipid_class(lipid: Lipid) -> str:
    """Head groups and core type, e.g. PE-DAG, 2G-GDGT, PG-AR (isoprenoid cores by their type, chains and rings are
    not part of the class)"""
    from LipidCalculator.structures.assembly import isoprenoid_core
    core = lipid.core
    try:
        iso = isoprenoid_core(core)
    except Exception:
        iso = None
    if iso is not None:
        core = iso[1]
    return '-'.join([*lipid.heads, core])


def normalized_name(name: str) -> str | None:
    """Names of measured spectra (MSMS-Public) in a form parse_library_name accepts, e.g. PC(16:0/18:1(9Z)) -->
    PC 16:0/18:1, LysoPC(0:0/18:0) --> LPC 18:0, Ceramide (d18:1/16:0) --> Cer 18:1;O2/16:0; None for isotope labelled
    standards"""
    if re.search(r'\(d\d+\)\s*$', name):
        return None
    name = re.sub(r'_.*$', '', name).strip()  # 'MGDG (18:3/18:3)_(2S)-1,2-bis-O-...'
    name = re.sub(r'\((?:\d+[EZ]?,?)+\)', '', name)  # double bond positions
    name = re.sub(r'^LysoP([CEGSI])', r'LP\1', name)
    name = re.sub(r'^TAG\b', 'TG', name)
    name = re.sub(r'^Ceramide \(d(\d+:\d+)/(\d+:\d+)\)', r'Cer \1;O2/\2', name)
    if m := re.fullmatch(r'([A-Za-z]+) ?\(([\d:/_]+)\)', name):
        chains = [c for c in re.split('[/_]', m[2]) if c != '0:0']
        name = f'{m[1]} {"/".join(chains)}'
    return name


@lru_cache(maxsize=4096)
def _parse(name: str) -> Lipid | None:
    """Lipid of a library name (also normalized, see normalized_name), None if it cannot be parsed or built"""
    from LipidCalculator.databases.reference_library import parse_library_name
    for n in dict.fromkeys([name, normalized_name(name)]):
        if not n:
            continue
        try:
            lipid = parse_library_name(n)
            lipid.mol()  # fails for lipids that cannot be built
            return lipid
        except Exception:
            continue
    return None


@lru_cache(maxsize=2048)
def _candidates(name: str, adduct: str, max_cleavages: int, max_water: int) -> tuple[Candidate, ...] | None:
    lipid = _parse(name)
    if lipid is None:
        return None
    try:
        return tuple(candidate_fragments(lipid, adduct, max_cleavages=max_cleavages, max_water=max_water))
    except Exception as e:
        logger.info(f'no fragments for {name} {adduct}: {e}')
        return None


def _same_formula(lipid: Lipid, formula: str | None) -> bool:
    if not formula:
        return True
    try:
        return Composition(formula).atoms == Composition(lipid.formula).atoms
    except Exception:
        return True


def analyse_spectrum(spectrum: LibrarySpectrum, min_rel_intensity: float = MIN_REL_INTENSITY, ppm: float = 10,
                     mda: float = 5, max_cleavages: int = MAX_CLEAVAGES, max_water: int = MAX_WATER,
                     in_silico_mz_shift: float = IN_SILICO_MZ_SHIFT, measured_ppm: float = 20,
                     measured_mda: float = 10) -> tuple[str, list[dict]]:
    """(status, rows of the intense peaks with their explanation), status: 'ok', 'not parsed', 'formula differs',
    'no adduct', 'no fragments'. in_silico_mz_shift: subtracted from the m/z of in silico spectra, measured spectra
    (often low resolution) are matched with measured_ppm/ measured_mda instead of ppm/ mda"""
    lipid = _parse(spectrum.name)
    if lipid is None:
        return 'not parsed', []
    if not spectrum.adduct:
        return 'no adduct', []
    if not _same_formula(lipid, spectrum.formula):
        return 'formula differs', []
    try:
        adduct = Adduct(spectrum.adduct).name
    except Exception:
        return 'no adduct', []
    candidates = _candidates(spectrum.name, adduct, max_cleavages, max_water)
    if candidates is None:
        return 'no fragments', []
    base = max(i for _, i in spectrum.peaks)
    idcs = [k for k, (_, i) in enumerate(spectrum.peaks) if i >= min_rel_intensity * base]
    peaks = [spectrum.peaks[k] for k in idcs]
    annotations = [spectrum.annotations[k] for k in idcs]
    shift = 0. if spectrum.is_measured else in_silico_mz_shift
    if spectrum.is_measured:
        ppm, mda = measured_ppm, measured_mda
    explanations = explain(list(candidates), [(mz - shift, i) for mz, i in peaks], ppm=ppm, mda=mda,
                           annotations=annotations)
    rows = []
    for e in explanations:
        c = e.candidate
        rows.append(dict(
            feature_id=spectrum.feature_id, name=spectrum.name, lipid=lipid.name, lipid_class=lipid_class(lipid),
            adduct=adduct, source=spectrum.source, is_measured=spectrum.is_measured,
            mz=e.mz + shift, relative_intensity=e.relative_intensity,
            library_annotation=e.annotation, explained=c is not None,
            ion_formula=c.ion_formula if c else None, lost_formula=c.lost_formula if c else None,
            rule=c.rule if c else None, label=c.label if c else None,
            complexity=c.complexity if c else None, error_mda=e.error_mda,
        ))
    return 'ok', rows


def _work(args) -> tuple[str, list[dict]]:
    spectrum, kwargs = args
    return analyse_spectrum(spectrum, **kwargs)


def mine(path: str, sample: int | None = None, workers: int = 1, seed: int = 0, name_filter=None,
         **kwargs) -> tuple[pd.DataFrame, pd.Series]:
    """(rows of the intense peaks of all library spectra with their explanation, number of spectra per status)"""
    rows: list[dict] = []
    status = defaultdict(int)
    spectra = iter_spectra(path, sample=sample, seed=seed, name_filter=name_filter)
    tasks = ((s, kwargs) for s in spectra)
    if workers > 1:
        with Pool(workers, initializer=quiet) as pool:
            for st, r in tqdm(pool.imap(_work, tasks, chunksize=64), desc='explaining spectra', total=sample):
                status[st] += 1
                rows.extend(r)
    else:
        for st, r in tqdm(map(_work, tasks), desc='explaining spectra', total=sample):
            status[st] += 1
            rows.extend(r)
    return pd.DataFrame(rows), pd.Series(status, name='spectra')


def _mode(values: pd.Series) -> tuple[str | None, float]:
    values = values.dropna()
    if values.empty:
        return None, 0.
    counts = values.value_counts()
    return counts.index[0], counts.iloc[0] / len(values)


def class_rules(peaks: pd.DataFrame, min_frequency: float = MIN_FREQUENCY,
                min_median_intensity: float = MIN_MEDIAN_INTENSITY, min_spectra: int = MIN_SPECTRA) -> pd.DataFrame:
    """Rules per lipid class and adduct: in how many spectra they explain an intense peak (frequency), how intense the
    peak is (median of the relative intensities), the most common ion formula and loss (fixed for head group ions or
    head group losses: diagnostic m/z or neutral loss) and if the rule is characteristic"""
    if peaks.empty:
        return pd.DataFrame()
    n_spectra = peaks.groupby(['lipid_class', 'adduct'])['feature_id'].nunique()
    n_measured = peaks[peaks.is_measured].groupby(['lipid_class', 'adduct'])['feature_id'].nunique()
    explained = peaks[peaks.explained & (peaks.rule != 'precursor')]
    # strongest peak per spectrum and rule
    per_spectrum = (explained.sort_values('relative_intensity', ascending=False)
                    .drop_duplicates(['feature_id', 'rule']))
    out = []
    for (cls, adduct, rule), g in per_spectrum.groupby(['lipid_class', 'adduct', 'rule']):
        n = n_spectra[(cls, adduct)]
        nm = int(n_measured.get((cls, adduct), 0))
        gm = g[g.is_measured]
        ion, ion_share = _mode(g.ion_formula)
        loss, loss_share = _mode(g.lost_formula)
        out.append(dict(
            lipid_class=cls, adduct=adduct, rule=rule, n_spectra=n, n_found=len(g), frequency=len(g) / n,
            median_relative_intensity=float(g.relative_intensity.median()),
            n_measured=nm, n_found_measured=len(gm), frequency_measured=len(gm) / nm if nm else np.nan,
            median_relative_intensity_measured=float(gm.relative_intensity.median()) if len(gm) else np.nan,
            complexity=int(g.complexity.min()),
            ion_formula=ion, ion_formula_share=ion_share, mz=float(g[g.ion_formula == ion].mz.median()),
            lost_formula=loss, lost_formula_share=loss_share,
            example=g.label.iloc[0],
        ))
    rules = pd.DataFrame(out)
    # the same ion or loss in (almost) all species: a diagnostic m/z or neutral loss of the class
    rules['fixed_ion'] = rules.ion_formula_share >= FIXED_SHARE
    rules['fixed_loss'] = (rules.lost_formula_share >= FIXED_SHARE) & rules.lost_formula.notna()
    rules['characteristic'] = ((rules.frequency >= min_frequency)
                               & (rules.median_relative_intensity >= min_median_intensity)
                               & (rules.n_spectra >= min_spectra))
    rules['characteristic_measured'] = ((rules.frequency_measured >= min_frequency)
                                        & (rules.median_relative_intensity_measured >= min_median_intensity)
                                        & (rules.n_measured >= min_spectra))
    return rules.sort_values(['lipid_class', 'adduct', 'frequency', 'median_relative_intensity'],
                             ascending=[True, True, False, False]).reset_index(drop=True)


def spectrum_summary(peaks: pd.DataFrame) -> pd.DataFrame:
    """Per class and adduct: spectra, intense peaks and the share explained (intensity weighted), in silico and
    measured"""
    if peaks.empty:
        return pd.DataFrame()
    p = peaks.assign(w_explained=peaks.relative_intensity * peaks.explained)
    g = p.groupby(['lipid_class', 'adduct', 'is_measured'])
    return pd.DataFrame(dict(
        n_spectra=g.feature_id.nunique(), n_peaks=g.size(), explained=g.explained.mean(),
        explained_intensity=g.w_explained.sum() / g.relative_intensity.sum(),
    )).reset_index()


TABLE_COLUMNS: list[str] = [
    'lipid_class', 'adduct', 'rule', 'n_spectra', 'frequency', 'median_relative_intensity', 'n_measured',
    'frequency_measured', 'median_relative_intensity_measured', 'complexity', 'fixed_ion', 'ion_formula', 'mz',
    'fixed_loss', 'lost_formula', 'characteristic', 'characteristic_measured', 'example']


def write_rules(rules: pd.DataFrame, path: str = RULES_PATH) -> None:
    """Store the characteristic rules (in silico or measured evidence) for characteristic_fragments (json) and as
    table (csv next to it)"""
    keep = rules[rules.characteristic | rules.characteristic_measured]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keep.reindex(columns=TABLE_COLUMNS).round(4).to_csv(os.path.splitext(path)[0] + '.csv', index=False)
    data = defaultdict(lambda: defaultdict(list))
    for r in keep.itertuples():
        data[r.lipid_class][r.adduct].append(dict(
            rule=r.rule, frequency=round(r.frequency, 3),
            median_relative_intensity=round(r.median_relative_intensity, 3),
            n_spectra=int(r.n_spectra), n_measured=int(r.n_measured),
            frequency_measured=None if pd.isna(r.frequency_measured) else round(r.frequency_measured, 3),
            median_relative_intensity_measured=None if pd.isna(r.median_relative_intensity_measured)
            else round(r.median_relative_intensity_measured, 3),
            evidence='measured' if r.characteristic_measured else 'in silico',
        ))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1, sort_keys=True)


@lru_cache(maxsize=1)
def load_rules(path: str = RULES_PATH) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _class_rules(lipid: Lipid, adduct: str, rules: dict | None, hydrocarbon_ions: bool = True) -> list[dict]:
    """Stored characteristic rules of the class of the lipid with the adduct; rules with measured evidence get the
    frequency and intensity of the measured spectra"""
    rules = load_rules() if rules is None else rules
    out = rules.get(lipid_class(lipid), {}).get(adduct, [])
    if not hydrocarbon_ions:
        out = [r for r in out if not r['rule'].startswith(HYDROCARBON_RULE_PREFIX)]
    return [_with_evidence_values(r) for r in out]


def _with_evidence_values(rule: dict) -> dict:
    if rule.get('evidence') != 'measured':
        return rule
    out = dict(rule)
    if rule.get('frequency_measured') is not None:
        out['frequency'] = rule['frequency_measured']
    if rule.get('median_relative_intensity_measured') is not None:
        out['median_relative_intensity'] = rule['median_relative_intensity_measured']
    return out


def characteristic_fragments(lipid: Lipid | str, adduct: str = '[M+H]+', rules: dict = None,
                             max_cleavages: int = MAX_CLEAVAGES, max_water: int = MAX_WATER,
                             hydrocarbon_ions: bool = True) -> pd.DataFrame:
    """Characteristic fragments of a lipid with the adduct: the characteristic rules of its class applied to its
    building blocks (m/z, ion formula, rule, label, expected relative intensity, frequency, evidence). Classes without
    rules get the fragments of single cleavages (evidence 'rule only', no intensity). hydrocarbon_ions: include the
    carbocations of C-C cleavages within chains (unspecific, mostly from in silico spectra)."""
    if isinstance(lipid, str):
        lipid = Lipid.parse(lipid)
    adduct = Adduct(adduct).name
    candidates = candidate_fragments(lipid, adduct, max_cleavages=max_cleavages, max_water=max_water,
                                     hydrocarbon_ions=hydrocarbon_ions)
    class_rules_ = _class_rules(lipid, adduct, rules, hydrocarbon_ions)
    columns = ['mz', 'ion_formula', 'rule', 'label', 'expected_relative_intensity', 'frequency', 'evidence']
    if class_rules_:
        by_rule = {r['rule']: r for r in class_rules_}
        rows = [dict(mz=c.mz, ion_formula=c.ion_formula, rule=c.rule, label=c.label,
                     expected_relative_intensity=by_rule[c.rule]['median_relative_intensity'],
                     frequency=by_rule[c.rule]['frequency'], evidence=by_rule[c.rule]['evidence'])
                for c in candidates if c.rule in by_rule]
        df = pd.DataFrame(rows, columns=columns)
        return df.sort_values(['frequency', 'expected_relative_intensity'], ascending=False).reset_index(drop=True)
    rows = [dict(mz=c.mz, ion_formula=c.ion_formula, rule=c.rule, label=c.label, expected_relative_intensity=np.nan,
                 frequency=np.nan, evidence='rule only')
            for c in candidates if c.complexity == 1 and c.rule != 'precursor']
    return pd.DataFrame(rows, columns=columns)


def annotate_peaks(lipid: Lipid | str, adduct: str, peaks: list[tuple[float, float]], ppm: float = 10,
                   mda: float = 5, min_rel_intensity: float = 0., rules: dict = None, hydrocarbon_ions: bool = True,
                   max_cleavages: int = MAX_CLEAVAGES, max_water: int = MAX_WATER) -> pd.DataFrame:
    """Peaks (m/z, intensity) of an MS2 spectrum of the lipid with the adduct, explained by the simplest fragment of
    its building blocks within the tolerance (the stricter of ppm and mDa). Columns: mz, relative_intensity,
    ion_formula, label, rule, complexity, error_mda, characteristic (the rule is characteristic for the class),
    frequency, evidence. Peaks below min_rel_intensity of the base peak are left out. The share of the intensity
    explained is in df.attrs['explained_intensity']."""
    if isinstance(lipid, str):
        lipid = Lipid.parse(lipid)
    adduct = Adduct(adduct).name
    columns = ['mz', 'relative_intensity', 'ion_formula', 'label', 'rule', 'complexity', 'error_mda',
               'characteristic', 'frequency', 'evidence']
    peaks = [(float(mz), float(i)) for mz, i in peaks if i > 0]
    if not peaks:
        df = pd.DataFrame(columns=columns)
        df.attrs['explained_intensity'] = np.nan
        return df
    candidates = candidate_fragments(lipid, adduct, max_cleavages=max_cleavages, max_water=max_water,
                                     hydrocarbon_ions=hydrocarbon_ions)
    by_rule = {r['rule']: r for r in _class_rules(lipid, adduct, rules, hydrocarbon_ions)}
    base = max(i for _, i in peaks)
    peaks = sorted(p for p in peaks if p[1] >= min_rel_intensity * base)
    rows = []
    for e in explain(candidates, peaks, ppm=ppm, mda=mda):
        c = e.candidate
        r = by_rule.get(c.rule) if c else None
        rows.append(dict(mz=e.mz, relative_intensity=e.relative_intensity,
                         ion_formula=c.ion_formula if c else None, label=c.label if c else None,
                         rule=c.rule if c else None, complexity=c.complexity if c else None,
                         error_mda=e.error_mda, characteristic=r is not None,
                         frequency=r['frequency'] if r else np.nan, evidence=r['evidence'] if r else None))
    df = pd.DataFrame(rows, columns=columns)
    explained = df.ion_formula.notna()
    df.attrs['explained_intensity'] = float(df.relative_intensity[explained].sum() / df.relative_intensity.sum())
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('library', help='msIO sqlite database with MS2 spectra')
    parser.add_argument('--out-dir', default='.')
    parser.add_argument('--sample', type=int, default=None, help='random sample of the library entries')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min-rel-intensity', type=float, default=MIN_REL_INTENSITY)
    parser.add_argument('--max-cleavages', type=int, default=MAX_CLEAVAGES, help='linkages cleaved per fragment')
    parser.add_argument('--max-water', type=int, default=MAX_WATER, help='water losses per fragment')
    parser.add_argument('--min-frequency', type=float, default=MIN_FREQUENCY)
    parser.add_argument('--min-median-intensity', type=float, default=MIN_MEDIAN_INTENSITY)
    parser.add_argument('--write-rules', action='store_true',
                        help=f'store the characteristic rules for characteristic_fragments ({RULES_PATH})')
    args = parser.parse_args()

    peaks, status = mine(args.library, sample=args.sample, workers=args.workers, seed=args.seed,
                         min_rel_intensity=args.min_rel_intensity, max_cleavages=args.max_cleavages,
                         max_water=args.max_water)
    print(status.to_string())
    os.makedirs(args.out_dir, exist_ok=True)
    peaks.to_csv(os.path.join(args.out_dir, 'per_compound.csv.gz'), index=False)
    rules = class_rules(peaks, min_frequency=args.min_frequency, min_median_intensity=args.min_median_intensity)
    rules.to_csv(os.path.join(args.out_dir, 'class_rules.csv'), index=False)
    summary = spectrum_summary(peaks)
    summary.to_csv(os.path.join(args.out_dir, 'summary.csv'), index=False)
    status.to_csv(os.path.join(args.out_dir, 'status.csv'))
    if args.write_rules:
        write_rules(rules)
    print(summary.groupby('is_measured')[['n_spectra', 'n_peaks']].sum().to_string())
    print(f'characteristic rules: {int(rules.characteristic.sum())} (in silico + measured), '
          f'{int(rules.characteristic_measured.sum())} (measured)')


if __name__ == '__main__':
    main()
