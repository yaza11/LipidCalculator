"""
Kendrick mass defects (CH2 base) of all lipid classes that can be built from the pieces in package.json.

- every core lipid, quinone and carotenoid on its own, and every head (or functional) group on every core with an
  attachment point, built with saturated reference chains (C16:0, the sphingoid base with its double bond). Within a
  class the KMD does not depend on the chain length (CH2 series), see KMD_SHIFTS for other changes
- the ArchLips tetraether cores (isomers grouped by formula), bare and with every head group, here the formula
  change of the head group (determined on archaeol) is added to the core formula instead of building the molecules
- KMD is round(KM) - KM, 'KMD (nominal)' is nominal mass - KM, which does not wrap around at 0.5 (use it to compare
  classes of heavy lipids)
- permanently charged lipids (e.g. acylcarnitines) are given as the ion, without adducts

- the plot can use other base units than CH2 (--base, e.g. H2, O, CO2, C5H8 for isoprenoids) and can be drawn in
  polar coordinates (--polar): the angle is 2 pi KMD (nominal), one turn per mass unit, so the KMD does not wrap around,
  the radius is the Kendrick mass. The tables always contain the CH2 based values.

    python -m LipidCalculator.compound_groups.kendrick_mass_defects [out_dir] [--base C5H8] [--polar]
"""
import argparse
import itertools
import logging
import os
import re
import sqlite3
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from LipidCalculator.adduct.parser import Adduct
from LipidCalculator.compound_creation.formula_parser import CompoundDict, hill_formula
from LipidCalculator.compound_groups.intact_polar_lipids.archlips_cores import TETRAETHER_FAMILIES, archlips_cores
from LipidCalculator.compound_groups.intact_polar_lipids.chains import Chain, max_double_bonds
from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds
from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import IPL_PIECES, CORE_GROUPS, \
    HEAD_GROUPS, chain_targets, cores_of, n_head_attachments, pieces_of
from LipidCalculator.nomenclature import Lipid
from LipidCalculator.nomenclature.names import parse_name

KENDRICK_FACTOR: float = 14.0 / CompoundDict('CH2').mass
ADDUCTS: dict[str, Adduct] = {name: Adduct(name) for name in ('[M+H]+', '[M+NH4]+', '[M+Na]+', '[M-H]-')}
# formula changes within a class, their KMD shifts are given by kmd_shift
KMD_SHIFTS: dict[str, str] = {
    '+CH2 (chain length, methyl)': 'CH2',
    '+C=C, ring or isoprene unit (-H2)': '-H2',
    '+OH (+O)': 'O',
    '+hexose (C6H10O5)': 'C6H10O5',
    '+HPO3': 'HPO3',
    '+SO3': 'SO3',
}


# ---------------------------------------------------------------------------------------------------------------------
# Kendrick masses
# ---------------------------------------------------------------------------------------------------------------------
def nominal_mass(composition) -> int:
    """Nominal mass (most common isotopes) of anything CompoundDict.from_any accepts"""
    table = Chem.GetPeriodicTable()
    return sum(table.GetMostCommonIsotope(el) * n for el, n in CompoundDict.from_any(composition).atoms.items())


def kendrick_factor(base: str = 'CH2') -> float:
    """nominal mass / exact mass of the base unit, e.g. 14 / 14.01565 for CH2"""
    return nominal_mass(base) / CompoundDict(base).mass


def kendrick_mass(mass, base: str = 'CH2'):
    return mass * (KENDRICK_FACTOR if base == 'CH2' else kendrick_factor(base))


def rebase(df: pd.DataFrame, base: str = 'CH2') -> pd.DataFrame:
    """KM, KMD and KMD (nominal) for another base unit, from the CH2 based columns KM and KMD (nominal): the nominal
    mass (KM + KMD (nominal)) does not depend on the base unit"""
    if base == 'CH2':
        return df
    nominal = np.round(df.KM + df['KMD (nominal)'])
    km = kendrick_mass(df.KM / KENDRICK_FACTOR, base)
    return df.assign(KM=km, KMD=kendrick_mass_defect(km), **{'KMD (nominal)': nominal - km})


def kendrick_mass_defect(km):
    """round(KM) - KM (works on numbers, arrays and Series)"""
    return np.round(km) - km


def kmd_shift(change: str) -> float:
    """KMD (nominal) change caused by a formula change"""
    return nominal_mass(change) - kendrick_mass(CompoundDict(change).mass)


def kmd_row(composition: CompoundDict, **meta) -> dict:
    """Formula, masses and KMDs of the neutral (or permanently charged) lipid and its adducts"""
    charge = composition.charge
    m = composition.mz if charge else composition.mass
    km = kendrick_mass(m)
    nominal = nominal_mass(composition)
    row = dict(meta, charge=charge, formula=hill_formula(composition), DBE=composition.DBE, mass=round(m, 6),
               KM=round(km, 6), KMD=round(kendrick_mass_defect(km), 5))
    row['nominal mass'] = nominal
    row['KMD (nominal)'] = round(nominal - km, 5)
    for name, adduct in ADDUCTS.items():
        mz = None if charge else adduct.mz(composition)  # permanently charged: M is already the ion
        row[f'm/z {name}'] = None if mz is None else round(mz, 6)
        row[f'KMD {name}'] = None if mz is None else round(kendrick_mass_defect(kendrick_mass(mz)), 5)
    return row


# ---------------------------------------------------------------------------------------------------------------------
# generated lipid classes
# ---------------------------------------------------------------------------------------------------------------------
def _reference_chains(targets: list[tuple[int, int]]) -> list[str]:
    """Saturated chains (apart from double bonds in the piece), C16 or C18 for sphingoid bases"""
    return [str(Chain(max(16 if n_c < 2 else 18, n_c + 1), n_db)) for n_c, n_db in targets]


def _standard_name(head: str, core: str, chains: list[str]) -> str:
    """Standard name of the reference lipid (e.g. TG 16:0_16:0_16:0 for the Acyl head on DAG), '' if it fails"""
    try:
        return Lipid((head,) if head else (), core, tuple(chains)).name
    except Exception:
        return ''


def lipid_classes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """KMDs of all cores and head-core combinations, and the combinations that could not be built"""
    heads = list(pieces_of(HEAD_GROUPS).items())
    rows, failures = [], []
    for group in CORE_GROUPS:
        for entry in IPL_PIECES[group]:
            core, core_smiles = entry['abbreviation'], entry['SMILES']
            options = [('', None)] + (heads if n_head_attachments(core_smiles) else [])
            for head, head_smiles in options:
                targets = chain_targets(core_smiles) + (chain_targets(head_smiles) if head_smiles else [])
                chains = _reference_chains(targets)
                names = ([head] if head else []) + [core] + chains
                try:
                    mol = ipl_automatic_bonds(names, split_chain=False, sort_chains=False)
                except Exception as e:
                    failures.append(dict(head=head, core=core, pieces=' '.join(names), error=str(e)[:200]))
                    continue
                rows.append(kmd_row(CompoundDict.from_mol(mol), group=group, head=head, core=core,
                                    n_chains=len(chains), reference=' '.join(names),
                                    name=_standard_name(head, core, chains)))
    return pd.DataFrame(rows), pd.DataFrame(failures)


def head_increments(classes: pd.DataFrame, core: str = 'AR') -> dict[str, CompoundDict]:
    """Formula change caused by each head group, determined on the given core"""
    on_core = classes[classes.core == core].set_index('head').formula
    base = CompoundDict(on_core[''])
    return {head: CompoundDict(formula) - base for head, formula in on_core.items() if head}


def archlips_classes(increments: dict[str, CompoundDict]) -> pd.DataFrame:
    """KMDs of the ArchLips cores (isomers grouped by formula), bare and with each head group"""
    by_formula: dict[str, list[str]] = defaultdict(list)
    for name, smiles in archlips_cores().items():
        mol = Chem.MolFromSmiles(smiles.replace('[Fr]', '[H]'))
        if mol is None:
            logging.warning(f'could not parse SMILES of ArchLips core {name}')
            continue
        by_formula[hill_formula(CompoundDict.from_mol(mol))].append(name)
    rows = []
    for formula, names in by_formula.items():
        names = sorted(names)
        listed = ', '.join(names[:6]) + (f' (+{len(names) - 6})' if len(names) > 6 else '')
        core = CompoundDict(formula)
        for head in ['', *increments]:
            rows.append(kmd_row(core + increments[head] if head else core, head=head, archlips_cores=listed,
                                n_isomers=len(names)))
    return pd.DataFrame(rows)


# lipid families of the cores for the overview plot (in plotting order)
TETRAETHER_CORE = re.compile('|'.join([*TETRAETHER_FAMILIES, 'BPD']))
CORE_FAMILIES: dict[str, set[str]] = {
    'glycerolipids': {*cores_of('glycerol'), 'DGTS', 'BL'},
    'sphingolipids': {*cores_of('sphingoid'), 'SL'},
    'sterol lipids': {'CE'},  # and all SE and ST cores
    'archaeal diethers': {'AR', 'BPG', 'PGPGP'},  # and all *-PA cores
    'tetraethers': set(),  # matched by TETRAETHER_CORE
    'amino acid & acyl lipids': {'OL', 'NAGly', 'NAGlySer', 'CAR', 'NAE', 'VAE'},
    'quinones': set(),
    'carotenoids': set(),
}
FAMILY_COLORS: list[str] = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']


def core_family(core: str, group: str) -> str:
    if group in ('quinones', 'carotenoids'):
        return group
    for family, cores in CORE_FAMILIES.items():
        if core in cores:
            return family
    if core.startswith(('SE ', 'ST ')):
        return 'sterol lipids'
    if core.endswith('-PA'):
        return 'archaeal diethers'
    if TETRAETHER_CORE.match(core):
        return 'tetraethers'
    raise ValueError(f'no lipid family for core {core}')


# ---------------------------------------------------------------------------------------------------------------------
# reference series: triacylglycerols and bitumen
# ---------------------------------------------------------------------------------------------------------------------
# triacylglycerols TG n:db;O<k> plotted as series: total acyl carbons, double bonds, hydroxyl groups (oxidized TGs),
# the double bonds are also limited to methylene-interrupted fatty acids (at most (length - 4) / 3 per chain, e.g. 22:6)
TG_LIMITS: dict = dict(carbons=(30, 66), double_bonds=(0, 18), hydroxy=(0, 3))


def tg_series(limits: dict = TG_LIMITS) -> pd.DataFrame:
    """KMDs of triacylglycerols (sum compositions, built from their LIPID MAPS names)"""
    rows = []
    for n in range(limits['carbons'][0], limits['carbons'][1] + 1):
        for db in range(limits['double_bonds'][0], min(limits['double_bonds'][1], max_double_bonds(n, 3)) + 1):
            for n_oh in range(limits['hydroxy'][0], limits['hydroxy'][1] + 1):
                name = f'TG {n}:{db}' + {0: '', 1: ';O'}.get(n_oh, f';O{n_oh}')
                try:
                    composition = parse_name(name).composition
                except AssertionError:  # double bonds and hydroxyl groups do not fit into the chains
                    logging.info(f'{name} cannot be built')
                    continue
                rows.append(kmd_row(composition, name=name, carbons=n, double_bonds=db, hydroxy=n_oh))
    return pd.DataFrame(rows)


# formula space of bitumen/ petroleum compounds (petroleomics classes HC, Nn, Oo, Ss and mixed), DBE up to the
# condensed aromatic (planar) limit, masses of the typical FT-ICR range
BITUMEN_LIMITS: dict = dict(C=(10, 90), N=2, O=4, S=3, heteroatoms=4, dbe_per_c=0.75, mass=(150., 1100.))


def bitumen_formulas(limits: dict = BITUMEN_LIMITS) -> pd.DataFrame:
    """Neutral CcHhNnOoSs formulas of bitumen compound classes with DBE between 0 and dbe_per_c * C"""
    rows = [(c, 2 * c + 2 + n - 2 * dbe, n, o, s, dbe)
            for n, o, s in itertools.product(range(limits['N'] + 1), range(limits['O'] + 1), range(limits['S'] + 1))
            if n + o + s <= limits['heteroatoms']
            for c in range(limits['C'][0], limits['C'][1] + 1)
            for dbe in range(int(limits['dbe_per_c'] * c) + 1)]
    elements = ['C', 'H', 'N', 'O', 'S']
    df = pd.DataFrame(rows, columns=[*elements, 'DBE'])
    counts = df[elements].to_numpy()
    df['mass'] = counts @ [CompoundDict(el).mass for el in elements]
    df = df[(df.H >= 0) & df.mass.between(*limits['mass'])].reset_index(drop=True)
    df['KM'] = kendrick_mass(df.mass)
    df['KMD (nominal)'] = df[elements].to_numpy() @ [nominal_mass(el) for el in elements] - df.KM
    df.insert(0, 'formula', [hill_formula(dict(zip(elements, row))) for row in df[elements].itertuples(index=False)])
    return df


def match_mass(measured: pd.Series, reference: pd.DataFrame, ppm: float = 5.) -> list[str]:
    """Names of the reference rows (columns mass, name) within ppm of each measured neutral mass"""
    ref = reference.sort_values('mass')
    masses, names = ref['mass'].to_numpy(), ref['name'].to_numpy()
    tolerance = measured.to_numpy() * ppm * 1e-6
    lows = np.searchsorted(masses, measured - tolerance)
    highs = np.searchsorted(masses, measured + tolerance)
    return [', '.join(names[lo:hi]) for lo, hi in zip(lows, highs)]


# ---------------------------------------------------------------------------------------------------------------------
# measured features
# ---------------------------------------------------------------------------------------------------------------------
def read_measured_features(db_path: str, default_adduct: str = '[M+H]+') -> pd.DataFrame:
    """Measured features of a feature database (tables metaboscape_features and formula_candidate) with their
    neutral masses: the m/z is converted with the adduct of the best SIRIUS formula, otherwise with the MetaboScape
    adduct, otherwise default_adduct is assumed (column adduct_source)."""
    with sqlite3.connect(f'file:{db_path}?mode=ro', uri=True) as con:
        features = pd.read_sql('SELECT feature_id, rt_seconds, mz_meas AS mz, adduct_metaboscape, '
                               'name_metaboscape, formula_metaboscape FROM metaboscape_features', con)
        sirius = pd.read_sql('SELECT feature_id, formula_sirius, adduct_sirius, lipid_class FROM formula_candidate '
                             'WHERE formula_rank = 1', con)
    features = features.merge(sirius.drop_duplicates('feature_id'), on='feature_id', how='left')
    features['adduct_source'] = 'assumed'
    features['adduct'] = default_adduct
    for column, source in [('adduct_metaboscape', 'MetaboScape'), ('adduct_sirius', 'SIRIUS')]:
        has = features[column].notna()
        features.loc[has, 'adduct'] = features.loc[has, column]
        features.loc[has, 'adduct_source'] = source
    adducts = {a: Adduct(a.replace(' ', '')) for a in features.adduct.unique()}
    features['M'] = [adducts[a].mz_to_mass(mz) for a, mz in zip(features.adduct, features.mz)]
    features['adduct'] = [repr(adducts[a]) for a in features.adduct]
    return with_kendrick(features.drop(columns=['adduct_metaboscape', 'adduct_sirius']))


def with_kendrick(measured: pd.DataFrame) -> pd.DataFrame:
    """Add KM and KMD to a table of measured features with their neutral masses (columns feature_id, M and
    adduct_source, where 'assumed' marks guessed adducts; optional: formula_sirius, name). Use it to bring features
    from other sources than read_measured_features."""
    missing = {'feature_id', 'M', 'adduct_source'} - set(measured.columns)
    if missing:
        raise ValueError(f'measured features lack the columns {sorted(missing)}')
    measured = measured.copy()
    measured['KM'] = kendrick_mass(measured.M.astype(float))
    measured['KMD'] = kendrick_mass_defect(measured.KM)
    return measured


def _nominal_kmd(km: pd.Series, reference: pd.DataFrame) -> pd.Series:
    """KMD on the nominal scale of the reference lipids: the measured KMD is shifted by the integer that brings it
    closest to the median KMD (nominal) of the reference lipids at that Kendrick mass"""
    bins = np.arange(0, reference.KM.max() + 100, 50)
    median = reference.groupby(pd.cut(reference.KM, bins), observed=True)['KMD (nominal)'].median()
    centers = np.array([b.mid for b in median.index])
    expected = np.interp(km, centers, median.values)
    kmd = kendrick_mass_defect(km)
    return kmd + np.round(expected - kmd)


def read_clusters(path: str) -> pd.DataFrame:
    """Cluster table (csv) with the columns feature_id and cluster and optionally color (any matplotlib color),
    e.g. the co-occurrence clusters of the features. Cluster -1 means not clustered."""
    clusters = pd.read_csv(path)
    missing = {'feature_id', 'cluster'} - set(clusters.columns)
    if missing:
        raise ValueError(f'cluster table {path} lacks the columns {sorted(missing)}')
    return clusters.loc[:, [c for c in ('feature_id', 'cluster', 'color') if c in clusters.columns]]


def add_clusters(measured: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    """Add the columns cluster (and cluster_color) to the measured features, features without a cluster get NaN"""
    clusters = clusters.drop_duplicates('feature_id').rename(columns={'color': 'cluster_color'})
    return measured.drop(columns=['cluster', 'cluster_color'], errors='ignore').merge(clusters, on='feature_id',
                                                                                      how='left')


# ---------------------------------------------------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------------------------------------------------
INK, MUTED, GRID, BACKGROUND = '#2b2b29', '#6b6a64', '#e4e3de', '#d3d2cc'
BACKGROUND_LINE = '#a9a89f'  # outlines (TG series) among the grey generated classes behind measured features
REGION_FILL = '#ecebe5'  # bitumen formula space


def _plot_xy(km, kmd, polar: bool) -> tuple:
    """Plotting coordinates of Kendrick masses and KMDs (nominal), polar: angle 2π·KMD (one turn per mass unit, so the
    KMD does not wrap around), radius KM"""
    return (2 * np.pi * kmd, km) if polar else (km, kmd)


def _draw_region(ax, points: pd.DataFrame, color: str, polar: bool = False, km_step: float | None = None,
                 kmd_step: float | None = None, fill: str | None = None, linestyle: str = '-',
                 linewidth: float = 1.2) -> None:
    """Outline (and fill, behind all points) the area covered by the points (columns KM and KMD (nominal)). The area
    is determined in the KM-KMD plane (grid steps default to 1 % of the ranges, at least 10 and 0.01) and its outline
    is transformed like the points, so it has the same shape in polar plots"""
    import contourpy
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    from scipy import ndimage

    km, kmd = points.KM.to_numpy(float), points['KMD (nominal)'].to_numpy(float)
    km_step = km_step or max(10., np.ptp(km) / 100)
    kmd_step = kmd_step or max(.01, np.ptp(kmd) / 100)
    x_edges = np.arange(km.min() - 3 * km_step, km.max() + 4 * km_step, km_step)
    y_edges = np.arange(kmd.min() - 3 * kmd_step, kmd.max() + 4 * kmd_step, kmd_step)
    counts, _, _ = np.histogram2d(km, kmd, bins=(x_edges, y_edges))
    occupied = ndimage.binary_closing(counts > 0, structure=np.ones((3, 3)), iterations=2).astype(float)
    occupied = ndimage.gaussian_filter(occupied, 1)
    x, y = (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2
    contours = contourpy.contour_generator(x, y, occupied.T, fill_type='OuterCode', line_type='SeparateCode')

    def transformed(vertices: np.ndarray) -> np.ndarray:
        return np.column_stack(_plot_xy(vertices[:, 0], vertices[:, 1], polar))

    if fill:
        for vertices, codes in zip(*contours.filled(.5, np.inf)):
            ax.add_patch(PathPatch(Path(transformed(vertices), codes), facecolor=fill, edgecolor='none', zorder=0))
    for vertices in contours.lines(.5)[0]:
        ax.plot(*transformed(vertices).T, color=color, lw=linewidth, ls=linestyle, zorder=1 if fill else 5)


def _base_label(base: str) -> str:
    """e.g. 'C5H8' --> 'C$_5$H$_8$'"""
    return re.sub(r'(\d+)', r'$_{\1}$', base)


def _style_axes(ax, title: str, base: str = 'CH2', polar: bool = False) -> None:
    ax.grid(color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=9)
    unit = _base_label(base)
    if polar:
        ax.spines['polar'].set_color(MUTED)
        ax.set_xticks(np.linspace(0, 2 * np.pi, 10, endpoint=False), [f'{k / 10:.1f}' for k in range(10)])
        ax.set_rlabel_position(342)  # KMD ~0.95, where hardly any lipids are
        ax.set_title(f'{title}\nangle: KMD ({unit}, nominal), one turn per mass unit, radius: Kendrick mass ({unit})',
                     loc='left', color=INK, fontsize=10)
        return
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.set_xlabel(f'Kendrick mass ({unit}) of the neutral mass', color=INK)
    ax.set_ylabel(f'Kendrick mass defect ({unit}, nominal)', color=INK)
    ax.set_title(title, loc='left', color=INK)


def _legend_below(ax, handles: list, ncols: int) -> None:
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, -.12), ncols=ncols, frameon=False,
              labelcolor=INK, fontsize=9, handletextpad=.4, columnspacing=1.2, borderaxespad=0)


def _marker(color, label: str, ms: float = 6, face: str | None = None):
    """Legend handle of a filled circle, or with face (e.g. 'white', 'none') an open circle with the color as edge"""
    from matplotlib.lines import Line2D
    return Line2D([], [], ls='', marker='o', ms=ms, mfc=face or color, mec=color if face else 'none', label=label)


def _cluster_series(measured: pd.DataFrame) -> list[tuple[pd.Series, object, str]]:
    """(mask, color, label) of the unclustered features and of each cluster (largest first), colors from the column
    cluster_color, otherwise from tab20"""
    import matplotlib

    clustered = measured.cluster.notna() & (measured.cluster != -1)
    series = [(~clustered, MUTED, 'not clustered')]
    fallback = matplotlib.colormaps['tab20'].colors
    for i, label in enumerate(measured.cluster[clustered].value_counts().index):
        mask = measured.cluster == label
        color = fallback[i % len(fallback)]
        if 'cluster_color' in measured.columns and measured.cluster_color[mask].notna().any():
            color = measured.cluster_color[mask].dropna().iloc[0]
        name = int(label) if float(label).is_integer() else label
        series.append((mask, color, f'cluster {name}'))
    return series


def plot_overview(classes: pd.DataFrame, archlips: pd.DataFrame, path: str,
                  measured: pd.DataFrame | None = None, bitumen: pd.DataFrame | None = None,
                  tgs: pd.DataFrame | None = None, base: str = 'CH2', polar: bool = False) -> None:
    """KMD (nominal) over Kendrick mass of the neutral lipids colored by lipid family (cores without head groups as
    open circles) and, if measured features are given (read_measured_features), a second panel with the measured
    features in front of the generated lipids (grey). The region of bitumen compounds (bitumen_formulas) is outlined
    and the triacylglycerol series (tg_series) is shown in all panels."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    data = pd.concat([
        classes.assign(family=[core_family(c, g) for c, g in zip(classes.core, classes.group)]),
        archlips.assign(family='tetraethers'),
    ], ignore_index=True)
    def coordinates(df: pd.DataFrame | None) -> pd.DataFrame | None:
        """rebased to the base unit, with the plotting coordinates _x, _y (see _plot_xy)"""
        if df is None:
            return None
        df = rebase(df, base)
        x, y = _plot_xy(df.KM, df['KMD (nominal)'], polar)
        return df.assign(_x=x, _y=y)

    data, measured, bitumen, tgs = (coordinates(df) for df in (data, measured, bitumen, tgs))
    colors = dict(zip(CORE_FAMILIES, FAMILY_COLORS))
    n_panels = 1 if measured is None else 2
    fig, axs = plt.subplots(1, n_panels, figsize=(7.5 * n_panels, 7.5 if polar else 7), sharex=True, sharey=True,
                            layout='constrained', squeeze=False,
                            subplot_kw={'projection': 'polar'} if polar else None)

    # TG series and bitumen region: own legend entries in the panel of the generated classes, in the panel of the
    # measured features they are part of the (grey) generated classes behind the features
    shared_handles = []
    tg_style = []  # mask, line style, line width, label
    if tgs is not None:
        oxidized = tgs.hydroxy > 0
        (c0, c1), n_oh = TG_LIMITS['carbons'], TG_LIMITS['hydroxy'][1]
        tg_style = [(~oxidized, '-', 1.4, f'TG {c0}–{c1}:n'),
                    (oxidized, '--', 1.1, f'TG {c0}–{c1}:n;O–;O{n_oh}')]
        shared_handles += [Line2D([], [], color=INK, ls=ls, lw=lw, label=f'{label} ({mask.sum()})')
                           for mask, ls, lw, label in tg_style]
    if bitumen is not None:
        dbe = BITUMEN_LIMITS['dbe_per_c']
        shared_handles.append(Patch(facecolor=REGION_FILL, edgecolor=MUTED, ls=':',
                                    label=f'bitumen formula space (CHNOS, DBE ≤ {dbe}·C)'))

    # generated lipid classes, largest families first so that the small ones stay visible
    ax = axs[0, 0]
    for family in sorted(CORE_FAMILIES, key=lambda f: -(data.family == f).sum()):
        sel = data[data.family == family]
        with_head = sel['head'] != ''
        ax.scatter(sel._x[with_head], sel._y[with_head], s=6, c=colors[family], lw=0, alpha=.85,
                   rasterized=True)
        ax.scatter(sel._x[~with_head], sel._y[~with_head], s=24, facecolors='white',
                   edgecolors=colors[family], lw=1.2, zorder=3)
    handles = [_marker(colors[f], f'{f} ({(data.family == f).sum()})') for f in CORE_FAMILIES]
    handles.append(_marker(MUTED, 'core without head group', ms=7, face='white'))
    _legend_below(ax, handles + shared_handles, ncols=2)
    _style_axes(ax, 'generated lipid classes', base, polar)

    # measured features in front of the generated classes
    if measured is not None:
        ax = axs[0, 1]
        ax.scatter(data._x, data._y, s=4, c=BACKGROUND, lw=0, rasterized=True)
        if 'cluster' in measured.columns:
            series = _cluster_series(measured)
            title = 'measured features by co-occurrence cluster'
        else:
            assumed = measured.adduct_source == 'assumed'
            series = [(~assumed, FAMILY_COLORS[0], 'adduct or formula known'),
                      (assumed, FAMILY_COLORS[1], '[M+H]+ assumed')]
            title = 'measured features'
        for mask, color, label in series:
            ax.scatter(measured._x[mask], measured._y[mask], s=8, color=color, lw=0, alpha=.75,
                       zorder=2, rasterized=True)
        handles = [_marker(color, f'{label} ({mask.sum()})') for mask, color, label in series]
        if 'TG (SIRIUS formula)' in measured:
            is_tg = measured['TG (SIRIUS formula)'] != ''
            ax.scatter(measured._x[is_tg], measured._y[is_tg], s=24, facecolors='none',
                       edgecolors=INK, lw=.7, zorder=6)
            handles.append(_marker(INK, f'SIRIUS formula is a TG ({is_tg.sum()})', ms=6, face='none'))
        if 'name' in measured:
            named = measured['name'].notna() & (measured['name'] != '')
            ax.scatter(measured._x[named], measured._y[named], s=24, marker='s', facecolors='none',
                       edgecolors=INK, lw=.7, zorder=6)
            handles.append(Line2D([], [], ls='', marker='s', ms=5, mfc='none', mec=INK,
                                  label=f'annotated ({named.sum()})'))
        included = [name for name, df in (('TGs', tgs), ('bitumen', bitumen)) if df is not None]
        handles.append(_marker(BACKGROUND, 'generated lipid classes' +
                               (f' (incl. {" and ".join(included)}, see left)' if included else '')))
        _legend_below(ax, handles, ncols=2 if len(handles) > 4 else 1)
        _style_axes(ax, title, base, polar)
        ax.yaxis.label.set_visible(False)

    for ax, outline in zip(axs.flat, (INK, BACKGROUND_LINE)):
        if bitumen is not None:
            _draw_region(ax, bitumen, MUTED, polar, fill=REGION_FILL, linestyle=':', linewidth=1)
        for mask, ls, lw, _ in tg_style:
            _draw_region(ax, tgs[mask], outline, polar, linestyle=ls, linewidth=lw)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main(out_dir: str, measured: str | pd.DataFrame | None = None,
         clusters: str | pd.DataFrame | None = None, base: str = 'CH2', polar: bool = False) -> None:
    """measured: feature database (read_measured_features) or a table of measured features with neutral masses
    (with_kendrick)
    clusters: cluster table (read_clusters, or its csv path) to color the measured features by cluster
    base: base unit of the Kendrick masses in the plot (the tables are CH2 based), polar: polar plot"""
    RDLogger.DisableLog('rdApp.*')
    logging.disable(logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        classes, failures = lipid_classes()
    archlips = archlips_classes(head_increments(classes))
    tgs = tg_series()
    shifts = pd.DataFrame([{'change': k, 'formula': hill_formula(v), 'KMD shift': round(kmd_shift(v), 5)}
                           for k, v in KMD_SHIFTS.items()])

    os.makedirs(out_dir, exist_ok=True)
    tables = {'lipid_classes': classes, 'archlips_cores': archlips, 'shifts': shifts, 'tg_series': tgs}
    if len(failures):
        tables['build_failures'] = failures
    if measured is not None:
        measured = read_measured_features(measured) if isinstance(measured, str) else with_kendrick(measured)
        reference = pd.concat([classes, archlips])[['KM', 'KMD (nominal)']]
        measured['KMD (nominal)'] = _nominal_kmd(measured.KM, reference)
        measured['TG (5 ppm)'] = match_mass(measured.M, tgs)
        # stronger evidence: the best SIRIUS formula is the formula of a TG
        tg_by_formula = tgs.groupby('formula')['name'].agg(', '.join)
        if 'formula_sirius' in measured:
            measured['TG (SIRIUS formula)'] = measured.formula_sirius.map(tg_by_formula).fillna('')
        if clusters is not None:
            measured = add_clusters(measured, read_clusters(clusters) if isinstance(clusters, str) else clusters)
        tables['measured_features'] = measured
    for name, table in tables.items():
        table.to_csv(os.path.join(out_dir, f'kmd_{name}.csv'), index=False)
    suffix = ('' if base == 'CH2' else f'_{base}') + ('_polar' if polar else '')
    plot_overview(classes, archlips, os.path.join(out_dir, f'kmd_overview{suffix}.png'), measured, bitumen_formulas(),
                  tgs, base, polar)
    print(f'{len(classes)} lipid classes, {len(archlips)} ArchLips rows, {len(tgs)} TGs, {len(failures)} not '
          f'buildable, written to {os.path.abspath(out_dir)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out_dir', nargs='?', default='kendrick_mass_defects')
    parser.add_argument('--measured', help='feature database (sqlite) with measured features to add to the plot')
    parser.add_argument('--clusters', help='csv with the columns feature_id, cluster (and optionally color) to color '
                                           'the measured features by cluster (e.g. co-occurrence clusters)')
    parser.add_argument('--base', default='CH2', help='base unit of the Kendrick masses in the plot, e.g. CH2 '
                                                      '(default), H2, O, CO2, C5H8')
    parser.add_argument('--polar', action='store_true', help='polar plot: angle KMD (one turn per mass unit), radius Kendrick mass')
    args = parser.parse_args()
    main(args.out_dir, args.measured, args.clusters, args.base, args.polar)
