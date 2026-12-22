# LipidCalculator

Toolbox for working with intact polar lipids (IPLs) and other lipids in mass spectrometry: build lipid structures from
names or building blocks, translate between naming conventions, calculate ions, isotope patterns and candidate sum
formulas, and generate an atlas of lipid compounds.

## Installation

```bash
pip install git+https://github.com/yaza11/LipidCalculator.git
```

Requires Python ≥ 3.11. The main dependencies (RDKit, NumPy, SciPy, pandas, IsoSpecPy, pygoslin, ...) are installed
automatically. Some features need extras:

- the reference library of the atlas (`databases/atlas.py`) uses
  [msIO](https://github.com/yaza11/msIO): `pip install git+https://github.com/yaza11/msIO.git`
- the formula table (`formulas/table/build_database.py`) uses DuckDB
- LIPID MAPS annotations need the SDF of the [LIPID MAPS Structure Database](https://www.lipidmaps.org/databases/lmsd/download)
  (free account required)

## Quick start

```python
from LipidCalculator import Lipid, Adduct, Composition, ion_table

# lipids from names in any supported convention, or from their pieces
pc = Lipid.parse('PC 16:0_18:1')         # LIPID MAPS shorthand
gdgt = Lipid.parse('2Gly-GDGT-0')        # ArchLips
pe = Lipid.parse('PE DAG C16:0 C18:1')   # building blocks (pieces)
cren = Lipid.parse('Crenarchaeol')       # trivial name

pc.formula            # 'C42H82NO8P'
pc.mass               # 759.5778
pc.mz('[M+H]+')       # 760.5851
pc.names              # {'standard': 'PC 16:0_18:1', 'lipidmaps': ..., 'lipidcalculator': 'PC-DAG 16:0/18:1', 'piece_list': ...}
pc.smiles, pc.mol()   # structure (RDKit)
pc.ions()             # table of [M+H]+, [M+NH4]+, [M+Na]+
pc.core_only()        # the lipid without head groups

# compositions and adducts
Composition('C6H12O6 - H2O')            # {'C': 6, 'H': 10, 'O': 5}
Composition('{PG 34:1} - {DAG 34:1}')   # lipid names in braces are resolved to their formulas
Adduct('[M+Na]+').mz('C6H12O6')          # 203.0526
ion_table(['C6H12O6'], ['[M+H]+', '[M+Na]+'])
```

### Isotope patterns

```python
from LipidCalculator.isotopes.pattern import IsotopePattern

pattern = IsotopePattern.from_formula('C42H82NO8P', adduct='[M+H]+',
                                      mass_resolution=100_000, merge_method='weighted_average')
pattern.as_dataframe()
pattern.plot()
```

Measured patterns can be scored against candidates (`isotopes/score.py`, SIRIUS likelihood) or fitted for
isotope ratios / δ values (`IsoPatternFit`).

### Sum formulas from a mass

```python
from LipidCalculator.formulas.milp import formula_table

formula_table(759.5778, mass_tolerance_ppm=3, elements=['C', 'H', 'N', 'O', 'P'],
                                 n_formulas_max=5, exclusive_elements=[])
#       formula   DBE  Lewis  Senior  err_ppm
# 0  C42H82NO8P   3.0   True    True     0.01
# ...
```

- `formulas/milp.py`: the k best formulas by mass error (MILP, with Seven Golden Rules constraints)
- `formulas/enumeration.py`: exact enumeration of all formulas within a tolerance
- `formulas/precursor_fragments.py`: formulas of a precursor and its MS2 fragments that are consistent with each other
- `formulas/table/`: precomputed, filterable formula table (DuckDB): `build_list.py`, `build_database.py`, `query.py`

### Characteristic MS2 fragments

Intense fragments of lipids that are explained by simple fragmentation: cleavage of the linkages between building
blocks (ester, ether, glycosidic, phosphoester and amide bonds, C-N bonds of methylated amines), with water and adduct
losses (`ms2/building_blocks.py`). Rules per lipid class and adduct (e.g. PC-DAG [M+H]+: ion of the PC head, m/z
184.07) are mined from library spectra (`ms2/characteristic.py`) and applied to any species of the class:

```python
from LipidCalculator import Lipid
from LipidCalculator.ms2.characteristic import characteristic_fragments
from LipidCalculator.ms2.building_blocks import candidate_fragments

characteristic_fragments('PE 16:0_18:1', '[M+H]+')   # m/z, ion formula, rule, expected relative intensity, evidence
candidate_fragments(Lipid.parse('2Gly-GDGT-0'), '[M+NH4]+')   # all explainable fragments, simplest first per formula
```

Mining (msIO spectral library, in silico and measured spectra are counted separately):

```bash
python -m LipidCalculator.ms2.characteristic library.sqlite --out-dir results --workers 8 [--sample 5000] [--write-rules]
```

writes `per_compound.csv.gz` (intense peaks of every spectrum with their explanation), `class_rules.csv` (rules per
class and adduct with frequency, median intensity, fixed ion/loss), `summary.csv` and, with `--write-rules`, the rules
used by `characteristic_fragments` (`ms2/data/characteristic_fragments.json`).

## GUI

```bash
lipidcalculator-gui              # after installation
python -m LipidCalculator.gui    # equivalent
```

The tkinter app combines the IPL builder, adduct calculator, formula generator, isotope-pattern tool and MS2 fragments
in tabs. Single
tools can be started on their own, e.g. `python -m LipidCalculator.gui.isotope`.

The IPL builder has three tabs:
- **Build IPL**: assemble a lipid step by step (core, head groups, chains, modifications), each step listing what is
  allowed next. Three modes:
  - *unconstrained*: any building blocks that fit together, e.g. chains of any length (`70:3;O`, or per site
    `18:1;(2OH)`), tetraether ring patterns as spec (`40:0_40:0(2cp)`), modifications of isoprenoid cores as far as
    they fit; the lists are suggestions, other values can be typed
    ([structures/unconstrained.py](LipidCalculator/structures/unconstrained.py))
  - *assembly rules* (`assembly_rules.json`, chains as sum composition or per site), with the number of lipids below
    each choice
  - *attested* combinations (strict, by source), optionally relaxed (head groups, chains or modifications from the
    rules), see [structures/attestation.py](LipidCalculator/structures/attestation.py)
- **Isoprenoid blocks**: isoprenoid cores from isoprene units
- **Batch / target list**: tables with formulas, m/z values and SMILES, from ranges of building blocks or for all
  lipids below the chosen steps of the Build tab's tree, with the sources that attest each combination

The Build IPL and Isoprenoid blocks tabs show the characteristic MS2 fragments of the lipid for the selected adduct
(see [Characteristic MS2 fragments](#characteristic-ms2-fragments); chain hydrocarbon ions on request). The **MS2
fragments** tab annotates a pasted peak list of a lipid (m/z and intensity per line) with the fragments explained by its
building blocks and marks the peaks that are characteristic for its class.

## Lipid nomenclature

Lipids are defined by their building blocks; names are only attached to them. Any of the following conventions can be
parsed, and `lipid.name` returns a standardized name:

| Convention | Used for | Example |
|---|---|---|
| ArchLips (Zheng et al., *Nat. Commun.* 2025) | archaeal lipids (standard) | `2Gly-GDGT-0`, `PG-Archaeol(20:0_20:0)` |
| LIPID MAPS shorthand (Liebisch et al., *J. Lipid Res.* 2020) | bacterial and eukaryotic lipids (standard) | `PC 16:0_18:1`, `Cer 18:1;O2/24:0` |
| Trivial names | where neither applies | `Crenarchaeol`, `Phytane` |
| LipidCalculator names (`lipidcalculator`) | internal identification of pieces | `PC-DAG 16:0/18:1`, `PE-AR(20:0_25:1)` |
| Piece lists (`piece_list`) | input to the structure builder | `PE DAG C16:0 C18:1`, `2G GDGT0` |

Other dialects (SwissLipids, HMDB, MS-DIAL, ...) are normalized via [Goslin](https://github.com/lifs-tools/pygoslin).
See [nomenclature/names.py](LipidCalculator/nomenclature/names.py) and the module docstrings in
[nomenclature/](LipidCalculator/nomenclature/) for the rules.

### Building blocks

- **Pieces** (head groups, cores/backbones, quinones, carotenoids, ...) are defined in
  [structures/data/pieces.json](LipidCalculator/structures/data/pieces.json) with their abbreviations and SMILES.
- **Fatty chains** use `C<carbons>:<double bonds>` with optional hydroxyl groups, e.g. `C18:1;(2OH)`
  ([chains.py](LipidCalculator/structures/chains.py)).
- **Isoprenoid cores** (tetraethers, diethers, hydrocarbons) are built from isoprene units, e.g. `GDGT(40:0_40:0(2cp))`,
  `AR(20:0_25:0)` ([isoprenoid/cores.py](LipidCalculator/structures/isoprenoid/cores.py));
  the ArchLips cores are available under their ArchLips names (the table
  [structures/data/archlips_cores.json](LipidCalculator/structures/data/archlips_cores.json) is created from the
  ArchLips spectral library with `python -m LipidCalculator.structures.isoprenoid.archlips_cores path/to/Archlips_Full_spectral_library.msp`).
- **Structure knowledge levels**: a name such as `PC 34:1` defines counts but not every position. The builder places
  the rest by rule, and [comparison_levels.py](LipidCalculator/structures/comparison_levels.py) records which aspects
  are defined by the name and at which level two structures should be compared.

Browse all building blocks, their names and the assembly rules in the interactive explorer
([lipid_building_blocks.html](LipidCalculator/explorer/lipid_building_blocks.html)); regenerate it with

```bash
python -m LipidCalculator.explorer.page lipid_building_blocks.html
```

## Lipid atlas

[databases/atlas.py](LipidCalculator/databases/atlas.py) builds an SQLite database of all lipids that can be
assembled, with names in every convention, formula, mass, DBE, aromaticity index, Kendrick mass
defect, SMILES, InChI/InChIKey, and matches in reference libraries (ArchLips, MS-DIAL, LIPID MAPS).

Which combinations are generated is controlled by the assembly rules
([assembly.py](LipidCalculator/structures/assembly.py),
[assembly_rules.json](LipidCalculator/structures/data/assembly_rules.json)) and optionally restricted
to combinations attested in reference data
([attestation.py](LipidCalculator/structures/attestation.py)):

```bash
# all combinations allowed by the rules
python -m LipidCalculator.databases.atlas atlas.db

# strict: only combinations attested in reference lipids
python -m LipidCalculator.databases.atlas atlas.db --attested

# relaxed: attested combinations, but chains and modifications from the rules
python -m LipidCalculator.databases.atlas atlas.db --attested --relax chains modifications
```

Run with `--help` for all options (reference library, LMSD path, number of workers, ...).

## Package overview

Layers from bottom to top: chemistry ← structures ← nomenclature ← databases/analysis/explorer/gui.

| Package | Content |
|---|---|
| `chemistry/` | compositions and the formula/expression parser (`Composition`), adducts (`Adduct`, `ion_table`), element and isotope data, valences, RDKit helpers |
| `isotopes/` | isotope pattern prediction, isotope score, carbon range from M+1, δ values |
| `formulas/` | sum formulas from (MS1/MS2) masses: MILP, exact enumeration, precursor + fragments, formula table |
| `structures/` | building blocks (`data/pieces.json`), backbones, chains, isoprenoid cores, building molecules (`build.py`), the `Lipid` class, equivalent pieces, comparison levels, assembly rules and attestation |
| `nomenclature/` | naming conventions (`conventions/`: LIPID MAPS, ArchLips, trivial, LipidCalculator names, piece lists, Goslin) and the name registry (`names.py`, `vocabulary.py`) |
| `ms2/` | characteristic fragments from building blocks and library spectra, MS2 fragment prediction (alpha/inductive/sigma cleavage), adduct placement on molecules |
| `drawing/` | depiction of lipids, molecule plots |
| `databases/` | lipid atlas (SQLite), LIPID MAPS Structure Database reader |
| `analysis/` | Kendrick mass defects (`kendrick.py`) and their overview plots and tables (`kendrick_overview.py`) |
| `explorer/` | interactive HTML explorer of the building blocks and assembly rules |
| `gui/` | tkinter GUI |

Tests are in `tests/` (`pytest`), one-off scripts in `scripts/`, removed code in `attic/`.

## Data sources and license

The code is licensed under the [MIT License](LICENSE). Two data files derived from third-party libraries are licensed
under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial use only), see
[structures/data/NOTICE.txt](LipidCalculator/structures/data/NOTICE.txt) for sources and attribution:

- `structures/data/archlips_cores.json`: the ArchLips core structures, from the ArchLips spectral library
  (Zenodo, doi:10.5281/zenodo.16040382, CC BY-NC 4.0; Zheng et al., *Nat. Commun.* 2025, doi:10.1038/s41467-025-67286-3)
- `structures/data/attested_combinations.json.gz`: the building-block combinations found in ArchLips, the LIPID MAPS
  Structure Database (CC BY 4.0) and the MS-DIAL libraries (CC BY 4.0)

The LMSD itself is not redistributed; download it yourself for LIPID MAPS annotations.
