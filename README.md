# LipidCalculator

Toolbox for working with intact polar lipids (IPLs) and other lipids in mass spectrometry: build lipid structures from
names or building blocks, translate between naming conventions, calculate ions, isotope patterns and candidate sum
formulas, and generate an atlas of lipid compounds.

## Installation

```bash
pip install git+https://github.com/yaza11/LipidCalculator.git
```

Requires Python ≥ 3.11. The main dependencies (RDKit, NumPy, SciPy, pandas, IsoSpecPy, pygoslin, ...) are installed
automatically; see [requirements.txt](requirements.txt) for the pinned versions. Some features need extras:

- writing compound databases (`compound_groups/to_sql.py`, the reference library in `create_atlas.py`) uses
  [msIO](https://github.com/yaza11/msIO): `pip install git+https://github.com/yaza11/msIO.git`
- the formula table (`formulae_generation/create_database.py`) uses DuckDB
- LIPID MAPS annotations need the SDF of the [LIPID MAPS Structure Database](https://www.lipidmaps.org/databases/lmsd/download)
  (free account required)

## Quick start

```python
from LipidCalculator import Lipid, Adduct, CompoundDict, ion_table

# lipids from names in any supported convention, or from their pieces
pc = Lipid.parse('PC 16:0_18:1')         # LIPID MAPS shorthand
gdgt = Lipid.parse('2Gly-GDGT-0')        # ArchLips
pe = Lipid.parse('PE DAG C16:0 C18:1')   # building blocks (pieces)
cren = Lipid.parse('Crenarchaeol')       # trivial name

pc.formula            # 'C42H82NO8P'
pc.mass               # 759.5778
pc.mz('[M+H]+')       # 760.5851
pc.names              # {'standard': 'PC 16:0_18:1', 'lipidmaps': ..., 'blocks': 'PC-DAG 16:0/18:1', 'pieces': ...}
pc.smiles, pc.mol()   # structure (RDKit)
pc.ions()             # table of [M+H]+, [M+NH4]+, [M+Na]+
pc.core_only()        # the lipid without head groups

# compositions and adducts
CompoundDict('C6H12O6 - H2O')            # {'C': 6, 'H': 10, 'O': 5}
CompoundDict('{PG 34:1} - {DAG 34:1}')   # lipid names in braces are resolved to their formulas
Adduct('[M+Na]+').mz('C6H12O6')          # 203.0526
ion_table(['C6H12O6'], ['[M+H]+', '[M+Na]+'])
```

### Isotope patterns

```python
from LipidCalculator.isotopes.isotope_pattern import IsotopePattern

pattern = IsotopePattern.from_formula('C42H82NO8P', adduct='[M+H]+',
                                      mass_resolution=100_000, merge_method='weighted_average')
pattern.as_dataframe()
pattern.plot()
```

Measured patterns can be scored against candidates (`isotopes/isotope_score.py`, SIRIUS likelihood) or fitted for
isotope ratios / δ values (`IsoPatternFit`).

### Sum formulas from a mass

```python
from LipidCalculator.formulae_generation.from_mass_milp import get_formulas_default_constraints

get_formulas_default_constraints(759.5778, mass_tolerance_ppm=3, elements=['C', 'H', 'N', 'O', 'P'],
                                 n_formulas_max=5, exclusive_elements=[])
#       formula   DBE  Lewis  Senior  err_ppm
# 0  C42H82NO8P   3.0   True    True     0.01
# ...
```

- `from_mass_milp.py`: the k best formulas by mass error (MILP, with Seven Golden Rules constraints)
- `from_mass_tree.py`: exact enumeration of all formulas within a tolerance
- `joint_milp.py`: formulas of a precursor and its MS2 fragments that are consistent with each other
- `create_list.py` / `create_database.py` / `query_database.py`: precomputed, filterable formula table (DuckDB)

## GUI

```bash
lipidcalculator-gui              # after installation
python -m LipidCalculator.gui    # equivalent
```

The tkinter app combines the IPL builder, adduct calculator, formula generator and isotope-pattern tool in tabs. Single
tools can be started on their own, e.g. `python -m LipidCalculator.gui.isotope_gui`.

## Lipid nomenclature

Lipids are defined by their building blocks; names are only attached to them. Any of the following conventions can be
parsed, and `lipid.name` returns a standardized name:

| Convention | Used for | Example |
|---|---|---|
| ArchLips (Zheng et al., *Nat. Commun.* 2025) | archaeal lipids (standard) | `2Gly-GDGT-0`, `PG-Archaeol(20:0_20:0)` |
| LIPID MAPS shorthand (Liebisch et al., *J. Lipid Res.* 2020) | bacterial and eukaryotic lipids (standard) | `PC 16:0_18:1`, `Cer 18:1;O2/24:0` |
| Trivial names | where neither applies | `Crenarchaeol`, `Phytane` |
| Building blocks | internal identification of pieces | `PC-DAG 16:0/18:1`, `PE-AR(20:0_25:1)` |
| Pieces | input to the structure builder | `PE DAG C16:0 C18:1`, `2G GDGT0` |

Other dialects (SwissLipids, HMDB, MS-DIAL, ...) are normalized via [Goslin](https://github.com/lifs-tools/pygoslin).
See [nomenclature/names.py](LipidCalculator/nomenclature/names.py) and the module docstrings in
[nomenclature/](LipidCalculator/nomenclature/) for the rules.

### Building blocks

- **Pieces** (head groups, cores/backbones, quinones, carotenoids, ...) are defined in
  [compound_groups/package.json](LipidCalculator/compound_groups/package.json) with their abbreviations and SMILES.
- **Fatty chains** use `C<carbons>:<double bonds>` with optional hydroxyl groups, e.g. `C18:1;(2OH)`
  ([chains.py](LipidCalculator/compound_groups/intact_polar_lipids/chains.py)).
- **Isoprenoid cores** (tetraethers, diethers, hydrocarbons) are built from isoprene units, e.g. `GDGT(40:0_40:0(2cp))`,
  `AR(20:0_25:0)` ([isoprenoid_blocks.py](LipidCalculator/compound_groups/intact_polar_lipids/isoprenoid_blocks.py));
  the ArchLips cores are available under their ArchLips names.
- **Structure knowledge levels**: a name such as `PC 34:1` defines counts but not every position. The builder places
  the rest by rule, and [levels.py](LipidCalculator/nomenclature/levels.py) records which aspects are defined by the name
  and at which level two structures should be compared.

Browse all building blocks, their names and the assembly rules in the interactive explorer
([lipid_building_blocks.html](LipidCalculator/nomenclature/lipid_building_blocks.html)); regenerate it with

```bash
python -m LipidCalculator.nomenclature.explorer lipid_building_blocks.html
```

## Lipid atlas

[create_atlas.py](LipidCalculator/compound_groups/intact_polar_lipids/create_atlas.py) builds an SQLite database of all
lipids that can be assembled, with names in every convention, formula, mass, DBE, aromaticity index, Kendrick mass
defect, SMILES, InChI/InChIKey, and matches in reference libraries (ArchLips, MS-DIAL, LIPID MAPS).

Which combinations are generated is controlled by the assembly rules
([assembly.py](LipidCalculator/compound_groups/intact_polar_lipids/assembly.py),
[assembly_rules.json](LipidCalculator/compound_groups/intact_polar_lipids/assembly_rules.json)) and optionally restricted
to combinations attested in reference data
([attestation.py](LipidCalculator/compound_groups/intact_polar_lipids/attestation.py)):

```bash
# all combinations allowed by the rules
python -m LipidCalculator.compound_groups.intact_polar_lipids.create_atlas atlas.db

# strict: only combinations attested in reference lipids
python -m LipidCalculator.compound_groups.intact_polar_lipids.create_atlas atlas.db --attested

# relaxed: attested combinations, but chains and modifications from the rules
python -m LipidCalculator.compound_groups.intact_polar_lipids.create_atlas atlas.db --attested --relax chains modifications
```

Run with `--help` for all options (reference library, LMSD path, number of workers, ...).

## Package overview

| Module | Content |
|---|---|
| `adduct/` | ion types (`[M+H]+`, `[2M+Na]+`, `[M-H2O+H]+`, ...) and ion tables |
| `compound_creation/` | formula and expression parser (`CompoundDict`), Hill formulas |
| `compound_groups/` | lipid pieces, IPL generation, isoprenoid cores, assembly rules, atlas, Kendrick mass defects, LMSD reader |
| `compound_series/` | adduct and isotope series of a compound |
| `formulae_generation/` | sum formulas from (MS1/MS2) masses: MILP, exact enumeration, formula database |
| `isotopes/` | isotope data, pattern prediction, scoring and δ-value fitting |
| `nomenclature/` | `Lipid` class, naming conventions, canonicalization, building-block explorer |
| `rdkit/` | depiction of lipids, fragment prediction (alpha/inductive/sigma cleavage) |
| `gui/` | tkinter GUI |

## Data sources

ArchLips core structures are from Zheng et al., *Nat. Commun.* 2025 (doi:10.1038/s41467-025-67286-3). LIPID MAPS data
(CC BY 4.0) is not redistributed; download the LMSD yourself.
