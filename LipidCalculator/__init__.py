"""
Entry points:
- Composition: compositions from formulas and expressions, e.g. Composition('C6H12O6 - H2O'),
  Composition('{PG 34:1} - {DAG 34:1}') (rules in chemistry/composition.py)
- Adduct: ion types like [M+H]+ or [M-H2O+H]+, Adduct('[M+Na]+').mz('C6H12O6')
- ion_table: m/z of several molecules and adducts as a table
- Lipid: lipids from names in any convention or from their pieces, e.g. Lipid.parse('PC 16:0_18:1'),
  Lipid.parse('PE DAG C16:0 C18:1'), with structure, composition, names and ions (loaded on first use)
"""
from LipidCalculator._version import __version__
from LipidCalculator.chemistry.adduct import Adduct, ion_table
from LipidCalculator.chemistry.composition import Composition, parse_expression
from LipidCalculator.chemistry.composition import Composition as CompoundDict


def __getattr__(name: str):
    # Lipid loads the lipid pieces and rdkit helpers, so it is only imported when used
    if name == 'Lipid':
        from LipidCalculator.structures.lipid import Lipid
        return Lipid
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
