"""The structure behind a lipid name: building blocks that ipl_automatic_bonds turns into a molecule."""
from dataclasses import dataclass, field
from functools import cached_property
from typing import Iterable

from rdkit import Chem
from rdkit.Chem import Mol

DEFAULT_ADDUCTS: tuple[str, ...] = ('[M+H]+', '[M+NH4]+', '[M+Na]+')


class NotSupported(ValueError):
    """The name cannot be mapped to building blocks"""


@dataclass(frozen=True)
class Lipid:
    """
    A lipid defined by its building blocks, with its structure, composition, names and ions.

    Create it from a name in any convention (see LipidCalculator.nomenclature.names) or from its pieces:
        Lipid.parse('PC 16:0_18:1')               # LIPID MAPS
        Lipid.parse('2Gly-GDGT-0')                # ArchLips
        Lipid.parse('Crenarchaeol')               # trivial name
        Lipid.parse('PE DAG C16:0 C18:1')         # pieces, as for ipl_automatic_bonds
        Lipid.parse(['PG', 'AR'])                 # pieces as a list
        Lipid(heads=('PG',), core='AR', core_hydroxy=1)

    and use it:
        lipid.name / lipid.names                  # standard name / names in all conventions that cover it
        lipid.mol() / lipid.smiles                # structure
        lipid.composition / lipid.formula / lipid.mass
        lipid.mz('[M+H]+') / lipid.ion('[M+H]+')  # m/z and composition of an ion
        lipid.ions()                              # table of the ions for several adducts
        lipid.core_only()                         # the lipid without head groups

    Building blocks:
    - heads: head groups (up to two, the second one is bonded to the second attachment point of the core, e.g. the
      other glycerol of tetraethers)
    - core: abbreviation of the core (package.json), a core built from isoprene units (e.g. GDGT(40:0_40:0(2cp))) or
      an ArchLips core (e.g. GDGT-2a)
    - chains: like C16:0 or C18:1;(2OH) (a single chain is a sum composition and is split between the attachment
      points), the C may be omitted
    - core_chains: isoprenoid chains of the core (e.g. '20:0_25:0' for archaeol)
    - core_double_bonds: double bonds in the biphytanyl chains of tetraethers
    - core_hydroxy: hydroxyl groups at C3 of the isoprenoid chains (OH-GDGTs, hydroxyarchaeols)
    - core_methyls: additional methyl groups at C13 of the biphytanyl chains (Homo-Me-GDGTs)

    Equivalent building blocks are replaced on creation, so that equal lipids compare equal (see canonical.py):
    head group aliases (MMPE -> PME), cores that are a head group on another core (DGTS C34:1 -> TMHS DAG C34:1).
    Head groups with chains (Acyl, AHex, ...) without a chain raise NotSupported.
    """
    heads: tuple[str, ...] = ()
    core: str = ''
    chains: tuple[str, ...] = ()
    core_chains: str | None = None
    core_double_bonds: int = 0
    core_hydroxy: int = 0
    core_methyls: int = 0
    # ArchLips isomer label (e.g. 'a' of Gly-2OH-GDD-0a) if the building blocks do not define the isomer (the core
    # piece is a representative structure, e.g. the head group may be at another OH)
    isomer: str | None = None
    # lipid class of the name it was parsed from (e.g. 'archaeol', 'tetraether', 'MS-DIAL PC'), not part of the identity
    family: str = field(default='', compare=False)
    # aspects of the structure that the name it was parsed from leaves open beyond what the building blocks show, e.g.
    # {'sn positions'} for PC 16:0_18:1 or {'chain distribution'} for SM 34:1;O2 (see levels.py), not part of the
    # identity
    unspecified: frozenset[str] = field(default=frozenset(), compare=False)

    def __post_init__(self):
        # accept a single head group as str, lists and chains without C
        from LipidCalculator.nomenclature.canonical import canonical
        heads = (self.heads,) if isinstance(self.heads, str) else tuple(self.heads)
        chains = (self.chains,) if isinstance(self.chains, str) else tuple(self.chains)
        chains = tuple(c if c.startswith('C') else 'C' + c for c in chains)
        # equivalent pieces (head group aliases, cores that are a head group on another core) are mapped to one of
        # them, head groups with chains need a chain (see canonical.py)
        heads, core, chains = canonical(heads, self.core, chains)
        object.__setattr__(self, 'heads', heads)
        object.__setattr__(self, 'core', core)
        object.__setattr__(self, 'chains', chains)

    @classmethod
    def parse(cls, name: str | Iterable[str], convention: str | None = None) -> 'Lipid':
        """Lipid from a name in any convention (tried in the order of names.CONVENTIONS if not given) or from a list of
        pieces, e.g. 'PC 16:0_18:1', '2Gly-GDGT-0', 'Archaeol', 'PE DAG C16:0 C18:1', ['PG', 'AR']"""
        from LipidCalculator.nomenclature import pieces
        from LipidCalculator.nomenclature.names import parse_name
        if not isinstance(name, str):
            return pieces.parse(name)
        return parse_name(name, convention)

    def pieces(self) -> list[str]:
        return [*self.heads, self.core, *self.chains]

    def build_kwargs(self) -> dict:
        """Keyword arguments for ipl_automatic_bonds"""
        kwargs = dict(split_chain=len(self.chains) == 1, sort_chains=False)
        if self.core_chains:
            kwargs['core_chains'] = self.core_chains
        if self.core_double_bonds:
            kwargs['core_double_bonds'] = self.core_double_bonds
        if self.core_hydroxy:
            kwargs['core_hydroxy'] = self.core_hydroxy
        if self.core_methyls:
            kwargs['core_methyls'] = self.core_methyls
        return kwargs

    @cached_property
    def _mol(self) -> Mol:
        from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds
        return ipl_automatic_bonds(self.pieces(), **self.build_kwargs())

    def mol(self) -> Mol:
        """The molecule (a copy, so it can be modified)"""
        return Chem.Mol(self._mol)

    @property
    def smiles(self) -> str:
        return Chem.MolToSmiles(self._mol)

    @cached_property
    def composition(self):
        """CompoundDict of the molecule"""
        from LipidCalculator.compound_creation.formula_parser import CompoundDict
        return CompoundDict.from_mol(self._mol)

    @property
    def formula(self) -> str:
        """Formula in Hill notation (with charge for charged molecules)"""
        from LipidCalculator.compound_creation.formula_parser import hill_formula
        return hill_formula(self.composition, with_charge=True)

    @property
    def mass(self) -> float:
        """Monoisotopic mass"""
        return self.composition.mass

    @property
    def name(self) -> str:
        """Standard name (ArchLips for archaeal lipids, LIPID MAPS shorthand for others, see names.standard_name)"""
        from LipidCalculator.nomenclature.names import standard_name
        return standard_name(self)

    @property
    def names(self) -> dict[str, str]:
        """Names in all conventions that cover the lipid, the standard name first"""
        from LipidCalculator.nomenclature.names import all_names
        return all_names(self)

    def ion(self, adduct):
        """CompoundDict of the ion (with charge) for an adduct (str like '[M+H]+' or Adduct)"""
        return _adduct(adduct).ion_composition(self.composition)

    def mz(self, adduct) -> float:
        """m/z of the ion for an adduct (str like '[M+H]+' or Adduct)"""
        return _adduct(adduct).mass_to_mz(self.mass)

    def ions(self, adducts: Iterable = DEFAULT_ADDUCTS):
        """Table (pandas DataFrame) with name, adduct, formula and m/z of the ions"""
        from LipidCalculator.adduct.parser import ion_table
        return ion_table({self.name: self}, adducts)

    def core_only(self) -> 'Lipid':
        """The core lipid (without head groups)"""
        return Lipid(core=self.core, chains=self.chains, core_chains=self.core_chains,
                     core_double_bonds=self.core_double_bonds, core_hydroxy=self.core_hydroxy,
                     core_methyls=self.core_methyls, family=self.family)

    def __str__(self) -> str:
        return self.name


def _adduct(adduct):
    from LipidCalculator.adduct.parser import Adduct
    return adduct if isinstance(adduct, Adduct) else Adduct(adduct)
