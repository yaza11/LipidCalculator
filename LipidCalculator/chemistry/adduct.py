"""
Adducts (ion types) like [M+H]+, [M-H2O+H]+, [2M+Na]+ or [M+2H]2+, see Adduct for the accepted notations.
"""
import re
from typing import Iterable, Self

from LipidCalculator.chemistry.composition import Composition, hill_formula
from LipidCalculator.chemistry.constants import m_e


def _split_adduct_and_charge(ipt: str) -> tuple[str, str]:
    """e.g. ION=[M+H+H]2+ or ION=[M+H]+ or [2M+H]+"""
    assert not ipt.startswith('ION=')

    *adduct_formula, charge = ipt.split(']')
    adduct_formula = ']'.join(adduct_formula)
    adduct_formula = adduct_formula.lstrip('[')
    return adduct_formula, charge


def _parse_charge(c: str):
    """e.g. 2+ or - or +"""
    assert (c.count('+') == 1) ^ (c.count('-') == 1), 'Expecting exactly one + or -'
    sign = 1 if '+' in c else -1

    c = c.rstrip('+-')
    if len(c) > 0:
        assert c.isdigit(), 'charge should be a whole number followed by the sign or just the sign for singly charged molecules'
        return sign * int(c)
    return sign


_ADDUCT_MOLECULE = re.compile(r'(\d*)M(?:\[(\d+)\])?')  # e.g., 2M[3]+H --> 2, 3, square bracket term is optional
_ADDUCT_TERM = re.compile(r'([+-])(\d*)([^+-]+)')  # sign, multiplier and characters until hte next sign


def _parse_adduct_composition(ipt: str) -> tuple[int, int, Composition]:
    """
    Multiplicity, isotope index and composition change of the part in square brackets, e.g.
    'M+H' --> (1, 0, H), '2M+Na' --> (2, 0, Na), 'M[1]+Na' --> (1, 1, Na), 'M-H2O+H' --> (1, 0, -H2O + H).
    Adduct notation differs from expressions (see chemistry/composition.py): every + and - inside the brackets is an operation
    (the charge follows the brackets) and needs no spaces, a number in front of a formula is a multiplier (M+2H), e is
    ignored (the electrons are given by the charge).
    """
    ipt = ipt.replace(' ', '')
    m = _ADDUCT_MOLECULE.match(ipt)
    if m is None:
        raise ValueError(f'adduct {ipt!r} must start with M, nM or M[isotope], e.g. M+H, 2M+Na, M[1]+H')
    multiplicity = int(m[1] or 1)
    isotope = int(m[2] or 0)
    rest = ipt[m.end():]
    terms = list(_ADDUCT_TERM.finditer(rest))
    if ''.join(t[0] for t in terms) != rest:
        raise ValueError(f'cannot parse {rest!r} of adduct {ipt!r}, use e.g. M+H, M-H2O+H, M+2H')
    composition = Composition()
    for term in terms:
        sign, n, formula = term.groups()
        if formula == 'e':
            continue
        composition += Composition(formula) * ((1 if sign == '+' else -1) * int(n or 1))
    return multiplicity, isotope, composition


class Adduct:
    charge: int = None
    multiplicity: int = None
    composition: Composition = None
    isotope: int = 0

    def __init__(self, adduct: str = None):
        """
        NOTATION
        - [<n>M<isotope><changes>]<charge>, e.g. [M+H]+, [2M+Na]+, [M-H2O+H]+, [M+2H]2+, [M[1]+Na]+
        - n: number of molecules (dimers [2M+H]+), 1 is omitted
        - isotope: index of the isotopologue in square brackets (M[1]: one 13C), alternatively the isotope can be part
          of the changes (M+C[13]-C+H)
        - changes: formulas (see chemistry/composition.py) added (+) or removed (-), every + and - inside the brackets is an
          operation, spaces are ignored; a number in front of a formula multiplies it (M+2H = M+H+H = M+H2),
          e (electrons) is ignored because they are given by the charge ([M-e]+ = [M]+)
        - charge: after the brackets, the sign with an optional number in front (+, -, 2+, 2-)
        - also accepted: ION=[M+H]+ (MetaboScape), H+ (short for [M+H]+), [M+?] (unknown adduct, no composition)

        Examples: [M+H]+, [M-H]-, [M+NH4]+, [M+Na]+, [M+HCOO]-, [M-H2O+H]+, [M]+, [M-e]+, [M+H+Na]2+, [2M+H]+,
        [2M+H2]2+, ION=[M+H]+, H+

        :param adduct: string to parse
        """
        if adduct is None:
            return

        # handle simplified notation
        if '[' not in adduct:
            c = adduct[-1]
            f = adduct[:-1]
            adduct = f'[M+{f}]{c}'
        if adduct.startswith('ION='):  # metaboscape notation
            adduct = adduct[4:]
        # adduct notation is now standardized (at least enough for our purposes)
        self.adduct = adduct

        if adduct == '[M+?]':
            return

        adduct_composition, charge_str = _split_adduct_and_charge(adduct)
        self.charge: int = _parse_charge(charge_str)
        self.multiplicity, self.isotope, composition = _parse_adduct_composition(adduct_composition)

        if 'C[13]' in composition.composition:
            assert not self.isotope, 'if isotopes are provided for the composition, isotope index must not be provided for M'
            self.isotope += composition.composition['C[13]']
        if 'S[34]' in composition.composition:
            assert not self.isotope, 'if isotopes are provided for the composition, isotope index must not be provided for M'
            self.isotope += composition.composition['S[34]'] * 2

        # charge is part of composition so that we get correct mass
        self.composition: Composition = composition + Composition({"+": self.charge})
        if (self.isotope > 0) and ('C[13]' not in composition.composition) and ('S[34]' not in composition.composition):
            self.composition += (Composition('C[13]') - Composition('C[12]')) * self.isotope

    @classmethod
    def from_props(cls, multiplicity: int, charge: int, composition: Composition, adduct: str | None = None):
        new = cls(None)
        new.multiplicity = multiplicity
        new.charge = charge
        new.composition = composition
        new.adduct = adduct
        return new

    @classmethod
    def from_any(cls, x: 'str | Adduct') -> Self:
        """Adduct of an Adduct (returned as is) or a string"""
        return x if isinstance(x, Adduct) else cls(x)

    @property
    def name(self) -> str:
        """The adduct string as given (standardized, e.g. H+ --> [M+H]+) or, if there is none, the repr"""
        return getattr(self, 'adduct', None) or repr(self)

    def copy(self):
        return Adduct.from_props(self.multiplicity, self.charge, self.composition.copy(), self.adduct)

    def __eq__(self, other) -> bool:
        return (self.multiplicity == other.multiplicity) and (self.charge == other.charge) and (
                self.composition == other.composition)

    def __repr__(self) -> str:
        eta: str = str(self.multiplicity) if self.multiplicity > 1 else ''
        i = f'[{self.isotope}]' if self.isotope > 0 else ''
        comp: Composition = self.composition.copy()
        if '-' in comp.composition:
            comp.composition.pop('-')
        elif '+' in comp.composition:
            comp.composition.pop('+')
        comp += -(Composition('C[13]') - Composition('C[12]')) * self.isotope
        s_comp = '+' if comp.mass > 0 else '-'
        if s_comp == '-':
            comp *= -1
        comp: str = comp.formula.replace(' - ', '-')
        n_charges: int = abs(self.charge)
        s_charge: str = '+' if self.charge > 0 else '-'
        charge: str = f'{str(n_charges) if n_charges > 1 else ''}{s_charge}'
        if not comp:
            return f'[{eta}M{i}]{charge}'
        return f'[{eta}M{i}{s_comp}{comp}]{charge}'

    @property
    def mass(self) -> float:
        return self.composition.mass

    def mass_to_mz(self, mass: float):
        return (mass * self.multiplicity + self.mass) / abs(self.charge)

    def mz_to_mass(self, mz: float):
        # inverse of mass_to_mz, so the absolute charge is needed here as well
        return (mz * abs(self.charge) - self.mass) / self.multiplicity

    @classmethod
    def from_charge(cls, charge: int) -> Self:
        """Ion of the unchanged atoms, only electrons removed or added ([M]+, [M]2+, [M]-), e.g. for fragment ions whose
        composition is the composition of the ion"""
        return cls.from_props(1, charge, Composition({'+': charge}))

    def ion_composition(self, molecule) -> Composition:
        """Composition of the ion including the charge, e.g. C2H6O and [M+H]+ --> C2H7O+. molecule: formula or
        expression, Composition, rdkit molecule, Lipid or anything else Composition.from_any accepts"""
        molecule = Composition.from_any(molecule)
        ion = molecule * self.multiplicity + self.composition
        if any(count < 0 for el, count in ion.composition.items() if el not in ('+', '-')):
            raise ValueError(f'adduct {self.name} cannot be formed from {hill_formula(molecule)}')
        return ion

    def mz(self, molecule) -> float:
        """m/z of the ion of a molecule (anything ion_composition accepts)"""
        return self.mass_to_mz(Composition.from_any(molecule).mass)


def ion_table(molecules, adducts: Iterable[str | Adduct] = ('[M+H]+', '[M+NH4]+', '[M+Na]+')):
    """
    Table (pandas DataFrame) with the ions of molecules: columns name, adduct, formula (of the ion, with charge) and
    mz. molecules: one molecule or a list or dict (name --> molecule) of them, each anything Adduct.ion_composition
    accepts (formula, expression like '{PC 34:1}', Composition, Lipid, rdkit molecule). Ions that cannot be formed
    (e.g. [M-H2O+H]+ of a molecule without O) are skipped.
    """
    import pandas as pd

    if isinstance(molecules, dict):
        items = list(molecules.items())
    elif isinstance(molecules, str) or not isinstance(molecules, Iterable):
        items = [(str(molecules), molecules)]
    else:
        items = [(str(m), m) for m in molecules]
    adducts = [Adduct.from_any(a) for a in adducts]
    rows = []
    for name, molecule in items:
        composition = Composition.from_any(molecule)
        for adduct in adducts:
            try:
                ion = adduct.ion_composition(composition)
            except ValueError:
                continue
            rows.append(dict(name=name, adduct=adduct.name,
                             formula=hill_formula(ion, with_charge=True), mz=adduct.mass_to_mz(composition.mass)))
    return pd.DataFrame(rows, columns=['name', 'adduct', 'formula', 'mz'])


if __name__ == '__main__':
    # check against https://fiehnlab.ucdavis.edu/staff/kind/metabolomics/ms-adduct-calculator/
    ipts = ['ION=[M+Na]+', 'ION=[M[1]+Na]+', 'ION=[M+H]+', 'ION=[M+H+H]2+', 'ION=[M-H2O]+', 'ION=[2M+H]+']
    # ipts = ['ION=[M2+H]+']
    M = 853.33089
    mz = 876.32
    for ipt in ipts:
        add = Adduct(ipt)
        print(add.adduct, str(add), round(add.mass_to_mz(M), 6), round(add.mz_to_mass(mz), 6))
