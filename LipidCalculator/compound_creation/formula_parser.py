"""
Compositions (elemental counts) parsed from strings, see CompoundDict.

NOMENCLATURE
============
Formula (a single part, e.g. C6H12O6, Mg(OH)2, C[13]C2H6O, C5H15NO4P+, H2O-2)
- an element is a capital letter followed by lowercase letters (Na, Cl) and an optional count, which may be a
  decimal (C6, H0.5); a count of 1 is omitted, elements may appear several times and are summed (C[13]C2 = 3 C)
- isotopes are written as the element followed by the mass number in square brackets, e.g. C[13], H[2]2 (two
  deuterium atoms); the most common isotope (C[12], H[1], ...) is the same as the plain element
- groups are put in parentheses with an optional count, they can be nested: (H2O)2, Mg((OH)2)
- the charge is written at the very end: one sign followed by an optional number (H+, H2O-2, (H2O)+2) or the sign
  repeated (H2O++); + and - inside a formula always denote its charge, never an operation
- a formula contains no spaces

Expression (several parts, e.g. 'C6H12O6 - H2O', '- H2O + H', '2 H2O + Na+', '{PG 34:1} - {DAG 34:1}')
- parts are separated by ' + ' or ' - ' with exactly one space on each side, so 'C6H12O6-H2O' is an error (a formula
  with the charge 'H2O'), while 'C6H12O6 - H2O' is a difference
- the first part may be preceded by a sign, with or without a space: '-H2O', '- H2O + H'
- a part may be preceded by a multiplier and a space: '2 H2O', '0.5 C2H4'; a number directly in front of a formula
  (2H2O) is not allowed, write '2 H2O' or '(H2O)2'
- a part in curly braces is the name of a lipid in any supported naming convention (see LipidCalculator.nomenclature,
  e.g. '{PC 16:0_18:1}', '{Archaeol}', '{PE DAG C16:0 C18:1}'), it stands for the composition of the molecule
- the charges of the parts add up: 'C6H12O6 + Na+' has the charge +1, 'C6H12O6 - H+' the charge -1
- an empty string is the empty composition

Formatting (CompoundDict.formula) follows the same rules, so formatted compositions can be parsed again: positive
counts first, negative counts after ' - ' (e.g. 'C2 - H2O', '-H2O' if there are no positive counts), the charge is
put on the positive part if there is one.
"""
from __future__ import annotations

import re
from typing import ItemsView, Iterable, Self

from rdkit.Chem import Mol, GetFormalCharge
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from LipidCalculator.formulae_generation.constants_for_checks import EL_TO_DBE, VALENCE_ELECTRONS, SENIOR_VALENCES
from LipidCalculator.isotopes.isotopes import isotope_mass, element_to_most_common_isotope_notation
from LipidCalculator.isotopes.elements import elements

# heavy minus sign, used by earlier versions to mark negative counts in formulas (only read by CompoundDict.from_diff)
NEG_SIGN: str = chr(0x2796)
ALPHABET: str = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
NUMBERS: str = '0123456789'
VALID_CHARACTERS: set[str] = set(ALPHABET.lower() + ALPHABET.upper() + NUMBERS + '.()[]')
# separators of the parts of an expression
PART_SEPARATORS: tuple[str, str] = (' + ', ' - ')
_MULTIPLIER = re.compile(
    r'(\d+(?:\.\d+)?) (\S.*)')  # integer (or float) part followed by space and non-whitespace character
_ONLY_CHARGE = re.compile(r'[+-]\d*')  # + or - followed by zero or more digits


def get_charge_from_str(formula: str) -> int:
    assert not (('+' in formula) and ('-' in formula)), \
        'string cannot contain both plus and minus'
    charge_p: int = formula.count('+')
    charge_m: int = -formula.count('-')
    return charge_m + charge_p


def remove_charge(formula: str) -> str:
    return formula.strip('+-')


def is_part_of_numeric(x: str) -> bool:
    return x.isdigit() or (x == '.')


def lexer(s: str) -> str:
    """
    Turn a sum formula into an algebraic expression by adding + and *
    operators and brackets.
    """
    if not set(s).issubset(VALID_CHARACTERS):
        raise ValueError(f'formula {s!r} contains invalid characters: {set(s) - VALID_CHARACTERS}')

    def get_type(char_: str) -> None | str:
        if char_.isalpha() and char_.isupper():
            return 'el_start'
        elif char_.isalpha() and char_.islower():
            return 'el'
        elif char_.isdigit() or (char_ == '.'):
            return 'num'
        elif char_ == '(':
            return 'par_start'
        elif char_ == ')':
            return 'par_end'
        elif char_ == '[':
            return 'ignore_start'
        elif char_ == ']':
            return 'ignore_end'
        else:
            return

    s_new = ''
    current_type = None
    last_type = None
    flag_ignore = False
    for char in s:
        current_type = get_type(char)
        if current_type == 'ignore_start':
            flag_ignore = True
        if current_type == 'ignore_end':
            flag_ignore = False
        # compound dict object ends at element
        if (last_type in ('el_start', 'el', 'ignore_end')) and (current_type != 'el') and (not flag_ignore):
            s_new += '}'
        # plus between elements and ) element
        if current_type in ('el_start', 'par_start') and (
                last_type in ('el', 'el_start', 'num', 'par_end', 'ignore_end')) and (not flag_ignore):
            s_new += '+'
        elif (current_type == 'num') and (last_type not in ('num',)) and (not flag_ignore):
            s_new += '*'
        if (current_type == 'el_start') and (not flag_ignore):
            s_new += '{'

        last_type = current_type
        s_new += char
    if current_type in ('el_start', 'el', 'ignore_end'):
        s_new += '}'

    return s_new


def parse_formula(s: str) -> CompoundDict:
    """Composition of a single formula (see the module docstring), use parse_expression for expressions"""
    if len(s) == 0:
        return CompoundDict({})
    if ' ' in s:
        raise ValueError(f'formula {s!r} contains spaces, separate the parts of an expression by " + " or " - "')
    # remove redundant brackets
    s = s.replace('()', '')
    if s.startswith('(') and s.endswith(')'):
        return parse_formula(s[1:-1])

    # handle charge first
    if '+' in s and '-' in s:
        raise ValueError(f'{s!r}: the charge of a formula has one sign (e.g. H2O+, H2O-2), parts of an expression are '
                         f'separated by " + " or " - " (with spaces)')
    charge, sign = 0, None
    for sign in '+-':
        if sign in s:
            s, charge_str = s.split(sign, 1)
            if not (charge_str.isdigit() or charge_str == sign * len(charge_str)):
                raise ValueError(
                    f'{s + sign + charge_str}: + and - in a formula denote its charge and can only be followed by '
                    f'a number or more of the same sign (e.g. H2O-2, H2O--), parts of an expression are separated '
                    f'by " {sign} " (with spaces)')
            charge = int(charge_str) if charge_str.isdigit() else len(charge_str) + 1
            break

    s = lexer(s)
    to_eval = s.replace('{', 'CompoundDict({"').replace('}', '": 1}, skip_cleaning=True)')
    cd = eval(to_eval) if to_eval else CompoundDict({}, skip_cleaning=True)

    if charge != 0:
        cd += CompoundDict({sign: charge}, skip_cleaning=True)
    cd.clean()
    return cd


def _split_parts(expr: str) -> list[tuple[int, str]]:
    """'- H2O + 2 H' --> [(-1, 'H2O'), (1, '2 H')], separators inside curly braces are ignored"""
    s = expr.strip()
    sign = 1
    # leading sign
    if s[:1] in '+-' and not _ONLY_CHARGE.fullmatch(s):
        sign = -1 if s[0] == '-' else 1
        # continue after sign
        s = s[1:].lstrip(' ')
    parts: list[tuple[int, str]] = []
    depth, start, i = 0, 0, 0
    while i < len(s):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth < 0:
                raise ValueError(f'unmatched "}}" in {expr!r}')
        elif depth == 0 and s.startswith(PART_SEPARATORS, i):
            parts.append((sign, s[start:i]))
            sign = 1 if s[i + 1] == '+' else -1
            i += 3
            start = i
            continue
        i += 1
    if depth != 0:
        raise ValueError(f'unmatched "{{" in {expr!r}')
    parts.append((sign, s[start:]))
    return parts


def _named_composition(name: str) -> CompoundDict:
    """Composition of the molecule with a lipid name (any convention of LipidCalculator.nomenclature)"""
    from LipidCalculator.nomenclature.lipid import Lipid
    return Lipid.parse(name).composition


def parse_expression(expr: str, check_elements: bool = True) -> CompoundDict:
    """
    Composition of a formula or an expression of several parts, e.g. 'C6H12O6 - H2O', '- H2O + H', '2 H2O + Na+',
    '{PG 34:1} - {DAG 34:1}'. See the module docstring for the rules. check_elements: only allow element symbols
    (and isotopes of elements).
    """
    if not expr.strip():
        return CompoundDict(check_elements=check_elements)
    if NEG_SIGN in expr:
        raise ValueError(f'{expr!r}: separate parts by " - " instead of {NEG_SIGN}')
    composition: dict[str, int | float] = {}
    for sign, part in _split_parts(expr):
        multiplier = 1
        if m := _MULTIPLIER.fullmatch(part):
            multiplier = float(m[1]) if '.' in m[1] else int(m[1])
            part = m[2]
        if not part:
            raise ValueError(f'{expr} contains an empty part, separate parts by " + " or " - "')
        if part.startswith('{') and part.endswith('}') and part.count('{') == 1:
            cd = _named_composition(part[1:-1].strip())
        elif '{' in part or '}' in part:
            raise ValueError(f'{part!r}: a name must be the whole part, e.g. "2 {{PC 34:1}}"')
        elif ' ' in part:
            raise ValueError(f'{part!r} in {expr!r}: spaces are only allowed around " + " and " - " and after a '
                             f'multiplier ("2 H2O")')
        elif part[0].isdigit():
            raise ValueError(f'{part!r}: separate a multiplier from the formula by a space ("2 H2O") or use '
                             f'parentheses ("(H2O)2")')
        else:
            cd = parse_formula(part)
        for key, value in cd.composition.items():
            composition[key] = composition.get(key, 0) + sign * multiplier * value
    # whole numbers from decimal multipliers as int (0.5 C2H4 --> CH2)
    composition = {key: int(v) if isinstance(v, float) and v.is_integer() else v for key, v in composition.items()}
    return CompoundDict(composition, check_elements=check_elements)


def parse_equation(eq: str, check_elements: bool = True) -> CompoundDict:
    """Same as parse_expression (kept for backwards compatibility)"""
    return parse_expression(eq, check_elements=check_elements)


class CompoundDict:
    """
    Elemental composition (element or isotope --> count, the charge under the keys '+' or '-') that supports
    arithmetic: cd1 + cd2, cd1 - cd2, 2 * cd. Counts may be negative (differences, e.g. neutral losses).

    Create it from
    - a formula or an expression (see the module docstring for the rules):
      CompoundDict('C6H12O6'), CompoundDict('C6H12O6 - H2O'), CompoundDict('2 H2O + Na+'),
      CompoundDict('{PG 34:1} - {DAG 34:1}')
    - a dict: CompoundDict({'C': 6, 'H': 12, 'O': 6}), CompoundDict({'H': 1, '+': 1})
    - an rdkit molecule: CompoundDict.from_mol(mol)
    - anything with a composition (Lipid, Compound, Mol, str, dict): CompoundDict.from_any(x)
    """
    _elements_sorting: list = 'C H'.split()
    _check_elements: bool = True

    def __init__(
            self,
            compound_dict: dict[str, float | int] | str = None,
            skip_cleaning=False,
            check_elements=True
    ):
        """check_elements: only allow element symbols (and isotopes of elements) as keys"""
        if skip_cleaning:  # premature exit without checking keys and cleaning
            self._composition: dict[str, float | int] = compound_dict
            return
        if compound_dict is None:
            compound_dict = {}

        assert isinstance(compound_dict, dict | str), \
            f'provided input {compound_dict} is neither dict nor string (got type {type(compound_dict)})'

        if isinstance(compound_dict, str):
            self._composition: dict[str, float | int] = parse_expression(
                compound_dict, check_elements=check_elements
            ).composition
        else:
            self._composition: dict[str, float | int] = compound_dict

        if check_elements:
            invalid = [key for key in self.composition if key.split('[')[0] not in elements + ['+', '-']]
            if invalid:
                raise ValueError(f'invalid element(s) {invalid}')
        else:
            self._check_elements = check_elements

        self.clean()

    @classmethod
    def from_mol(cls, mol: Mol) -> Self:
        """Composition (including the net formal charge) of an rdkit molecule"""
        assert isinstance(mol, Mol), f'provided Molecule must be instance of {type(Mol)}, but got {type(mol)}'
        # CalcMolFormula appends the charge (e.g. C5H14NO+), the net charge is taken from the formal charges
        cd = parse_formula(re.sub(r'[+-]\d*$', '', CalcMolFormula(mol)))
        charge = GetFormalCharge(mol)
        if charge:
            cd += cls({'+': charge})
        return cd

    @classmethod
    def from_any(cls, x) -> Self:
        """Composition of a CompoundDict (returned as is), formula or expression (str), dict, rdkit molecule or an
        object with a composition attribute (e.g. Lipid, Compound)"""
        if isinstance(x, CompoundDict):
            return x
        if isinstance(x, str | dict):
            return cls(x)
        if isinstance(x, Mol):
            return cls.from_mol(x)
        if (composition := getattr(x, 'composition', None)) is not None:
            return cls.from_any(composition)
        raise TypeError(f'cannot get a composition from {type(x).__name__}')

    @classmethod
    def from_elemental_dict(cls, ipt: dict[str, int | float]) -> Self:
        cd = cls(ipt, skip_cleaning=True)
        return cd

    @classmethod
    def from_diff(cls, ipt: str) -> Self:
        """Legacy: formulas with negative counts after a heavy minus sign (NEG_SIGN), e.g. 'C6' + NEG_SIGN + 'O2',
        new formulas use ' - ' (see the module docstring)"""
        return cls(ipt.replace(NEG_SIGN, ' - '))

    def _clean_charge(self) -> None:
        """Make sure that only either + or - entry exists and that their values or positive or zero"""
        # cant use -= since + or - entries may not exist
        if ('+' in self.composition) and ('-' in self.composition):
            self.composition['+'] = self.composition.get('+', 0) - self.composition.pop('-')
        if self.composition.get('+', 0) < 0:
            self.composition['-'] = self.composition.get('-', 0) - self.composition.pop('+')
        if self.composition.get('-', 0) < 0:
            self.composition['+'] = self.composition.get('+', 0) - self.composition.pop('-')

    def clean(self) -> None:
        def _strip_most_common_isotope_notation(iso: str) -> str:
            if '[' not in iso:
                return iso
            el = iso.split('[')[0]
            if element_to_most_common_isotope_notation.get(el) == iso:
                return el
            return iso

        self._clean_charge()
        # if isotope has been specified but it is the most common one, remove notation
        self._composition = {_strip_most_common_isotope_notation(iso): count for iso, count in self.composition.items()
                             if count != 0}

    @property
    def composition(self) -> dict[str, float | int]:
        return self._composition

    @property
    def formula(self) -> str:
        """Formula that can be parsed again, e.g. 'C6H12O6', 'C5H15NO4P+', 'C2 - H2O', '-H2O' (see the module
        docstring), C and H first if there is carbon, otherwise alphabetical"""
        self.clean()

        out_pos = ''  # part of the formular with positive atom counts
        out_neg = ''  # part of the formula with negative atom counts
        # first, use common elements
        _els = set(self.composition.keys())
        if _has_pos_charge := ('+' in _els):
            _els.remove('+')
            _has_neg_charge = False
        elif _has_neg_charge := ('-' in _els):
            _els.remove('-')
        if 'C' in _els:
            que = [el for el in self._elements_sorting if el in _els] + sorted(
                el for el in _els if el not in self._elements_sorting)
        else:
            que = sorted(_els)
        for el in que:
            ct = self.composition[el]
            if (is_pos := (ct > 0)) and (ct == 1):
                out_pos += el
            elif is_pos:
                out_pos += el + str(ct)
            elif ct == -1:
                out_neg += el
            else:
                out_neg += el + str(-ct)

        if not que:  # only a charge
            if not (_has_pos_charge or _has_neg_charge):
                return ''
            key = '+' if _has_pos_charge else '-'
            c = str(round(self.composition[key], 2))
            return key + ('' if c == '1' else c)

        # always put charge on positive part, if available
        if _has_pos_charge:
            c = str(round(self.composition['+'], 2))
            if c == '1':
                c = ''
            if len(out_pos) > 0:
                out_pos += '+' + c
            else:
                out_neg += '-' + c
        elif _has_neg_charge:
            c = str(round(self.composition['-'], 2))
            if c == '1':
                c = ''
            if len(out_pos) > 0:
                out_pos += '-' + c
            else:
                out_neg += '+' + c

        # negative counts as a difference (parsable as an expression)
        if not out_neg:
            return out_pos
        if not out_pos:
            return '-' + out_neg
        return f'{out_pos} - {out_neg}'

    @property
    def charge(self) -> int | float:
        """Number of charges (negative for anions), 0 for neutral compounds"""
        return self.composition.get('+', 0) - self.composition.get('-', 0)

    @property
    def atoms(self) -> dict[str, float | int]:
        """Composition without the charge"""
        return {el: n for el, n in self.composition.items() if el not in ('+', '-')}

    @property
    def DBE(self):
        """(Ring and) double bond equivalent of the atoms (the charge is ignored, so even-electron ions have
        half-integer values)"""
        atoms = self.atoms
        if any(el not in EL_TO_DBE for el in atoms):
            raise ValueError(f'some elements not in DBE table')
        return 1. + sum(el_count * EL_TO_DBE[el] for el, el_count in atoms.items())

    @property
    def is_lewis(self) -> bool:
        # number of electrons in outer shells must be even (ions: valence electrons of the atoms minus the charge)
        return (sum([ct * VALENCE_ELECTRONS[el] for el, ct in self.atoms.items()]) - self.charge) % 2 == 0

    @property
    def is_senior(self) -> bool:
        # conditions (on the atoms, the charge is ignored):
        atoms = self.atoms
        if not atoms:
            return False
        V = sum([SENIOR_VALENCES[el] * el_count for el, el_count in atoms.items()])
        # total valence must be even
        if not (V % 2) == 0:
            return False

        # highest valence atom must find enough partners
        v_max = max([SENIOR_VALENCES[el] for el in atoms])
        if not (V >= 2 * v_max):
            return False

        # connecting n atoms requires at least (n - 1) bonds
        n = sum(atoms.values())
        if not (V >= 2 * (n - 1)):
            return False
        return True

    @property
    def mz(self) -> float:
        """m/z of a charged compound (the mass includes the removed or added electrons)"""
        if not self.charge:
            raise ValueError(f'{self.formula} is not charged')
        return self.mass / abs(self.charge)

    def __add__(self, other: Self) -> Self:
        new_dict = self.composition.copy()

        for key, value in other.composition.items():
            if key in new_dict:
                new_dict[key] += value
            else:
                new_dict[key] = value

        # self._composition = new_dict
        return self.__class__(new_dict, check_elements=self._check_elements and other._check_elements)

    def __sub__(self, other: Self) -> Self:
        new_dict: dict[str, int | float] = self.composition.copy()
        for key, value in other.composition.items():
            if key in new_dict:
                new_dict[key] -= value
            else:
                new_dict[key] = -value

        # self._composition = new_dict
        return self.__class__(new_dict, check_elements=self._check_elements and other._check_elements)

    def __mul__(self, other: float | int) -> Self:
        new_dict = self.composition.copy()
        for key, value in self.composition.items():
            if key in new_dict:
                new_dict[key] *= other

        # self._composition = new_dict
        return self.__class__(new_dict, check_elements=self._check_elements)

    def __rmul__(self, other: float | int) -> Self:
        return self.__mul__(other)

    def __neg__(self) -> Self:
        return self.__mul__(-1)

    def __hash__(self) -> int:
        # formula uniquely defined through composition
        return hash(self.formula)

    def __eq__(self, other: Self) -> bool:
        return self.__hash__() == other.__hash__()

    def __repr__(self) -> str:
        return str(self.composition)

    def __getitem__(self, item: str) -> int | float:
        return self.composition[item]

    def __setitem__(self, key: str, value: int | float) -> None:
        self.composition[key] = value

    def items(self) -> ItemsView:
        return self.composition.items()

    def values(self) -> Iterable:
        return self.composition.values()

    def keys(self) -> Iterable:
        return self.composition.keys()

    @property
    def mass(self) -> float:
        s = 0
        for key, value in self.composition.items():
            s += value * isotope_mass(key)
        return s

    def copy(self) -> Self:
        return self.__class__(self.composition.copy())


def hill_formula(cd: CompoundDict | dict[str, int] | str, with_charge: bool = False) -> str:
    """
    Formula in Hill notation (C, H, then alphabetical; without C alphabetical), e.g. C5H15NO4P. with_charge: the
    charge is appended (C5H15NO4P+, C10H20O2+2), otherwise it is dropped.
    """
    if isinstance(cd, dict):
        comp = cd
    elif isinstance(cd, CompoundDict):
        comp = cd.composition
    elif isinstance(cd, str):
        comp = CompoundDict(cd).composition
    else:
        raise ValueError('cd must be either a str, dict or CompoundDict')
    charge = comp.get('+', 0) - comp.get('-', 0)
    comp = {el: n for el, n in comp.items() if el not in ('+', '-') and n != 0}
    if 'C' in comp:
        els = sorted(comp, key=lambda el: (el != 'C', el != 'H', el))
    else:
        els = sorted(comp)
    out = ''
    for el in els:
        n = comp[el]
        n = int(n) if float(n).is_integer() else n
        out += el + (str(n) if n != 1 else '')
    if with_charge and charge:
        out += ('+' if charge > 0 else '-') + (str(abs(int(charge))) if abs(charge) != 1 else '')
    return out


def test_performance():
    import time
    from tqdm import tqdm

    C_range = range(-10, 31)
    H_range = range(10, 81, 2)
    O_range = range(0, 21)
    N_range = range(11)
    charges = [2, 1, -1, -2]

    n_iter = len(C_range) * len(H_range) * len(O_range) * len(N_range) * len(charges)

    t0 = time.time()
    for c in tqdm(C_range, 'running test', total=len(C_range)):
        for h in H_range:
            for o in O_range:
                for n in N_range:
                    for charge in charges:
                        d = dict(C=c, H=h, O=o, N=n)
                        d['+'] = charge
                        cd = CompoundDict(d)
                        cd.formula
    t1 = time.time()
    print(f'took {t1 - t0:.3f} s for {n_iter} iterations')
