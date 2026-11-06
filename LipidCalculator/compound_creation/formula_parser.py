"""This module implements functions for parsing strings for (complex) formulae,
making use of a custom syntax and exposing the CompoundDict class, which allows
arithmetic operations on Compounds defined by their elemental counts."""
from __future__ import annotations

from typing import ItemsView, Iterable, Callable, Literal
from typing import Self

from rdkit.Chem import Mol, GetFormalCharge
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from LipidCalculator.formulae_generation.constants_for_checks import EL_TO_DBE, VALENCE_ELECTRONS, SENIOR_VALENCES
from LipidCalculator.isotopes.isotopes import isotope_mass, element_to_most_common_isotope_notation
from LipidCalculator.isotopes.elements import elements

NEG_SIGN: str = chr(0x2796)
ALPHABET: str = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
NUMBERS: str = '0123456789'
VALID_CHARACTERS: set[str] = set(ALPHABET.lower() + ALPHABET.upper() + NUMBERS + '.()[]')


def get_charge_from_str(formula: str) -> int:
    assert not (('+' in formula) and ('-' in formula)), \
        'string cannot contain both plus and minus'
    charge_p: int = formula.count('+')
    charge_m: int = -formula.count('-')
    return charge_m + charge_p


def remove_charge(formula: str) -> str:
    return formula.strip('+-')


def ignore_square_brackets(s: str) -> str:
    """
    Ignore everything in square brackets (isotope type does not matter for element dict)
    """
    s_new = ''
    encountered_bracket_open = False
    for char in s:
        if char == '[':
            encountered_bracket_open = True
            continue
        elif char == ']':
            encountered_bracket_open = False
            continue

        if not encountered_bracket_open:
            s_new += char
    return s_new


def group_start_end(
        s, start_function: Callable[[str], bool], end_function: Callable[[str], bool], start_end_symbols: Iterable
):
    bracket_start, bracket_end = start_end_symbols
    s_new: str = ''
    encountered_start: bool = False
    for char in s:
        if start_function(char):
            s_new += bracket_start + char
            encountered_start = True
            continue
        # encountering end of element-count pair
        if encountered_start and (end_function(char)):
            s_new += char + bracket_end
            encountered_start = False
            continue
        # in all other cases just append symbol
        s_new += char
    return s_new


def is_part_of_numeric(x: str) -> bool:
    return x.isdigit() or (x == '.')


def numeric_ends(char: str) -> bool:
    """numeric or lowercase"""
    # islower only returns True if all symbols are lowercase letters
    return not (char.islower() or is_part_of_numeric(char))


def new_group(x: str) -> bool:
    return x in '({'


def end_group(x: str) -> bool:
    return x in '})'


def bracket_numbers(s: str) -> str:
    return group_start_end(s, is_part_of_numeric, lambda x: not is_part_of_numeric(x), '()')


def group_element_count(s: str) -> str:
    """
    identify start and end of elements and their counts
    """
    return group_start_end(s,
                           start_function=lambda x: x.isupper(),
                           end_function=lambda x: end_group(x) or (x.isupper()) or (x in ''),
                           start_end_symbols='{}')


def format_charge(s: str) -> str:
    """identify charge by +/- or ^{+/-...} (which is how the output will be formatted)"""
    return group_start_end(s, start_function=lambda x: x in '+-', end_function=..., start_end_symbols='{}')


def insert_operations(s: str) -> str:
    """add * before (, add + before { and replace NEG_SIGN by -"""
    s = s.replace(NEG_SIGN, '-')
    s_new = ''
    last_idx: int = len(s) - 1
    for idx, char in enumerate(s):
        if last_idx:
            continue
        if char == '}':
            # check that next index is another group or bracket
            if (s[idx + 1] in '({'):
                s_new += '+'
        elif char == ')':
            if (s[idx + 1] in '({'):
                s_new += '*'
    return s_new


def insert_elementary_cds(s: str) -> str:
    # turn {Xnum} into {"X": num} for evaluation
    pre_dict = 'CompoundDict('
    post_dict = ', skip_cleaning=True)'

    s_new = ''
    encountered_opening = False
    encountered_start_numeric = False
    for char in s:
        if char == '{':  # found start of
            encountered_opening = True
            encountered_start_numeric = False
            s += pre_dict + '{\'' + char
            continue
        # check for start of number
        if not encountered_start_numeric and is_numeric(char):
            ...


def better_parser(s: str) -> CompoundDict:
    s = ignore_square_brackets(s)
    s = bracket_numbers(s)
    s = group_element_count(s)
    s = format_charge(s)
    s = insert_operations(s)
    s = insert_elementary_cds(s)
    return eval(s)


def lexer(s: str) -> str:
    """
    Turn a sum formula into an algebraic expression by adding + and *
    operators and brackets.
    """
    assert set(s).issubset(VALID_CHARACTERS), \
        f'formula contains invalid characters: {set(s) - VALID_CHARACTERS}'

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
    def check_only_numeric_after_charge(chars: str):
        assert all([is_part_of_numeric(c) or (c == sym) for c in
                    chars]), f'charge contains non-numeric symbols, make sure provided string ends in number, you provided {chars}'

    if len(s) == 0:
        return CompoundDict({})
    # remove redundant brackets
    s = s.replace('()', '')
    if s.startswith('(') and s.endswith(')'):
        return parse_formula(s[1:-1])

    # handle charge first
    if (sym := '+') in s:
        s, charge = s.split('+', 1)
        check_only_numeric_after_charge(charge)
        charge = int(charge) if charge.isdigit() else len(charge) + 1
    elif (sym := '-') in s:
        s, charge = s.split('-', 1)
        check_only_numeric_after_charge(charge)
        charge = int(charge) if charge.isdigit() else len(charge) + 1
    else:
        charge = 0

    s = lexer(s)
    to_eval = s.replace('{', 'CompoundDict({"').replace('}', '": 1}, skip_cleaning=True)')
    cd = eval(
        to_eval
    )

    if charge != 0:
        cd += CompoundDict({sym: charge}, skip_cleaning=True)
    cd.clean()
    return cd


class CompoundDict:
    """Wrapper around dicts."""
    _elements_sorting: list = 'C H'.split()
    _check_elements: bool = True

    def __init__(
            self,
            compound_dict: dict[str, float | int] | str = None,
            skip_cleaning=False,
            check_elements=True
    ):
        if skip_cleaning:  # premature exit without checking keys and cleaning
            self._composition: dict[str, float | int] = compound_dict
            return
        if compound_dict is None:
            compound_dict = {}

        assert isinstance(compound_dict, dict | str), \
            f'provided input {compound_dict} is neither dict nor string (got type {type(compound_dict)})'

        if isinstance(compound_dict, str):
            self._composition: dict[str, float | int] = parse_formula(
                compound_dict
            ).composition
        else:
            self._composition: dict[str, float | int] = compound_dict

        if check_elements:
            assert all([
                key.split('[')[0] in (elements + ['+', '-'])
                for key in self.composition
            ]), "provided dict contains invalid element(s)"
        else:
            self._check_elements = check_elements

        self.clean()

    @classmethod
    def from_mol(cls, mol: Mol) -> Self:
        assert isinstance(mol, Mol), f'provided Molecule must be instance of {type(Mol)}, but got {type(mol)}'
        f_mol = CalcMolFormula(mol)
        charge = GetFormalCharge(mol)
        f_charge = ('+' if charge > 0 else '-') + str(abs(charge))
        cd = cls(f'{f_mol}{f_charge}')
        return cd

    @classmethod
    def from_elemental_dict(cls, ipt: dict[str, int | float]) -> Self:
        cd = cls(ipt, skip_cleaning=True)
        return cd

    @classmethod
    def from_diff(cls, ipt: str) -> Self:
        if NEG_SIGN in ipt:
            assert ipt.count(NEG_SIGN) <= 1, f'found more than one {NEG_SIGN}'
            pos, neg = ipt.split(NEG_SIGN)
            cd = cls(pos) - cls(neg)
        else:
            cd = cls(ipt)
        return cd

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

        # use heavy minus sign to mark negative atom counts
        out = out_pos
        if len(out_neg) > 0:
            out += NEG_SIGN + out_neg

        return out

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


def parse_equation(eq: str, check_elements: bool = True) -> CompoundDict:
    """
    Transform an expression to a compound dict. Constituents must not be charged and multiplicity must be added as index
    (so instead of 2 H2O write (H2O)2). Example: '- H2O + H'
    """
    if len(eq) == 0:
        return CompoundDict()

    eq.replace(NEG_SIGN, ' - ')
    eq = eq.replace(' ', '')
    if (not eq.startswith('-')) and (not eq.startswith('+')):  # make sure each constituent is preceded by + or -
        eq = '+' + eq
    parts: list[str] = []
    links: list[Literal['+', '-']] = [eq[0]]
    mults: list[int] = []

    # add * if a letter follows a number
    mult = ''
    part = ''
    is_mult: bool = True
    is_part: bool = False
    for idx, s in enumerate(eq[1:]):
        if is_mult:  # check if we are currently running over multiplicty symbols
            assert not s.islower(), (f'Multiplicty must be ended by an upper case '
                                     f'letter to indicate element ({eq[:idx]}')
            if s.isnumeric():  # multiplicty number continues
                mult += s
                continue
            elif s.isalpha() or s == '(':
                # flush
                mults.append(mult)
                mult = ''
                is_mult = False
                is_part = True  # next comes part
            else:
                raise ValueError(eq[:idx])
        if is_part:
            if s in '+-':  # terminates part
                parts.append(part)
                part = ''
                is_part = False
                is_mult = True
                links.append(s)
                continue
            else:
                part += s
    # last flush is not triggered but must be part
    parts.append(part)

    # build equation from parts
    expr = ''
    for link, mult, part in zip(links, mults, parts):
        if mult == '':
            mult = '1'
        expr += f' {link} {mult}*CompoundDict("{part}", check_elements={check_elements})'

    return eval(expr)


def test_neg():
    s = f'C6{NEG_SIGN}O2'
    cd = CompoundDict(s)
    print(cd.composition)
    print(cd.formula)
    return cd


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


def test_parsing():
    s = 'Mg((OH3)(AlC)2)4Pb[21]O23.33'
    print('inpt', s)
    s = ignore_square_brackets(s)
    print('ignoring []', s)
    s = bracket_numbers(s)
    print('() rd numbers', s)


def test_eq():
    print(parse_equation('2H2O'))
    print(parse_equation('12H2O'))
    print(parse_equation('-2H2O'))
    print(parse_equation('-2H2O - K'))
    print(parse_equation('C[13] - C[12]'))
    print(parse_equation('M + NH4', check_elements=False))
    print(parse_equation('M[2] + NH4', check_elements=False))
    print(parse_equation('M+H-(H2O)2', check_elements=False))


if __name__ == '__main__':
    pass

    test_eq()
    # print(lexer(NEG_SIGN + 'H2O'))
    # parse_formula('((C6H12O6)())')

    # d = CompoundDict('C6H12O6N+')
    # c = CompoundDict('C6H14O7-')
    # f = d - c
    #
    # # charge should be considered part of the molecule, so negating the formula also negates the charge
    # # so can safely parse the string by splitting at negative signs
    # # if this does not work, the input is malformatted
    #
    # print(f.formula)
    # f2 = CompoundDict(f.formula)
    # print(f2.formula)

    # test_neg()

    eq = '-H2O + H'
    eq = 'H+H'
    # print(parse_equation(eq))

    # e_plus = CompoundDict('H-').mass - CompoundDict('H').mass
    # formula_c37_3 = 'C37H70ONa'
    # formula_cren = 'C82H154O6Na'
    # mz_C37_3 = CompoundDict(formula_c37_3).mass - e_plus
    # mz_cren = CompoundDict(formula_cren).mass - e_plus
    # parse_formula('H+H')

    # for i in range(5):
    #     test_performance()
