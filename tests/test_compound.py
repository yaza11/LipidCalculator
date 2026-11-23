from LipidCalculator.chemistry.composition import CompoundDict, NEG_SIGN

# from LipidCalculator.chemistry.isotope_data import Isotope

formulas = [
    'C86H138O6',
    '',
    'Mg((OH3)(AlC)2)4Pb',
    'Mg((OH3)(AlC)2)4Pb2',
    'H2O',
    'H2O++',
    'H2O--',
    'H2O-2',
    'C[13]C2',
    '(C6H12O6)',
    '((C6H12O6)())',
    'H+',
    '(H)+',
    '(H2O)-2'
]

dicts = [
    {'C': 86, 'H': 138, 'O': 6},
    {},
    {'Mg': 1, 'O': 4, 'H': 12, 'Al': 8, 'C': 8, 'Pb': 1},
    {'Mg': 1, 'O': 4, 'H': 12, 'Al': 8, 'C': 8, 'Pb': 2},
    {'H': 2, 'O': 1},
    {'H': 2, 'O': 1, '+': 2},
    {'H': 2, 'O': 1, '-': 2},
    {'H': 2, 'O': 1, '-': 2},
    {'C[13]': 1, 'C': 2},
    {'C': 6, 'H': 12, 'O': 6},
    {'C': 6, 'H': 12, 'O': 6},
    {'H': 1, '+': 1},
    {'H': 1, '+': 1},
    {'H': 2, 'O': 1, '-': 2}
]

masses = [
    1267.049340,
    0,
    619.887574,
    827.864215,
    18.010565,
    18.00946784018187,
    18.01166215981813,  # anions are heavier by the electrons
    18.01166215981813,
    37.00335483507,  # 13C 12C2
]


def test_algebra_dicts():
    d0 = CompoundDict('')
    d1 = CompoundDict({'O': 5, 'H': 6})
    d2 = CompoundDict({'O': 10, 'C': 2})

    print(d0)
    print(d1 + d2)
    print(d1 * 4)

    expr = d1 + (d2 + d1 * 2) * 2

    print(expr)


def test_formulas():
    for f, d in zip(formulas, dicts):
        print(f, CompoundDict(f), CompoundDict(d))
        assert CompoundDict(f) == CompoundDict(d), \
            f'parsed ({CompoundDict(f).composition}) != expected ({CompoundDict(d).composition})'


def test_masses():
    for f, m in zip(formulas, masses):
        c = CompoundDict(f)
        assert abs(c.mass - m) < 1e-4
