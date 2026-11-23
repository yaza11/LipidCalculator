"""
Chain (structures/chains.py): notations, sum compositions and structures.

    pytest tests/test_chains.py
    python -m tests.test_chains
"""
from LipidCalculator.structures.chains import Chain

# building block notation, LIPID MAPS notation, Chain
NOTATIONS: list[tuple[str, str, Chain]] = [
    ('C16:0', '16:0', Chain(16, 0)),
    ('C18:1', '18:1', Chain(18, 1)),
    ('C0:0', '0:0', Chain(0, 0)),
    ('C16:0;O', '16:0;O', Chain(16, 0, hydroxy=1)),
    ('C24:0;2O', '24:0;O2', Chain(24, 0, hydroxy=2)),
    ('C24:0;(2OH)', '24:0;(2OH)', Chain(24, 0, hydroxy_positions=(2,))),
    ('C18:1;(2OH);O', '18:1;(2OH);O', Chain(18, 1, hydroxy_positions=(2,), hydroxy=1)),
]


def test_notations():
    for building_block, lipidmaps, chain in NOTATIONS:
        assert Chain.parse(building_block) == chain, building_block
        assert str(chain) == building_block, building_block
        assert Chain.from_lipidmaps(lipidmaps) == chain, lipidmaps
        assert chain.lipidmaps() == lipidmaps, lipidmaps
    # MS-DIAL writes hydroxyl groups without position as ;2O
    assert Chain.from_lipidmaps('24:0;2O') == Chain(24, 0, hydroxy=2)


def test_invalid():
    for name in ('16:0', 'C16', 'C16:0;oxo', 'C16:0;O2'):
        try:
            Chain.parse(name)
        except ValueError:
            continue
        raise AssertionError(f'{name} was parsed')
    for name in ('C16:0', '16:0;2O2'):
        try:
            Chain.from_lipidmaps(name)
        except ValueError:
            continue
        raise AssertionError(f'{name} was parsed')


def test_sum_and_split():
    assert Chain(16, 0) + Chain(18, 1, hydroxy_positions=(2,)) == Chain(34, 1, hydroxy=1)
    assert Chain(35, 3, hydroxy=1).split(2) == [Chain(17, 1), Chain(18, 2, hydroxy=1)]
    assert Chain(52, 3, hydroxy=2).split(3) == [Chain(17, 1), Chain(17, 1, hydroxy=1), Chain(18, 1, hydroxy=1)]
    assert sum(Chain(35, 3, hydroxy=1).split(2), Chain(0, 0)) == Chain(35, 3, hydroxy=1)


def test_smiles():
    # double bonds spread evenly, hydroxyl groups without position from C2, positions include the carbons of the
    # piece (here the carbonyl carbon of an acyl chain)
    assert Chain(4, 0).smiles() == '[Cs]CCCC'
    assert Chain(18, 1).smiles(core_carbons=1) == '[Cs]CCCCCCCC=CCCCCCCCC'
    assert Chain(16, 0, hydroxy=1).smiles(core_carbons=1) == '[Cs]C(O)CCCCCCCCCCCCCC'
    assert Chain(16, 0, hydroxy_positions=(3,)).smiles(core_carbons=1) == '[Cs]CC(O)CCCCCCCCCCCCC'
    for chain, core in ((Chain(1, 0), 2), (Chain(18, 0), (1, 1))):
        try:
            chain.smiles(*(core if isinstance(core, tuple) else (core,)))
        except AssertionError:
            continue
        raise AssertionError(f'{chain} fitted into a piece with {core} of its atoms')


if __name__ == '__main__':
    import sys
    failed = 0
    for test_name, test in list(globals().items()):
        if test_name.startswith('test_') and callable(test):
            try:
                test()
                print(f'passed  {test_name}')
            except AssertionError as error:
                failed += 1
                print(f'FAILED  {test_name}\n{error}')
    sys.exit(1 if failed else 0)
