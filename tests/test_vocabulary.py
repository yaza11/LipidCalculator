"""
Consistency of the naming vocabulary (nomenclature/vocabulary.py) with the building blocks and round trips of the names
it defines: a lipid named in a convention must be parsed back to the same lipid.

    pytest tests/test_vocabulary.py
    python -m tests.test_vocabulary
"""
from collections import Counter

from LipidCalculator.structures.pieces import ABBREVIATIONS, PIECES_BY_GROUP
from LipidCalculator.nomenclature import vocabulary
from LipidCalculator.nomenclature.conventions import archlips, lipidmaps, trivial
from LipidCalculator.structures.lipid import Lipid
from LipidCalculator.nomenclature.names import parse_name

# chains of the representative lipids of the classes
GLYCERO_CHAINS: tuple[str, ...] = ('C16:0', 'C18:1', 'C18:2')
SPHINGO_CHAINS: tuple[str, ...] = ('C18:1', 'C16:0')


def test_pieces_exist():
    """All head groups and cores named in the vocabulary are pieces of pieces.json"""
    pieces = [e.head for e in vocabulary.HEADS] + [e.core for e in vocabulary.CORES] \
        + [h for e in vocabulary.CLASSES for h in e.heads] \
        + [e.backbone for e in vocabulary.CLASSES if e.backbone not in vocabulary.CORES_BY_BACKBONE] \
        + [c for cores in vocabulary.CORES_BY_BACKBONE.values() for c in cores]
    assert not (missing := sorted(set(pieces) - set(ABBREVIATIONS))), f'not in pieces.json: {missing}'


def test_quinones_named():
    """Every quinone of pieces.json has an ArchLips name"""
    quinones = {e['abbreviation'] for e in PIECES_BY_GROUP['quinones']}
    named = set(vocabulary.archlips_core_names('quinone').values())
    assert quinones == named, f'without name: {quinones - named}, not a quinone: {named - quinones}'


def test_names_unique():
    """A name stands for one entry only, a structure has one written name"""
    class_names = Counter(n for e in vocabulary.CLASSES for n in (*e.lipidmaps, *e.aliases, *([e.lyso] if e.lyso else [])))
    assert not (dup := [n for n, k in class_names.items() if k > 1]), f'class names used twice: {dup}'
    written = Counter((e.backbone, e.heads) for e in vocabulary.CLASSES if e.write)
    assert not (dup := [k for k, n in written.items() if n > 1]), f'structures with two written names: {dup}'
    head_names = Counter(n for e in vocabulary.HEADS for n in e.archlips)
    assert not (dup := [n for n, k in head_names.items() if k > 1]), f'ArchLips head names used twice: {dup}'
    core_names = Counter(n for e in vocabulary.CORES for n in e.archlips)
    assert not (dup := [n for n, k in core_names.items() if k > 1]), f'ArchLips core names used twice: {dup}'


def _round_trip(lipid: Lipid, convention: str, fmt) -> str | None:
    """Error message if the lipid cannot be named or its name is not parsed back to the same structure (the pieces may
    differ: the same core can be a piece of pieces.json, an ArchLips core or have explicit default chains, e.g.
    GDGT0 and GDGT-0, MK and MK(3:0))"""
    name = fmt(lipid)
    if name is None:
        return f'{lipid.pieces()}: no {convention} name'
    try:
        parsed = parse_name(name, convention)
        if parsed == lipid or parsed.smiles == lipid.smiles:
            return None
    except Exception as e:
        return f'{name}: {type(e).__name__}: {e}'
    return f'{name}: parsed as {parsed.pieces()} ({parsed.smiles}), expected {lipid.pieces()} ({lipid.smiles})'


def _class_lipids() -> list[Lipid]:
    """A representative lipid of every written LIPID MAPS class (and its lyso form)"""
    out = []
    for e in vocabulary.CLASSES:
        if not e.write:
            continue
        if e.backbone == 'glycerol':
            out.append(Lipid(e.heads, 'DAG', GLYCERO_CHAINS[:e.n_chains]))
            if e.lyso:
                out.append(Lipid(e.heads, 'DAG', (GLYCERO_CHAINS[0], 'C0:0')))
        elif e.backbone == 'sphingoid':
            out.append(Lipid(e.heads, 'CER', SPHINGO_CHAINS))
    return out


def test_lipidmaps_classes_round_trip():
    errors = [m for lipid in _class_lipids() if (m := _round_trip(lipid, 'lipidmaps', lipidmaps.format))]
    assert not errors, '\n'.join(errors)


def test_archlips_round_trip():
    lipids = [Lipid((e.head,), 'GDGT0') for e in vocabulary.HEADS] \
        + [Lipid(core=e.core) for e in vocabulary.CORES]
    errors = [m for lipid in lipids if (m := _round_trip(lipid, 'archlips', archlips.format))]
    assert not errors, '\n'.join(errors)


def test_archlips_head_spellings():
    """All spellings of a head group are read as it"""
    errors = [f'{name}: {archlips.head_abbreviation(name)}, expected {e.head}' for e in vocabulary.HEADS
              for name in e.archlips if archlips.head_abbreviation(name) != e.head]
    assert not errors, '\n'.join(errors)


def test_trivial_round_trip():
    """Every trivial name is parsed, and the lipid is named with the first trivial name of its structure"""
    first: dict[Lipid, str] = {}
    errors = []
    for name in vocabulary.TRIVIAL:
        lipid = trivial.parse(name)
        first.setdefault(lipid, name)
        if trivial.format(lipid) != first[lipid]:
            errors.append(f'{name}: named {trivial.format(lipid)}, expected {first[lipid]}')
    assert not errors, '\n'.join(errors)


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
