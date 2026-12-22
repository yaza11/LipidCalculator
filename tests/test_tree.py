"""
The tree of building blocks (explorer/trees.py) contains every piece of pieces.json (the generated cores of the core
families by the variants of their sites), every ArchLips core and every name of the vocabulary.

    pytest tests/test_tree.py
    python -m tests.test_tree
"""
from functools import lru_cache

from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_core_specs
from LipidCalculator.structures.backbones import BACKBONES
from LipidCalculator.structures.pieces import ABBREVIATIONS, CORE_FAMILIES, GENERATED_CORES
from LipidCalculator.nomenclature import vocabulary
from LipidCalculator.explorer.trees import building_block_tree, search_index


@lru_cache(maxsize=None)
def _index() -> dict[str, list[str]]:
    return search_index(building_block_tree())


def _missing(texts) -> list[str]:
    return sorted({t for t in texts if t.lower() not in _index()})


def test_pieces():
    assert not (missing := _missing(a for a in ABBREVIATIONS if a not in GENERATED_CORES)), \
        f'pieces not in the tree: {missing}'


def test_core_family_variants():
    variants = [v for family in CORE_FAMILIES for site in BACKBONES[family].sites.values() for v in site.variants]
    assert not (missing := _missing(variants)), f'variants not in the tree: {missing}'


def test_archlips_cores():
    assert not (missing := _missing(archlips_core_specs())), f'ArchLips cores not in the tree: {missing}'


def test_vocabulary():
    names = [n for e in vocabulary.CLASSES for n in (*e.lipidmaps, *e.aliases, *([e.lyso] if e.lyso else []))]
    names += [n for e in vocabulary.HEADS for n in e.archlips] + [n for e in vocabulary.CORES for n in e.archlips]
    names += list(vocabulary.TRIVIAL)
    assert not (missing := _missing(names)), f'names not in the tree: {missing}'


def test_class_examples():
    """Every lipid class that is written has an example lipid named with it"""
    root = building_block_tree()
    written = {n for e in vocabulary.CLASSES if e.write for n in e.lipidmaps[:1]}
    missing = [node.label for node in root.walk() if node.kind == 'class' and node.label in written
               and not (node.example and node.example['names'].get('LIPID MAPS', '').startswith(node.label))]
    assert not missing, f'classes without example: {missing}'


def test_assembly_tree():
    """Every family of the rules is a node, the counts add up to the lipids that the rules allow"""
    from LipidCalculator.structures.assembly import AssemblyRules
    from LipidCalculator.explorer.trees import assembly_tree
    rules = AssemblyRules.load()
    root = assembly_tree(rules)
    assert [f.label for f in root.children] == [f.name for f in rules.families]
    assert root.count == sum(1 for _ in rules.walk())
    bad = [n.label for n in root.walk() if n.children and n.kind != 'chains'
           and n.count != sum(c.count for c in n.children) * (len(n.values) if n.values else 1)]
    assert not bad, f'counts do not add up: {bad}'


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
