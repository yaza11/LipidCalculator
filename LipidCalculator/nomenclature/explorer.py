"""
Explorer of the building blocks: a self-contained HTML page with two trees (tree.py)
- Assembly rules: which pieces can be combined (assembly_rules.json): families of cores, cores, head group sites,
  chains (as rules) and modifications, with the number of lipids below each node and the first of them
- Pieces & names: the building blocks with their names in the naming conventions, their structure and an example lipid
Structures are drawn in the browser with RDKit.js, the assembly tree as a graph with d3 (as a list without it). The
page is templates/explorer.html filled with the data.

    python -m LipidCalculator.nomenclature.explorer [explorer.html]
"""
import argparse
import json
import logging
import os
import warnings

RDKIT_JS: str = 'https://cdn.jsdelivr.net/npm/@rdkit/rdkit@2025.3.4-1.0.0/dist/RDKit_minimal.js'
RDKIT_WASM: str = 'https://cdn.jsdelivr.net/npm/@rdkit/rdkit@2025.3.4-1.0.0/dist/RDKit_minimal.wasm'
# graph of the assembly tree (d3.tree), without it (offline) the assembly tree is shown as a list
D3_JS: str = 'https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js'
TEMPLATE_PATH: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates', 'explorer.html')


def explorer_data(rules=None) -> dict:
    """The trees of the page and a summary line"""
    from rdkit import RDLogger
    from LipidCalculator.nomenclature.tree import assembly_tree, building_block_tree

    RDLogger.DisableLog('rdApp.*')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pieces = building_block_tree()
        assembly = assembly_tree(rules)
    nodes = list(pieces.walk())
    summary = (f'{assembly.count:,} lipids from {sum(n.kind in ("core", "archlips core") for n in nodes)} cores and '
               f'{sum(n.kind == "head group" for n in nodes)} head groups; '
               f'{sum(n.kind == "class" for n in nodes)} lipid classes named in the conventions')
    return dict(assembly=assembly.to_dict(), pieces=pieces.to_dict(), summary=summary)


def write_explorer(path: str, rules=None) -> str:
    """Write the explorer page to path, returns the absolute path"""
    with open(TEMPLATE_PATH, encoding='utf-8') as f:
        template = f.read()
    data = json.dumps(explorer_data(rules), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    html = template.replace('__RDKIT_JS__', RDKIT_JS).replace('__RDKIT_WASM__', RDKIT_WASM) \
        .replace('__D3_JS__', D3_JS).replace('__DATA__', data)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    return os.path.abspath(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', nargs='?', default='lipid_building_blocks.html')
    parser.add_argument('--rules', default=None, help='rules of the combinations (default: assembly_rules.json)')
    parser.add_argument('--attested', action='store_true', help='only attested combinations (see attestation.py)')
    parser.add_argument('--sources', nargs='+', default=None, help='sources that attest a combination (default: all)')
    parser.add_argument('--relax', nargs='+', default=(), choices=('heads', 'chains', 'modifications'),
                        help='with --attested: these steps from the rules')
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    rules = None
    if args.rules or args.attested:
        from LipidCalculator.compound_groups.intact_polar_lipids.assembly import Rules
        rules = Rules.load(args.rules) if args.rules else Rules.load()
    if args.attested:
        from LipidCalculator.compound_groups.intact_polar_lipids.attestation import Attestation, AttestedRules
        rules = AttestedRules(rules, Attestation.load(), sources=args.sources, relax=args.relax)
    print(f'written to {write_explorer(args.path, rules)}')
