"""
Two trees of LipidCalculator, used by explorer.py:
- building_block_tree: the pieces with the names of each node in the naming conventions: backbones with their sites
  and core variants, the lipid classes formed by head groups on them, isoprenoid core types with the ArchLips cores
  and pieces.json presets built from them, other cores and the head groups
- assembly_tree: which pieces can be combined (assembly.py, assembly_rules.json): families of cores -> cores -> head
  group sites -> chains -> modifications. Values of a step that lead to the same subtree are one node (e.g. all head
  groups without chains on DAG), chains are rule nodes that are not expanded; every node counts the lipids below it

Both are derived from the definitions (backbones.py, isoprenoid/cores.py, archlips_cores.json, pieces.json,
vocabulary.py, assembly_rules.json), they are not maintained by hand.
"""
from collections import defaultdict
from dataclasses import dataclass, field

# chains of the example lipids (as many as the pieces take)
EXAMPLE_CHAINS: tuple[str, ...] = ('C16:0', 'C18:1', 'C18:2', 'C20:4', 'C22:6')
# convention keys of Lipid.names -> labels shown in the tree
CONVENTION_LABELS: dict[str, str] = {'standard': 'standard', 'lipidmaps': 'LIPID MAPS', 'archlips': 'ArchLips',
                                     'trivial': 'trivial', 'lipidcalculator': 'LipidCalculator',
                                     'piece_list': 'pieces'}


@dataclass
class Node:
    label: str
    kind: str
    names: dict[str, str] = field(default_factory=dict)
    smiles: str | None = None
    spec: str | None = None
    info: str = ''
    example: dict | None = None
    children: list['Node'] = field(default_factory=list)
    # assembly tree: the site the step fills, the rule of the step, the values of this node and the lipids below it
    site: str | None = None
    rule: str | None = None
    values: list[str] | None = None
    count: int | None = None

    def add(self, *nodes: 'Node') -> 'Node':
        self.children.extend(n for n in nodes if n is not None)
        return self

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()

    def to_dict(self) -> dict:
        out = {k: v for k, v in (('label', self.label), ('kind', self.kind), ('names', self.names),
                                 ('smiles', self.smiles), ('spec', self.spec), ('info', self.info),
                                 ('example', self.example), ('site', self.site), ('rule', self.rule),
                                 ('values', self.values), ('count', self.count)) if v}
        if self.children:
            out['children'] = [child.to_dict() for child in self.children]
        return out


def _lipid_example(lipid) -> dict | None:
    """Names (all conventions) and SMILES of a lipid, None if it cannot be built or named"""
    try:
        return dict(names={CONVENTION_LABELS[k]: v for k, v in lipid.names.items()}, smiles=lipid.smiles)
    except Exception:
        return None


def _example(heads: tuple[str, ...], core: str, chains: tuple[str, ...] | None = None, **kwargs) -> dict | None:
    """Names (all conventions) and SMILES of an example lipid, None if it cannot be built or named"""
    from LipidCalculator.structures.equivalence import n_chain_sites
    from LipidCalculator.structures.lipid import Lipid
    if chains is None:
        n = n_chain_sites(core) + sum(n_chain_sites(h) for h in heads)
        chains = EXAMPLE_CHAINS[:n]
    try:
        return _lipid_example(Lipid(heads, core, chains, **kwargs))
    except Exception:
        return None


def _core_names(core: str) -> dict[str, str]:
    """Names of a core without head groups and chains in the conventions that name it"""
    from LipidCalculator.nomenclature.conventions import archlips, trivial
    from LipidCalculator.structures.lipid import Lipid
    out = {'pieces': core}
    try:
        lipid = Lipid(core=core)
        for key, fmt in (('ArchLips', archlips.format), ('trivial', trivial.format)):
            if (name := fmt(lipid)) is not None:
                out[key] = name
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------------------------------------------------
# backbones: glycerol, sphingoid
# ---------------------------------------------------------------------------------------------------------------------
def _backbone(name: str) -> Node:
    from LipidCalculator.structures.pieces import CORE_VARIANTS, backbone_cores, \
        piece_smiles, core_with_sites
    from LipidCalculator.structures.backbones import BACKBONES, Linkage
    from LipidCalculator.nomenclature import vocabulary

    backbone = BACKBONES[name]
    node = Node(name, 'backbone', smiles=backbone.template.format(**{s: f'[*:{i}]' for i, s in
                                                                     enumerate(backbone.sites, 1)}),
                info=f'backbone with the chain sites {", ".join(backbone.sites)} (template {backbone.template})')
    sites = Node('sites', 'group', info='chain sites, in the order of the chains')
    for site_name, site in backbone.sites.items():
        site_node = Node(site_name, 'site', info=f'chain site (placeholder {site.placeholder})')
        for variant_name, variant in site.variants.items():
            names = {'LIPID MAPS prefix': variant.lipidmaps_prefix or '(none)'} if isinstance(variant, Linkage) \
                else {'LIPID MAPS': f';O{variant.n_oxygens}'}
            site_node.add(Node(variant_name, 'variant', names=names,
                               smiles=variant.smiles.format(f'[{site.placeholder}]'),
                               info=f'atoms of the chain in the core: {variant.smiles}'))
        sites.add(site_node)
    cores = Node('cores', 'group', info='variants of the backbone (pieces.json)')
    for core in backbone_cores(name):
        variant = CORE_VARIANTS[core]
        cores.add(Node(core, 'core', names=_core_names(core), smiles=piece_smiles(core),
                       info=', '.join(f'{site}: {v}' for site, v in variant.sites)))
    if name == 'glycerol':
        example_core = core_with_sites('glycerol', sn1='acyl', sn2='acyl')
    else:
        example_core = core_with_sites('sphingoid', base='sphingosine', N='acyl')
    classes = Node('lipid classes', 'group', info='head groups on the backbone and the class names of LIPID MAPS/ '
                                                  'MS-DIAL (first name written, all read)')
    for entry in vocabulary.classes(name):
        names = {'LIPID MAPS': ', '.join(entry.lipidmaps)}
        if entry.aliases:
            names['also read'] = ', '.join(entry.aliases)
        if entry.lyso:
            names['lyso'] = entry.lyso
        chains = None
        if name == 'sphingoid':
            # sphingoid base, N-acyl chain and the chains of the head groups
            from LipidCalculator.structures.equivalence import n_chain_sites
            chains = ('C18:1', 'C16:0') + EXAMPLE_CHAINS[:sum(n_chain_sites(h) for h in entry.heads)]
        classes.add(Node(entry.lipidmaps[0], 'class', names=names,
                         info=f'{" ".join(entry.heads) or "no head group"} on {name}'
                              + ('' if entry.write else ' (only read, not written)'),
                         example=_example(entry.heads, example_core, chains)))
    return node.add(sites, cores, classes)


# ---------------------------------------------------------------------------------------------------------------------
# isoprenoid cores
# ---------------------------------------------------------------------------------------------------------------------
_MODIFICATIONS: list[tuple[str, str]] = [
    ('cp<p>', 'cyclopentane ring: the methyl of the branched C<p> bonded to C<p+3>, e.g. cp7'),
    ('ch<p>', 'cyclohexane ring: the methyl of C<p> bonded to C<p+4>, e.g. ch11 (crenarchaeol)'),
    ('OH<p>', 'hydroxyl group at C<p>, e.g. OH3'),
    ('Me<p>', 'additional methyl group at C<p>, e.g. Me13 (Homo-Me)'),
    ('db<p>', 'double bond between C<p> and C<p+1>, e.g. db2'),
    ("<p>'", 'position in the second half of the chain (counted from its own end), e.g. cp7\''),
    ('2cp, OH, :n', 'numbers without position, placed by the rules of isoprenoid/cores.py'),
    ('x2:15-1:14', 'cross-link of GMGTs: methyl of C15 of chain 2 bonded to C14 of chain 1'),
    ('parallel', 'tetraethers with two bridges: parallel instead of antiparallel chains'),
]


def _anchor_text(anchor, polyols) -> str:
    if anchor == 'OH':
        return 'free OH'
    if anchor is None:
        return 'hydrocarbon end'
    polyol, k = anchor
    o = {'glycerol': ('sn-3', 'sn-2')}.get(polyols[polyol], ('C2', 'C3'))[k]
    return f'{o} of {polyols[polyol]} {polyol + 1}'


def _archlips_family(name: str) -> tuple[str, str, str] | None:
    """(family, prefix of modifications, rings) of an ArchLips core name"""
    from LipidCalculator.structures.isoprenoid.archlips_cores import CORE_NAME
    m = CORE_NAME.fullmatch(name)
    if m is None:
        return None
    prefix = ''.join(p for p in (f'{m["uns"]}-uns-' if m['uns'] else '', m['homo'], m['oh']) if p)
    return m['family'], prefix or 'unmodified', m['rings']


def _prefix_key(prefix: str) -> tuple[int, int, int]:
    """Order of the modification prefixes of ArchLips names: hydroxyl groups, double bonds, methyl groups"""
    from LipidCalculator.nomenclature.modification_prefix import parse_prefix
    modifications, _ = parse_prefix('' if prefix == 'unmodified' else prefix)
    return modifications['core_hydroxy'], modifications['core_double_bonds'], modifications['core_methyls']


def _isoprenoid() -> Node:
    from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_cores, \
        archlips_core_specs
    from LipidCalculator.structures.assembly import core_infos
    from LipidCalculator.structures.isoprenoid.cores import CORE_TYPES, ISOPRENOID_SPEC_RE
    from LipidCalculator.structures.pieces import ISOPRENOID_SPECS
    from LipidCalculator.nomenclature.conventions import trivial
    from LipidCalculator.structures.lipid import Lipid

    group = Node('isoprenoid cores', 'group', info='cores built from isoprene units (isoprenoid/cores.py): a core '
                                                    'type with polyols and chains, the chains with modifications')
    # presets of pieces.json by core type
    by_type: dict[str, list[tuple[str, str]]] = {
        name: [(p, ISOPRENOID_SPECS[p]) for p in info.presets] for name, info in core_infos().items() if info.kind == 'isoprenoid'}
    archlips_by_family: dict[str, dict[str, dict[str, list[str]]]] = defaultdict(lambda: defaultdict(
        lambda: defaultdict(list)))
    for name in archlips_core_specs():
        if family := _archlips_family(name):
            archlips_by_family[family[0]][family[1]][family[2]].append(name)
    structures, specs = archlips_cores(), archlips_core_specs()
    trivial_by_type = _trivial_by_core_type(by_type)

    for core_type, layout in CORE_TYPES.items():
        chains = '; '.join(f'{c.kind} ({" - ".join(_anchor_text(a, layout.polyols) for a in c.anchors)})'
                           for c in layout.chains)
        node = Node(core_type, 'core type', info=f'{layout.description}. Polyols: '
                                                 f'{", ".join(layout.polyols) or "none"}. Chains: {chains}')
        presets = Node('pieces.json presets', 'group')
        for abbreviation, spec in by_type.get(core_type, []):
            presets.add(Node(abbreviation, 'core', names=_core_names(abbreviation), spec=spec,
                             smiles=_piece_smiles(abbreviation)))
        if presets.children:
            node.add(presets)
        if trivial_by_type.get(core_type):
            node.add(Node('trivial names', 'group').add(*trivial_by_type[core_type]))
        if core_type in archlips_by_family:
            archlips = Node('ArchLips cores', 'group', info='regioisomers of the ArchLips library')
            for prefix, by_rings in sorted(archlips_by_family[core_type].items(), key=lambda kv: _prefix_key(kv[0])):
                prefix_node = Node(prefix, 'group')
                for rings, names in sorted(by_rings.items(), key=lambda kv: (len(kv[0]), kv[0])):
                    ring_node = Node(f'{rings} ring{"s" if rings != "1" else ""}' if rings.isdigit() else rings,
                                     'group')
                    for name in sorted(names):
                        names_ = {'ArchLips': name}
                        if (t := trivial.format(Lipid(core=name))) is not None:
                            names_['trivial'] = t
                        ring_node.add(Node(name, 'archlips core', names=names_, smiles=structures[name],
                                           spec=specs[name] if ISOPRENOID_SPEC_RE.fullmatch(specs[name]) else None,
                                           info='' if ISOPRENOID_SPEC_RE.fullmatch(specs[name]) else
                                           'stored as structure (cannot be built from isoprene units)'))
                    prefix_node.add(ring_node)
                archlips.add(prefix_node)
            node.add(archlips)
        group.add(node)
    group.add(Node('modifications', 'group', info='notation of the chains of isoprenoid cores, e.g. '
                                                  'GDGT(40:0(cp7)_40:0(cp7\')) for GDGT-2a').add(
        *(Node(token, 'modification', info=text) for token, text in _MODIFICATIONS)))
    return group


def _trivial_by_core_type(presets: dict[str, list[tuple[str, str]]]) -> dict[str, list[Node]]:
    """Nodes of the trivial names, by the core type of their core"""
    from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_core_specs
    from LipidCalculator.structures.isoprenoid.cores import ISOPRENOID_SPEC_RE
    from LipidCalculator.nomenclature.conventions import lipidcalculator, trivial

    spec_of = {abbreviation: spec for entries in presets.values() for abbreviation, spec in entries}
    spec_of.update(archlips_core_specs())
    out: dict[str, list[Node]] = defaultdict(list)
    for name, (convention, other) in trivial.TRIVIAL_NAMES.items():
        lipid = trivial.parse(name)
        spec = spec_of.get(lipid.core, lipid.core)
        core_type = m[1] if (m := ISOPRENOID_SPEC_RE.fullmatch(spec)) else lipid.core
        example = _example(lipid.heads, lipid.core, lipid.chains, core_chains=lipid.core_chains,
                           core_hydroxy=lipid.core_hydroxy)
        out[core_type].append(Node(name, 'core', names={'trivial': name, CONVENTION_LABELS[convention]: other,
                                                        'LipidCalculator': lipidcalculator.format(lipid)},
                                   spec=spec if ISOPRENOID_SPEC_RE.fullmatch(spec) else None, example=example))
    return out


def _piece_smiles(abbreviation: str) -> str:
    from LipidCalculator.structures.pieces import piece_smiles
    return piece_smiles(abbreviation)


# ---------------------------------------------------------------------------------------------------------------------
# other cores and head groups
# ---------------------------------------------------------------------------------------------------------------------
def _head_kind(smiles: str) -> str:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if any(a.GetSymbol() == 'P' for a in mol.GetAtoms()):
        return 'phosphate head groups'
    if any(any(mol.GetAtomWithIdx(i).GetSymbol() == 'O' for i in ring) for ring in mol.GetRingInfo().AtomRings()):
        return 'glycosyl head groups'
    return 'other head groups'


def _heads() -> Node:
    from LipidCalculator.structures.pieces import HEAD_GROUPS, pieces_in_groups
    from LipidCalculator.nomenclature import vocabulary
    from LipidCalculator.structures.equivalence import head_aliases

    archlips_names = vocabulary.archlips_head_names()
    classes: dict[str, list[str]] = defaultdict(list)
    for entry in vocabulary.CLASSES:
        for head in entry.heads:
            classes[head].append(entry.lipidmaps[0])
    groups: dict[str, Node] = {}
    for head, smiles in pieces_in_groups(HEAD_GROUPS).items():
        names = {'pieces': head, 'ArchLips': archlips_names.get(head, head)}
        if classes.get(head):
            names['LIPID MAPS classes'] = ', '.join(classes[head])
        info = f'same structure as {head_aliases()[head]}, which is used' if head in head_aliases() else ''
        kind = _head_kind(smiles)
        groups.setdefault(kind, Node(kind, 'group')).add(
            Node(head, 'head group', names=names, smiles=smiles, info=info))
    return Node('head groups', 'group', info='head groups and functional groups (pieces.json), bonded to the free O '
                                             'of a core').add(*groups.values())


def _other_cores(covered: set[str]) -> Node:
    from LipidCalculator.structures.pieces import PIECES_BY_GROUP
    from LipidCalculator.nomenclature import vocabulary

    group = Node('other cores', 'group')
    skeleton = vocabulary.skeleton_classes()
    with_chains = Node('chains on a fixed skeleton', 'group', info='LIPID MAPS/ MS-DIAL classes with one or two '
                                                                   'chains on a core')
    for cls, core in skeleton.items():
        with_chains.add(Node(cls, 'class', names={'LIPID MAPS': cls, 'pieces': core}, smiles=_piece_smiles(core),
                             example=_example((), core)))
        covered.add(core)
    group.add(with_chains)
    dimers = Node('dimeric archaeols', 'group', info='cardiolipin analogues, chains changed with core_chains')
    quinones = Node('quinones', 'group', info='side chain in isoprene units, e.g. MK(7:7)')
    from LipidCalculator.structures.pieces import ISOPRENOID_TEMPLATES
    for entry in vocabulary.CORES:
        target = quinones if entry.kind == 'quinone' else dimers
        template = ISOPRENOID_TEMPLATES.get(entry.core)
        names = {'ArchLips': entry.archlips[0], 'pieces': entry.core}
        info = ''
        if template is not None:
            names['default chains' + (' (isoprene units)' if template.in_units else '')] = template.isoprenoid_chains
            info = f'template {template.template}, the chains [*:k] are built from isoprene units'
        target.add(Node(entry.archlips[0], 'core', names=names, smiles=_piece_smiles(entry.core), info=info,
                        example=_example((), entry.core)))
        covered.add(entry.core)
    group.add(dimers, quinones)
    sterols, rest = Node('sterols', 'group'), Node('more cores', 'group')
    carotenoids = Node('carotenoids', 'group')
    for group_name in ('core lipids', 'quinones', 'carotenoids'):
        for entry in PIECES_BY_GROUP[group_name]:
            core = entry['abbreviation']
            if core in covered:
                continue
            target = carotenoids if group_name == 'carotenoids' else \
                sterols if core.startswith(('SE ', 'ST ', 'CE')) else rest
            target.add(Node(core, 'core', names=_core_names(core), smiles=entry['SMILES'],
                            info=entry.get('name', '') if entry.get('name') != core else ''))
            covered.add(core)
    return group.add(sterols, carotenoids, rest)


def _variant_smiles(smiles: str) -> str:
    """SMILES of a structural variant for the drawing: chain sites as Cs, the fields of other sites left out"""
    from collections import defaultdict
    return smiles.replace('{}', '[Cs]').format_map(defaultdict(str))


def _core_family(name: str) -> tuple[Node, set[str]]:
    """Node of a core family (variants of a structural backbone): its sites with their variants and the cores of
    pieces.json; the covered cores"""
    from LipidCalculator.structures.backbones import BACKBONES
    from LipidCalculator.structures.pieces import CORE_FAMILY_LABELS, family_cores, piece_smiles, CORE_VARIANTS

    backbone = BACKBONES[name]
    listed = family_cores(name, listed_only=True)
    n_all = len(family_cores(name))
    node = Node(name, 'family', info=f'{CORE_FAMILY_LABELS[name]}; {n_all} allowed combinations of the variants of '
                                     f'its sites, {len(listed)} of them in pieces.json, the others are named '
                                     f'systematically')
    sites = Node('sites', 'group', info='one assembly step per site, in this order')
    for site_name, site in backbone.sites.items():
        site_node = Node(site_name, 'site', info=f'{len(site.variants)} variants')
        for variant_name, variant in site.variants.items():
            label = getattr(variant, 'label', '')
            site_node.add(Node(variant_name, 'variant', names={'description': label} if label else {},
                               smiles=_variant_smiles(variant.smiles)))
        sites.add(site_node)
    cores = Node('cores', 'group', info='variants in pieces.json')
    for core in listed:
        cores.add(Node(core, 'core', names=_core_names(core), smiles=piece_smiles(core),
                       info=', '.join(f'{site}: {v}' for site, v in CORE_VARIANTS[core].sites)))
    return node.add(sites, cores), set(listed)


def building_block_tree() -> Node:
    from LipidCalculator.structures.pieces import backbone_cores, PIECES_BY_GROUP
    from LipidCalculator.structures.backbones import CHAIN_BACKBONES
    from LipidCalculator.structures.pieces import CORE_FAMILIES

    root = Node('building blocks', 'root', info='LipidCalculator builds lipids from a core, head groups and chains; '
                                                'each node lists its names in the naming conventions')
    root.add(*(_backbone(name) for name in CHAIN_BACKBONES))
    isoprenoid = _isoprenoid()
    root.add(isoprenoid)
    covered = {core for name in CHAIN_BACKBONES for core in backbone_cores(name)}
    for family in CORE_FAMILIES:
        node, members = _core_family(family)
        root.add(node)
        covered |= members
    covered |= {e['abbreviation'] for e in PIECES_BY_GROUP['core lipids'] if 'block' in e} | {'AR'}
    root.add(_other_cores(covered))
    root.add(_heads())
    return root


def search_index(root: Node) -> dict[str, list[str]]:
    """Lower case texts (label, names, spec) -> labels, to check that every name is in the tree"""
    out: dict[str, list[str]] = defaultdict(list)
    for node in root.walk():
        for text in (node.label, node.spec, *node.names.values()):
            if text:
                # lists of names are separated by ', ' (names themselves may contain commas, e.g. 2,6-dimethyl...)
                for part in {text, *text.split(', ')}:
                    out[part.lower()].append(node.label)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# assembly tree
# ---------------------------------------------------------------------------------------------------------------------
# steps whose values are summarized by a rule instead of being listed
_RULE_KINDS: set[str] = {'sum', 'chain'}
# node kind of the options of a step
_NODE_KINDS: dict[str, str] = {'core': 'core', 'variant': 'preset', 'head': 'head', 'presets': 'preset',
                               'modifications': 'modification', 'sum': 'chains', 'chain': 'chains'}


def _value_text(value) -> str:
    from LipidCalculator.structures.assembly import END
    if value is END:
        return 'none'
    if isinstance(value, tuple) and len(value) == 3 and all(isinstance(v, int) for v in value):
        parts = [f'{n} {name}' for n, name in zip(value, ('DB', 'OH', 'Me')) if n]
        return ', '.join(parts) or 'unmodified'
    if isinstance(value, tuple):
        return '_'.join(value)
    return str(value)


def _values_label(values: list[str]) -> str:
    if len(values) <= 3:
        return ', '.join(values)
    return f'{", ".join(values[:3])}, … ({len(values)})'


class _AssemblyTreeBuilder:
    """Expands the rules from each core; values of a step with the same subtree are merged into one node. The nodes
    keep the signature of their subtree (_sig) and an assembly of their first value (_assembly) while building."""

    def __init__(self, rules):
        self.rules = rules
        self.examples: dict = {}

    def example(self, a) -> dict | None:
        """Names and structure of the first lipid below the assembly"""
        lipid = next(self.rules.walk(a), (None, None))[1]
        if lipid is None:
            return None
        if lipid not in self.examples:
            self.examples[lipid] = _lipid_example(lipid)
        return self.examples[lipid]

    def expand(self, a) -> tuple[list[Node], int]:
        """Child nodes of the assembly and the number of lipids below it"""
        options = self.rules.options(a)
        if options is None:
            return [], int(self.rules.allowed(a))
        if options.kind in _RULE_KINDS:
            return self._rule_node(a, options)
        return self.group(a, options, list(options))

    def _rule_node(self, a, options) -> tuple[list[Node], int]:
        """One node for all values of the step (chains), with the following steps of its first value"""
        values = list(options)
        if not values:
            return [], 0
        n = sum(self.rules.count(self.rules.add(a, options, v)) for v in values)
        if not n:
            return [], 0
        children, _ = self.expand(self.rules.add(a, options, values[0]))
        label = f'{len(values)} sum compositions' if options.kind == 'sum' else             f'{len(values)} chains ({options.rule.split(":")[0]})'
        info = f'{len(values)} values, summarized by the rule'
        if children:
            info += f'; the following steps are shown for {_value_text(values[0])}'
        kind = _NODE_KINDS[options.kind]
        node = Node(label, kind, site=options.site, rule=options.rule, count=n, children=children, info=info,
                    values=[_value_text(v) for v in values[:3]] + (['…'] if len(values) > 3 else []))
        node._sig = (kind, options.site, options.rule, n, tuple(c._sig for c in children))
        node._assembly = a
        return [node], n

    def group(self, a, options, values) -> tuple[list[Node], int]:
        """One node per group of values with the same subtree"""
        kind = _NODE_KINDS[options.kind]
        groups: dict[tuple, Node] = {}
        total = 0
        for value in values:
            b = self.rules.add(a, options, value)
            children, n = self.expand(b)
            if not n:
                continue  # no lipid below (e.g. not attested)
            total += n
            sig = (kind, options.site, n, tuple(c._sig for c in children))
            if sig in groups:
                groups[sig].values.append(_value_text(value))
                groups[sig].count += n
                continue
            node = Node('', kind, site=options.site, rule=options.rule, values=[_value_text(value)], count=n,
                        children=children)
            node._sig, node._assembly = sig, b
            groups[sig] = node
        for node in groups.values():
            node.label = _values_label(node.values)
            node._sig += (tuple(node.values),)
        return list(groups.values()), total

    def finish(self, node: Node) -> None:
        """Examples of the nodes (first lipid below them)"""
        if hasattr(node, '_assembly'):
            node.example = self.example(node._assembly)
        for child in node.children:
            self.finish(child)


def _family_rule(family) -> str:
    heads = '; '.join(f'head {i}: {h["allowed"] if isinstance(h["allowed"], str) else ", ".join(h["allowed"])}'
                      for i, h in enumerate(family.heads, 1)) or 'no head groups'
    chains = f'chains: {family.chains["mode"]}'
    if family.chains.get('rules'):
        chains += ' (' + ', '.join(f'{site} sites: {rule}' for site, rule in family.chains['rules'].items()) + ')'
    if family.chains.get('order'):
        chains += f', {family.chains["order"]}'
    out = f'{heads}. {chains}.'
    if family.modifications:
        out += ' Modifications: ' + ', '.join(f'{k.replace("_", " ")} {v}' for k, v in
                                              family.modifications.items()) + '.'
    return out


def assembly_tree(rules=None) -> Node:
    """Families of the rules -> cores -> head group sites -> chains -> modifications, see the module docstring"""
    from LipidCalculator.structures.assembly import Assembly, AssemblyRules, core_infos
    rules = rules or AssemblyRules.load()
    builder = _AssemblyTreeBuilder(rules)
    root = Node('assembly', 'root', info=rules.data.get('description', ''))
    start = Assembly()
    core_options = rules.options(start)
    for family, data in zip(rules.families, rules.data['families']):
        children, n = builder.group(start, core_options, [c for c in core_infos() if rules.family(c) is family])
        root.add(Node(family.name, 'family', info=data.get('help', ''), rule=_family_rule(family), site='family',
                      count=n, children=children))
    root.count = sum(c.count for c in root.children)
    builder.finish(root)
    return root
