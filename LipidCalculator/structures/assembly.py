"""
Which pieces can be combined into a lipid, as a tree of partial assemblies and rules for the next piece.

CONVENTIONS
===========
- a lipid is assembled in a fixed order, so every lipid has exactly one path from the root:
    1. a core: a piece of pieces.json (DAG, CER, MK, ...) or the type of an isoprenoid core (GDGT, AR, BPD, ...; the
       presets of pieces.json like GDGT0 are its ring patterns, see 3.) or a core family (steroid, carotenoid: the
       variants of a structural backbone), followed by one step per site of the backbone (steroid nucleus, side chain,
       3-O; carotenoid halves) that ends in the core (listed in pieces.json or generated)
    2. its head group sites one by one (in the order of the core, e.g. glycerol 1 before glycerol 2 of GDGTs), END
       leaves the remaining sites free
    3. its chain sites: the sites of the core, then those of the head groups, in one of the modes
         sum      one step fills all chain sites with a sum composition (PC 34:1, Cer 18:1;O2/16:0)
         sites    one step per site (PC 16:0/18:1, AR(20:0_25:1))
         presets  one step picks a combination of chains of pieces.json (ring patterns of tetraethers, GDGT0-8)
         default  the chains of the piece as they are (no step)
    4. modifications of the whole core (double bonds, hydroxyl and methyl groups of isoprenoid cores, placed by
       isoprenoid.cores.add_core_modifications), if the family of the core has them
- nodes are partial assemblies (Assembly), edges are the pieces added; Rules.options(assembly) gives what may be
  added next. Cores and head groups are explicit lists, chains are summarized by a rule (ChainRule: lengths, double
  bonds, ...), so a branch with thousands of chains is one Options object that can be counted, tested for membership
  and expanded when needed
- the rules are data (assembly_rules.json): each core belongs to the first family whose 'match' fits, the family
  gives the allowed head groups per site, the chain mode and rules per chain site kind and the modifications
- the order of interchangeable pieces is fixed by the rules (non-decreasing chains of archaeols, ordered head groups
  of symmetric tetraethers), so no lipid is reached twice
- Rules.walk() enumerates all lipids (the atlas), Rules.count() counts them, Rules.contains(lipid) checks a lipid
  against the rules without enumerating; tree.assembly_tree() summarizes the tree for the explorer

    rules = Rules.load()
    rules.contains(Lipid.parse('PC 34:1'))          # True
    for category, lipid in rules.walk(): ...
"""
import itertools
import json
import os
import re
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from typing import Callable, Iterable, Iterator

from LipidCalculator.structures.backbones import BACKBONES, CHAIN_BACKBONES
from LipidCalculator.structures.chains import Chain, max_double_bonds
from LipidCalculator.structures.isoprenoid.cores import ISOPRENOID_SPEC_RE, CORE_TYPES, \
    format_isoprenoid_spec, format_isoprenoid_chains, parse_isoprenoid_spec, parse_isoprenoid_chains
from LipidCalculator.structures.pieces import ISOPRENOID_SPECS, CORE_GROUPS, CORE_VARIANTS, HEAD_GROUPS, \
    PIECES_BY_GROUP, ISOPRENOID_TEMPLATES, CORE_FAMILIES, GENERATED_CORES, core_family, core_with_sites, \
    pieces_in_groups, piece_smiles
from LipidCalculator.structures.placeholders import chain_placeholders, n_head_attachments

RULES_FILE: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'assembly_rules.json')
# value of a head group step that leaves the remaining head group sites free
END: None = None
_TEMPLATE_SITE = re.compile(r'\[\*:\d+]')


# ---------------------------------------------------------------------------------------------------------------------
# pieces: cores with their head group and chain sites
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ChainSite:
    name: str  # e.g. 'sn1', 'base', 'chain 1', 'side chain', 'Acyl chain 1'
    kind: str  # key of the chain rules of a family: 'fatty', 'sphingoid base', 'single', 'bridge', 'side chain'
    implicit: tuple[int, int] = (0, 0)  # carbons and double bonds of the chain contained in the piece


@dataclass(frozen=True)
class CoreInfo:
    name: str  # piece of pieces.json or isoprenoid core type
    group: str  # group of pieces.json
    kind: str  # 'piece', 'isoprenoid' (core type with presets) or 'template' (piece with isoprenoid chains)
    n_head_sites: int
    chain_sites: tuple[ChainSite, ...]
    presets: tuple[str, ...] = ()  # isoprenoid: pieces of pieces.json of the core type (ring patterns)
    family: str | None = None  # core family (pieces.CORE_FAMILIES) of the core

    @property
    def single_chains(self) -> bool:
        """Isoprenoid core with single chains only (archaeol): the chains are given as core_chains of a preset"""
        return self.kind == 'isoprenoid' and all(layout.kind == 'single' for layout in CORE_TYPES[self.name].chains)


def _piece_sites(name: str, smiles: str) -> tuple[ChainSite, ...]:
    targets = chain_placeholders(smiles)
    if name in CORE_VARIANTS and CORE_VARIANTS[name].backbone in CHAIN_BACKBONES:
        sites = CORE_VARIANTS[name].chain_site_names()
        return tuple(ChainSite(site, 'sphingoid base' if site == 'base' else 'fatty', t)
                     for site, t in zip(sites, targets))
    return tuple(ChainSite(f'chain {i}' if len(targets) > 1 else 'chain', 'fatty', t)
                 for i, t in enumerate(targets, 1))


@lru_cache(maxsize=None)
def core_infos() -> dict[str, CoreInfo]:
    """The cores in the order of pieces.json (the generated cores of the core families after the listed ones of their
    group), presets of isoprenoid cores are grouped by their core type"""
    from LipidCalculator.structures.equivalence import core_equivalent
    out: dict[str, CoreInfo] = {}
    presets: dict[str, list[str]] = {}
    for group in CORE_GROUPS:
        generated = [dict(abbreviation=name, SMILES=piece_smiles(name)) for name, variant in GENERATED_CORES.items()
                     if CORE_FAMILIES[variant.backbone] == group]
        for entry in PIECES_BY_GROUP[group] + generated:
            name, smiles = entry['abbreviation'], entry['SMILES']
            if core_equivalent(name):  # a head group on another core (e.g. DGTS = TMHS DAG)
                continue
            if name in ISOPRENOID_SPECS:
                core_type = ISOPRENOID_SPEC_RE.fullmatch(ISOPRENOID_SPECS[name])[1]
                if core_type not in presets:
                    presets[core_type] = []
                    layouts = CORE_TYPES[core_type].chains
                    out[core_type] = CoreInfo(core_type, group, 'isoprenoid', n_head_attachments(smiles), tuple(
                        ChainSite(f'chain {i}', layout.kind) for i, layout in enumerate(layouts, 1)))
                presets[core_type].append(name)
            elif name in ISOPRENOID_TEMPLATES:
                template = ISOPRENOID_TEMPLATES[name]
                n = len(_TEMPLATE_SITE.findall(template.template))
                kind = 'side chain' if template.in_units else 'single'
                out[name] = CoreInfo(name, group, 'template', n_head_attachments(smiles), tuple(
                    ChainSite(kind if n == 1 else f'chain {i}', kind) for i in range(1, n + 1)))
            else:
                out[name] = CoreInfo(name, group, 'piece', n_head_attachments(smiles), _piece_sites(name, smiles),
                                     family=core_family(name))
    for core_type, names in presets.items():
        out[core_type] = replace(out[core_type], presets=tuple(names))
    return out


@lru_cache(maxsize=None)
def _head_smiles() -> dict[str, str]:
    return pieces_in_groups(HEAD_GROUPS)


@lru_cache(maxsize=None)
def head_chain_sites(head: str) -> tuple[ChainSite, ...]:
    targets = chain_placeholders(_head_smiles()[head])
    return tuple(ChainSite(f'{head} chain' + (f' {i}' if len(targets) > 1 else ''), 'fatty', t)
                 for i, t in enumerate(targets, 1))


@lru_cache(maxsize=None)
def _listed_heads(heads: tuple[str, ...]) -> tuple[str, ...]:
    """Head groups of a list in the rules: aliases replaced, without duplicates and head groups with chains"""
    from LipidCalculator.structures.equivalence import head_aliases
    heads = [head_aliases().get(h, h) for h in heads if h in _head_smiles()]
    return tuple(h for h in dict.fromkeys(heads) if not head_chain_sites(h))


@lru_cache(maxsize=None)
def core_supports(core: str, double_bonds: int = 0, hydroxy: int = 0, methyls: int = 0,
                  core_chains: str | None = None) -> bool:
    """Whether the modifications can be applied to the core (e.g. not hydroxyl groups on unsaturated chains)"""
    from LipidCalculator.structures.lipid import Lipid
    try:
        Lipid((), core, core_chains=core_chains, core_double_bonds=double_bonds, core_hydroxy=hydroxy,
              core_methyls=methyls).mol()
        return True
    except Exception:
        return False


@lru_cache(maxsize=None)
def is_symmetric(core: str) -> bool:
    """Whether swapping two (different) head groups gives the same molecule"""
    from rdkit import Chem
    from LipidCalculator.structures.lipid import Lipid
    try:
        return Chem.MolToInchiKey(Lipid(('PG', '1G'), core).mol()) == \
            Chem.MolToInchiKey(Lipid(('1G', 'PG'), core).mol())
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------------
# chain rules
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ChainRule:
    """
    The chains allowed at a site, without listing them:
    - notation: 'fatty' (C16:0, carbons), 'isoprenoid' (20:0, carbons in steps of 5) or 'isoprene units' (7:7)
    - carbons: smallest and largest length (in the unit of the notation), including the carbons in the piece
    - max_double_bonds: per chain (None: only double_bond_limit)
    - double_bond_limit: 'methylene-interrupted' ((carbons - 4) / 3), 'isoprene units' (one per unit) or 'piece'
      (exactly the double bonds contained in the piece, e.g. sphingosine)
    - hydroxy: numbers of hydroxyl groups without position
    """
    name: str
    notation: str
    carbons: tuple[int, int]
    max_double_bonds: int | None = None
    double_bond_limit: str = 'methylene-interrupted'
    hydroxy: tuple[int, ...] = (0,)

    @classmethod
    def from_json(cls, name: str, data: dict) -> 'ChainRule':
        return cls(name, data['notation'], tuple(data['carbons']), data.get('max_double_bonds'),
                   data.get('double_bond_limit', 'methylene-interrupted'), tuple(data.get('hydroxy', (0,))))

    @property
    def hydroxy_values(self) -> tuple[int, ...]:
        """Hydroxyl groups of the chains (only fatty chains take them)"""
        return self.hydroxy if self.notation == 'fatty' else (0,)

    @property
    def lengths(self) -> range:
        step = 5 if self.notation == 'isoprenoid' else 1
        return range(self.carbons[0], self.carbons[1] + 1, step)

    def double_bonds(self, length: int, implicit: tuple[int, int] = (0, 0)) -> range:
        if self.double_bond_limit == 'piece':
            return range(implicit[1], implicit[1] + 1)
        if self.double_bond_limit == 'isoprene units':
            high = length // 5 if self.notation == 'isoprenoid' else length
        else:
            high = max_double_bonds(length)
        if self.max_double_bonds is not None:
            high = min(high, self.max_double_bonds)
        return range(implicit[1], high + 1)

    def format(self, length: int, double_bonds: int, hydroxy: int = 0) -> str:
        if self.notation == 'fatty':
            return str(Chain(length, double_bonds, hydroxy=hydroxy))
        return f'{length}:{double_bonds}'

    def chains(self, implicit: tuple[int, int] = (0, 0)) -> Iterator[str]:
        for length in self.lengths:
            if length < implicit[0]:
                continue
            for db in self.double_bonds(length, implicit):
                for oh in self.hydroxy_values:
                    yield self.format(length, db, oh)

    def key(self, chain: str) -> tuple[int, int, int] | None:
        """(length, double bonds, hydroxyl groups) of a chain in the notation of the rule, None if it has other
        modifications"""
        if not isinstance(chain, str):
            return None  # e.g. the modifications of a path with fewer chains than sites
        try:
            if self.notation == 'fatty':
                c = Chain.parse(chain if chain.startswith('C') else 'C' + chain)
                return None if c.hydroxy_positions else (c.carbons, c.double_bonds, c.hydroxy)
            units = self.notation == 'isoprene units'
            block, = parse_isoprenoid_chains(chain, in_units=units)
        except ValueError:
            return None
        length = block.n_carbons // 5 if units else block.n_carbons
        if format_isoprenoid_chains([block], in_units=units) != f'{length}:{block.n_double_bonds}':
            return None  # rings, hydroxyl groups, positions, ...
        return length, block.n_double_bonds, 0

    def accepts(self, chain: str, implicit: tuple[int, int] = (0, 0)) -> bool:
        if (key := self.key(chain)) is None:
            return False
        length, db, oh = key
        return length in self.lengths and length >= implicit[0] and db in self.double_bonds(length, implicit) \
            and oh in self.hydroxy_values

    def describe(self, implicit: tuple[int, int] = (0, 0)) -> str:
        unit = {'fatty': 'C', 'isoprenoid': 'C', 'isoprene units': 'isoprene units '}[self.notation]
        lengths = ', '.join(map(str, self.lengths)) if self.notation == 'isoprenoid' else \
            f'{self.carbons[0]}-{self.carbons[1]}'
        db = {'methylene-interrupted': 'methylene-interrupted double bonds',
              'isoprene units': 'up to one double bond per isoprene unit',
              'piece': 'the double bonds of the piece'}[self.double_bond_limit]
        if self.max_double_bonds is not None:
            db += f' (at most {self.max_double_bonds})'
        oh = f', hydroxyl groups {"/".join(map(str, self.hydroxy))}' if self.hydroxy != (0,) else ''
        return f'{self.name}: {unit}{lengths}, {db}{oh}'


# ---------------------------------------------------------------------------------------------------------------------
# assemblies and options
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Assembly:
    """A partial lipid: the pieces added so far (a node of the tree)"""
    core: str | None = None
    heads: tuple[str, ...] = ()
    chain_mode: str | None = None  # set when the head groups are complete
    chains: tuple = ()  # values of the chain steps: one per site (sites), one sum (tuple of chains) or one preset
    chains_closed: bool = False
    modifications: tuple[int, int, int] | None = None  # double bonds, hydroxyl groups, methyl groups
    family: str | None = None  # core family chosen at the core step (pieces.CORE_FAMILIES)
    variants: tuple[str, ...] = ()  # variants of the sites of the family chosen so far

    @property
    def heads_closed(self) -> bool:
        return self.chain_mode is not None


@dataclass(frozen=True)
class Options:
    """What may be added at the next site: explicit values (cores, head groups) or a rule (chains). Iterating expands
    the values, `in` tests a value (with the rule, without expanding if possible)."""
    site: str
    kind: str  # 'core', 'variant', 'head', 'sum', 'presets', 'chain', 'modifications'
    rule: str  # the rule in words (shown for the summarized branches)
    values: Callable[[], Iterable] = field(repr=False, compare=False)
    test: Callable[[object], bool] | None = field(default=None, repr=False, compare=False)
    # value of a text typed by the user (raises ValueError), for steps that allow values beyond those listed
    parse: Callable[[str], object] | None = field(default=None, repr=False, compare=False)

    def __iter__(self) -> Iterator:
        return iter(self.values())

    def __contains__(self, value) -> bool:
        return self.test(value) if self.test is not None else value in list(self.values())

    def count(self) -> int:
        return sum(1 for _ in self.values())


@dataclass(frozen=True)
class Family:
    name: str
    match: dict
    category: str | None
    heads: tuple[dict, ...]
    chains: dict
    modifications: dict | None

    def matches(self, info: CoreInfo) -> bool:
        m = self.match
        if 'core_types' in m and not (info.kind == 'isoprenoid' and info.name in m['core_types']):
            return False
        if 'groups' in m and info.group not in m['groups']:
            return False
        if m.get('chain_sites') and not any(s.kind in ('fatty', 'sphingoid base') for s in info.chain_sites):
            return False
        return True


# ---------------------------------------------------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------------------------------------------------
class AssemblyRules:
    """The rules of assembly_rules.json: which pieces may be added to an assembly next"""

    def __init__(self, data: dict, chain_mode: str | None = None):
        """chain_mode: 'sum' or 'sites' instead of the mode of the families (where they have chain rules)"""
        self.data = data
        self.chain_mode = chain_mode
        self._variants: dict[str | None, 'AssemblyRules'] = {chain_mode: self}
        self.chain_rules = {name: ChainRule.from_json(name, d) for name, d in data['chain_rules'].items()}
        self.families = [Family(f['name'], f['match'], f.get('category'), tuple(f['heads']), f['chains'],
                                f.get('modifications')) for f in data['families']]

    @classmethod
    def load(cls, path: str = RULES_FILE, chain_mode: str | None = None) -> 'AssemblyRules':
        with open(path, encoding='utf-8') as f:
            return cls(json.load(f), chain_mode)

    def with_chain_mode(self, chain_mode: str | None) -> 'AssemblyRules':
        if chain_mode not in self._variants:
            self._variants[chain_mode] = AssemblyRules(self.data, chain_mode)
        return self._variants[chain_mode]

    # --- pieces -------------------------------------------------------------------------------------------------------
    @cached_property
    def heads(self) -> list[str]:
        from LipidCalculator.structures.equivalence import head_aliases
        heads = self.data.get('heads') or list(_head_smiles())
        return [h for h in heads if h not in head_aliases()]

    @cached_property
    def _family_of(self) -> dict[str, Family]:
        return {name: next(f for f in self.families if f.matches(info)) for name, info in core_infos().items()}

    def family(self, core: str) -> Family:
        return self._family_of[core]

    def category(self, core: str) -> str:
        return self.family(core).category or core_infos()[core].group

    def _allowed_heads(self, core: str, k: int) -> tuple[str, ...]:
        """Head groups allowed at head group site k of the core"""
        allowed = self.family(core).heads[k]['allowed']
        if allowed == 'all':
            return tuple(self.heads)
        if allowed == 'without chains':
            return tuple(h for h in self.heads if not head_chain_sites(h))
        return _listed_heads(tuple(allowed))

    def n_head_sites(self, core: str) -> int:
        return min(len(self.family(core).heads), core_infos()[core].n_head_sites)

    # --- core families ------------------------------------------------------------------------------------------------
    def _core_candidates(self) -> list[str]:
        """Cores of the tree (core families: only the listed variants if the rules say so)"""
        listed_only = {name for name, d in self.data.get('core_families', {}).items() if d.get('variants') == 'listed'}
        return [c for c in core_infos() if not (c in GENERATED_CORES and core_family(c) in listed_only)]

    @cached_property
    def _family_members(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for core in self._core_candidates():
            if (family := core_infos()[core].family) is not None:
                out.setdefault(family, []).append(core)
        return out

    def _core_values(self) -> list[str]:
        """Values of the core step: the cores, the members of a family as the family (at its first member)"""
        out = []
        for core in self._core_candidates():
            family = core_infos()[core].family
            value = core if family is None else family
            if value not in out:
                out.append(value)
        return out

    def _core_rule(self, n: int) -> str:
        return f'cores of pieces.json, isoprenoid cores by core type, core families by their sites ({n})'

    def _variant_options(self, a: Assembly) -> Options:
        """The variants of the next site of the family that lead to a member of the tree"""
        sites = BACKBONES[a.family].sites
        site = list(sites)[len(a.variants)]
        k = len(a.variants)
        found = set()
        for core in self._family_members.get(a.family, []):
            chosen = [v for _, v in CORE_VARIANTS[core].sites]
            if tuple(chosen[:k]) == a.variants:
                found.add(chosen[k])
        values = [v for v in sites[site].variants if v in found]
        return Options(site, 'variant', f'{site} of the {a.family} ({len(values)})', lambda: values)

    def _start_core(self, core: str, family: str | None = None, variants: tuple[str, ...] = ()) -> Assembly:
        a = Assembly(core=core, family=family, variants=variants)
        if self.n_head_sites(core) == 0:
            a = self._close_heads(a)
        return a

    def chain_sites(self, a: Assembly) -> tuple[ChainSite, ...]:
        """Chain sites of the core, then of the head groups"""
        return core_infos()[a.core].chain_sites + tuple(s for h in a.heads for s in head_chain_sites(h))

    def _chain_mode(self, core: str) -> str:
        family = self.family(core)
        mode = family.chains['mode']
        if self.chain_mode in ('sum', 'sites') and mode in ('sum', 'sites') and family.chains.get('rules'):
            return self.chain_mode
        return mode

    def _site_rule(self, a: Assembly, site: ChainSite) -> ChainRule:
        name = self.family(a.core).chains.get('rules', {}).get(site.kind)
        if name is None:
            raise KeyError(f'no chain rule for {site.kind} sites in the family {self.family(a.core).name}')
        return self.chain_rules[name]

    # --- the tree -----------------------------------------------------------------------------------------------------
    def add(self, a: Assembly, options: Options, value) -> Assembly:
        """The assembly with value added at the site of options (closing the phases that are complete)"""
        if options.kind == 'core':
            if value in CORE_FAMILIES:
                return Assembly(family=value)
            return self._start_core(value)
        if options.kind == 'variant':
            variants = a.variants + (value,)
            sites = BACKBONES[a.family].sites
            if len(variants) < len(sites):
                return replace(a, variants=variants)
            return self._start_core(core_with_sites(a.family, **dict(zip(sites, variants))), a.family, variants)
        if options.kind == 'head':
            if value is END:
                return self._close_heads(a)
            a = replace(a, heads=a.heads + (value,))
            return self._close_heads(a) if len(a.heads) == self.n_head_sites(a.core) else a
        if options.kind in ('sum', 'presets', 'chain'):
            a = replace(a, chains=a.chains + (value,))
            if options.kind != 'chain' or len(a.chains) == len(self.chain_sites(a)):
                a = self._close_chains(a)
            return a
        if options.kind == 'modifications':
            return replace(a, modifications=value)
        raise ValueError(options.kind)

    def _close_heads(self, a: Assembly) -> Assembly:
        a = replace(a, chain_mode=self._chain_mode(a.core))
        if a.chain_mode == 'default' or not self.chain_sites(a):
            a = self._close_chains(a)
        return a

    def _close_chains(self, a: Assembly) -> Assembly:
        # without modifications in the family the assembly is complete
        return replace(a, chains_closed=True,
                       modifications=None if self.family(a.core).modifications else (0, 0, 0))

    def complete(self, a: Assembly) -> bool:
        return a.modifications is not None

    def allowed(self, a: Assembly) -> bool:
        """Whether a complete assembly is a lipid of the tree (always for the rules, see attestation.AttestedRules)"""
        return True

    def options(self, a: Assembly) -> Options | None:
        """What may be added next, None if the assembly is complete"""
        if a.core is None:
            if a.family is not None:
                return self._variant_options(a)
            values = self._core_values()
            return Options('core', 'core', self._core_rule(len(values)), lambda: values)
        if not a.heads_closed:
            k = len(a.heads)
            allowed = self._allowed_heads(a.core, k)
            rule = self.family(a.core).heads[k]['allowed']
            rule = f'head groups: {rule}' if isinstance(rule, str) else f'head groups: {", ".join(allowed)}'
            return Options(f'head {k + 1}', 'head', rule + ' (or END: no more head groups)',
                           lambda: [END, *allowed])
        if not a.chains_closed:
            return self._chain_options(a)
        if a.modifications is None:
            return self._modification_options(a)
        return None

    def _chain_options(self, a: Assembly) -> Options:
        sites = self.chain_sites(a)
        family = self.family(a.core)
        if a.chain_mode == 'sum':
            rule = self.chain_rules[family.chains['rules']['fatty']]
            return Options('chains', 'sum', f'sum composition of {len(sites)} chain(s), each {rule.describe()}',
                           lambda: _fatty_sums(a.core, sites, rule))
        if a.chain_mode == 'presets':
            presets = self._presets(a)
            return Options('chains', 'presets', f'chains of {", ".join(presets)}', lambda: presets)
        if a.chain_mode == 'sites':
            site = sites[len(a.chains)]
            rule = self._site_rule(a, site)
            previous = self._previous_chain(a, rule)

            def values():
                chains = rule.chains(site.implicit)
                return [c for c in chains if previous is None or rule.key(c) >= previous]

            def test(v) -> bool:
                return rule.accepts(v, site.implicit) and (previous is None or rule.key(v) >= previous)

            order = ' (not shorter/ less unsaturated than the previous chain)' if previous is not None else ''
            return Options(site.name, 'chain', rule.describe(site.implicit) + order, values, test)
        raise ValueError(f'unknown chain mode {a.chain_mode}')

    def _previous_chain(self, a: Assembly, rule: ChainRule) -> tuple | None:
        if self.family(a.core).chains.get('order') != 'non-decreasing' or not a.chains:
            return None
        return rule.key(a.chains[-1])

    def _presets(self, a: Assembly) -> list[str]:
        presets = list(core_infos()[a.core].presets)
        if len(a.heads) == 2 and self.family(a.core).heads[1].get('symmetric_cores') == 'ordered':
            second = self._allowed_heads(a.core, 1)
            h1, h2 = a.heads
            if h1 in second and second.index(h1) > second.index(h2):
                presets = [p for p in presets if not is_symmetric(p)]
        return presets

    def _modification_options(self, a: Assembly) -> Options:
        m = self.family(a.core).modifications
        kinds = (m.get('double_bonds', [0]), m.get('hydroxy', [0]), m.get('methyls', [0]))
        core, core_chains = self._lipid_core(a)
        allowed_heads = len(a.heads) <= m.get('max_heads', len(a.heads))

        def test(v) -> bool:
            v = tuple(v)
            if v == (0, 0, 0):
                return True
            return allowed_heads and all(n in k for n, k in zip(v, kinds)) and \
                core_supports(core, *v, core_chains=core_chains)

        values = lambda: [v for v in itertools.product(*kinds) if test(v)]
        rule = ', '.join(f'{name} {"/".join(map(str, k))}' for name, k in
                         zip(('double bonds', 'hydroxyl groups', 'methyl groups'), kinds) if k != [0])
        if 'max_heads' in m:
            rule += f' (with at most {m["max_heads"]} head group(s))'
        return Options('modifications', 'modifications', f'modifications of the whole core: {rule}', values, test)

    # --- lipids -------------------------------------------------------------------------------------------------------
    def _lipid_core(self, a: Assembly) -> tuple[str, str | None]:
        """Core and core_chains of the Lipid"""
        info = core_infos()[a.core]
        if info.kind == 'isoprenoid':
            if a.chain_mode == 'presets':
                return a.chains[0], None
            if info.single_chains and info.presets:
                return info.presets[0], '_'.join(a.chains)
            return format_isoprenoid_spec(a.core, parse_isoprenoid_chains('_'.join(a.chains))), None
        if info.kind == 'template' and a.chain_mode == 'sites':
            return a.core, '_'.join(a.chains)
        return a.core, None

    def lipid(self, a: Assembly):
        from LipidCalculator.structures.lipid import Lipid
        core, core_chains = self._lipid_core(a)
        chains = ()
        if core_infos()[a.core].kind == 'piece' and a.chain_mode != 'default':
            chains = a.chains[0] if a.chain_mode == 'sum' else a.chains
        db, oh, me = a.modifications or (0, 0, 0)
        return Lipid(a.heads, core, chains, core_chains=core_chains, core_double_bonds=db, core_hydroxy=oh,
                     core_methyls=me)

    def _complete_assemblies(self, a: Assembly = Assembly()) -> Iterator[Assembly]:
        """All complete and allowed assemblies below a"""
        options = self.options(a)
        if options is None:
            if self.allowed(a):
                yield a
            return
        for value in options:
            yield from self._complete_assemblies(self.add(a, options, value))

    def walk(self, a: Assembly = Assembly()) -> Iterator[tuple[str, 'Lipid']]:
        """(category, lipid) of all complete assemblies below a"""
        for complete in self._complete_assemblies(a):
            yield self.category(complete.core), self.lipid(complete)

    def count(self, a: Assembly = Assembly()) -> int:
        """Number of lipids below a (as walk, without building them)"""
        return sum(1 for _ in self._complete_assemblies(a))

    # --- membership ---------------------------------------------------------------------------------------------------
    def steps(self, lipid) -> list[tuple[str, list]]:
        """(chain mode, step values) of the paths that could lead to the lipid: core, head groups, END, chains,
        modifications (see contains)"""
        mods = (lipid.core_double_bonds, lipid.core_hydroxy, lipid.core_methyls)
        heads = [*lipid.heads, END]
        core = lipid.core
        if (iso := isoprenoid_core(core)) is not None:
            spec, core_type, blocks = iso
            if core_type not in core_infos():
                return []
            info = core_infos()[core_type]
            preset = core if core in info.presets else \
                next((p for p in info.presets if ISOPRENOID_SPECS[p] == spec), None)
            paths = []
            if preset is not None and not lipid.core_chains:
                paths.append(('presets', [core_type, *heads, preset, mods]))
            site_chains = lipid.core_chains or format_isoprenoid_chains(blocks)
            paths.append(('sites', [core_type, *heads, *site_chains.split('_'), mods]))
            return paths
        if core in ISOPRENOID_TEMPLATES and lipid.core_chains:
            return [('sites', [core, *heads, *lipid.core_chains.split('_'), mods])]
        start = core_path(core)
        if lipid.chains:
            return [('sum', [*start, *heads, tuple(lipid.chains), mods]),
                    ('sites', [*start, *heads, *lipid.chains, mods])]
        return [('default', [*start, *heads, mods])]

    def contains(self, lipid) -> bool:
        """Whether the rules allow the lipid, with its chains as sum composition or per site"""
        return any(self.with_chain_mode(mode if mode in ('sum', 'sites') else None)._follows(values, mode)
                   for mode, values in self.steps(lipid))

    def _follows(self, values: list, mode: str) -> bool:
        """Whether the step values are allowed one after the other"""
        a, values = Assembly(), list(values)
        while (options := self.options(a)) is not None:
            if options.kind in ('sum', 'presets', 'chain') and a.chain_mode != mode:
                return False
            if options.kind != 'head' and values[:1] == [END]:
                values.pop(0)  # all head group sites taken (or none), no END step
            if not values or (value := values.pop(0)) not in options:
                return False
            a = self.add(a, options, value)
        # steps that the rules skip (no chain steps in the default mode, no modifications) must not add anything
        return all(v is END or v == (0, 0, 0) for v in values)


def core_path(core: str) -> list[str]:
    """Values of the core steps of a core: the core, or for a member of a core family the family and its variants"""
    family = core_family(core)
    if family is None:
        return [core]
    return [family, *(variant for _, variant in CORE_VARIANTS[core].sites)]


def isoprenoid_core(core: str) -> tuple[str, str, list] | None:
    """(spec, core type, chain blocks) of a core built from isoprene units (spec, preset or ArchLips core), None for
    other cores"""
    from LipidCalculator.structures.isoprenoid.resolve import isoprenoid_spec
    spec = isoprenoid_spec(core)
    if spec is None:
        return None
    core_type, blocks, _ = parse_isoprenoid_spec(spec)
    return spec, core_type, blocks


def sphingoid_sites(sites: tuple[ChainSite, ...]) -> bool:
    """Ceramide without chains in head groups: its sum composition is given as sphingoid base and N-acyl chain"""
    return len(sites) == 2 and any(s.kind == 'sphingoid base' for s in sites)


@lru_cache(maxsize=None)
def _fatty_sums(core: str, sites: tuple[ChainSite, ...], rule: ChainRule) -> tuple[tuple[str, ...], ...]:
    """Sum compositions of all chain sites (each chain within the rule), at least the double bonds of the pieces; the
    chains of ceramides are given as sphingoid base and N-acyl chain like LIPID MAPS names (e.g. Cer 18:1;O2/16:0)"""
    from LipidCalculator.structures.core_variants import sum_composition
    n = len(sites)
    sphingoid = sphingoid_sites(sites)
    out = []
    for carbons in range(n * rule.carbons[0], n * rule.carbons[1] + 1):
        high = max_double_bonds(carbons, n)
        if rule.max_double_bonds is not None:
            high = min(n * rule.max_double_bonds, high)
        for double_bonds in range(sum(s.implicit[1] for s in sites), high + 1):
            for hydroxy in rule.hydroxy:
                if value := sum_composition(core, sphingoid, carbons, double_bonds, hydroxy):
                    out.append(value)
    return tuple(out)
