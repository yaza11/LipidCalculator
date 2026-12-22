"""
The assembly tree without the rules of assembly_rules.json: any building blocks that fit together (the IPL builder of
the GUI, for structures the rules or the attestation do not cover).

CONVENTIONS
===========
- same steps as AssemblyRules (core, head group sites, chain sites, modifications), so a lipid assembled here has the
  same path as in the rules (structures/assembly.py)
- cores: all cores of the tree; head groups: all head groups (also those with chains) at every head group site of
  the core, in any order
- chains: any length, double bonds and hydroxyl groups that fit into the chain (fatty chains as sum composition or per
  site, see chain_mode); isoprenoid chains of archaeols and templates (quinones, ...) per site in their notation
  (20:1(OH), 7:7); ring patterns of tetraethers (presets) as pieces.json presets, ArchLips cores or any spec of the
  core type (GDGT(40:0_40:0(2cp)), also written as its chains 40:0_40:0(2cp))
- modifications of isoprenoid cores (double bonds, hydroxyl and methyl groups) up to the number that fits into the
  core (isoprenoid.resolve.max_core_modifications), combinations are tested by building the core
- the listed values are suggestions (those of the rules, all combinations of modifications), Options.parse reads any
  other value; walk() and count() enumerate the suggestions only

    rules = UnconstrainedRules(AssemblyRules.load())
    options = rules.options(Assembly('DAG', ('PC',), 'sum'))
    options.parse('70:3') in options     # True
"""
import itertools
import re
from functools import lru_cache

from LipidCalculator.structures.assembly import END, Assembly, AssemblyRules,ChainRule, ChainSite, Options, \
    _fatty_sums, core_infos, core_supports, sphingoid_sites
from LipidCalculator.structures.chains import Chain
from LipidCalculator.structures.isoprenoid.cores import ISOPRENOID_SPEC_RE, format_isoprenoid_chains, \
    parse_isoprenoid_chains, parse_isoprenoid_spec

MODIFICATION_KINDS: tuple[str, ...] = ('double_bonds', 'hydroxy', 'methyls')
# chain rules of assembly_rules.json that give the suggestions per chain site kind
SUGGESTIONS: dict[str, str] = {'fatty': 'fatty', 'sphingoid base': 'fatty', 'single': 'phytanyl',
                               'side chain': 'quinone side chain'}


# ---------------------------------------------------------------------------------------------------------------------
# chains: typed text -> value, does it fit
# ---------------------------------------------------------------------------------------------------------------------
def parse_fatty_chain(text: str) -> Chain:
    """'16:0', 'C16:0', '18:1;(2OH)', '24:0;O' (building block notation), '18:1;O2' (LIPID MAPS)"""
    text = text.strip()
    try:
        return Chain.parse(text if text.startswith('C') else 'C' + text)
    except ValueError:
        return Chain.from_lipidmaps(text.removeprefix('C'))


def fatty_chain_fits(chain: Chain, implicit: tuple[int, int] = (0, 0)) -> bool:
    """Whether the chain fits into a site whose piece contains implicit (carbons, double bonds): at least one carbon
    atom beyond the piece, room for the double bonds and hydroxyl groups (the builder places them)"""
    length, double_bonds = chain.carbons - implicit[0], chain.double_bonds - implicit[1]
    return chain.carbons >= 1 and length >= 0 and 0 <= double_bonds <= length and \
        chain.n_hydroxy <= max(length, 0) + implicit[0] and all(1 <= p <= chain.carbons for p in chain.hydroxy_positions)


def parse_sum(text: str, core: str, sites: tuple[ChainSite, ...]) -> tuple[str, ...]:
    """The sum composition of the chain sites as the sum step writes it, e.g. '34:1' or '16:0_18:1' -> ('C34:1',),
    '18:1;O2/16:0' or '34:1;O2' of a ceramide -> ('C18:1;2O', 'C16:0') (see core_variants.sum_composition)"""
    from LipidCalculator.structures.core_variants import sphingoid_base, sum_composition
    chains = [parse_fatty_chain(part) for part in re.split(r'[_/]', text.strip()) if part.strip()]
    if not chains:
        raise ValueError('no chains given')
    total = sum(chains[1:], chains[0])
    sphingoid = sphingoid_sites(sites)
    if len(chains) == 1 and not sphingoid:
        return (str(chains[0]),)  # keeps positioned hydroxyl groups of a single chain
    hydroxy = total.n_hydroxy
    if sphingoid:
        # the oxygens of the sphingoid base are part of the core (;O2 of sphingosine), only further hydroxyl groups
        # count: those of the N-acyl chain (18:1;O2/16:0;O) or the sum beyond the base (34:1;O2 -> none, 34:1;O3 -> 1)
        n_base = sphingoid_base(core).n_oxygens
        written = chains[0].n_hydroxy
        if written not in (0, n_base) and (len(chains) > 1 or written < n_base):
            raise ValueError(f'the sphingoid base of {core} has {n_base} oxygen atoms (;O{n_base})')
        hydroxy = sum(c.n_hydroxy for c in chains[1:]) if len(chains) > 1 else max(written - n_base, 0)
    value = sum_composition(core, sphingoid, total.carbons, total.double_bonds, hydroxy)
    if value is None:
        raise ValueError(f'{text} cannot be split into a sphingoid base and an N-acyl chain')
    return value


def sum_fits(value, sites: tuple[ChainSite, ...]) -> bool:
    """Whether a sum composition fits into the chain sites (each site takes at least one carbon atom beyond the piece)"""
    if not isinstance(value, tuple) or not value:
        return False
    try:
        chains = [parse_fatty_chain(c) for c in value]
    except ValueError:
        return False
    total = sum(chains[1:], chains[0])
    carbons = sum(s.implicit[0] for s in sites) + sum(s.implicit[0] < 1 for s in sites)
    implicit = (sum(s.implicit[0] for s in sites), sum(s.implicit[1] for s in sites))
    return total.carbons >= carbons and fatty_chain_fits(total, implicit)


def parse_isoprenoid_chain(text: str, in_units: bool = False) -> str:
    """One isoprenoid chain in the notation of the site, normalized, e.g. '20:1(OH)', '7:7' (in isoprene units)"""
    blocks = parse_isoprenoid_chains(text, in_units=in_units)
    if len(blocks) != 1:
        raise ValueError(f'{text}: one chain per site')
    return format_isoprenoid_chains(blocks, in_units=in_units)


@lru_cache(maxsize=None)
def ring_patterns(core_type: str) -> tuple[str, ...]:
    """Cores of a tetraether type: the presets of pieces.json, then the ArchLips cores and other pieces of the family"""
    from LipidCalculator.structures.isoprenoid.archlips_cores import tetraether_isomers
    presets = list(core_infos()[core_type].presets)
    others = [core for (family, _), cores in tetraether_isomers().items() if family == core_type for core in cores]
    return tuple(dict.fromkeys(presets + others))


def parse_ring_pattern(text: str, core_type: str) -> str:
    """A core of the type: a listed name or a spec, also written as its chains (40:0_40:0(2cp) -> GDGT(...))"""
    text = text.strip()
    for name in ring_patterns(core_type):
        if name.lower() == text.lower():
            return name
    if (match := ISOPRENOID_SPEC_RE.fullmatch(text)) is None:
        text = f'{core_type}({text})'  # the chains of a spec, e.g. 40:0_40:0(2cp)
    elif match[1] != core_type:
        raise ValueError(f'{text} is not a {core_type} core')
    parse_isoprenoid_spec(text)  # raises ValueError
    return text


# ---------------------------------------------------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------------------------------------------------
class UnconstrainedRules(AssemblyRules):
    """The assembly tree with any building blocks that fit together (see the module docstring)"""

    def __init__(self, rules: AssemblyRules, chain_mode: str | None = None):
        """chain_mode: fatty chains as 'sum' composition (default) or per chain 'sites'"""
        super().__init__(rules.data, chain_mode)

    def with_chain_mode(self, chain_mode: str | None) -> 'UnconstrainedRules':
        if chain_mode not in self._variants:
            self._variants[chain_mode] = UnconstrainedRules(self, chain_mode)
        return self._variants[chain_mode]

    # --- structure ---
    def _core_candidates(self) -> list[str]:
        return list(core_infos())  # all variants of the core families

    def n_head_sites(self, core: str) -> int:
        return core_infos()[core].n_head_sites

    def _allowed_heads(self, core: str, k: int) -> tuple[str, ...]:
        return tuple(self.heads)

    def _chain_mode(self, core: str) -> str:
        info = core_infos()[core]
        if info.kind == 'piece':
            return self.chain_mode or 'sum'
        if info.kind == 'template':
            return 'sites'
        return 'sites' if info.single_chains else 'presets'

    def _close_chains(self, a: Assembly) -> Assembly:
        from dataclasses import replace
        has_modifications = any(n > 0 for n in self._modification_limits(a))
        return replace(a, chains_closed=True, modifications=None if has_modifications else (0, 0, 0))

    def _modification_limits(self, a: Assembly) -> tuple[int, int, int]:
        """Most double bonds, hydroxyl and methyl groups of the whole core"""
        from LipidCalculator.structures.isoprenoid.resolve import max_core_modifications, takes_core_double_bonds
        if core_infos()[a.core].kind != 'isoprenoid':
            return 0, 0, 0
        core, _ = self._lipid_core(a)
        return tuple(max_core_modifications(core, kind) if kind != 'double_bonds' or takes_core_double_bonds(core)
                     else 0 for kind in MODIFICATION_KINDS)

    # --- options ---
    def options(self, a: Assembly) -> Options | None:
        if a.core is not None and not a.heads_closed:
            heads = [END, *self.heads]
            return Options(f'head {len(a.heads) + 1}', 'head', 'any head group (or END: no more head groups)',
                           lambda: heads)
        return super().options(a)

    def _chain_options(self, a: Assembly) -> Options:
        sites = self.chain_sites(a)
        if a.chain_mode == 'sum':
            rule = self.chain_rules['fatty']
            return Options('chains', 'sum', f'sum composition of {len(sites)} chain(s) of any length, e.g. 34:1, '
                                            f'70:3;O (listed: {rule.describe()})',
                           lambda: _fatty_sums(a.core, sites, rule), lambda v: sum_fits(v, sites),
                           lambda text: parse_sum(text, a.core, sites))
        if a.chain_mode == 'presets':
            patterns = ring_patterns(a.core)
            return Options('chains', 'presets', f'ring pattern: a core of pieces.json or ArchLips, or any '
                                                f'{a.core} spec, e.g. 40:0_40:0(2cp)',
                           lambda: patterns, lambda v: isinstance(v, str) and (v in patterns or core_supports(v)),
                           lambda text: parse_ring_pattern(text, a.core))
        site = sites[len(a.chains)]
        rule: ChainRule = self.chain_rules[SUGGESTIONS[site.kind]]
        if rule.notation == 'fatty':
            def test(v) -> bool:
                if not isinstance(v, str):
                    return False
                try:
                    return fatty_chain_fits(parse_fatty_chain(v), site.implicit)
                except ValueError:
                    return False

            return Options(site.name, 'chain', 'any chain, e.g. 16:0, 18:1;(2OH), 24:0;O',
                           lambda: list(rule.chains(site.implicit)), test, lambda text: str(parse_fatty_chain(text)))
        in_units = rule.notation == 'isoprene units'

        def test_isoprenoid(v) -> bool:
            if not isinstance(v, str):
                return False
            try:
                return parse_isoprenoid_chain(v, in_units) == v
            except ValueError:
                return False

        example = 'in isoprene units, e.g. 7:7' if in_units else 'e.g. 20:1, 25:0(OH), 0:0 (no chain)'
        return Options(site.name, 'chain', f'any isoprenoid chain {example}', lambda: list(rule.chains()),
                       test_isoprenoid, lambda text: parse_isoprenoid_chain(text, in_units))

    def _modification_options(self, a: Assembly) -> Options:
        limits = self._modification_limits(a)
        core, core_chains = self._lipid_core(a)

        def test(v) -> bool:
            if not isinstance(v, tuple) or not all(isinstance(n, int) for n in v):
                return False
            return len(v) == 3 and all(0 <= n <= high for n, high in zip(v, limits)) and \
                (v == (0, 0, 0) or core_supports(core, *v, core_chains=core_chains))

        def parse(text: str) -> tuple[int, int, int]:
            numbers = [int(n) for n in re.findall(r'\d+', text)]
            if len(numbers) != 3:
                raise ValueError('three numbers: double bonds, hydroxyl groups, methyl groups')
            return tuple(numbers)

        rule = ', '.join(f'{name} 0-{high}' for name, high in
                         zip(('double bonds', 'hydroxyl groups', 'methyl groups'), limits) if high)
        return Options('modifications', 'modifications', f'modifications of the whole core: {rule} (if they fit '
                                                         f'together)',
                       lambda: list(itertools.product(*(range(high + 1) for high in limits))), test, parse)
