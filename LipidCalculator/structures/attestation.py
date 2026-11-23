"""
Attested combinations: the paths of the assembly tree (assembly.py) that reference lipids take, for generating lipids
in a strict mode (only attested combinations) and in relaxed modes (some steps from the rules).

CONVENTIONS
===========
- a reference lipid (a name of a library or database) is mapped to its path in the tree: core (core type for
  isoprenoid cores), head groups, chain values, modifications (double bonds, hydroxyl and methyl groups of the core),
  at the granularity of the tree: chains of families in sum mode as sum compositions (PC 16:0_18:1 is attested as
  PC 34:1), ring patterns of tetraethers as the named core (pieces.json presets like GDGT2 or ArchLips cores like
  GDGT-2a, with the ArchLips isomer letter if the building blocks do not define the isomer)
- each path records its sources: ArchLips (in silico library: combinatorial enumeration of literature structures),
  MS-DIAL (in silico library), MSMS-Public (measured spectra), LMSD (LIPID MAPS Structure Database, curated)
- strict mode (AttestedRules without relax): each step offers the attested next values, also those outside the rules
  of assembly_rules.json (they show where the rules are too narrow, see the report of build)
- relaxed modes (relax={'chains'}, {'modifications'}, {'heads'}): these steps offer the values of the rules, the
  other steps must still form an attested combination, e.g. relax={'chains'}: attested core, head groups and
  modifications with all chains the rules allow
- the attested paths are stored in attested_combinations.json.gz (written by build from the reference library and
  LMSD, they are not part of the repository if the sources are not available)

    attestation = Attestation.load()
    strict = AttestedRules(Rules.load(), attestation, sources={'LMSD', 'MSMS-Public'})
    relaxed = AttestedRules(Rules.load(), attestation, relax={'chains'})
    for category, lipid in strict.walk(): ...

    python -m LipidCalculator.structures.attestation [--library lib.sqlite] [--lmsd LMSD.sdf]
"""
import argparse
import gzip
import json
import os
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Iterable, Iterator

from LipidCalculator.structures.assembly import END, Assembly, Options, AssemblyRules, core_infos

ATTESTATION_FILE: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                                     'attested_combinations.json.gz')
SOURCES: dict[str, str] = {
    'LMSD': 'LIPID MAPS Structure Database (curated structures)',
    'MP1': 'MP1 library of the reference database (names generated with LipidCalculator)',
    'MSMS-Public': 'MS/MS spectra of measured standards (MS-DIAL MSMS-Public)',
    'MS-DIAL': 'MS-DIAL in silico library',
    'ArchLips': 'ArchLips in silico library (combinatorial enumeration of literature structures)',
}
RELAXABLE: tuple[str, ...] = ('heads', 'chains', 'modifications')
WILDCARD: str = '*'
# a path: core, head groups, chain values, modifications
AssemblyPath = tuple[str, tuple[str, ...], tuple, tuple[int, int, int]]


# ---------------------------------------------------------------------------------------------------------------------
# lipids -> paths
# ---------------------------------------------------------------------------------------------------------------------
# SIMPLIFY: sum composition / sphingoid split written three times: here, assembly._fatty_sums and
#   atlas._species_fallback; one helper in structures/core_variants.py
def _sum_value(core: str, sites, chains: tuple[str, ...]) -> tuple[str, ...] | None:
    """The sum composition of chains given per site, as the sum step of the tree writes it (see assembly._fatty_sums),
    None if it has no such value (lyso lipids: an empty site)"""
    from LipidCalculator.structures.chains import Chain
    from LipidCalculator.structures.core_variants import sphingoid_species
    parsed = [Chain.parse(c) for c in chains]
    if len(parsed) == 1:
        return (str(parsed[0]),)
    if any(c.is_empty for c in parsed) or len(parsed) != len(sites):
        return None
    carbons, double_bonds = sum(c.carbons for c in parsed), sum(c.double_bonds for c in parsed)
    hydroxy = sum(c.n_hydroxy for c in parsed)
    if len(sites) == 2 and any(s.kind == 'sphingoid base' for s in sites):
        split = sphingoid_species(core, carbons, double_bonds)
        if split is None:
            return None
        (c_sph, db_sph), (c_acyl, db_acyl) = split
        return str(Chain(c_sph, db_sph)), str(Chain(c_acyl, db_acyl, hydroxy=hydroxy))
    return (str(Chain(carbons, double_bonds, hydroxy=hydroxy)),)


# SIMPLIFY: the lipid -> steps logic is written twice: here and AssemblyRules.steps (isoprenoid spec, presets, template
#   chains); one AssemblyRules.path(lipid, mode) that both use (also for AttestedRules.contains)
def assembly_path(rules: AssemblyRules, lipid) -> AssemblyPath | str:
    """The path of the lipid in the tree of the rules, or the reason why it has none"""
    from LipidCalculator.structures.isoprenoid.resolve import default_isoprenoid_chains, isoprenoid_spec
    from LipidCalculator.structures.isoprenoid.cores import format_isoprenoid_chains, \
        parse_isoprenoid_spec
    mods = (lipid.core_double_bonds, lipid.core_hydroxy, lipid.core_methyls)
    heads = tuple(lipid.heads)
    spec = isoprenoid_spec(lipid.core)
    if spec is not None:
        core_type, blocks, _ = parse_isoprenoid_spec(spec)
        if core_type not in core_infos():
            return f'isoprenoid core type {core_type} not in the tree'
        mode = rules._chain_mode(core_type)
        if mode == 'presets':
            if lipid.core_chains:
                return 'tetraether with core_chains'
            value = lipid.core if lipid.isomer is None else f'{lipid.core}|{lipid.isomer}'
            chains = (value,)
        else:
            text = lipid.core_chains or default_isoprenoid_chains(lipid.core) or format_isoprenoid_chains(blocks)
            chains = tuple(text.split('_'))
        core = core_type
    elif lipid.core in core_infos():
        core, info = lipid.core, core_infos()[lipid.core]
        mode = rules._chain_mode(core)
        if info.kind == 'template':
            # the chains of the template if none are given (MK is MK(3:0))
            chains = tuple((lipid.core_chains or default_isoprenoid_chains(core)).split('_'))
        elif mode == 'sum':
            sites = rules.chain_sites(Assembly(core, heads))
            try:
                value = _sum_value(core, sites, lipid.chains)
            except ValueError:
                return 'chain notation the building blocks cannot read'
            if value is None:
                return 'lyso lipid (empty chain site)' if any(c == 'C0:0' for c in lipid.chains) \
                    else 'chains do not match the chain sites'
            chains = (value,)
        elif mode == 'sites':
            chains = tuple(lipid.chains)
        else:
            if lipid.chains:
                return 'chains on a core without chain steps'
            chains = ()
    else:
        return 'core not in the tree'
    if any(mods) and spec is None:
        return 'modifications of a core that is not built from isoprene units'
    if len(heads) > core_infos()[core].n_head_sites:
        return 'more head groups than head group sites'
    return core, heads, chains, mods


def _to_json(path: AssemblyPath) -> list:
    core, heads, chains, mods = path
    return [core, list(heads), [list(c) if isinstance(c, tuple) else c for c in chains], list(mods)]


def _from_json(item: list) -> AssemblyPath:
    core, heads, chains, mods = item
    return core, tuple(heads), tuple(tuple(c) if isinstance(c, list) else c for c in chains), tuple(mods)


# ---------------------------------------------------------------------------------------------------------------------
# attestation
# ---------------------------------------------------------------------------------------------------------------------
class Attestation:
    """Attested paths with their sources"""

    def __init__(self, paths: dict[AssemblyPath, frozenset[str]], chain_mode: str | None = None, report: dict | None = None):
        self.paths = paths
        self.chain_mode = chain_mode  # chain mode of the rules the paths were made for
        self.report = report or {}

    @classmethod
    def from_lipids(cls, rules: AssemblyRules, items: Iterable[tuple[str, object]]) -> 'Attestation':
        """From (source, Lipid) pairs; the report counts per source the lipids with a path, those the rules allow and
        the reasons of those without path"""
        paths: dict[AssemblyPath, set[str]] = defaultdict(set)
        report: dict[str, Counter] = defaultdict(Counter)
        for source, lipid in items:
            path = assembly_path(rules, lipid)
            if isinstance(path, str):
                report[source][f'no path: {path}'] += 1
                continue
            paths[path].add(source)
            report[source]['path'] += 1
            report[source]['path, allowed by the rules' if rules.contains(lipid) else 'path, outside the rules'] += 1
        return cls({p: frozenset(s) for p, s in paths.items()}, rules.chain_mode, {k: dict(v) for k, v in report.items()})

    def save(self, path: str = ATTESTATION_FILE) -> None:
        data = dict(sources=SOURCES, chain_mode=self.chain_mode, report=self.report,
                    paths=[_to_json(p) + [sorted(s)] for p, s in sorted(self.paths.items(), key=str)])
        with gzip.open(path, 'wt', encoding='utf-8') as f:
            json.dump(data, f, separators=(',', ':'))

    @classmethod
    def load(cls, path: str = ATTESTATION_FILE) -> 'Attestation':
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            data = json.load(f)
        return cls({_from_json(item[:4]): frozenset(item[4]) for item in data['paths']}, data.get('chain_mode'),
                   data.get('report'))

    def trie(self, sources: Iterable[str] | None = None, relax: Iterable[str] = ()) -> dict:
        """core -> head groups -> chains -> modifications -> sources of the paths from the sources (all if None), the
        relaxed steps replaced by WILDCARD"""
        sources = None if sources is None else frozenset(sources)
        relax = frozenset(relax)
        out: dict = {}
        for (core, heads, chains, mods), found in self.paths.items():
            if sources is not None and not found & sources:
                continue
            node = out.setdefault(core, {}).setdefault(WILDCARD if 'heads' in relax else heads, {})
            node = node.setdefault(WILDCARD if 'chains' in relax else chains, {})
            key = WILDCARD if 'modifications' in relax else mods
            node[key] = node.get(key, frozenset()) | found
        return out


# ---------------------------------------------------------------------------------------------------------------------
# rules restricted to attested combinations
# ---------------------------------------------------------------------------------------------------------------------
def _next_values(keys: Iterable[tuple], prefix: tuple, end: bool = False) -> list:
    """Values that continue prefix in one of the attested tuples, END first if end and prefix itself is attested"""
    keys = list(keys)
    out = [END] if end and prefix in keys else []
    k = len(prefix)
    for key in keys:
        if len(key) > k and key[:k] == prefix and key[k] not in out:
            out.append(key[k])
    return out


class AttestedRules(AssemblyRules):
    """The rules restricted to attested paths (strict mode) or with some steps from the rules (relax, see the module
    docstring). Generates lipids like Rules (walk, count), complete assemblies are allowed if their path is attested."""

    def __init__(self, rules: AssemblyRules, attestation: Attestation, sources: Iterable[str] | None = None,
                 relax: Iterable[str] = ()):
        super().__init__(rules.data, rules.chain_mode)
        if attestation.chain_mode != rules.chain_mode:
            raise ValueError(f'the attestation was made for chain mode {attestation.chain_mode}, the rules use '
                             f'{rules.chain_mode}')
        self.relax = frozenset(relax)
        if unknown := self.relax - set(RELAXABLE):
            raise ValueError(f'can relax {RELAXABLE}, got {sorted(unknown)}')
        self.sources = None if sources is None else frozenset(sources)
        if self.sources is not None and (unknown := self.sources - set(SOURCES)):
            raise ValueError(f'unknown sources {sorted(unknown)}, known: {list(SOURCES)}')
        self.attestation = attestation
        self.trie = attestation.trie(self.sources, self.relax)

    def with_chain_mode(self, chain_mode: str | None) -> 'AssemblyRules':
        raise NotImplementedError('the attestation is made for one chain mode, build one for the other mode')

    def contains(self, lipid) -> bool:
        """Whether the lipid is in the attested (or relaxed) tree: its path (assembly_path) replayed step by step.
        Rules.contains cannot be used: its steps keep the chains of the lipid, the attestation has sum compositions"""
        path = assembly_path(self, lipid)
        if isinstance(path, str):
            return False
        core, heads, chains, mods = path
        heads, chains = list(heads), list(chains)
        a = Assembly()
        while (options := self.options(a)) is not None:
            if options.kind == 'core':
                value = core
            elif options.kind == 'head':
                value = heads.pop(0) if heads else END
            elif options.kind == 'modifications':
                value = mods
            elif chains:  # sum, presets or one chain site
                value = chains.pop(0)
            else:
                return False
            if value not in options:
                return False
            a = self.add(a, options, value)
        return not heads and not chains and a.modifications == mods and self.allowed(a)

    # --- structure: as many head groups as attested, chain steps for attested template chains ---
    def n_head_sites(self, core: str) -> int:
        return super().n_head_sites(core) if 'heads' in self.relax else core_infos()[core].n_head_sites

    def _chain_mode(self, core: str) -> str:
        mode = super()._chain_mode(core)
        if mode == 'default' and core_infos()[core].kind == 'template' and 'chains' not in self.relax and any(
                chains for by_chains in self.trie.get(core, {}).values() for chains in by_chains):
            return 'sites'  # e.g. BPG(0:0_20:0_20:0_20:0) of ArchLips
        return mode

    # --- the attested part of the tree ---
    def _heads_node(self, a: Assembly) -> dict:
        return self.trie.get(a.core, {})

    def _chains_node(self, a: Assembly) -> dict:
        return self._heads_node(a).get(WILDCARD if 'heads' in self.relax else a.heads, {})

    def _mods_node(self, a: Assembly) -> dict:
        return self._chains_node(a).get(WILDCARD if 'chains' in self.relax else a.chains, {})

    def options(self, a: Assembly) -> Options | None:
        if a.core is None:
            values = [c for c in core_infos() if c in self.trie]
            return Options('core', 'core', f'attested cores ({len(values)})', lambda: values)
        if not a.heads_closed:
            if 'heads' in self.relax:
                return super().options(a)
            values = _next_values(self._heads_node(a), a.heads, end=True)
            return Options(f'head {len(a.heads) + 1}', 'head', f'attested head groups ({len(values)})',
                           lambda: values)
        if not a.chains_closed:
            if 'chains' in self.relax:
                return self._chain_options(a)
            values = _next_values(self._chains_node(a), a.chains)
            if a.chain_mode == 'sites':
                site = self.chain_sites(a)[len(a.chains)].name if self.chain_sites(a)[len(a.chains):] \
                    else f'chain {len(a.chains) + 1}'
                return Options(site, 'chain', f'attested chains ({len(values)})', lambda: values)
            return Options('chains', a.chain_mode, f'attested chains ({len(values)})', lambda: values)
        if a.modifications is None:
            if 'modifications' in self.relax:
                return self._modification_options(a)
            values = sorted(self._mods_node(a))
            return Options('modifications', 'modifications', f'attested modifications ({len(values)})',
                           lambda: values)
        return None

    def add(self, a: Assembly, options: Options, value) -> Assembly:
        a = super().add(a, options, value)
        # template chains attested per site: the chain steps end with the attested chains (not the template sites)
        if options.kind == 'chain' and not a.chains_closed and not _next_values(self._chains_node(a), a.chains):
            a = self._close_chains(a)
        return a

    def _close_chains(self, a: Assembly) -> Assembly:
        a = super()._close_chains(a)
        # a modification step for attested modifications also where the family has none (e.g. OH-BPD)
        if a.modifications == (0, 0, 0) and 'modifications' not in self.relax and \
                any(any(m) for m in self._mods_node(a)):
            a = replace(a, modifications=None)
        return a

    def allowed(self, a: Assembly) -> bool:
        """Whether the complete assembly is an attested path (its modifications are attested)"""
        return 'modifications' in self.relax or a.modifications in self._mods_node(a)

    def lipid(self, a: Assembly):
        if a.chain_mode == 'presets' and '|' in a.chains[0]:
            core, isomer = a.chains[0].split('|')
            return replace(super().lipid(replace(a, chains=(core,))), isomer=isomer)
        return super().lipid(a)

    # SIMPLIFY: same recursion as AssemblyRules.walk and AssemblyRules.count; one _complete_assemblies(a) generator to
    #   map over
    def paths(self, a: Assembly = Assembly()) -> Iterator[AssemblyPath]:
        """The attested paths below a (as walk, without building the lipids)"""
        options = self.options(a)
        if options is None:
            if self.allowed(a):
                yield a.core, a.heads, a.chains, a.modifications
            return
        for value in options:
            yield from self.paths(self.add(a, options, value))


# ---------------------------------------------------------------------------------------------------------------------
# building the attestation from the reference library and LMSD
# ---------------------------------------------------------------------------------------------------------------------
def _parse_library_entry(entry: tuple[str, str]):
    from LipidCalculator.databases.reference_library import parse_library_name
    source, name = entry
    try:
        return source, parse_library_name(name)
    except Exception:
        return source, None


def _parse_lmsd_record(record: dict):
    from LipidCalculator.databases.lmsd import candidate_names
    from LipidCalculator.structures.lipid import Lipid
    for _, name in candidate_names(record):
        try:
            return 'LMSD', Lipid.parse(name)
        except Exception:
            continue
    return 'LMSD', None


def _init_worker() -> None:
    import logging
    import warnings
    from rdkit import RDLogger
    warnings.simplefilter('ignore')
    RDLogger.DisableLog('rdApp.*')
    logging.disable(logging.WARNING)


def reference_lipids(library: str | None, lmsd: str | None, workers: int | None = None) -> list[tuple[str, object]]:
    """(source, Lipid) of the names of the reference library and LMSD, Lipid None if the name cannot be parsed"""
    import sqlite3
    from multiprocessing import Pool
    from LipidCalculator.databases.reference_library import library_source
    entries: list = []
    if library:
        with sqlite3.connect(f'file:{os.path.abspath(library)}?mode=ro', uri=True) as con:
            rows = con.execute('SELECT DISTINCT m.annotation_type, m.annotation_source, c.name_sirius '
                               'FROM compound_candidate c JOIN metaboscape_features m ON m.feature_id = c.feature_id '
                               'WHERE c.name_sirius IS NOT NULL').fetchall()
        entries = sorted({(library_source(t, s).split(' (')[0], name) for t, s, name in rows})
    records = []
    if lmsd:
        from LipidCalculator.databases.lmsd import read_sdf
        records = read_sdf(lmsd)
    with Pool(workers or max(1, (os.cpu_count() or 2) - 1), initializer=_init_worker) as pool:
        out = pool.map(_parse_library_entry, entries, chunksize=500)
        out += pool.map(_parse_lmsd_record, records, chunksize=200)
    return out


def build_attestation(rules: AssemblyRules | None = None, library: str | None = None, lmsd: str | None = None,
          workers: int | None = None) -> Attestation:
    """Attestation of the names of the reference library and LMSD (defaults of databases/atlas.py)"""
    from LipidCalculator.databases.atlas import LMSD_PATH
    from LipidCalculator.databases.reference_library import REFERENCE_LIBRARY_PATH
    _init_worker()
    rules = rules or AssemblyRules.load()
    lipids = reference_lipids(library or REFERENCE_LIBRARY_PATH, lmsd or LMSD_PATH, workers)
    unparsed = Counter(source for source, lipid in lipids if lipid is None)
    attestation = Attestation.from_lipids(rules, ((s, l) for s, l in lipids if l is not None))
    for source, n in unparsed.items():
        attestation.report.setdefault(source, {})['name not parsed'] = n
    return attestation


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--library', default=None, help='reference library (msIO sqlite database)')
    parser.add_argument('--lmsd', default=None, help='LIPID MAPS Structure Database (SDF)')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--out', default=ATTESTATION_FILE)
    args = parser.parse_args()
    result = build_attestation(library=args.library, lmsd=args.lmsd, workers=args.workers)
    result.save(args.out)
    print(f'{len(result.paths)} attested paths written to {args.out}')
    for source, counts in result.report.items():
        print(source, json.dumps(dict(sorted(counts.items(), key=lambda kv: -kv[1])), indent=1))
