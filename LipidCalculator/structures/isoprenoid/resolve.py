"""Isoprenoid cores by name: the spec of a core (a spec itself, a preset of pieces.json or an ArchLips core), its
SMILES with other isoprenoid chains and modifications of the whole core, and how many modifications fit."""
from functools import lru_cache

from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_core_specs
from LipidCalculator.structures.isoprenoid.cores import CORE_TYPES, add_core_modifications, format_isoprenoid_chains, \
    format_isoprenoid_spec, is_isoprenoid_spec, isoprenoid_spec_smiles, parse_isoprenoid_chains, parse_isoprenoid_spec
from LipidCalculator.structures.pieces import ISOPRENOID_SPECS, ISOPRENOID_TEMPLATES


def isoprenoid_spec(name: str) -> str | None:
    """Spec of isoprenoid/cores.py of a core: the name itself (e.g. GDGT(40:0_40:0(2cp))), a preset of pieces.json (e.g.
    GDGT0) or an ArchLips core (e.g. GDGT-2a); None for other cores"""
    if is_isoprenoid_spec(name):
        return name
    if name in ISOPRENOID_SPECS:
        return ISOPRENOID_SPECS[name]
    spec = archlips_core_specs().get(name)
    return spec if spec is not None and is_isoprenoid_spec(spec) else None


def isoprenoid_core_smiles(core: str, core_chains: str | None = None, double_bonds: int = 0, hydroxy: int = 0,
                           methyls: int = 0) -> str | None:
    """SMILES of a core with its isoprenoid chains (core_chains, e.g. '20:1_25:0(OH)' for archaeols, in isoprene units
    for quinones, e.g. '7:7') and the modifications of the whole core (isoprenoid.cores.add_core_modifications), None
    if neither is given; raises ValueError for cores that cannot take them"""
    if not (core_chains or double_bonds or hydroxy or methyls):
        return None
    if core in ISOPRENOID_TEMPLATES:
        if double_bonds or hydroxy or methyls:
            raise ValueError(f'{core} takes modifications only in its chains (core_chains)')
        return ISOPRENOID_TEMPLATES[core].smiles(core_chains)
    spec = isoprenoid_spec(core)
    if spec is None:
        raise ValueError(f'{core} is not built from isoprene units, its chains cannot be modified')
    if core_chains:
        core_type, chains, options = parse_isoprenoid_spec(spec)
        new = parse_isoprenoid_chains(core_chains)
        if len(new) != len(chains):
            raise ValueError(f'{core} has {len(chains)} isoprenoid chain(s), got {len(new)} ({core_chains})')
        spec = format_isoprenoid_spec(core_type, new, options)
    return isoprenoid_spec_smiles(add_core_modifications(spec, double_bonds=double_bonds, hydroxy=hydroxy,
                                                         methyls=methyls))


@lru_cache(maxsize=None)
def default_isoprenoid_chains(core: str) -> str:
    """Isoprenoid chains of a core that core_chains replaces (notation of ArchLips, in isoprene units for quinones),
    e.g. '20:0_20:0' for AR, '3:0' for MK, empty for cores without them (tetraethers are modified by core_double_bonds,
    core_hydroxy and core_methyls instead)"""
    if core in ISOPRENOID_TEMPLATES:
        return ISOPRENOID_TEMPLATES[core].isoprenoid_chains
    spec = isoprenoid_spec(core)
    if spec is None:
        return ''
    core_type, chains, _ = parse_isoprenoid_spec(spec)
    if any(layout.kind != 'single' for layout in CORE_TYPES[core_type].chains):
        return ''
    return format_isoprenoid_chains(chains)


@lru_cache(maxsize=None)
def max_core_modifications(core: str, kind: str) -> int:
    """How many modifications of the whole core of a kind ('double_bonds', 'hydroxy', 'methyls') fit into the core
    (see isoprenoid.cores.add_core_modifications), 0 for cores not built from isoprene units"""
    spec = isoprenoid_spec(core)
    if spec is None:
        return 0
    n = 0
    while True:
        try:
            add_core_modifications(spec, **{kind: n + 1})
        except ValueError:
            return n
        n += 1


def takes_core_double_bonds(core: str) -> bool:
    """Whether the core has biphytanyl chains (tetraethers) that can be unsaturated (the chains of archaeols and
    quinones get their double bonds with core_chains)"""
    return not default_isoprenoid_chains(core) and max_core_modifications(core, 'double_bonds') > 0
