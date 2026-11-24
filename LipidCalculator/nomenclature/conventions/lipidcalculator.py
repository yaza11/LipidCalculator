"""
Names of the building blocks of LipidCalculator (pieces.json abbreviations and cores from isoprene units), e.g.
PC-DAG 16:0/18:1, 2G-(PG-)GDGT0, PE-AR(20:0_25:1), Di-uns-GDGT0, 1G-GMGT(40:0_40:0(2cp)). They identify the pieces
used to build a molecule, but are not meant for communication (see names.standard_name).
"""
import re

from LipidCalculator.nomenclature.modification_prefix import format_prefix, parse_prefix
from LipidCalculator.structures.chains import CHAIN_LIST_PATTERN
from LipidCalculator.structures.isoprenoid.archlips_cores import is_archlips_core
from LipidCalculator.structures.isoprenoid.cores import is_isoprenoid_spec
from LipidCalculator.structures.pieces import (
    ABBREVIATIONS, ABBREVIATION_TO_GROUP, CORE_GROUPS
)
from LipidCalculator.structures.lipid import Lipid, NotSupported


def ipl_name(head: str | None, core: str, chains: list[str], head2: str | None = None,
             core_chains: str | None = None, core_double_bonds: int = 0, core_hydroxy: int = 0,
             core_methyls: int = 0) -> str:
    """e.g. PE-AR(20:0_20:1), 2G-(PG-)Di-uns-Homo-Me-OH-GDGT0 or PC-DAG 34:1"""
    name = format_prefix(core_double_bonds, core_methyls, core_hydroxy) + (
        core if not core_chains else f'{core}({core_chains})')
    if head2:
        name = f'({head2}-){name}'
    if head:
        name = f'{head}-{name}'
    if chains:
        name += ' ' + '/'.join(chain[1:] for chain in chains)
    return name


def format(lipid: Lipid) -> str:
    heads = list(lipid.heads) + [None] * (2 - len(lipid.heads))
    return ipl_name(heads[0], lipid.core, list(lipid.chains), head2=heads[1], core_chains=lipid.core_chains,
                    core_double_bonds=lipid.core_double_bonds, core_hydroxy=lipid.core_hydroxy,
                    core_methyls=lipid.core_methyls)


def _is_core(core: str) -> bool:
    return ABBREVIATION_TO_GROUP.get(core) in CORE_GROUPS or is_isoprenoid_spec(core) or is_archlips_core(core)


def _core_with_chains(core: str) -> re.Match | None:
    """Match of a core with its isoprenoid chains in parentheses, e.g. 'AR(20:0_25:0)'"""
    m = re.fullmatch(r'(.+?)\((.+)\)', core)
    return m if m and _is_core(m[1]) else None


def _parse_core(core: str) -> dict:
    """Keyword arguments of Lipid, e.g. 'Di-uns-GDGT0' --> dict(core='GDGT0', core_double_bonds=2, ...),
    'AR(20:0_25:0)' --> dict(core='AR', core_chains='20:0_25:0', ...)"""
    # a core may start like a prefix (the ArchLips core OH-GDGT-1), so prefixes are read only up to a core
    modifications, core = parse_prefix(core, stop=lambda rest: _is_core(rest) or _core_with_chains(rest) is not None)
    if _is_core(core):
        return modifications | dict(core=core)
    if m := _core_with_chains(core):
        return modifications | dict(core=m[1], core_chains=m[2])
    raise NotSupported(f'{core} is not a core')


def parse(name: str) -> Lipid:
    name = name.strip()
    chains: tuple[str, ...] = ()
    if (m := re.fullmatch(r'(.+) (' + CHAIN_LIST_PATTERN + ')', name)) and not _is_core(name):
        name, chains = m[1], tuple(f'C{c}' for c in m[2].split('/'))
    # head groups contain hyphens, so try all splits: <head>-(<head2>-)<core> or <head>-<core> or <core>
    candidates = [(None, None, name)]
    for i in (i for i, char in enumerate(name) if char == '-'):
        head, rest = name[:i], name[i + 1:]
        if head not in ABBREVIATIONS:
            continue
        candidates.append((head, None, rest))
        if m := re.match(r'\((.+?)-\)', rest):
            candidates.append((head, m[1], rest[m.end():]))
    for head, head2, core in reversed(candidates):
        if head2 is not None and head2 not in ABBREVIATIONS:
            continue
        try:
            core_kwargs = _parse_core(core)
        except NotSupported:
            continue
        heads = tuple(h for h in (head, head2) if h)
        return Lipid(heads, chains=chains, **core_kwargs, parsed_as='LipidCalculator')
    raise NotSupported(f'{name} is not a LipidCalculator name')
