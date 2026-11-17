"""
The pieces a molecule is built from, separated by spaces, as passed to ipl_automatic_bonds, e.g. PE DAG C16:0 C18:1,
2G GDGT0, PG OH-AR, PE PE GDGT(40:0_40:0(2cp)) or DGTS C34:2.

RULES
=====
- pieces are separated by single spaces, the abbreviations are those of compound_groups/package.json (abbreviations
  that contain spaces, e.g. 'ST 24:1;O3;G', are recognized as a whole)
- head groups (and functional groups like P): at most two, the first one is bonded to the first attachment point of
  the core (e.g. sn-1 of glycerol 1 of tetraethers), the second one to the second attachment point
- exactly one core: an abbreviation (DAG, AR, GDGT0, MK, ...), an isoprenoid core built from isoprene units (e.g.
  AR(20:0_25:0), GDGT(40:0_40:0(2cp))) or an ArchLips core (e.g. GDGT-2a); modifications of its isoprenoid chains are
  prefixes in the order [<n>-uns-][Homo-<n>Me-][<n>OH-] (e.g. OH-AR, Di-uns-GDGT0, Homo-Me-OH-GDGT0) and the
  isoprenoid chains of an abbreviation core can be given in parentheses (AR(20:0_25:0), MK(7:7))
- chains: C<carbons>:<double bonds> (the C may be omitted), optionally followed by hydroxyl groups (;(2OH) with
  position, ;O or ;2O without), in the order of the attachment points (core first, then head groups); a single chain
  for several attachment points is a sum composition that is split between them (PE DAG C34:2)
- the order of heads, core and chains does not matter (PE DAG C16:0 and DAG PE C16:0 are the same), only the order
  within the heads and within the chains
"""
import re
from typing import Iterable

from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import ABBREVIATIONS, ABBREVIATION_TO_GROUP
from LipidCalculator.nomenclature.blocks import _parse_core, ipl_name
from LipidCalculator.nomenclature.lipid import Lipid, NotSupported

HEAD_GROUPS: tuple[str, ...] = ('head groups', 'functional groups')
_CHAIN = re.compile(r'C?\d+:\d+(?:;(?:\(\d+OH\)|\d*O))*')
# abbreviations that contain spaces, longest first
_MULTI_WORD: list[list[str]] = sorted((a.split() for a in ABBREVIATIONS if ' ' in a), key=len, reverse=True)


def _tokens(name: str) -> list[str]:
    """Split at spaces, keeping abbreviations with spaces together"""
    words = name.split()
    out, i = [], 0
    while i < len(words):
        match = next((w for w in _MULTI_WORD if words[i:i + len(w)] == w), None)
        n = len(match) if match else 1
        out.append(' '.join(words[i:i + n]))
        i += n
    return out


def parse(name: str | Iterable[str]) -> Lipid:
    """Lipid from pieces, as a string ('PE DAG C16:0 C18:1') or a list (['PE', 'DAG', 'C16:0', 'C18:1'])"""
    tokens = _tokens(name) if isinstance(name, str) else [str(t).strip() for t in name]
    heads: list[str] = []
    chains: list[str] = []
    core: dict | None = None
    for token in tokens:
        if _CHAIN.fullmatch(token):
            chains.append(token if token.startswith('C') else 'C' + token)
        elif ABBREVIATION_TO_GROUP.get(token) in HEAD_GROUPS:
            heads.append(token)
        else:
            try:
                kwargs = _parse_core(token)
            except NotSupported:
                # raise ... from None: suppress original error context
                raise NotSupported(f'{token} is neither a head group, a core nor a chain') from None
            if core is not None:
                raise NotSupported(f'{name} has more than one core ({core["core"]}, {kwargs["core"]})')
            core = kwargs
    if core is None:
        raise NotSupported(f'{name} has no core')
    if len(heads) > 2:
        raise NotSupported(f'{name} has more than two head groups')
    return Lipid(tuple(heads), chains=tuple(chains), **core, family='pieces')


def name(lipid: Lipid) -> str:
    """e.g. PE DAG C16:0 C18:1, 2G PG Di-uns-GDGT0, PG AR(20:0_25:0)"""
    core = ipl_name(None, lipid.core, [], core_chains=lipid.core_chains, core_double_bonds=lipid.core_double_bonds,
                    core_hydroxy=lipid.core_hydroxy, core_methyls=lipid.core_methyls)
    return ' '.join([*lipid.heads, core, *lipid.chains])
