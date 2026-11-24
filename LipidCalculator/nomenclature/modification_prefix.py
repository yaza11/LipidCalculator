"""
Prefix of the modifications of isoprenoid cores in ArchLips and LipidCalculator names: [<n>-uns-][Homo-<n>Me-][<n>OH-]
(double bonds, additional methyl groups, hydroxyl groups), e.g. Di-uns-Homo-Me-OH-GDGT-0, 2OH-GDD-2, OH-AR. Numbers
of double bonds are words (Mono, Di, ..., Octa, see archlips_cores.UNSATURATION), LipidCalculator names write the
others as digits (9-uns-), numbers of methyl and hydroxyl groups are omitted if 1.
"""
import re
from typing import Callable

from LipidCalculator.structures.isoprenoid.archlips_cores import UNSATURATION
from LipidCalculator.structures.lipid import NotSupported

# number of double bonds -> word, e.g. 2 --> 'Di'
UNSATURATION_WORDS: dict[int, str] = {n: word for word, n in UNSATURATION.items()}
# the prefix in ArchLips names (words for the double bonds, fixed order), without groups
PREFIX_PATTERN: str = r'(?:(?:' + '|'.join(UNSATURATION) + r')-uns-)?(?:Homo-\d?Me-)?(?:\d?OH-)?'
_DOUBLE_BONDS = re.compile(r'(\w+)-uns-')
_METHYLS = re.compile(r'Homo-(\d?)Me-')
_HYDROXY = re.compile(r'(\d?)OH-')


def format_prefix(double_bonds: int = 0, methyls: int = 0, hydroxy: int = 0) -> str:
    """e.g. (2, 1, 1) --> 'Di-uns-Homo-Me-OH-', (0, 0, 2) --> '2OH-', (9, 0, 0) --> '9-uns-'"""
    uns = f'{UNSATURATION_WORDS.get(double_bonds, double_bonds)}-uns-' if double_bonds else ''
    homo = f'Homo-{methyls if methyls > 1 else ""}Me-' if methyls else ''
    oh = f'{hydroxy if hydroxy > 1 else ""}OH-' if hydroxy else ''
    return uns + homo + oh


def parse_prefix(name: str, stop: Callable[[str], bool] = lambda rest: False) -> tuple[dict[str, int], str]:
    """Modifications at the start of a name (keyword arguments of Lipid) and the rest of the name, e.g.
    'Di-uns-Homo-Me-OH-GDGT0' --> (dict(core_double_bonds=2, core_methyls=1, core_hydroxy=1), 'GDGT0'). Each prefix
    may occur once, in any order; parsing ends at the first part that is no further prefix or before a rest for which
    stop(rest) is true (e.g. the ArchLips core OH-GDGT-1 is a core of its own). Unknown words before -uns- raise
    NotSupported."""
    found: dict[str, int] = {}
    while not stop(name):
        if (m := _DOUBLE_BONDS.match(name)) and 'core_double_bonds' not in found:
            if m[1] not in UNSATURATION and not m[1].isdigit():
                raise NotSupported(f'unknown unsaturation {m[1]}')
            found['core_double_bonds'] = int(m[1]) if m[1].isdigit() else UNSATURATION[m[1]]
        elif (m := _METHYLS.match(name)) and 'core_methyls' not in found:
            found['core_methyls'] = int(m[1] or 1)
        elif (m := _HYDROXY.match(name)) and 'core_hydroxy' not in found:
            found['core_hydroxy'] = int(m[1] or 1)
        else:
            break
        name = name[m.end():]
    return dict(core_double_bonds=0, core_methyls=0, core_hydroxy=0) | found, name
