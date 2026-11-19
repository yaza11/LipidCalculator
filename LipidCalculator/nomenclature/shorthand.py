"""
LIPID MAPS shorthand notation (Liebisch et al., J. Lipid Res. 2020, doi:10.1194/jlr.S120001025) through Goslin
(Kopczynski et al., Anal. Chem. 2020 and 2022, pygoslin), which reads the names of many conventions and dialects
(LIPID MAPS, SwissLipids, HMDB, MS-DIAL, ...) and writes them in the current shorthand notation.

Used to compare lipid names across conventions (e.g. LMSD abbreviations, library names and the LIPID MAPS names of
LipidCalculator) at a common level of structural detail:
    normalize('PC(16:0/18:1(9Z))')                    -> 'PC 16:0/18:1(9Z)'
    normalize('PC(16:0/18:1(9Z))', 'species')         -> 'PC 34:1'
    normalize('Cer(d18:1/16:0)', 'molecular_species') -> 'Cer 18:1;O2/16:0'
    shorthand_key('DGTS 34:1')                        -> 'dgts 34:1' (unknown to Goslin: normalized string)

Archaeal lipids (ArchLips names) are not covered by Goslin.
"""
import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)

# levels of structural detail (pygoslin LipidLevel), from low to high
LEVELS: tuple[str, ...] = ('species', 'molecular_species', 'sn_position', 'structure_defined', 'full_structure',
                           'complete_structure')
# spellings that Goslin does not know -> spellings it knows (LMSD writes PEth)
ALIASES: dict[str, str] = {'PEth': 'PEtOH'}


@lru_cache(maxsize=None)
def _parser():
    """pygoslin LipidParser (tries all grammars), None if pygoslin is not installed"""
    try:
        from pygoslin.parser.Parser import LipidParser
    except ImportError:
        logger.warning('pygoslin is not installed, lipid names are not normalized')
        return None
    return LipidParser()


@lru_cache(maxsize=2 ** 20)
def parse(name: str):
    """pygoslin LipidAdduct of a name, None if it cannot be parsed"""
    parser = _parser()
    if parser is None or not name:
        return None
    first, _, rest = name.strip().partition(' ')
    name = f'{ALIASES.get(first, first)} {rest}'.strip() if rest else ALIASES.get(first, first)
    try:
        return parser.parse(name)
    except Exception:
        return None


def level(name: str) -> str | None:
    """Level of structural detail of the name, e.g. 'species' for PC 34:1"""
    lipid = parse(name)
    return None if lipid is None else lipid.lipid.info.level.name.lower()


def normalize(name: str, at_level: str | None = None) -> str | None:
    """Name in the current shorthand notation, at its own level or at a lower level (e.g. 'species' for the sum
    composition), None if Goslin cannot parse it"""
    from pygoslin.domain.LipidLevel import LipidLevel
    lipid = parse(name)
    if lipid is None:
        return None
    own = lipid.lipid.info.level
    if at_level is None:
        return lipid.get_lipid_string()
    requested = LipidLevel[at_level.upper()]
    try:
        return lipid.get_lipid_string(requested if requested.value < own.value else own)
    except Exception:
        return None


def simple_key(name: str) -> str:
    """Case insensitive, single spaces"""
    return re.sub(r'\s+', ' ', name.strip()).lower()


def shorthand_key(name: str, at_level: str = 'species') -> str:
    """Key to compare names: Goslin normalized at the level (or lower), otherwise the simplified name"""
    return simple_key(normalize(name, at_level) or name)


def sum_formula(name: str) -> str | None:
    """Sum formula Goslin computes for the name (neutral lipid), None if it cannot be parsed"""
    lipid = parse(name)
    try:
        return None if lipid is None else lipid.get_sum_formula()
    except Exception:
        return None
