"""
Lipid names in several conventions: any of them can be used to find a lipid (parse_name), but names for
communication are standardized (standard_name):
- archaeal lipids: ArchLips (Zheng et al., Nat. Commun. 2025), e.g. 2Gly-GDGT-0, PG-Archaeol(20:0_20:0)
- bacterial and eukaryotic lipids: LIPID MAPS shorthand (also used by RefMet), e.g. PC 16:0_18:1
- otherwise trivial names (e.g. Phytane) or the building blocks of LipidCalculator (e.g. MAR(40:0))

Conventions (see the modules for their rules):
- trivial: literature names, e.g. Archaeol, Crenarchaeol, Phytane (trivial.py)
- archlips: e.g. 2Gly-GDGT-0, GDGT-2a, PG-Archaeol(20:0_20:0) (archlips.py)
- lipidmaps: LIPID MAPS shorthand and MS-DIAL names, e.g. PC 16:0_18:1, PC 34:1, Cer 18:1;O2/16:0 (lipidmaps.py),
  other dialects (SwissLipids, HMDB, older LIPID MAPS names like PC(16:0/18:1(9Z))) through Goslin (conventions/goslin.py)
- lipidcalculator: building blocks joined to a name, e.g. PC-DAG 16:0/18:1, 2G-(PG-)GDGT0, PE-AR(20:0_25:1) (conventions/lipidcalculator.py)
- piece_list: building blocks separated by spaces, as for build_lipid, e.g. PE DAG C16:0 C18:1 (conventions/piece_list.py)
"""
from typing import Callable

from LipidCalculator.nomenclature.conventions import archlips, lipidcalculator, lipidmaps, piece_list, trivial
from LipidCalculator.structures.lipid import Lipid, NotSupported

# convention -> (parse, format), MS-DIAL uses LIPID MAPS shorthand
CONVENTIONS: dict[str, tuple[Callable[[str], Lipid], Callable[[Lipid], str | None]]] = {
    'trivial': (trivial.parse, trivial.format),
    'archlips': (archlips.parse, archlips.format),
    'lipidmaps': (lipidmaps.parse, lipidmaps.format),
    'lipidcalculator': (lipidcalculator.parse, lipidcalculator.format),
    'piece_list': (piece_list.parse, piece_list.format),
}
# conventions tried for the standard name, in this order
STANDARD_ORDER: list[str] = ['archlips', 'lipidmaps', 'trivial', 'lipidcalculator']


def parse_name(name: str, convention: str | None = None) -> Lipid:
    """Building blocks of a lipid name, conventions are tried in the order of CONVENTIONS if not given. Names that no
    convention covers are normalized with Goslin (other dialects, e.g. PC(16:0/18:1(9Z)), Cer(d18:1/16:0), see
    conventions/goslin.py) and parsed again, double bond positions and geometry are dropped (not defined by the pieces)."""
    if convention is not None:
        return CONVENTIONS[convention][0](name)
    errors = []
    for key, (parse, _) in CONVENTIONS.items():
        try:
            return parse(name)
        except NotSupported as e:
            errors.append(f'{key}: {e}')
    from LipidCalculator.nomenclature.conventions.goslin import normalize
    normalized = normalize(name, 'sn_position')
    if normalized is not None and normalized != name:
        for key, (parse, _) in CONVENTIONS.items():
            try:
                lipid = parse(normalized)
            except NotSupported as e:
                errors.append(f'{key} ({normalized}): {e}')
                continue
            _check_goslin_formula(name, normalized, lipid)
            return lipid
    raise NotSupported(f'could not parse "{name}" ({"; ".join(errors)})')


def _check_goslin_formula(name: str, normalized: str, lipid: Lipid) -> None:
    """The lower level of the normalized name can lose information that the building blocks need (e.g. estolides,
    TG 16:0;5O(FA 18:0)/16:0/16:0 becomes TG 34:1;O2/16:0/16:0, a chain with a double bond instead of an ester), so
    the formula of the lipid must be the one Goslin computes for the original name"""
    import re
    from LipidCalculator.nomenclature.conventions.goslin import sum_formula
    expected = sum_formula(name)
    if expected is None:
        return

    def neutral(formula: str) -> str:
        return re.sub(r'[+-]\d*$', '', formula)
    try:
        formula = lipid.formula
    except Exception as e:
        raise NotSupported(f'{name} ({normalized}) cannot be built: {e}') from None
    from LipidCalculator.chemistry.composition import Composition
    if Composition(neutral(formula)).composition != Composition(neutral(expected)).composition \
            and lipid.composition.charge == 0:
        raise NotSupported(f'{name} is read as {normalized} ({formula}), but its formula is {expected}')


def format_name(lipid: Lipid, convention: str = 'standard') -> str | None:
    """Name in a convention ('standard', 'archlips', 'lipidmaps', 'trivial', 'lipidcalculator', 'piece_list'), None if the
    convention does not cover the lipid"""
    if convention == 'standard':
        return standard_name(lipid)
    return CONVENTIONS[convention][1](lipid)


def standard_name(lipid: Lipid) -> str:
    """Name for communication: ArchLips for archaeal lipids, LIPID MAPS shorthand for others"""
    for convention in STANDARD_ORDER:
        if (name := CONVENTIONS[convention][1](lipid)) is not None:
            return name
    raise NotSupported(f'{lipid} has no name')  # blocks names every lipid, so this is not reached


def all_names(lipid: Lipid) -> dict[str, str]:
    """Names in all conventions that cover the lipid, the standard name first"""
    out = {'standard': standard_name(lipid)}
    for convention, (_, fmt) in CONVENTIONS.items():
        if (name := fmt(lipid)) is not None:
            out[convention] = name
    return out
