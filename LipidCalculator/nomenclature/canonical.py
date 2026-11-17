"""
Canonical building blocks: different pieces can describe the same lipid, Lipid maps them to one of them on creation.

- head group aliases: head groups of package.json with the same structure (e.g. MMPE = PME drawn as zwitterion,
  AC = Ac), the one in PREFERRED_HEADS or the first one in package.json is used. Both stay in package.json so that both spellings can be parsed.
- equivalent cores: cores that are a head group on another core (e.g. DGTS = TMHS on DAG), the head group on the core
  is used (the name parsers map to it, e.g. DGTS 34:1 is TMHS DAG C34:1), chains are reordered to the attachment
  points of the other core.
- head groups with chains (e.g. Acyl, AHex, APG) need a chain: if all of their attachment points stay empty, the
  lipid is the same as the one without the acyl chain, so NotSupported is raised.

The equivalences are determined from the structures (InChIKeys of the built molecules, charges ignored) when they are
needed for the first time.
"""
import itertools
from collections import Counter
from functools import lru_cache

from LipidCalculator.nomenclature.lipid import NotSupported

HEAD_GROUPS: tuple[str, ...] = ('head groups', 'functional groups')
CORE_GROUPS: tuple[str, ...] = ('core lipids', 'quinones', 'carotenoids')
# spelling used for head group aliases (ArchLips mostly writes Ac-, not AC-)
PREFERRED_HEADS: set[str] = {'Ac'}
# chains with which equivalent cores are compared (distinct lengths to find the order of the attachment points)
_REFERENCE_CHAINS: tuple[str, ...] = ('C14:0', 'C16:0', 'C18:0', 'C20:0', 'C22:0', 'C24:0')


def _key(mol) -> str:
    """InChIKey without the protonation flag (MMPE as zwitterion is PME)"""
    from rdkit import Chem
    return '-'.join(Chem.MolToInchiKey(mol).split('-')[:2])


@lru_cache(maxsize=None)
def _pieces() -> dict[str, tuple[str, str]]:
    """abbreviation -> (group, SMILES) of package.json"""
    from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import IPL_PIECES
    return {e['abbreviation']: (g, e['SMILES']) for g in HEAD_GROUPS + CORE_GROUPS for e in IPL_PIECES[g]}


@lru_cache(maxsize=None)
def n_chain_targets(piece: str) -> int:
    """Chain attachment points of a piece (0 for cores built from isoprene units and ArchLips cores)"""
    if piece not in _pieces():
        return 0
    from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import CHAIN_PLACEHOLDERS
    smiles = _pieces()[piece][1]
    return sum(smiles.count(f'[{p}]') for p in CHAIN_PLACEHOLDERS)


@lru_cache(maxsize=None)
def _composition(piece: str) -> Counter:
    """Atoms (with H) of a piece without placeholders, bonding pieces does not change the H count"""
    from rdkit import Chem
    from LipidCalculator.compound_groups.intact_polar_lipids.pieces_from_json import PLACEHOLDER_ELEMENTS
    mol = Chem.AddHs(Chem.MolFromSmiles(_pieces()[piece][1]))
    return Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() not in PLACEHOLDER_ELEMENTS)


@lru_cache(maxsize=None)
def head_aliases() -> dict[str, str]:
    """head group -> the head group of package.json with the same structure that is used (PREFERRED_HEADS, otherwise
    the first one)"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    groups: dict[str, list[str]] = {}
    for head, (group, smiles) in _pieces().items():
        if group in HEAD_GROUPS:
            groups.setdefault(_key(Chem.MolFromSmiles(smiles)), []).append(head)
    out = {}
    for heads in groups.values():
        used = next((h for h in heads if h in PREFERRED_HEADS), heads[0])
        out.update({h: used for h in heads if h != used})
    return out


def _build_key(names: list[str]) -> str | None:
    from LipidCalculator.compound_groups.intact_polar_lipids.generate_ipl import ipl_automatic_bonds
    try:
        return _key(ipl_automatic_bonds(names, split_chain=False, sort_chains=False))
    except Exception:
        return None


@lru_cache(maxsize=None)
def core_equivalent(core: str) -> tuple[str, str, tuple[int, ...]] | None:
    """(head, other core, order of the chains) if the core is a head group on another core, e.g.
    DGTS -> ('TMHS', 'DAG', (1, 0)): DGTS C16:0 C18:1 is TMHS DAG C18:1 C16:0"""
    import warnings
    if core not in _pieces() or _pieces()[core][0] not in CORE_GROUPS or not (n := n_chain_targets(core)):
        return None
    if n > len(_REFERENCE_CHAINS):
        return None
    composition = _composition(core)
    chains = list(_REFERENCE_CHAINS[:n])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        reference = None
        for head, (group, _) in _pieces().items():
            if group not in HEAD_GROUPS or head in head_aliases():
                continue
            for other, (other_group, smiles) in _pieces().items():
                if other == core or other_group not in CORE_GROUPS or '[Fr]' not in smiles \
                        or n_chain_targets(other) + n_chain_targets(head) != n \
                        or _composition(head) + _composition(other) != composition:
                    continue
                reference = reference or _build_key([core, *chains])
                for order in itertools.permutations(range(n)):
                    if _build_key([head, other, *(chains[i] for i in order)]) == reference:
                        return head, other, tuple(order)
    return None


def canonical(heads: tuple[str, ...], core: str, chains: tuple[str, ...]
              ) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Canonical heads, core and chains (see the module docstring), raises NotSupported for head groups whose chains
    stay empty"""
    heads = tuple(head_aliases().get(h, h) for h in heads)
    if equivalent := core_equivalent(core):
        head, core, order = equivalent
        heads = (head, *heads)
        if len(chains) == len(order):
            chains = tuple(chains[i] for i in order)
    # head groups with chains: chains are attached to the core first, then to the head groups in their order, a
    # single chain is a sum composition that is split over all attachment points
    n_targets = n_chain_targets(core) + sum(n_chain_targets(h) for h in heads)
    if len(chains) != 1 or n_targets < 2:
        start = n_chain_targets(core)
        for head in heads:
            n = n_chain_targets(head)
            given = [c for c in chains[start:start + n] if c not in ('C0:0', 'C0:0;')]
            if n and not given and not (len(chains) == 1 and n_targets == 1):
                raise NotSupported(f'{head} needs a chain, without it the lipid is the one without the acyl group')
            start += n
    return heads, core, chains
