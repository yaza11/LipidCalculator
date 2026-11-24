"""Series of lipids of a head group and a core over ranges of chains and core modifications (the batch generation of
the IPL builder), as keyword arguments of the building blocks (head, core, chains, core_chains, core_double_bonds,
core_hydroxy, core_methyls)."""
from itertools import product

from LipidCalculator.structures.isoprenoid.archlips_cores import (
    TETRAETHER_FAMILIES, tetraether_isomers, tetraether_piece, tetraether_rings
)
from LipidCalculator.structures.isoprenoid.resolve import max_core_modifications
from LipidCalculator.structures.pieces import takes_chains


def ipl_series(head: str | None, core: str, chains: list[str], iso: dict[str, range], archaeol_carbons: list[int],
               all_isomers: bool = False) -> list[dict]:
    """Building blocks for one head group and core: each chain (composition) for cores with chains, series of rings,
    isomers (all or the first one), double bonds, hydroxyl and methyl groups for tetraether families (e.g. GDGT),
    chain pairs from archaeol_carbons with double bonds and hydroxyl groups for AR, the core alone otherwise
    (combinations the rules cannot place are left out). iso: ranges of rings, core_double_bonds, core_hydroxy,
    core_methyls and archaeol_db (double bonds per archaeol chain)."""
    if takes_chains(core):
        return [dict(head=head, core=core, chains=[chain]) for chain in chains]
    if core in TETRAETHER_FAMILIES:
        cores = []
        for rings in tetraether_rings(core):
            if int(rings) not in iso['rings']:
                continue
            isomers = tetraether_isomers().get((core, rings)) or [tetraether_piece(core, rings)]
            cores += [i for i in (isomers if all_isomers else isomers[:1]) if i]
        out = []
        for c in cores:
            n_hydroxy, n_methyls = max_core_modifications(c, 'hydroxy'), max_core_modifications(c, 'methyls')
            out += [dict(head=head, core=c, chains=[], core_double_bonds=db, core_hydroxy=oh, core_methyls=me)
                    for db, oh, me in product(iso['core_double_bonds'], iso['core_hydroxy'], iso['core_methyls'])
                    if oh <= n_hydroxy and me <= n_methyls]
        return out
    if core == 'AR':
        # pairs of chains, each pair once (ArchLips does not distinguish the sn positions), hydroxyl groups at C3 as
        # in ArchLips names (e.g. 20:1(OH)_20:0), on either chain if they differ
        pairs = sorted({f'{c}:{db}' for c in archaeol_carbons for db in iso['archaeol_db']
                        if c % 5 == 0 and db <= c // 5}, key=lambda s: tuple(map(int, s.split(':'))))
        out = []
        for k, a in enumerate(pairs):
            for b in pairs[k:]:
                for oh in iso['core_hydroxy']:
                    variants = {0: [(a, b)], 1: [(f'{a}(OH)', b)] + ([(f'{b}(OH)', a)] if a != b else []),
                                2: [(f'{a}(OH)', f'{b}(OH)')]}.get(oh, [])
                    out += [dict(head=head, core=core, chains=[], core_chains=f'{c1}_{c2}') for c1, c2 in variants]
        return out
    return [dict(head=head, core=core, chains=[])]
