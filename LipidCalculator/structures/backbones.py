"""
Backbones with named attachment sites. Cores that only differ in how their chains are bonded (DAG, AEG, DEG) or in
their sphingoid base (CER, DHCER, PCER) are variants of a backbone: pieces.json gives the backbone and the variant of
each site (e.g. DAG: glycerol with acyl chains at sn-1 and sn-2) and the SMILES of the core is built from them.

CONVENTIONS
===========
- a backbone is a SMILES template with a field for each site, e.g. glycerol '[Fr]OCC(CO{sn1})O{sn2}' (sn-3 carries
  the head group placeholder Fr)
- chain sites are filled with the atoms of the chain that the core contains: the linkage of a chain (acyl: the
  carbonyl carbon, alkyl: C1) or the sphingoid base (C4 and C5 of sphingosine, ...), followed by the chain placeholder
  of the site (Cs or Rb, see pieces.py)
- the chains of a core are given in the order of its chain sites (Backbone.chain_sites, the order of the placeholders
  in the SMILES), e.g. sn-1, sn-2 for glycerol, sphingoid base, N-acyl chain for ceramides
- sites can also be structural (Fragment): the variant is a part of the skeleton (a steroid nucleus, a side chain, a
  half of a carotenoid). A variant may contain fields {site} of other sites (filled in turn) and {} for a chain
  (filled with the placeholder of the site); a site whose chosen variant has no {} takes no chain
- backbones whose variants cannot be joined by filling fields build the SMILES with Backbone.build (carotenoids: two
  halves joined at the central double bond C15=C15')
"""
import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class Linkage:
    """How a chain is bonded to the O (or N) of a site: the chain atoms contained in the core, {} is the chain
    placeholder"""
    smiles: str
    lipidmaps_prefix: str = ''  # prefix of the chain in LIPID MAPS names (O- for ether chains)


@dataclass(frozen=True)
class SphingoidBase:
    """C4 onwards of a sphingoid base (C1-C3 are part of the backbone), {} is the chain placeholder"""
    smiles: str
    n_oxygens: int  # oxygen atoms of the sphingoid base (;O2, ;O3 in LIPID MAPS names)


LINKAGES: dict[str, Linkage] = {
    'acyl': Linkage('C({})=O'),  # ester (or amide at N)
    'alkyl': Linkage('C{}', 'O-'),  # ether
}
SPHINGOID_BASES: dict[str, SphingoidBase] = {
    'sphingosine': SphingoidBase('/C=C/{}', 2),  # 4E double bond
    'sphinganine': SphingoidBase('CC{}', 2),
    'phytosphingosine': SphingoidBase('C(O){}', 3),  # 4-hydroxysphinganine
}


@dataclass(frozen=True)
class Fragment:
    """Structural variant of a site: SMILES with fields {site} of other sites and {} for a chain, and what it adds to
    the composition of the core (for names) as attributes"""
    smiles: str
    label: str = ''  # e.g. 'cholesterol', 'β end group'
    attributes: dict = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Site:
    placeholder: str | None  # chain placeholder (placeholders.CHAIN_PLACEHOLDERS), None for structural sites
    variants: dict = field(hash=False)  # variant name -> Linkage, SphingoidBase or Fragment


@dataclass(frozen=True)
class Backbone:
    template: str  # SMILES with a field {site} for each site (or for the sites whose variants contain the others)
    sites: dict = field(hash=False)  # site name -> Site, in the order of the chains
    # which combinations of variants are allowed (site name -> variant name), None: all
    allowed: Callable[[dict], bool] | None = field(default=None, hash=False, compare=False)
    # SMILES of a variant (CoreVariant) if it is not given by filling the template
    build: Callable[['CoreVariant'], str] | None = field(default=None, hash=False, compare=False)

    @property
    def chain_sites(self) -> tuple[str, ...]:
        """Sites that can take a chain"""
        return tuple(name for name, site in self.sites.items() if site.placeholder)

    def is_allowed(self, sites: dict[str, str]) -> bool:
        return self.allowed is None or self.allowed(sites)


BACKBONES: dict[str, Backbone] = {
    # sn-3 bonds the head group, chains at sn-1 (primary) and sn-2
    'glycerol': Backbone('[Fr]OCC(CO{sn1})O{sn2}', {
        'sn1': Site('Cs', LINKAGES),
        'sn2': Site('Rb', LINKAGES),
    }),
    # C1-C3 of the sphingoid base with head groups at the O of C1 and C3, N-acyl chain at C2
    'sphingoid': Backbone('[Fr]OCC(C(O[Fr]){base})N([H]){N}', {
        'base': Site('Rb', SPHINGOID_BASES),
        'N': Site('Cs', {'acyl': LINKAGES['acyl']}),
    }),
}


def _steroid(smiles: str, label: str, steroid_class: str, carbons: int, double_bonds: int = 0, oxygens: int = 0,
             conjugate: str = '') -> Fragment:
    """Part of a steroid: carbons, double bonds (C=C and C=O) and oxygens it adds to the sterol skeleton (LIPID MAPS
    ST C:DB;On), its class (sterol or bile acid) and the conjugate of bile acids (G, T)"""
    return Fragment(smiles, label, dict(steroid_class=steroid_class, carbons=carbons, double_bonds=double_bonds,
                                        oxygens=oxygens, conjugate=conjugate))


# steroid nucleus C1-C19 (natural configuration) with the 3-O substituent {o3} and the side chain {side} at C17
STEROID_NUCLEI: dict[str, Fragment] = {
    'sterol': _steroid('{o3}O[C@H]1CC[C@@]2(C)C(=CC[C@H]3[C@@H]4CC[C@H]({side})[C@@]4(C)CC[C@@H]32)C1',
                       'cholest-5-en-3\u03b2-ol (\u03945 sterol)', 'sterol', 19, 1, 1),
    'lithocholic': _steroid(
        '{o3}O[C@@H]1CC[C@@]2(C)[C@H](CC[C@@H]3[C@@H]2CC[C@]2(C)[C@@H]({side})CC[C@@H]32)C1',
        '5\u03b2-cholan-3\u03b1-ol (lithocholic)', 'bile acid', 19, 0, 1),
    'deoxycholic': _steroid(
        '{o3}O[C@@H]1CC[C@@]2(C)[C@H](CC[C@@H]3[C@@H]2C[C@H](O)[C@]2(C)[C@@H]({side})CC[C@@H]32)C1',
        '3\u03b1,12\u03b1-dihydroxy (deoxycholic)', 'bile acid', 19, 0, 2),
    'cholic': _steroid(
        '{o3}O[C@@H]1CC[C@@]2(C)[C@@H](C1)C[C@@H](O)[C@@H]1[C@@H]2C[C@H](O)[C@]2(C)[C@@H]({side})CC[C@@H]12',
        '3\u03b1,7\u03b1,12\u03b1-trihydroxy (cholic)', 'bile acid', 19, 0, 3),
    '7-oxolithocholic': _steroid(
        '{o3}O[C@@H]1CC[C@@]2(C)[C@H](CC(=O)[C@@H]3[C@@H]2CC[C@]2(C)[C@@H]({side})CC[C@@H]32)C1',
        '3\u03b1-hydroxy-7-oxo (7-oxolithocholic)', 'bile acid', 19, 1, 2),
}
# side chains from C20 (20R; 24R/S and 22E as in the natural sterols)
STEROID_SIDE_CHAINS: dict[str, Fragment] = {
    'cholesterol': _steroid('[C@H](C)CCCC(C)C', 'C8, cholesterol', 'sterol', 8),
    'campesterol': _steroid('[C@H](C)CC[C@@H](C)C(C)C', '24R-methyl, campesterol', 'sterol', 9),
    'brassicasterol': _steroid('[C@H](C)/C=C/[C@H](C)C(C)C', '22E, 24R-methyl, brassicasterol', 'sterol', 9, 1),
    'sitosterol': _steroid('[C@H](C)CC[C@@H](CC)C(C)C', '24R-ethyl, sitosterol', 'sterol', 10),
    'stigmasterol': _steroid('[C@H](C)/C=C/[C@@H](CC)C(C)C', '22E, 24S-ethyl, stigmasterol', 'sterol', 10, 1),
    'acid': _steroid('[C@H](C)CCC(=O)O', 'cholanoic acid (C24)', 'bile acid', 5, 1, 2),
    'glycine': _steroid('[C@H](C)CCC(=O)NCC(=O)O', 'glycine conjugate (G)', 'bile acid', 5, 1, 2, 'G'),
    'taurine': _steroid('[C@H](C)CCC(=O)NCCS(=O)(=O)O', 'taurine conjugate (T)', 'bile acid', 5, 1, 2, 'T'),
}
# substituent of O3, written towards O3 ({} is the chain)
STEROID_3O: dict[str, Fragment] = {
    'acyl': Fragment('{}C(=O)', 'fatty acyl ester'),
    'sulfate': Fragment('OS(=O)(=O)', 'sulfate (S)'),
    'acyl-hexoside': Fragment('{}C(=O)OCC1OC(C(O)C(O)C1O)', '6\u2032-O-acyl hexoside (Hex)'),
}


def _steroid_allowed(sites: dict[str, str]) -> bool:
    """Sterol nuclei with sterol side chains, bile acid nuclei with C24 acids; hexosides of sterols only"""
    steroid_class = STEROID_NUCLEI[sites['nucleus']].attributes['steroid_class']
    return STEROID_SIDE_CHAINS[sites['side chain']].attributes['steroid_class'] == steroid_class and \
        (sites['3-O'] != 'acyl-hexoside' or steroid_class == 'sterol')


# backbones whose sites are chain sites only (glycerolipids, sphingolipids)
CHAIN_BACKBONES: tuple[str, ...] = tuple(BACKBONES)

BACKBONES['steroid'] = Backbone('{nucleus}', {
    'nucleus': Site(None, STEROID_NUCLEI),
    'side chain': Site(None, STEROID_SIDE_CHAINS),
    '3-O': Site('Cs', STEROID_3O),
}, _steroid_allowed)
# fields of the sites in the SMILES of the variants (site name -> field name), the template uses {nucleus}
FIELD_NAMES: dict[str, dict[str, str]] = {'steroid': {'nucleus': 'nucleus', 'side chain': 'side', '3-O': 'o3'}}

# ---------------------------------------------------------------------------------------------------------------------
# carotenoids: two halves (C15 to the end group, carotenoid numbering) joined at the central double bond C15=C15' (E)
# ---------------------------------------------------------------------------------------------------------------------
CAROTENOID_HALVES_FILE: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                                           'carotenoid_halves.json')
# first atom of a SMILES
_FIRST_ATOM = re.compile(r'^(\[[^]]+]|Cl|Br|[BCNOSPFI]|[cnosp])')


def _load_carotenoid_halves() -> dict[str, Fragment]:
    """half name -> Fragment: SMILES rooted at C15 (its bond to C14 written with '/'), attributes for the name (end
    group, prefixes, apo, suffix, ester, stereo; see core_variants.carotenoid_name)"""
    with open(CAROTENOID_HALVES_FILE, encoding='utf-8') as f:
        data = json.load(f)
    return {name: Fragment(d['SMILES'], name, {k: v for k, v in d.items() if k != 'SMILES'})
            for name, d in data.items()}


CAROTENOID_HALVES: dict[str, Fragment] = _load_carotenoid_halves()
_HALF_ORDER: dict[str, int] = {name: k for k, name in enumerate(CAROTENOID_HALVES)}


def flip_bond_directions(smiles: str) -> str:
    """Swap / and \\ (the same relative configuration of the double bonds, as seen from the other side)"""
    return smiles.translate(str.maketrans('/\\', '\\/'))


def join_carotenoid_halves(half1: str, half2: str) -> str:
    """SMILES of two halves (rooted at C15, first bond '/') joined by the central E double bond C15=C15'"""
    first = _FIRST_ATOM.match(half1)
    return f'{first.group(1)}(={flip_bond_directions(half2)}){half1[first.end():]}'


BACKBONES['carotenoid'] = Backbone('', {
    'half 1': Site(None, CAROTENOID_HALVES),
    'half 2': Site(None, CAROTENOID_HALVES),
}, allowed=lambda sites: _HALF_ORDER[sites['half 1']] <= _HALF_ORDER[sites['half 2']],  # each carotenoid once
    build=lambda variant: join_carotenoid_halves(variant.fragment('half 1').smiles,
                                                 variant.fragment('half 2').smiles))


@dataclass(frozen=True)
class CoreVariant:
    """A core as a backbone with a variant for each of its sites, e.g. CoreVariant('glycerol', (('sn1', 'alkyl'),
    ('sn2', 'acyl'))) for AEG"""
    backbone: str
    sites: tuple[tuple[str, str], ...]

    @classmethod
    def from_json(cls, backbone: str, sites: dict[str, str]) -> 'CoreVariant':
        known = BACKBONES[backbone].sites
        if set(sites) != set(known):
            raise ValueError(f'{backbone} has the sites {list(known)}, got {list(sites)}')
        for site, variant in sites.items():
            if variant not in known[site].variants:
                raise ValueError(f'site {site} of {backbone} can be {list(known[site].variants)}, got {variant}')
        if not BACKBONES[backbone].is_allowed(sites):
            raise ValueError(f'{backbone} does not allow the combination {sites}')
        return cls(backbone, tuple((site, sites[site]) for site in known))

    def variant(self, site: str) -> str:
        return dict(self.sites)[site]

    def fragment(self, site: str) -> Linkage | SphingoidBase | Fragment:
        return BACKBONES[self.backbone].sites[site].variants[self.variant(site)]

    def chain_site_names(self) -> list[str]:
        """Sites that carry a chain with the chosen variants, in the order of the chains"""
        return [site for site, _ in self.sites if '{}' in self.fragment(site).smiles]

    def chain_variants(self) -> list[Linkage | SphingoidBase | Fragment]:
        """Linkage, sphingoid base (or fragment) of each chain, in the order of the chains"""
        return [self.fragment(site) for site in self.chain_site_names()]

    def smiles(self) -> str:
        if BACKBONES[self.backbone].build is not None:
            return BACKBONES[self.backbone].build(self)
        sites = BACKBONES[self.backbone].sites
        names = FIELD_NAMES.get(self.backbone, {})
        fields = {names.get(site, site): self.fragment(site).smiles.replace('{}', f'[{sites[site].placeholder}]')
                  for site, _ in self.sites}
        smiles = BACKBONES[self.backbone].template
        # variants may contain the fields of other sites
        for _ in range(len(fields) + 1):
            filled = smiles.format(**fields)
            if filled == smiles:
                break
            smiles = filled
        return smiles
