"""
Backbones with named attachment sites. Cores that only differ in how their chains are bonded (DAG, AEG, DEG) or in
their sphingoid base (CER, DHCER, PCER) are variants of a backbone: package.json gives the backbone and the variant of
each site (e.g. DAG: glycerol with acyl chains at sn-1 and sn-2) and the SMILES of the core is built from them.

CONVENTIONS
===========
- a backbone is a SMILES template with a field for each site, e.g. glycerol '[Fr]OCC(CO{sn1})O{sn2}' (sn-3 carries
  the head group placeholder Fr)
- chain sites are filled with the atoms of the chain that the core contains: the linkage of a chain (acyl: the
  carbonyl carbon, alkyl: C1) or the sphingoid base (C4 and C5 of sphingosine, ...), followed by the chain placeholder
  of the site (Cs or Rb, see pieces_from_json.py)
- the chains of a core are given in the order of its chain sites (Backbone.chain_sites, the order of the placeholders
  in the SMILES), e.g. sn-1, sn-2 for glycerol, sphingoid base, N-acyl chain for ceramides
"""
from dataclasses import dataclass, field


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
class Site:
    placeholder: str  # chain placeholder (pieces_from_json.CHAIN_PLACEHOLDERS)
    variants: dict = field(hash=False)  # variant name -> Linkage or SphingoidBase


@dataclass(frozen=True)
class Backbone:
    template: str  # SMILES with a field {site} for each chain site
    sites: dict = field(hash=False)  # site name -> Site, in the order of the chains

    @property
    def chain_sites(self) -> tuple[str, ...]:
        return tuple(self.sites)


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
        return cls(backbone, tuple((site, sites[site]) for site in known))

    def variant(self, site: str) -> str:
        return dict(self.sites)[site]

    def chain_variants(self) -> list[Linkage | SphingoidBase]:
        """Linkage or sphingoid base of each chain, in the order of the chains"""
        sites = BACKBONES[self.backbone].sites
        return [sites[site].variants[variant] for site, variant in self.sites]

    def smiles(self) -> str:
        sites = BACKBONES[self.backbone].sites
        fields = {site: sites[site].variants[variant].smiles.format(f'[{sites[site].placeholder}]')
                  for site, variant in self.sites}
        return BACKBONES[self.backbone].template.format(**fields)
