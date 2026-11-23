"""
Build isoprenoid cores (tetraethers, diethers and hydrocarbons) from isoprene units.

CONVENTIONS
===========
- cores are given as <type>(<chain>_<chain>_...), e.g. GDGT(40:0_40:0(2cp)), AR(20:0_25:0) or HT(19:0)
- the type defines the polyols and how the chains are bonded to them (see CORE_TYPES):
    - tetraethers: GDGT, BDGT, PDGT (glycerol, butanetriol or pentanetriol - glycerol, two chains), GMGT (H-shaped
      GDGT, the chains are bonded to each other at their centers), GTGT (one biphytanyl chain, one phytanyl chain at
      each glycerol), GDD, BDD, PDD (polyol, two chains ending in OH), BPD (one chain with OH at both ends)
    - diethers: AR (archaeol, chain 1 at sn-3, chain 2 at sn-2), MAR (macrocyclic archaeol)
    - hydrocarbons: HT (regular, head-to-tail, e.g. phytane HT(20:0), pristane HT(19:0)), HH (head-to-head, e.g.
      biphytane HH(40:0)), TT (tail-to-tail, e.g. squalane TT(30:0), lycopane TT(40:0), crocetane TT(20:0), PMI
      TT(25:0))
- chains consist of halves (phytanyl-like parts made of isoprene units), positions in a half are counted from its
  C1 (head, bonded to the ether O), methyl branches are at C3, C7, C11, C15, ... and the ω-end is an isopropyl group
- chain kinds:
    - bridge: two halves joined at their ω-ends (head-to-head, biphytanyl), the half at the first anchor gets the
      extra unit for odd numbers of units
    - single: one half with a free ω-end (phytanyl in archaeol)
    - tail-to-tail: two halves joined at their C1 (squalane), the first half gets the extra unit
- chains are given as <C atoms>:<double bonds>, optionally followed by modifications in parentheses, separated by
  commas and with an optional count: cp (cyclopentane ring), ch (cyclohexane ring), OH (hydroxyl group),
  e.g. 40:0, 40:1(2cp,OH), 25:0. The number of C atoms must be a multiple of 5 (isoprene units), only regular
  hydrocarbons (HT) can be shortened at their head (pristane, norpristane, ...)
- cyclopentane rings bond the methyl of Cn to Cn+3, they are placed at C7 of the first, C7 of the second half,
  then C3 (first, second half), C11, ... (as in GDGT-1 to GDGT-8)
- cyclohexane rings bond the methyl of C11 to C15 (as in crenarchaeol), first half first, they are placed before
  the cyclopentane rings
- hydroxyl groups go to C3 of the first, C3 of the second half, then C7, ... (also in rings, as long as the carbon
  has an H)
- double bonds go between each branched carbon and the preceding backbone carbon (Δ2, Δ6, ...), alternating
  between the halves
- tetraethers with two bridges are antiparallel: chain 1 is bonded to the first O of polyol 1 (sn-3 of glycerol)
  and the second O of polyol 2 (sn-2), chain 2 the other way round (as in GDGT-0)
- the cross-link of GMGTs bonds the methyl of C15 of chain 2 to C14 of chain 1 (both in the half at glycerol 1), as
  in the MS-DIAL archaeal lipid library (see GMGT_CROSSLINK)
- head groups bond to the free O of the polyols (sn-1 of glycerol, C1 of butanetriol and pentanetriol), polyol 1
  first (glycerol 2 first for PDGT and GTGT, CoreType.head_polyols, as in the ArchLips library), then to the free OH
  groups of the chains (chain 1 first). These placeholders are marked by atom map numbers.
- modifications can also be given at positions: cp7, ch11, OH3, Me13, db2 (double bond between C2 and C3), ' for the
  second half of a chain (e.g. GDGT-2a is GDGT(40:0(cp7)_40:0(cp7'))); the numbers given without position (e.g. 2cp, OH
  and the double bonds of 40:2) are placed after them by the rules above
- options of the core after the chains, separated by ';': a cross-link of GMGTs other than the default (e.g.
  x2:15-1:12), parallel bridges of tetraethers (e.g. GDGT(...;parallel) for crenarchaeol) and the order in which the
  polyols take head groups if it differs from the core type (e.g. heads=2,1: the first head group at polyol 2, the
  ArchLips library defines it for some regioisomers)
"""
import math
import re
from dataclasses import dataclass, field

from rdkit import Chem
from rdkit.Chem import Mol, RWMol

from LipidCalculator.structures.placeholders import add_head_placeholder, placeholder_smiles

ISOPRENE_CARBONS: int = 5
# backbone carbons per isoprene unit (the fifth carbon is the methyl branch)
UNIT_BACKBONE: int = 4

# anchor of a chain end: (polyol, O of the polyol), 'OH' for a free hydroxyl group, None for a hydrocarbon end
Anchor = tuple[int, int] | str | None


@dataclass(frozen=True)
class ChainLayout:
    kind: str  # 'bridge', 'single' or 'tail-to-tail'
    anchors: tuple[Anchor, ...] = ()
    description: str = ''


@dataclass(frozen=True)
class CrossLink:
    """Bond between the methyl of a branched carbon of one chain and a backbone carbon of another chain, both given
    as (chain, half, position)"""
    methyl: tuple[int, int, int]
    backbone: tuple[int, int, int]


@dataclass(frozen=True)
class CoreType:
    description: str
    polyols: tuple[str, ...]
    chains: tuple[ChainLayout, ...]
    crosslink: CrossLink | None = None
    # the polyols in the order in which they take head groups
    head_polyols: tuple[int, ...] = (0, 1)


# H-shaped GDGTs as in the MS-DIAL archaeal lipid library (library_arch_mp1_msdial_jul.sqlite): the methyl of C15 of
# the first half of chain 2 is bonded to C14 of the first half of chain 1 (reproduces 11 of its 16 GMGT cores, the
# others are positional isomers)
GMGT_CROSSLINK = CrossLink(methyl=(1, 0, 15), backbone=(0, 0, 14))


def _tetraether(polyol: str, description: str, crosslink: CrossLink | None = None,
                head_polyols: tuple[int, ...] = (0, 1)) -> CoreType:
    # glycerol - glycerol antiparallel, C2 of butanetriol/pentanetriol with the primary O of glycerol (as in the
    # archaeal lipid library)
    other = (1, 1) if polyol == 'glycerol' else (1, 0)
    return CoreType(description, (polyol, 'glycerol'), (
        ChainLayout('bridge', ((0, 0), other), 'biphytanyl'),
        ChainLayout('bridge', ((0, 1), (1, 1 - other[1])), 'biphytanyl'),
    ), crosslink, head_polyols)


def _diol(polyol: str, description: str) -> CoreType:
    return CoreType(description, (polyol,), (
        ChainLayout('bridge', ((0, 0), 'OH'), 'biphytanyl'),
        ChainLayout('bridge', ((0, 1), 'OH'), 'biphytanyl'),
    ))


CORE_TYPES: dict[str, CoreType] = {
    'GDGT': _tetraether('glycerol', 'glycerol dibiphytanyl glycerol tetraether'),
    'BDGT': _tetraether('butanetriol', 'butanetriol dibiphytanyl glycerol tetraether'),
    # the first head group is bonded to the glycerol (as in all PDGTs with one head group of the ArchLips library)
    'PDGT': _tetraether('pentanetriol', 'pentanetriol dibiphytanyl glycerol tetraether', head_polyols=(1, 0)),
    'GMGT': _tetraether('glycerol', 'glycerol monoalkyl glycerol tetraether (H-shaped)', crosslink=GMGT_CROSSLINK),
    'GTGT': CoreType('glycerol trialkyl glycerol tetraether', ('glycerol', 'glycerol'), (
        ChainLayout('bridge', ((0, 0), (1, 1)), 'biphytanyl'),
        ChainLayout('single', ((0, 1),), 'phytanyl at sn-2 of glycerol 1'),
        ChainLayout('single', ((1, 0),), 'phytanyl at sn-3 of glycerol 2'),
    ), head_polyols=(1, 0)),  # the first head group at glycerol 2 (matches most GTGTs of the ArchLips library)
    'GDD': _diol('glycerol', 'glycerol dibiphytanyl diol'),
    'BDD': _diol('butanetriol', 'butanetriol dibiphytanyl diol'),
    'PDD': _diol('pentanetriol', 'pentanetriol dibiphytanyl diol'),
    'BPD': CoreType('biphytanyl diol', (), (ChainLayout('bridge', ('OH', 'OH'), 'biphytanyl'),)),
    'AR': CoreType('archaeol (diether)', ('glycerol',), (
        ChainLayout('single', ((0, 0),), 'phytanyl at sn-3'),
        ChainLayout('single', ((0, 1),), 'phytanyl at sn-2'),
    )),
    'MAR': CoreType('macrocyclic archaeol', ('glycerol',), (ChainLayout('bridge', ((0, 0), (0, 1)), 'biphytanyl'),)),
    'HT': CoreType('regular isoprenoid alkane (head-to-tail, e.g. phytane, pristane)', (), (
        ChainLayout('single', (None,), 'head-to-tail'),)),
    'HH': CoreType('head-to-head isoprenoid alkane (e.g. biphytane)', (), (
        ChainLayout('bridge', (None, None), 'head-to-head'),)),
    'TT': CoreType('tail-to-tail isoprenoid alkane (e.g. squalane, lycopane, crocetane, PMI)', (), (
        ChainLayout('tail-to-tail', (), 'tail-to-tail'),)),
}
# tetraethers with two bridges between two polyols, which can also be parallel (CoreOptions.parallel)
TWO_BRIDGE_CORES: set[str] = {'GDGT', 'BDGT', 'PDGT', 'GMGT'}
# typical length (C atoms) of a chain of the kind
DEFAULT_CARBONS: dict[str, int] = {'bridge': 40, 'single': 20, 'tail-to-tail': 30}
# hydrocarbon chains that may be shortened at their head (e.g. pristane)
_TRUNCATABLE: set[str] = {'HT'}
# head carbons that are removed in this order when shortening a half, positions or ('methyl', position)
_TRUNCATION_ORDER: list[int | tuple[str, int]] = [1, 2, ('methyl', 3), 3]

ISOPRENOID_SPEC_RE = re.compile(rf'({"|".join(sorted(CORE_TYPES, key=len, reverse=True))})\((.+)\)')
_CHAIN_RE = re.compile(r'C?(\d+):(\d+)(?:\(([^()]*)\))?')
_MODIFICATION_RE = re.compile(r'(\d*)(cp|ch|OH)')
# modification at a position, ' marks the second half
_POSITIONED_RE = re.compile(r"(cp|ch|OH|Me|db)(\d+)('?)")
# cross-link: methyl of the branched carbon of a chain bonded to a backbone carbon of another chain, e.g. x2:15-1:14
_CROSSLINK_RE = re.compile(r"x(\d+):(\d+)('?)-(\d+):(\d+)('?)")
# backbone positions a ring spans from the branched carbon to the backbone carbon bonded to its methyl
RING_SPANS: dict[str, int] = {'cp': 3, 'ch': 4}
_POSITIONED_ORDER: list[str] = ['cp', 'ch', 'OH', 'Me', 'db']


def _position(half: int, position: int) -> str:
    return f'{position}' + "'" * half


# SIMPLIFY: hydroxy holds positions here (n_hydroxy the count, total_hydroxy the sum), in structures/chains.Chain
#   hydroxy is a count; align the names of both chain models
@dataclass
class IsoprenoidChain:
    """
    An isoprenoid chain: carbon atoms, double bonds (all) and modifications, either as numbers (placed by the rules of
    the module docstring) or at explicit positions (half, position), half 1 is the second half of chains with two
    halves
    """
    n_carbons: int = 40
    n_double_bonds: int = 0
    n_cyclopentanes: int = 0  # without position
    n_cyclohexanes: int = 0  # without position
    n_hydroxy: int = 0  # without position
    rings: tuple[tuple[str, int, int], ...] = ()  # ('cp' or 'ch', half, branched position)
    hydroxy: tuple[tuple[int, int], ...] = ()
    methyls: tuple[tuple[int, int], ...] = ()  # additional methyl groups
    double_bonds: tuple[tuple[int, int], ...] = ()  # (half, p): double bond between p and p + 1

    @property
    def total_cyclopentanes(self) -> int:
        return self.n_cyclopentanes + sum(kind == 'cp' for kind, _, _ in self.rings)

    @property
    def total_cyclohexanes(self) -> int:
        return self.n_cyclohexanes + sum(kind == 'ch' for kind, _, _ in self.rings)

    @property
    def total_hydroxy(self) -> int:
        return self.n_hydroxy + len(self.hydroxy)

    def __str__(self) -> str:
        mods = [f'{n if n > 1 else ""}{mod}' for n, mod in ((self.n_cyclopentanes, 'cp'),
                                                           (self.n_cyclohexanes, 'ch'),
                                                           (self.n_hydroxy, 'OH')) if n]
        positioned = [(kind, h, p) for kind, h, p in self.rings] + [('OH', h, p) for h, p in self.hydroxy] \
            + [('Me', h, p) for h, p in self.methyls] + [('db', h, p) for h, p in self.double_bonds]
        positioned.sort(key=lambda t: (_POSITIONED_ORDER.index(t[0]), t[1], t[2]))
        mods += [f'{kind}{_position(h, p)}' for kind, h, p in positioned]
        return f'{self.n_carbons}:{self.n_double_bonds}' + (f'({",".join(mods)})' if mods else '')


def is_isoprenoid_spec(name: str) -> bool:
    return ISOPRENOID_SPEC_RE.fullmatch(name) is not None


@dataclass(frozen=True)
class CoreOptions:
    """Options of a core: the cross-link of GMGTs (default: the one of the core type), for tetraethers with two
    bridges parallel instead of antiparallel chains, and the order in which the polyols take head groups (default:
    CoreType.head_polyols), e.g. (1, 0): the first head group at polyol 2"""
    crosslink: CrossLink | None = None
    parallel: bool = False
    heads: tuple[int, ...] | None = None

    def __str__(self) -> str:
        out = []
        if self.crosslink is not None:
            (c1, h1, p1), (c2, h2, p2) = self.crosslink.methyl, self.crosslink.backbone
            out.append(f'x{c1 + 1}:{_position(h1, p1)}-{c2 + 1}:{_position(h2, p2)}')
        if self.parallel:
            out.append('parallel')
        if self.heads is not None:
            out.append('heads=' + ','.join(str(k + 1) for k in self.heads))
        return ';'.join(out)


def format_isoprenoid_spec(core_type: str, chains: list[IsoprenoidChain], options: CoreOptions = CoreOptions()) -> str:
    """e.g. GDGT(40:0_40:0(2cp)), GDGT(40:0(cp7)_40:0(cp7');parallel)"""
    suffix = str(options)
    return f'{core_type}({"_".join(map(str, chains))}{";" + suffix if suffix else ""})'


def _parse_chain(chain: str) -> IsoprenoidChain:
    match = _CHAIN_RE.fullmatch(chain.strip())
    if match is None:
        raise ValueError(f'chain "{chain}" must have the form 40:0 or 40:1(2cp,OH)')
    out = IsoprenoidChain(n_carbons=int(match.group(1)), n_double_bonds=int(match.group(2)))
    mods = match.group(3)
    positioned: dict[str, list] = {'rings': [], 'hydroxy': [], 'methyls': [], 'double_bonds': []}
    for mod in (mods.split(',') if mods else []):
        mod = mod.strip()
        if match_mod := _POSITIONED_RE.fullmatch(mod):
            kind, p, half = match_mod.group(1), int(match_mod.group(2)), len(match_mod.group(3))
            if kind in RING_SPANS:
                positioned['rings'].append((kind, half, p))
            else:
                positioned[{'OH': 'hydroxy', 'Me': 'methyls', 'db': 'double_bonds'}[kind]].append((half, p))
            continue
        match_mod = _MODIFICATION_RE.fullmatch(mod)
        if match_mod is None:
            raise ValueError(f'modification "{mod}" must be cp, ch or OH with an optional count (e.g. 2cp) or cp, ch, '
                             f'OH, Me or db at a position (e.g. cp7, OH3\')')
        count = int(match_mod.group(1) or 1)
        attr = {'cp': 'n_cyclopentanes', 'ch': 'n_cyclohexanes', 'OH': 'n_hydroxy'}[match_mod.group(2)]
        setattr(out, attr, getattr(out, attr) + count)
    for attr, values in positioned.items():
        setattr(out, attr, tuple(values))
    if len(out.double_bonds) > out.n_double_bonds:
        raise ValueError(f'chain "{chain}" has more double bonds at positions than double bonds')
    return out


def _parse_options(options: list[str], core_type: str) -> CoreOptions:
    crosslink, parallel, heads = None, False, None
    n_polyols = len(CORE_TYPES[core_type].polyols)
    for option in options:
        option = option.strip()
        if m := _CROSSLINK_RE.fullmatch(option):
            crosslink = CrossLink(methyl=(int(m[1]) - 1, len(m[3]), int(m[2])),
                                  backbone=(int(m[4]) - 1, len(m[6]), int(m[5])))
        elif option == 'parallel' and core_type in TWO_BRIDGE_CORES:
            parallel = True
        elif (m := re.fullmatch(r'heads=([\d,]+)', option))                 and sorted(heads := tuple(int(k) - 1 for k in m[1].split(','))) == list(range(n_polyols)):
            pass
        else:
            raise ValueError(f'unknown option "{option}" of {core_type} (cross-link like x2:15-1:14, parallel or the '
                             f'order of the polyols for head groups like heads=2,1)')
    return CoreOptions(crosslink, parallel, heads)


def parse_isoprenoid_spec(spec: str) -> tuple[str, list[IsoprenoidChain], CoreOptions]:
    """'GDGT(40:0(cp7)_40:0;parallel)' --> ('GDGT', [IsoprenoidChain(40, rings=(('cp', 0, 7),)), IsoprenoidChain(40)],
    CoreOptions(parallel=True))"""
    match = ISOPRENOID_SPEC_RE.fullmatch(spec.strip())
    if match is None:
        raise ValueError(f'"{spec}" is not an isoprenoid core, use e.g. GDGT(40:0_40:0(2cp)) with one of the types '
                         f'{", ".join(CORE_TYPES)}')
    core_type = match.group(1)
    chain_part, *options = match.group(2).split(';')
    chains = [_parse_chain(chain) for chain in chain_part.split('_')]
    n_chains = len(CORE_TYPES[core_type].chains)
    if len(chains) != n_chains:
        raise ValueError(f'{core_type} has {n_chains} chain(s), got {len(chains)}')
    for chain in chains:
        if chain.n_carbons % ISOPRENE_CARBONS and core_type not in _TRUNCATABLE:
            raise ValueError(f'isoprenoid chains of {core_type} must have a multiple of 5 carbon atoms, '
                             f'got {chain.n_carbons}')
    return core_type, chains, _parse_options(options, core_type)


def parse_isoprenoid_spec_chains(spec: str) -> tuple[str, list[IsoprenoidChain]]:
    """'GDGT(40:0_40:0(2cp))' --> ('GDGT', [IsoprenoidChain(40), IsoprenoidChain(40, n_cyclopentanes=2)])"""
    core_type, chains, _ = parse_isoprenoid_spec(spec)
    return core_type, chains


@dataclass
class _Half:
    positions: dict[int, int] = field(default_factory=dict)  # position (counted from C1) --> atom
    methyls: dict[int, int] = field(default_factory=dict)  # position of the branched carbon --> methyl carbon

    @property
    def head(self) -> int:
        return self.positions[min(self.positions)]

    @property
    def tail(self) -> int:
        return self.positions[max(self.positions)]

    def segment(self, start: int, stop: int) -> list[int] | None:
        """Atoms at positions start to stop, None if one of them does not exist"""
        if not all(p in self.positions for p in range(start, stop + 1)):
            return None
        return [self.positions[p] for p in range(start, stop + 1)]


def _carbon(rw: RWMol) -> int:
    return rw.AddAtom(Chem.Atom(6))


def _add_half(rw: RWMol, n_units: int, n_removed: int = 0) -> _Half:
    """Half with n_units isoprene units, the first n_removed carbons (see _TRUNCATION_ORDER) are left out"""
    removed = _TRUNCATION_ORDER[:n_removed]
    half, previous = _Half(), None
    for position in range(1, n_units * UNIT_BACKBONE + 1):
        if position in removed:
            continue
        atom = _carbon(rw)
        if previous is not None:
            rw.AddBond(previous, atom, Chem.BondType.SINGLE)
        half.positions[position] = previous = atom
        if position % UNIT_BACKBONE == 3 and ('methyl', position) not in removed:
            half.methyls[position] = _carbon(rw)
            rw.AddBond(atom, half.methyls[position], Chem.BondType.SINGLE)
    return half


def _ring_atoms(half: _Half, p: int, span: int) -> list[int] | None:
    """Atoms of a ring from the methyl of the branched carbon at position p to the backbone carbon span positions
    further (the methyl first, the carbon it bonds to last), None if the half has no such ring"""
    segment = half.segment(p, p + span)
    if segment is None or p not in half.methyls:
        return None
    return [half.methyls[p]] + segment


def _close_ring(rw: RWMol, ring: list[int], in_ring: set[int]) -> None:
    rw.AddBond(ring[0], ring[-1], Chem.BondType.SINGLE)
    in_ring.update(ring)


def _place_rings(rw: RWMol, halves: list[_Half], chain: IsoprenoidChain, in_ring: set[int]) -> list[tuple[str, int, int]]:
    """Rings close between the methyl of a branched carbon and a backbone carbon 3 (cyclopentane) or 4
    (cyclohexane) positions further, returns the rings placed as (kind, half, position)"""
    n_positions = max(halves[0].positions)
    out = []
    for n_rings, span, first_positions, name in ((chain.n_cyclohexanes, 4, [11], 'cyclohexane'),
                                                 (chain.n_cyclopentanes, 3, [7, 3], 'cyclopentane')):
        positions = first_positions + [p for p in range(11, n_positions, UNIT_BACKBONE) if p not in first_positions]
        placed = 0
        for h, half, p in ((h, half, p) for p in positions for h, half in enumerate(halves)):
            if placed == n_rings:
                break
            ring = _ring_atoms(half, p, span)
            if ring is None or in_ring & set(ring):
                continue
            _close_ring(rw, ring, in_ring)
            out.append(('ch' if span == 4 else 'cp', h, p))
            placed += 1
        if placed < n_rings:
            raise ValueError(f'could only place {placed} of {n_rings} {name} ring(s) in a chain with '
                             f'{chain.n_carbons} carbon atoms')
    return out


def _branched_positions(halves: list[_Half]) -> list[tuple[int, _Half, int]]:
    """Branched positions alternating between the halves (C3 of the first, C3 of the second half, C7, ...)"""
    positions = sorted({p for half in halves for p in half.methyls})
    return [(h, half, p) for p in positions for h, half in enumerate(halves) if p in half.methyls]


def _can_take_group(rw: RWMol, idx: int) -> bool:
    """Whether a backbone carbon can take a hydroxyl or methyl group (sp3 carbon with an H)"""
    atom = rw.GetAtomWithIdx(idx)
    return atom.GetDegree() < 4 and not any(b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds())


def _can_take_double_bond(rw: RWMol, idx: int, in_ring: set[int]) -> bool:
    """Whether a backbone carbon can be part of a C=C double bond (not in a ring, not bonded to an O)"""
    return idx not in in_ring and _can_take_group(rw, idx) and not any(
        nb.GetSymbol() == 'O' for nb in rw.GetAtomWithIdx(idx).GetNeighbors())


def _place_hydroxy(rw: RWMol, halves: list[_Half], chain: IsoprenoidChain) -> list[tuple[int, int]]:
    """Hydroxyl groups given as a number, returns them as (half, position)"""
    out = []
    for h, half, p in _branched_positions(halves):
        if len(out) == chain.n_hydroxy:
            break
        atom = half.positions.get(p)
        if atom is None or not _can_take_group(rw, atom):
            continue
        rw.AddBond(atom, rw.AddAtom(Chem.Atom(8)), Chem.BondType.SINGLE)
        out.append((h, p))
    if len(out) < chain.n_hydroxy:
        raise ValueError(f'could only place {len(out)} of {chain.n_hydroxy} hydroxyl group(s) in a chain with '
                         f'{chain.n_carbons} carbon atoms')
    return out


def _place_double_bonds(rw: RWMol, halves: list[_Half], chain: IsoprenoidChain, in_ring: set[int]
                        ) -> list[tuple[int, int]]:
    """Double bonds given as a number, returns them as (half, p) for the double bond between p and p + 1"""
    n_double_bonds = chain.n_double_bonds - len(chain.double_bonds)  # those without position
    out = []
    for h, half, p in _branched_positions(halves):
        if len(out) == n_double_bonds:
            break
        segment = half.segment(p - 1, p)
        if segment is not None and all(_can_take_double_bond(rw, idx, in_ring) for idx in segment):
            rw.GetBondBetweenAtoms(*segment).SetBondType(Chem.BondType.DOUBLE)
            out.append((h, p - 1))
    if len(out) < n_double_bonds:
        raise ValueError(f'could only place {len(out)} of {n_double_bonds} double bond(s) in a chain with '
                         f'{chain.n_carbons} carbon atoms')
    return out


def _place_positioned(rw: RWMol, halves: list[_Half], chain: IsoprenoidChain, in_ring: set[int]) -> None:
    """Modifications at explicit positions (before those without position)"""
    def atom_at(half: int, p: int, what: str) -> int:
        if half >= len(halves) or p not in halves[half].positions:
            raise ValueError(f'{what} at C{_position(half, p)} is outside the chain {chain}')
        return halves[half].positions[p]

    for kind, h, p in chain.rings:
        ring = _ring_atoms(halves[h], p, RING_SPANS[kind]) if h < len(halves) else None
        if ring is None:
            raise ValueError(f'ring {kind}{_position(h, p)} does not fit into the chain {chain}')
        if in_ring & set(ring):
            raise ValueError(f'ring {kind}{_position(h, p)} overlaps another ring')
        _close_ring(rw, ring, in_ring)
    for element, sites, what in ((6, chain.methyls, 'methyl group'), (8, chain.hydroxy, 'hydroxyl group')):
        for h, p in sites:
            rw.AddBond(atom_at(h, p, what), rw.AddAtom(Chem.Atom(element)), Chem.BondType.SINGLE)
    for h, p in chain.double_bonds:
        a, b = atom_at(h, p, 'double bond'), atom_at(h, p + 1, 'double bond')
        rw.GetBondBetweenAtoms(a, b).SetBondType(Chem.BondType.DOUBLE)


def _add_chain(rw: RWMol, chain: IsoprenoidChain, kind: str, in_ring: set[int]) -> tuple[list[_Half], IsoprenoidChain]:
    """Add a chain with its modifications, the halves are in the order of the anchors. Returns the halves and the
    chain with all modifications at positions (those given as numbers where they were placed)"""
    n_units = math.ceil(chain.n_carbons / ISOPRENE_CARBONS)
    n_removed = n_units * ISOPRENE_CARBONS - chain.n_carbons
    min_units = 1 if kind == 'single' else 2
    if n_units < min_units:
        raise ValueError(f'{kind} chains need at least {min_units * ISOPRENE_CARBONS} carbon atoms, '
                         f'got {chain.n_carbons}')
    if kind == 'single':
        halves = [_add_half(rw, n_units, n_removed)]
    else:
        halves = [_add_half(rw, n) for n in ((n_units + 1) // 2, n_units // 2)]
        joined = [half.tail for half in halves] if kind == 'bridge' else [half.head for half in halves]
        rw.AddBond(*joined, Chem.BondType.SINGLE)
    _place_positioned(rw, halves, chain, in_ring)
    rings = _place_rings(rw, halves, chain, in_ring)
    hydroxy = _place_hydroxy(rw, halves, chain)
    double_bonds = _place_double_bonds(rw, halves, chain, in_ring)
    positioned = IsoprenoidChain(n_carbons=chain.n_carbons, n_double_bonds=chain.n_double_bonds,
                            rings=chain.rings + tuple(rings), hydroxy=chain.hydroxy + tuple(hydroxy),
                            methyls=chain.methyls, double_bonds=chain.double_bonds + tuple(double_bonds))
    return halves, positioned


def _add_polyol(rw: RWMol, polyol: str, map_number: int) -> list[int]:
    """Add glycerol, butanetriol or pentanetriol with a placeholder at the free O, returns the two O atoms the chains
    bond to"""
    c1, c2, c3 = _carbon(rw), _carbon(rw), _carbon(rw)
    rw.AddBond(c1, c2, Chem.BondType.SINGLE)
    rw.AddBond(c2, c3, Chem.BondType.SINGLE)
    os = []
    for c in (c1, c2, c3):
        os.append(rw.AddAtom(Chem.Atom(8)))
        rw.AddBond(c, os[-1], Chem.BondType.SINGLE)
    add_head_placeholder(rw, os[0], map_number)
    if polyol == 'glycerol':
        # sn-1 is free, chains at sn-3 (primary) and sn-2 (secondary)
        return [os[2], os[1]]
    # C1 is free, chains at C2 and C3, C4 (and C5) form a methyl (ethyl) group
    previous = c3
    for _ in range({'butanetriol': 1, 'pentanetriol': 2}[polyol]):
        new = _carbon(rw)
        rw.AddBond(previous, new, Chem.BondType.SINGLE)
        previous = new
    return [os[1], os[2]]


def _add_crosslink(rw: RWMol, chain_halves: list[list[_Half]], crosslink: CrossLink) -> tuple[int, int]:
    (c1, h1, p1), (c2, h2, p2) = crosslink.methyl, crosslink.backbone
    methyl = chain_halves[c1][h1].methyls.get(p1)
    backbone = chain_halves[c2][h2].positions.get(p2)
    if methyl is None or backbone is None:
        raise ValueError(f'the chains are too short for the cross-link (methyl of C{p1}, C{p2})')
    if not (_can_take_group(rw, methyl) and _can_take_group(rw, backbone)):
        raise ValueError(f'the cross-link (methyl of C{p1}, C{p2}) collides with a ring or double bond')
    rw.AddBond(methyl, backbone, Chem.BondType.SINGLE)
    return methyl, backbone


@dataclass
class _Assembly:
    rw: RWMol
    core_type: str
    options: CoreOptions
    chains: list[IsoprenoidChain]  # with all modifications at positions
    chain_halves: list[list[_Half]]
    chain_layouts: list[ChainLayout]
    in_ring: set[int]


def isoprenoid_spec_mol(spec: str) -> Mol:
    """Core with Fr placeholders (marked by atom map numbers in the order in which head groups are attached)"""
    mol = _assemble(spec).rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def _assemble(spec: str) -> _Assembly:
    core_type, chains, options = parse_isoprenoid_spec(spec)
    layout = CORE_TYPES[core_type]
    chain_layouts = list(layout.chains)
    if options.parallel:
        # the bridges exchange their anchors at the second polyol
        (a1, b1), (a2, b2) = (c.anchors for c in chain_layouts)
        chain_layouts = [ChainLayout('bridge', (a1, b2), 'biphytanyl'), ChainLayout('bridge', (a2, b1), 'biphytanyl')]
    rw = RWMol()
    head_order = list(options.heads) if options.heads else [k for k in layout.head_polyols if k < len(layout.polyols)]
    polyols = [_add_polyol(rw, polyol, head_order.index(k) + 1) for k, polyol in enumerate(layout.polyols)]
    map_number = len(polyols)
    chain_halves, positioned, in_ring = [], [], set()
    for chain, chain_layout in zip(chains, chain_layouts):
        if chain_layout.kind == 'single' and any(h for *_, h, _ in (*chain.rings, *chain.hydroxy, *chain.methyls,
                                                                     *chain.double_bonds)):
            raise ValueError(f'chain {chain} has only one half')
        halves, chain = _add_chain(rw, chain, chain_layout.kind, in_ring)
        chain_halves.append(halves)
        positioned.append(chain)
        for half, anchor in zip(halves, chain_layout.anchors):
            if anchor == 'OH':
                o = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(half.head, o, Chem.BondType.SINGLE)
                map_number += 1
                add_head_placeholder(rw, o, map_number)
            elif anchor is not None:
                polyol, k = anchor
                rw.AddBond(half.head, polyols[polyol][k], Chem.BondType.SINGLE)
    crosslink = options.crosslink or layout.crosslink
    if crosslink is not None:
        # the atoms of the cross-link cannot take double bonds (like atoms in rings)
        in_ring.update(_add_crosslink(rw, chain_halves, crosslink))
    return _Assembly(rw, core_type, options, positioned, chain_halves, chain_layouts, in_ring)


# order of the sites of modifications of the whole core given as numbers (core_double_bonds, core_hydroxy and
# core_methyls of build_lipid, the prefixes Di-uns-, OH-, Homo-Me- of ArchLips names): (anchor of the half
# (polyol, O of the polyol as in CORE_TYPES, e.g. (0, 1) is sn-2 of glycerol 1), position); a site is skipped if its
# atoms cannot take the modification. The orders reproduce most regioisomers of the ArchLips library (built from the
# unmodified isomer): 106 of 164 unsaturated, 33 of 45 hydroxylated and 143 of 169 methylated tetraethers
CORE_MODIFICATION_SITES: dict[str, list[tuple[tuple[int, int], int]]] = {
    'OH': [((0, 1), 3), ((1, 1), 3), ((0, 0), 3), ((1, 0), 3)],
    'Me': [((0, 1), 13), ((1, 1), 13), ((1, 0), 13), ((0, 0), 13)],
    'db': [((0, 0), 2), ((0, 1), 2), ((0, 1), 6), ((0, 0), 6), ((0, 0), 10), ((0, 0), 14), ((0, 1), 10), ((0, 1), 14),
           ((1, 1), 10), ((1, 1), 14), ((1, 1), 2), ((1, 1), 6), ((1, 0), 14), ((1, 0), 6), ((1, 0), 2), ((1, 0), 10)],
}
# double bonds: positions tried in all halves (chain by chain) after the sites of CORE_MODIFICATION_SITES, e.g. for
# GMGTs whose sites are taken by rings and the cross-link (ArchLips has hydroxyl and methyl groups only at the sites)
CORE_MODIFICATION_FALLBACK: dict[str, list[int]] = {'db': [2, 6, 10, 14]}
_CORE_MODIFICATION_NAMES: dict[str, str] = {'OH': 'hydroxyl group', 'Me': 'methyl group', 'db': 'double bond'}


# SIMPLIFY: re-implements the placement loops of _place_hydroxy / _place_double_bonds with its own site list; one
#   _place(kind, candidates) for the branched positions and CORE_MODIFICATION_SITES (rebuild the chains with
#   dataclasses.replace)
def add_core_modifications(spec: str, double_bonds: int = 0, hydroxy: int = 0, methyls: int = 0) -> str:
    """Spec with modifications of the whole core at the sites of CORE_MODIFICATION_SITES (hydroxyl groups, then methyl
    groups, then double bonds) and all modifications at positions; raises ValueError if they do not fit"""
    if not (double_bonds or hydroxy or methyls):
        return spec
    a = _assemble(spec)
    sites = {anchor: (j, h) for j, chain_layout in enumerate(a.chain_layouts)
             for h, anchor in enumerate(chain_layout.anchors) if isinstance(anchor, tuple)}
    # double bonds and methyl groups only in biphytanyl chains (tetraethers), single chains (archaeol) get them with
    # their chains (core_chains of build_lipid)
    bridges = {j for j, chain_layout in enumerate(a.chain_layouts) if chain_layout.kind == 'bridge'}
    added: dict[str, list[list[tuple[int, int]]]] = {kind: [[] for _ in a.chains] for kind in CORE_MODIFICATION_SITES}
    for kind, n in (('OH', hydroxy), ('Me', methyls), ('db', double_bonds)):
        placed = 0
        candidates = [(*sites[anchor], p) for anchor, p in CORE_MODIFICATION_SITES[kind] if anchor in sites]
        candidates += [(j, h, p) for j, halves in enumerate(a.chain_halves) for h in range(len(halves))
                       for p in CORE_MODIFICATION_FALLBACK.get(kind, []) if (j, h, p) not in candidates]
        for j, h, p in candidates:
            if placed == n:
                break
            if kind != 'OH' and j not in bridges:
                continue
            half = a.chain_halves[j][h]
            atom = half.positions.get(p)
            if atom is None:
                continue
            if kind == 'db':
                other = half.positions.get(p + 1)
                if other is None or not all(_can_take_double_bond(a.rw, idx, a.in_ring) for idx in (atom, other)):
                    continue
                a.rw.GetBondBetweenAtoms(atom, other).SetBondType(Chem.BondType.DOUBLE)
            else:
                if not _can_take_group(a.rw, atom):
                    continue
                a.rw.AddBond(atom, a.rw.AddAtom(Chem.Atom(8 if kind == 'OH' else 6)), Chem.BondType.SINGLE)
            added[kind][j].append((h, p))
            placed += 1
        if placed < n:
            raise ValueError(f'could only place {placed} of {n} {_CORE_MODIFICATION_NAMES[kind]}(s) in {spec}')
    chains = [IsoprenoidChain(n_carbons=c.n_carbons, n_double_bonds=c.n_double_bonds + len(added['db'][j]),
                         rings=c.rings, hydroxy=c.hydroxy + tuple(added['OH'][j]),
                         methyls=c.methyls + tuple(added['Me'][j]), double_bonds=c.double_bonds + tuple(added['db'][j]))
              for j, c in enumerate(a.chains)]
    return format_isoprenoid_spec(a.core_type, chains, a.options)


# ---------------------------------------------------------------------------------------------------------------------
# isoprenoid chains on other pieces (archaeol chains given as core_chains, quinones, dimeric archaeols)
# ---------------------------------------------------------------------------------------------------------------------
_ISOPRENOID_CHAIN_RE = re.compile(r'C?(\d+):(\d+)(?:\((OH|Me)\))?')
# positions of the modifications of isoprenoid chains in the notation of ArchLips, e.g. 20:0(OH): OH at the first
# branched carbon (C3), 20:0(Me): methyl group two carbons further (C5)
CHAIN_MODIFICATION_POSITIONS: dict[str, int] = {'OH': 3, 'Me': 5}


def parse_isoprenoid_chains(text: str, in_units: bool = False) -> list[IsoprenoidChain]:
    """Isoprenoid chains in the notation of ArchLips separated by _, e.g. '20:1_25:0(OH)' (core_chains of archaeols)
    or, in_units, in isoprene units, e.g. '7:7' (side chains of quinones); 0:0 is an empty chain"""
    text = text.strip()
    if text.startswith('(') and text.endswith(')'):
        text = text[1:-1]
    out = []
    for part in text.split('_'):
        m = _ISOPRENOID_CHAIN_RE.fullmatch(part.strip())
        if m is None:
            raise ValueError(f'chain "{part}" must have the form 20:1, 25:0(OH) or 20:2(Me)')
        n, db, mod = int(m[1]) * (ISOPRENE_CARBONS if in_units else 1), int(m[2]), m[3]
        if n % ISOPRENE_CARBONS:
            raise ValueError(f'isoprenoid chains must have a multiple of 5 carbon atoms, got {n}')
        position = ((0, CHAIN_MODIFICATION_POSITIONS[mod]),) if mod else ()
        out.append(IsoprenoidChain(n_carbons=n, n_double_bonds=db, hydroxy=position if mod == 'OH' else (),
                              methyls=position if mod == 'Me' else ()))
    return out


def format_isoprenoid_chains(chains: list[IsoprenoidChain], in_units: bool = False) -> str:
    """Inverse of parse_isoprenoid_chains (for chains without other modifications)"""
    parts = []
    for c in chains:
        mod = '(OH)' if c.hydroxy else '(Me)' if c.methyls else ''
        n = c.n_carbons // ISOPRENE_CARBONS if in_units else c.n_carbons
        parts.append(f'{n}:{c.n_double_bonds}{mod}')
    return '_'.join(parts)


def attach_isoprenoid_chains(template: str, chains: list[IsoprenoidChain]) -> str:
    """SMILES of a template whose dummy atoms [*:k] are replaced by the isoprenoid chain k (head-to-tail, bonded with
    its C1, modifications placed as in single chains of cores), an empty chain (0 carbons) leaves an H"""
    rw = RWMol(Chem.MolFromSmiles(template))
    dummies = sorted((a for a in rw.GetAtoms() if a.GetAtomicNum() == 0), key=lambda a: a.GetAtomMapNum())
    if len(dummies) != len(chains):
        raise ValueError(f'the template has {len(dummies)} isoprenoid chain(s), got {len(chains)}')
    to_remove = []
    for dummy, chain in zip(dummies, chains):
        anchor = dummy.GetNeighbors()[0].GetIdx()
        to_remove.append(dummy.GetIdx())
        if chain.n_carbons:
            halves, _ = _add_chain(rw, chain, 'single', set())
            rw.AddBond(anchor, halves[0].head, Chem.BondType.SINGLE)
    for idx in sorted(to_remove, reverse=True):
        rw.RemoveAtom(idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return placeholder_smiles(mol)


def isoprenoid_spec_smiles(spec: str) -> str:
    return placeholder_smiles(isoprenoid_spec_mol(spec))
