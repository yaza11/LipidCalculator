"""
Describe isoprenoid cores given as structures (e.g. the cores of the ArchLips library) by their polyols and isoprenoid
chains with the explicit positions of their modifications, the inverse of isoprenoid/cores.py. Only used to import
structures (archlips_cores.build_table), the cores are then built from their descriptions.

- polyols: carbon components of at most 5 carbon atoms with at least two O (glycerol, butanetriol, pentanetriol),
  numbered from the C with the free O (C1)
- chains: the other carbon components, their ends are the carbon atoms with only one carbon neighbor that are bonded to
  an O (an ether O to a polyol or a free OH); the backbone between two ends is the longest simple path (rings close
  between a methyl and the backbone, so the path through the methyl is shorter), chains with one end run to the
  carbon farthest from it
- halves: a chain with two ends is split into two halves of whole isoprene units, positions are counted from the end
  of each half (C1 at the O)
- modifications of a half: rings (methyl of the branched carbon at position p bonded to the backbone carbon at q),
  hydroxyl groups, double bonds (between p and p + 1) and methyl groups at positions that are not branched in regular
  isoprenoid chains; methyls bonded to the backbone of another chain are cross-links
"""
import itertools
from dataclasses import dataclass, field

from rdkit import Chem
from rdkit.Chem import Mol

POLYOLS: dict[int, str] = {3: 'glycerol', 4: 'butanetriol', 5: 'pentanetriol'}
UNIT_BACKBONE: int = 4
# position of the branched (methylated) carbons in a unit, counted from the head: C3, C7, C11, ...
BRANCH_PHASE: int = 3


class NotRecognized(ValueError):
    """The structure is not an isoprenoid core of the kind isoprenoid/cores.py can build"""


@dataclass
class RecognizedHalf:
    anchor: tuple[int, int] | str | None  # (polyol, O of the polyol), 'OH' or None (hydrocarbon end)
    atoms: list[int]  # backbone atoms, from C1
    rings: list[tuple[int, int]] = field(default_factory=list)  # (branched position, backbone position) of the ring
    hydroxy: list[int] = field(default_factory=list)
    double_bonds: list[int] = field(default_factory=list)  # p: double bond between p and p + 1
    methyls: list[int] = field(default_factory=list)  # additional methyl groups (not at the branched positions)

    @property
    def n_units(self) -> int:
        return len(self.atoms) // UNIT_BACKBONE

    def position(self, atom: int) -> int | None:
        return self.atoms.index(atom) + 1 if atom in self.atoms else None


@dataclass
class RecognizedChain:
    halves: list[RecognizedHalf]

    @property
    def kind(self) -> str:
        return 'bridge' if len(self.halves) == 2 else 'single'


@dataclass
class Polyol:
    kind: str
    carbons: list[int]  # C1, C2, ...
    oxygens: list[int | None]  # O at C1, C2, C3 (None if absent)


@dataclass
class Core:
    polyols: list[Polyol]
    chains: list[RecognizedChain]
    # (chain, half, branched position) of the methyl -> (chain, half, position) of the backbone carbon
    crosslinks: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = field(default_factory=list)


def _carbon_neighbors(mol: Mol, idx: int) -> list[int]:
    return [n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors() if n.GetSymbol() == 'C']


def _components(mol: Mol) -> list[list[int]]:
    """Carbon components (connected by C-C bonds)"""
    seen, out = set(), []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'C' or atom.GetIdx() in seen:
            continue
        stack, comp = [atom.GetIdx()], []
        seen.add(atom.GetIdx())
        while stack:
            idx = stack.pop()
            comp.append(idx)
            for n in _carbon_neighbors(mol, idx):
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        out.append(sorted(comp))
    return out


def _oxygens(mol: Mol, idx: int) -> list[int]:
    return [n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors() if n.GetSymbol() == 'O']


def _polyol(mol: Mol, comp: list[int]) -> Polyol:
    """C1 is the primary carbon with the free O (or, for glycerol without free O, any primary carbon)"""
    ends = [c for c in comp if len([n for n in _carbon_neighbors(mol, c) if n in comp]) == 1]
    free = [c for c in ends if any(mol.GetAtomWithIdx(o).GetDegree() == 1 for o in _oxygens(mol, c))]
    with_o = [c for c in ends if _oxygens(mol, c)]
    start = (free or with_o or ends)[0]
    order, prev = [start], None
    while len(order) < len(comp):
        nxt = [n for n in _carbon_neighbors(mol, order[-1]) if n in comp and n not in order]
        if len(nxt) != 1:
            raise NotRecognized('branched polyol')
        order.append(nxt[0])
    oxygens = [(_oxygens(mol, c) or [None])[0] for c in order[:3]]
    return Polyol(POLYOLS[len(comp)], order, oxygens)


def _longest_path(mol: Mol, start: int, allowed: set[int], end: int | None = None) -> list[int]:
    """Longest simple path from start (to end if given) through the allowed atoms"""
    best: list[int] = []
    stack = [(start, [start])]
    while stack:
        idx, path = stack.pop()
        if (end is None or idx == end) and len(path) > len(best):
            best = path
        if idx == end:
            continue
        for n in _carbon_neighbors(mol, idx):
            if n in allowed and n not in path:
                stack.append((n, path + [n]))
    return best


def _anchor(mol: Mol, head: int, polyols: list[Polyol]) -> tuple[int, int] | str | None:
    for o in _oxygens(mol, head):
        atom = mol.GetAtomWithIdx(o)
        if atom.GetDegree() == 1:
            return 'OH'
        for k, polyol in enumerate(polyols):
            if o in polyol.oxygens:
                return k, polyol.oxygens.index(o)
    return None


def _split(path: list[int], first_units: int) -> tuple[list[int], list[int]]:
    n = first_units * UNIT_BACKBONE
    return path[:n], path[n:][::-1]


def recognize(mol: Mol) -> Core:
    """Polyols, chains with halves and their modifications (see the module docstring), raises NotRecognized"""
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    if any(a.GetSymbol() not in ('C', 'O') for a in mol.GetAtoms()):
        raise NotRecognized('only C and O atoms')
    comps = _components(mol)
    polyols, chain_comps = [], []
    for comp in comps:
        if len(comp) in POLYOLS and sum(len(_oxygens(mol, c)) for c in comp) >= 2:
            polyols.append(_polyol(mol, comp))
        else:
            chain_comps.append(comp)
    # polyols in the order of the atoms of their C1 (e.g. the order of the SMILES)
    polyols.sort(key=lambda p: p.carbons[0])

    chains: list[RecognizedChain] = []
    for comp in chain_comps:
        allowed = set(comp)
        heads = [c for c in comp if len(_carbon_neighbors(mol, c)) == 1 and _oxygens(mol, c)]
        if len(heads) == 1:
            path = _longest_path(mol, heads[0], allowed)
            chains.append(RecognizedChain([RecognizedHalf(_anchor(mol, heads[0], polyols), path)]))
            continue
        if len(heads) % 2:
            raise NotRecognized(f'chain component with {len(heads)} ends')
        # pair the ends: disjoint longest paths covering the most atoms
        best = None
        for pairing in _pairings(heads):
            paths = [_longest_path(mol, a, allowed, b) for a, b in pairing]
            if not all(paths) or len(set().union(*paths)) != sum(map(len, paths)):
                continue
            if best is None or sum(map(len, paths)) > sum(map(len, best)):
                best = paths
        if best is None:
            raise NotRecognized('ends cannot be paired')
        for path in best:
            if len(path) % UNIT_BACKBONE:
                raise NotRecognized(f'backbone of {len(path)} carbon atoms is not made of isoprene units')
            n_units = len(path) // UNIT_BACKBONE
            first, second = _split(path, (n_units + 1) // 2)
            chains.append(RecognizedChain([RecognizedHalf(_anchor(mol, first[0], polyols), first),
                                 RecognizedHalf(_anchor(mol, second[0], polyols), second)]))

    core = Core(polyols, chains)
    _modifications(mol, core)
    return core


# O of a polyol the chain anchors (polyol, k) of isoprenoid/cores.py refer to -> O of Polyol.oxygens (C1, C2, C3)
_ANCHOR_OXYGENS: dict[str, tuple[int, int]] = {'glycerol': (2, 1), 'butanetriol': (1, 2), 'pentanetriol': (1, 2)}


def to_isoprenoid_spec(core: Core) -> str:
    """Spec of isoprenoid/cores.py (e.g. GDGT(40:0(cp7)_40:0(cp7'))) that builds the described core, the polyols in
    their order in the description where the core type allows it; raises NotRecognized"""
    from LipidCalculator.structures.isoprenoid.cores import CORE_TYPES, IsoprenoidChain, \
        ChainLayout, CoreOptions, CrossLink, TWO_BRIDGE_CORES, format_isoprenoid_spec

    for core_type, layout in CORE_TYPES.items():
        if len(layout.polyols) != len(core.polyols) or len(layout.chains) != len(core.chains) \
                or (layout.crosslink is None) != (not core.crosslinks) or len(core.crosslinks) > 1:
            continue
        variants = [(list(layout.chains), False)]
        if core_type in TWO_BRIDGE_CORES:
            (a1, b1), (a2, b2) = (c.anchors for c in layout.chains)
            variants.append(([ChainLayout('bridge', (a1, b2)), ChainLayout('bridge', (a2, b1))], True))
        for chain_layouts, parallel in variants:
            for polyol_order in itertools.permutations(range(len(core.polyols))):
                if [core.polyols[i].kind for i in polyol_order] != list(layout.polyols):
                    continue
                for chain_order in itertools.permutations(range(len(core.chains))):
                    for flips in itertools.product((False, True), repeat=len(core.chains)):
                        assignment = _assign(core, chain_layouts, polyol_order, chain_order, flips)
                        if assignment is None:
                            continue
                        crosslink = None
                        if core.crosslinks:
                            (m, b), = core.crosslinks
                            crosslink = CrossLink(assignment[m[:2]] + (m[2],), assignment[b[:2]] + (b[2],))
                            if crosslink == layout.crosslink:
                                crosslink = None
                        chains = [_chain_block(core, chain_order[j], flips[j], IsoprenoidChain) for j in
                                  range(len(chain_layouts))]
                        return format_isoprenoid_spec(core_type, chains, CoreOptions(crosslink, parallel))
    raise NotRecognized('no core type of isoprenoid/cores.py has this arrangement of polyols and chains')


def _assign(core: Core, chain_layouts, polyol_order, chain_order, flips) -> dict | None:
    """(chain, half) of the description -> (chain, half) of the layout if the anchors match, else None"""
    out = {}
    for j, chain_layout in enumerate(chain_layouts):
        chain = core.chains[chain_order[j]]
        if chain.kind != chain_layout.kind:
            return None
        halves = list(range(len(chain.halves)))[::-1] if flips[j] else list(range(len(chain.halves)))
        if flips[j] and len(halves) == 1:
            return None
        if chain.kind == 'bridge':
            n_units = sum(h.n_units for h in chain.halves)
            if chain.halves[halves[0]].n_units != (n_units + 1) // 2:
                return None
        for layout_half, (h, anchor) in enumerate(zip(halves, chain_layout.anchors)):
            described = chain.halves[h].anchor
            if isinstance(anchor, tuple):
                polyol = polyol_order[anchor[0]]
                anchor = (polyol, _ANCHOR_OXYGENS[core.polyols[polyol].kind][anchor[1]])
            if described != anchor:
                return None
            out[(chain_order[j], h)] = (j, layout_half)
    return out


def _chain_block(core: Core, c: int, flip: bool, chain_block):
    chain = core.chains[c]
    halves = chain.halves[::-1] if flip else chain.halves
    rings, hydroxy, methyls, double_bonds = [], [], [], []
    for h, half in enumerate(halves):
        for p, q in half.rings:
            kind = {3: 'cp', 4: 'ch'}.get(q - p)
            if kind is None:
                raise NotRecognized(f'ring from C{p} to C{q}')
            rings.append((kind, h, p))
        hydroxy += [(h, p) for p in half.hydroxy]
        methyls += [(h, p) for p in half.methyls]
        double_bonds += [(h, p) for p in half.double_bonds]
    n_carbons = sum(half.n_units for half in halves) * 5 + len(methyls)
    return chain_block(n_carbons=n_carbons - len(methyls), n_double_bonds=len(double_bonds), rings=tuple(rings),
                       hydroxy=tuple(hydroxy), methyls=tuple(methyls), double_bonds=tuple(double_bonds))


def recognize_smiles(smiles: str) -> str:
    """Spec of isoprenoid/cores.py for a SMILES (without placeholders), raises NotRecognized"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise NotRecognized(f'invalid SMILES {smiles}')
    return to_isoprenoid_spec(recognize(mol))


def _pairings(items: list[int]):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for i, other in enumerate(rest):
        for tail in _pairings(rest[:i] + rest[i + 1:]):
            yield [(first, other)] + tail


def _modifications(mol: Mol, core: Core) -> None:
    where: dict[int, tuple[int, int, int]] = {}  # backbone atom -> (chain, half, position)
    for c, chain in enumerate(core.chains):
        for h, half in enumerate(chain.halves):
            for p, atom in enumerate(half.atoms, 1):
                where[atom] = (c, h, p)
    backbone_bonds = {frozenset((a, b)) for chain in core.chains for half in chain.halves
                      for a, b in zip(half.atoms, half.atoms[1:])}
    # the bond between the halves of a bridge
    backbone_bonds |= {frozenset((chain.halves[0].atoms[-1], chain.halves[1].atoms[-1]))
                       for chain in core.chains if chain.kind == 'bridge'}
    for atom, (c, h, p) in where.items():
        half = core.chains[c].halves[h]
        for o in _oxygens(mol, atom):
            if mol.GetAtomWithIdx(o).GetDegree() == 1 and not (p == 1 and half.anchor == 'OH'):
                half.hydroxy.append(p)
        if p % UNIT_BACKBONE == BRANCH_PHASE and p != len(half.atoms) \
                and not any(n not in where for n in _carbon_neighbors(mol, atom)):
            raise NotRecognized(f'no methyl at the branched C{p}')
    # side carbons: methyls (bonded to one backbone carbon), rings and cross-links (methyl of a branched carbon bonded
    # to a second backbone carbon)
    side = {n for atom in where for n in _carbon_neighbors(mol, atom) if n not in where}
    for n in side:
        if _oxygens(mol, n):
            raise NotRecognized('side group is not a methyl')
        bonded = _carbon_neighbors(mol, n)
        if any(m not in where for m in bonded) or len(bonded) > 2:
            raise NotRecognized('side group is not a methyl')
        branched = [m for m in bonded if where[m][2] % UNIT_BACKBONE == BRANCH_PHASE]
        if len(bonded) == 1:
            c, h, p = where[bonded[0]]
            half = core.chains[c].halves[h]
            if p % UNIT_BACKBONE != BRANCH_PHASE:
                half.methyls.append(p)
            elif p == len(half.atoms) - 1:
                pass  # isopropyl end of a chain with one end
            continue
        if not branched:
            raise NotRecognized('ring or cross-link without a branched carbon')
        # the methyl belongs to the branched carbon nearer to the head (rings close towards the centre)
        owner = min(branched, key=lambda m: where[m][2]) if len(branched) == 2 else branched[0]
        target = next(m for m in bonded if m != owner)
        (c, h, p), (c2, h2, q) = where[owner], where[target]
        if (c2, h2) == (c, h):
            core.chains[c].halves[h].rings.append((p, q))
        else:
            core.crosslinks.append(((c, h, p), (c2, h2, q)))
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if frozenset((a, b)) not in backbone_bonds:
            raise NotRecognized('double bond outside the backbone')
        (c, h, p), (_, h2, q) = where[a], where[b]
        if h != h2:
            raise NotRecognized('double bond between the halves')
        core.chains[c].halves[h].double_bonds.append(min(p, q))
    for chain in core.chains:
        for half in chain.halves:
            for lst in (half.rings, half.hydroxy, half.double_bonds, half.methyls):
                lst.sort()
