"""
MS2 fragments of lipids explained by the cleavage of the linkages between their building blocks.

The molecule of a Lipid (Lipid.mol, atoms tagged with the piece they come from) is split at its linkages: bridging
O atoms (ester, ether, glycosidic and phosphoester O) and amide N atoms that are not part of a small ring. What remains
are the units: head group parts (e.g. ethanolamine and phosphate of PE, each sugar), the backbone (glycerol) and the
chains (acyl, alkyl, isoprenoid).

A fragment ion keeps a connected set of units. Every linkage between kept and lost units is cleaved (at most
max_cleavages), its heteroatom goes with either side and up to one H per cleavage moves between the sides. The ion
carries the charge of the adduct (NH4+ may lose NH3, the formate/acetate of negative adducts may leave as acid) and can
lose water. Fragments are ranked by their complexity (cleavages + water losses + adduct changes): the simpler, the more
likely the explanation.
"""
import bisect
import logging
from collections import Counter
from dataclasses import dataclass, field

from rdkit import Chem

from LipidCalculator.chemistry.adduct import Adduct
from LipidCalculator.chemistry.composition import Composition, hill_formula
from LipidCalculator.formulas.element_bounds import tolerance_da
from LipidCalculator.structures.build import PIECE_NAME_PROP, PIECE_ROLE_PROP

logger = logging.getLogger(__name__)

# heteroatoms in rings up to this size are not linkages (sugar ring O), larger rings are (GDGT macrocycles)
MAX_RING_SIZE_KEPT: int = 8
# lipids with more units are not split (the number of fragments grows with 2 ** units)
MAX_UNITS: int = 18
# carbocations from C-C cleavages within chains (e.g. C9H15+ of isoprenoid chains): less specific than cleavages of
# linkages, so they rank after them
MIN_HYDROCARBON_C: int = 3
HYDROCARBON_COMPLEXITY: int = 3
HYDROCARBON_RULE_PREFIX: str = 'hydrocarbon ion'

PERIODIC_TABLE = Chem.GetPeriodicTable()

Counts = dict[str, int]

# alternative charge carriers of an adduct: (formula of the carrier, neutral lost from the adduct)
CARRIER_ALTERNATIVES: dict[str, list[tuple[Counts, str]]] = {
    '[M+NH4]+': [({'H': 1, '+': 1}, 'NH3')],
    # the metal leaves with the neutral part as salt (R-ONa instead of R-OH), the fragment is protonated or carries
    # its own charge (choline)
    '[M+Na]+': [({'H': 1, '+': 1}, 'Na+ as salt')],
    '[M+K]+': [({'H': 1, '+': 1}, 'K+ as salt')],
    '[M+HCOO]-': [({'H': -1, '-': 1}, 'HCOOH')],
    '[M+CH3COO]-': [({'H': -1, '-': 1}, 'CH3COOH')],
}

# names of the loss of a single chain (label, O of the linkage lost with it, H moved to it)
CHAIN_LOSS_NAMES: dict[tuple[str, int, int], str] = {
    ('acyl', 1, 1): 'fatty acid',
    ('acyl', 0, -1): 'ketene',
    ('acyl', 1, -1): 'acid - H2',
    ('alkyl', 0, -1): 'alkene',
    ('alkyl', 1, 1): 'alcohol',
    ('alkyl', 0, 1): 'alkane',
}


@dataclass(frozen=True)
class Unit:
    """Part of the molecule between linkages. label: chain-independent name ('acyl', 'alkyl', 'backbone', 'phosphate',
    'sulfate' or '<head piece>:<formula>'), piece: head group the unit belongs to (None for units of the core)"""
    label: str
    counts: tuple[tuple[str, int], ...]
    piece: str | None = None
    chain_formula: str | None = None  # formula for chains (to tell chains apart in labels of single compounds)


@dataclass(frozen=True)
class Linkage:
    """Bridging heteroatom between two units"""
    counts: tuple[tuple[str, int], ...]
    units: tuple[int, int]


@dataclass
class Decomposition:
    units: list[Unit]
    linkages: list[Linkage]
    piece_sizes: Counter = field(default_factory=Counter)  # number of units per head piece


@dataclass(frozen=True)
class Candidate:
    """Fragment ion of a precursor ion. rule: chain-independent description (the same for all species of a class),
    label: human readable (the rule with the chains of the compound), lost_formula: atoms of the molecule (without
    the adduct) that are not part of the ion"""
    mz: float
    ion_formula: str
    rule: str
    label: str
    lost_formula: str
    complexity: int
    n_cleavages: int
    n_water: int
    carrier_lost: str | None
    h_shift: int


@dataclass
class Explanation:
    mz: float
    relative_intensity: float
    candidate: Candidate | None
    error_mda: float | None = None
    annotation: str | None = None  # label given by the library (cross-check only)


def _add(a: Counter, b) -> None:
    for k, v in (b.items() if isinstance(b, dict) else b):
        a[k] += v


def _atom_counts(mol: Chem.Mol, idcs) -> Counter:
    counts = Counter()
    for i in idcs:
        atom = mol.GetAtomWithIdx(i)
        counts[atom.GetSymbol()] += 1
        if h := atom.GetTotalNumHs():
            counts['H'] += h
    return counts


def _small_ring_atoms(mol: Chem.Mol) -> set[int]:
    return {i for ring in mol.GetRingInfo().AtomRings() if len(ring) <= MAX_RING_SIZE_KEPT for i in ring}


def _is_carbonyl_c(atom: Chem.Atom) -> bool:
    return atom.GetSymbol() == 'C' and any(
        b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == 'O' for b in atom.GetBonds())


def find_linkages(mol: Chem.Mol) -> list[int]:
    """Indices of the bridging heteroatoms: O with two heavy neighbours (ester, ether, glycosidic, phosphoester) and
    amide N, not in rings up to MAX_RING_SIZE_KEPT and not next to another linkage"""
    in_small_ring = _small_ring_atoms(mol)
    candidates = []
    for atom in mol.GetAtoms():
        if atom.GetIdx() in in_small_ring or atom.GetDegree() != 2 or atom.GetFormalCharge() != 0:
            continue
        if atom.GetSymbol() == 'O' and all(b.GetBondType() == Chem.BondType.SINGLE for b in atom.GetBonds()):
            candidates.append(atom.GetIdx())
        elif atom.GetSymbol() == 'N' and any(_is_carbonyl_c(n) for n in atom.GetNeighbors()):
            candidates.append(atom.GetIdx())
    linkers = set(candidates)
    return [i for i in candidates if not any(n.GetIdx() in linkers for n in mol.GetAtomWithIdx(i).GetNeighbors())]


def _unit_label(mol: Chem.Mol, idcs: list[int], counts: Counter) -> tuple[str, str | None]:
    """(label, head piece) of the unit made of the atoms idcs"""
    roles = Counter(mol.GetAtomWithIdx(i).GetProp(PIECE_ROLE_PROP) if mol.GetAtomWithIdx(i).HasProp(PIECE_ROLE_PROP)
                    else 'core' for i in idcs)
    heads = [r for r in roles if r.startswith('head')]
    if heads:
        role = max(heads, key=lambda r: roles[r])
        piece = next(mol.GetAtomWithIdx(i).GetProp(PIECE_NAME_PROP) for i in idcs
                     if mol.GetAtomWithIdx(i).GetProp(PIECE_ROLE_PROP) == role)
        return f'{piece}:{hill_formula(counts)}', piece
    if counts['P']:  # phosphates of cores (e.g. bisphosphatidylglycerol)
        return 'phosphate', None
    if counts['S'] and not counts['C']:
        return 'sulfate', None
    carbonyl = any(_is_carbonyl_c(mol.GetAtomWithIdx(i)) for i in idcs)
    if roles['chain']:
        # heteroatoms of the core other than the O of an acyl carbonyl group: sphingoid base with its chain (the first
        # C atoms of ether and acyl chains are part of the core piece)
        n_core_hetero = sum(1 for i in idcs if (a := mol.GetAtomWithIdx(i)).GetSymbol() != 'C'
                            and a.GetProp(PIECE_ROLE_PROP) == 'core') - (1 if carbonyl else 0)
        if n_core_hetero > 0:
            return 'backbone', None
        return ('acyl' if carbonyl else 'alkyl'), None
    if counts['C'] >= 8:  # isoprenoid chains are part of the core
        return ('acyl' if carbonyl else 'alkyl'), None
    return 'backbone', None


def find_amine_bonds(mol: Chem.Mol) -> list[tuple[int, int]]:
    """C-N bonds between an amine N (not amide, not in a ring) with methyl groups and its other C neighbours, e.g. the
    loss of trimethylamine from choline or of the trimethylammonium of DGTS"""
    in_small_ring = _small_ring_atoms(mol)
    bonds = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != 'N' or atom.GetIdx() in in_small_ring or atom.GetIsAromatic():
            continue
        nbrs = list(atom.GetNeighbors())
        if any(_is_carbonyl_c(n) or n.GetSymbol() != 'C' for n in nbrs):
            continue
        methyls = [n for n in nbrs if n.GetDegree() == 1]
        if not methyls:
            continue
        bonds += [(atom.GetIdx(), n.GetIdx()) for n in nbrs if n.GetDegree() > 1]
    return bonds


def decompose(mol: Chem.Mol) -> Decomposition:
    """Units and linkages of a molecule built by build_lipid (with piece tags)"""
    mol = Chem.RemoveHs(mol)
    linkers = find_linkages(mol)
    linker_set = set(linkers)
    cut_bonds = {frozenset(b) for b in find_amine_bonds(mol)}
    unit_of: dict[int, int] = {}
    units: list[Unit] = []
    for atom in mol.GetAtoms():
        start = atom.GetIdx()
        if start in linker_set or start in unit_of:
            continue
        stack, idcs = [start], []
        unit_of[start] = len(units)
        while stack:
            i = stack.pop()
            idcs.append(i)
            for n in mol.GetAtomWithIdx(i).GetNeighbors():
                j = n.GetIdx()
                if j not in linker_set and j not in unit_of and frozenset((i, j)) not in cut_bonds:
                    unit_of[j] = len(units)
                    stack.append(j)
        counts = _atom_counts(mol, idcs)
        label, piece = _unit_label(mol, idcs, counts)
        chain_formula = hill_formula(counts) if label in ('acyl', 'alkyl') else None
        units.append(Unit(label, tuple(sorted(counts.items())), piece, chain_formula))
    linkages = []
    for i in linkers:
        a, b = (unit_of[n.GetIdx()] for n in mol.GetAtomWithIdx(i).GetNeighbors())
        linkages.append(Linkage(tuple(sorted(_atom_counts(mol, [i]).items())), (a, b)))
    for a, b in cut_bonds:  # bond linkages: no atoms to distribute
        linkages.append(Linkage((), (unit_of[a], unit_of[b])))
    return Decomposition(units, linkages, Counter(u.piece for u in units if u.piece))


def _electrons(counts: Counts) -> int:
    n = 0
    for el, k in counts.items():
        if el == '+':
            n -= k
        elif el == '-':
            n += k
        else:
            n += PERIODIC_TABLE.GetAtomicNumber(el) * k
    return n


def _connected(mask: int, adjacency: list[int]) -> bool:
    start = mask & -mask
    seen = start
    frontier = start
    while frontier:
        low = frontier & -frontier
        frontier ^= low
        nbrs = adjacency[low.bit_length() - 1] & mask & ~seen
        seen |= nbrs
        frontier |= nbrs
    return seen == mask


def _describe(labels: list[Unit], decomposition: Decomposition, n_o: int, h_shift: int, as_loss: bool = True) -> str:
    """Name of a set of units (with n_o linkage heteroatoms and h_shift H), whole head pieces by their name"""
    counts = Counter(u.label for u in labels)
    pieces = Counter(u.piece for u in labels if u.piece)
    names = []
    for piece, n in sorted(pieces.items()):
        if n == decomposition.piece_sizes[piece]:
            names.append(f'{piece} head')
            for u in labels:
                if u.piece == piece:
                    counts[u.label] -= 1
    names += [(f'{n}x{label}' if n > 1 else label) for label, n in sorted(counts.items()) if n > 0]
    if as_loss and len(labels) == 1 and labels[0].label in ('acyl', 'alkyl') and \
            (name := CHAIN_LOSS_NAMES.get((labels[0].label, n_o, h_shift))):
        return f'{labels[0].label} chain as {name}'
    mods = ''.join(['+O' if n_o == 1 else (f'+{n_o}O' if n_o else ''),
                    {0: '', 1: '+H', -1: '-H'}.get(h_shift, f'{h_shift:+d}H')])
    return ' + '.join(names) + (f' ({mods})' if mods else '')


def candidate_fragments(
        lipid_or_mol, adduct: str | Adduct, max_cleavages: int = 2, max_water: int = 2, hydrocarbon_ions: bool = True
) -> list[Candidate]:
    """Fragment ions of the lipid with the adduct explained by cleavages of linkages between building blocks, sorted
    by m/z, one candidate (the simplest) per ion formula. The precursor itself is included (rule 'precursor')."""
    mol = lipid_or_mol.mol() if hasattr(lipid_or_mol, 'mol') else lipid_or_mol
    adduct = Adduct.from_any(adduct)
    decomposition = decompose(mol)
    units, linkages = decomposition.units, decomposition.linkages
    n = len(units)
    if n > MAX_UNITS:
        logger.warning(f'{n} units, more than {MAX_UNITS}: not split')
        n = 0
    unit_counts = [Counter(dict(u.counts)) for u in units]
    adjacency = [0] * n
    for lk in linkages:
        a, b = lk.units
        if n:
            adjacency[a] |= 1 << b
            adjacency[b] |= 1 << a

    adduct_counts = dict(adduct.composition.composition)
    carriers: list[tuple[Counts, str | None]] = [(adduct_counts, None)]
    carriers += CARRIER_ALTERNATIVES.get(adduct.name, [])
    charge = adduct.charge

    total = Counter()
    for c in unit_counts:
        _add(total, c)
    for lk in linkages:
        _add(total, lk.counts)

    best: dict[str, tuple] = {}
    full = (1 << n) - 1 if n else 0
    masks = range(1, full + 1) if n else [0]
    for mask in masks:
        if n:
            cut = [lk for lk in linkages if ((mask >> lk.units[0]) & 1) != ((mask >> lk.units[1]) & 1)]
            if len(cut) > max_cleavages or not _connected(mask, adjacency):
                continue
            kept_units = [i for i in range(n) if (mask >> i) & 1]
            lost_units = [i for i in range(n) if not (mask >> i) & 1]
            base = Counter()
            for i in kept_units:
                _add(base, unit_counts[i])
            for lk in linkages:
                if (mask >> lk.units[0]) & 1 and (mask >> lk.units[1]) & 1:
                    _add(base, lk.counts)
        else:
            cut, kept_units, lost_units, base = [], [], [], Counter(total)
        lost_labels = [units[i] for i in lost_units]
        kept_labels = [units[i] for i in kept_units]
        n_cut = len(cut)
        # heteroatoms of the cleaved linkages kept with the ion (all combinations, only the number matters for formulas
        # if the linkages are of the same element)
        # (atoms kept, number of linkage heteroatoms lost), bond linkages (amines) have no heteroatom to distribute
        atom_cuts = [lk for lk in cut if lk.counts]
        linkage_options: list[tuple[Counter, int]] = []
        for k in range(1 << len(atom_cuts)):
            c = Counter()
            n_kept_o = 0
            for j, lk in enumerate(atom_cuts):
                if (k >> j) & 1:
                    _add(c, lk.counts)
                    n_kept_o += 1
            linkage_options.append((c, len(atom_cuts) - n_kept_o))
        seen_link = set()
        for link_counts, n_lost_o in linkage_options:
            key_link = tuple(sorted(link_counts.items()))
            if key_link in seen_link:
                continue
            seen_link.add(key_link)
            for h_shift in range(-n_cut, n_cut + 1):  # H moved to the lost part
                neutral = Counter(base)
                _add(neutral, link_counts)
                neutral['H'] -= h_shift
                for carrier, carrier_lost in carriers:
                    if carrier_lost and carrier_lost.endswith(' as salt') and not lost_units:
                        continue  # the metal needs a neutral to leave with
                    ion0 = Counter(neutral)
                    _add(ion0, carrier)
                    for w in range(max_water + 1):
                        ion = Counter(ion0)
                        ion['H'] -= 2 * w
                        ion['O'] -= w
                        if any(v < 0 for k, v in ion.items()) or _electrons(ion) % 2:
                            continue
                        ion = {k: v for k, v in ion.items() if v}
                        if not any(k not in ('+', '-', 'H') for k in ion):
                            continue
                        formula = hill_formula(ion, with_charge=True)
                        complexity = n_cut + w + (carrier_lost is not None)
                        rank = (complexity, abs(h_shift), n_lost_o)
                        if formula in best and best[formula][0] <= rank:
                            continue
                        lost = Counter(total)
                        for k2, v in neutral.items():
                            lost[k2] -= v
                        lost = {k2: v for k2, v in lost.items() if v}
                        best[formula] = (rank, ion, lost, lost_labels, kept_labels, n_lost_o, h_shift, w,
                                         carrier_lost, n_cut, len(atom_cuts))

    out = []
    prec = adduct.name
    for formula, (rank, ion, lost, lost_labels, kept_labels, n_lost_o, h_shift, w, carrier_lost, n_cut,
                  n_atom_cut) in best.items():
        mz = Composition(ion).mz
        rule, label = _rule_and_label(prec, decomposition, lost_labels, kept_labels, n_atom_cut - n_lost_o, n_lost_o,
                                      h_shift, w, carrier_lost)
        out.append(Candidate(mz, formula, rule, label, hill_formula(lost) if lost else '', rank[0], n_cut, w,
                             carrier_lost, h_shift))
    if hydrocarbon_ions and charge == 1:
        out += _hydrocarbon_ions(decomposition, set(best))
    out.sort(key=lambda c: c.mz)
    return out


def _hydrocarbon_ions(decomposition: Decomposition, formulas: set[str]) -> list[Candidate]:
    """Carbocations CnH(2n+1-2d)+ from C-C cleavages within the chains (n >= MIN_HYDROCARBON_C, d up to the
    unsaturation of the chain + 1), complexity HYDROCARBON_COMPLEXITY"""
    n_links = Counter()
    for lk in decomposition.linkages:
        n_links.update(lk.units)
    out = {}
    for i, u in enumerate(decomposition.units):
        if u.label not in ('acyl', 'alkyl'):
            continue
        c = dict(u.counts)
        n_c = c.get('C', 0)
        # double bond equivalents of the chain with H at its linkages
        dbe = int(n_c + 1 - (c.get('H', 0) + n_links[i]) / 2 + c.get('N', 0) / 2)
        for n in range(MIN_HYDROCARBON_C, n_c + 1):
            for d in range(dbe + 2):
                h = 2 * n + 1 - 2 * d
                if h < 1:
                    continue
                formula = hill_formula({'C': n, 'H': h, '+': 1}, with_charge=True)
                if formula in formulas or formula in out:
                    continue
                rule = f'{HYDROCARBON_RULE_PREFIX} {formula} of {u.label} chain (C-C cleavage)'
                out[formula] = Candidate(Composition({'C': n, 'H': h, '+': 1}).mz, formula, rule, rule, '',
                                         HYDROCARBON_COMPLEXITY, 1, 0, None, 0)
    return list(out.values())


def _rule_and_label(prec: str, decomposition: Decomposition, lost: list[Unit], kept: list[Unit], n_kept_o: int,
                    n_lost_o: int, h_shift: int, w: int, carrier_lost: str | None) -> tuple[str, str]:
    """rule: chain-independent (lost unit labels, linkage atoms and H moved, water and adduct losses), label: the
    rule with the chains of the compound"""
    if carrier_lost and carrier_lost.endswith(' as salt'):
        tail = f' ({carrier_lost.split()[0]} lost with the neutral)'
    else:
        tail = f' - {carrier_lost}' if carrier_lost else ''
    tail += \
           (f' - {w}H2O' if w > 1 else (' - H2O' if w else ''))
    if not lost:
        rule = f'{prec}{tail}' if tail else 'precursor'
        return rule, rule
    lost_atoms = sum(sum(dict(u.counts).values()) for u in lost)
    kept_atoms = sum(sum(dict(u.counts).values()) for u in kept)
    if kept_atoms < lost_atoms:  # fragment ion: name what is kept, with the heteroatoms and H it got from the cleavages
        rule = f'ion of {_describe(kept, decomposition, n_kept_o, -h_shift, as_loss=False)}{tail}'
    else:
        rule = f'{prec} - {_describe(lost, decomposition, n_lost_o, h_shift)}{tail}'
    chains = [u.chain_formula for u in (kept if kept_atoms < lost_atoms else lost) if u.chain_formula]
    label = rule + (f' [{", ".join(chains)}]' if chains else '')
    return rule, label


def explain(candidates: list[Candidate], peaks: list[tuple[float, float]], ppm: float = 10, mda: float = 5,
            annotations: list[str | None] = None) -> list[Explanation]:
    """Simplest candidate within the tolerance (the stricter of ppm and mDa) of each peak (m/z, intensity), relative
    intensities to the base peak"""
    if not peaks:
        return []
    base = max(i for _, i in peaks) or 1.
    mzs = [c.mz for c in candidates]
    out = []
    for k, (mz, intensity) in enumerate(peaks):
        tol = tolerance_da(mz, ppm, mda)
        lo, hi = bisect.bisect_left(mzs, mz - tol), bisect.bisect_right(mzs, mz + tol)
        matches = sorted(candidates[lo:hi], key=lambda c: (c.complexity, abs(c.mz - mz)))
        best = matches[0] if matches else None
        out.append(Explanation(mz, intensity / base, best, None if best is None else (mz - best.mz) * 1e3,
                               annotations[k] if annotations else None))
    return out
