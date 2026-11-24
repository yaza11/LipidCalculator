"""
Which aspects of a structure a lipid (its building blocks, i.e. its name) defines, and at which level structures
should be compared.

The structure built from the building blocks is one representative: a name like PC 34:1, Mono-uns-GDGT-2 or
OH-Archaeol(20:0_20:0) defines counts (carbons, double bonds, rings, hydroxyl groups) but not every position, the
builder places the rest by its rules. Two kinds of uncertainty are kept apart:
- open aspects (this module): what the name leaves open, e.g. double bond positions of PC 16:0_18:1 or the ring
  placement of GDGT-2 (without ArchLips isomer letter). Structures are compared at the level that ignores them.
- literature evidence (structure_evidence.json, evidence()): which of the defined aspects are established in the
  literature for the lipid family, e.g. ArchLips isomer letters label modeled candidate regioisomers, the positions of
  additional methyl groups of GDGTs are mostly undetermined. Aspects that are drawn but not established are
  representative (representative_aspects), even if the name defines them.

ASPECTS
=======
chain distribution     how a sum composition is split over the chain sites
sn positions           which chain is at which site (PC 16:0_18:1 vs PC 16:0/18:1, archaeol 20:0_25:0)
ring placement         positions of cyclopentane/ cyclohexane rings on the biphytanyl chains
methyl positions       positions of additional methyl groups (Homo-Me-GDGTs)
hydroxyl positions     positions of hydroxyl groups on the chains
oxygen functional groups  which functional groups oxygens without position form (;O, ;2O of LIPID MAPS/ MS-DIAL names:
                       hydroxyl, oxo, ester to another chain) and where an esterified hydroxy fatty acid is linked
double bond positions  positions (and geometry) of C=C double bonds in the chains
crosslink position     the bond between the chains of H-shaped GMGTs
glycerol configuration parallel or antiparallel glycerols of tetraethers
head attachment        which O carries a head group, linkages and substituent positions within head groups
stereochemistry        always ignored

LEVELS (finest first)
======
structure                                 same constitution (stereochemistry ignored)
double bond positions open                same after replacing C=C double bonds of chains by single bonds
double bond and hydroxyl positions open   same after also removing hydroxyl groups on hydrocarbon chains
counts                                    same formula and ring sizes (every position open)
"""
import json
import os
from dataclasses import dataclass
from functools import lru_cache

ASPECTS: tuple[str, ...] = ('chain distribution', 'sn positions', 'ring placement', 'methyl positions',
                            'hydroxyl positions', 'oxygen functional groups', 'double bond positions',
                            'crosslink position',
                            'glycerol configuration', 'head attachment', 'stereochemistry')
# level -> aspects it leaves open (None: all)
LEVELS: dict[str, frozenset[str] | None] = {
    'structure': frozenset(),
    'double bond positions open': frozenset({'double bond positions'}),
    'double bond and hydroxyl positions open': frozenset({'double bond positions', 'hydroxyl positions'}),
    'counts': None,
}
EVIDENCE_PATH: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'structure_evidence.json')


# ---------------------------------------------------------------------------------------------------------------------
# what the building blocks define
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StructureFeatures:
    """Counts of a lipid's structural features (for isoprenoid cores from the spec of isoprenoid/cores.py)"""
    kind: str  # 'isoprenoid', 'quinone', 'template' (dimeric archaeols), 'fatty' or 'other'
    core_type: str | None = None  # isoprenoid core type (GDGT, AR, ...)
    cyclopentanes: int = 0
    cyclohexanes: int = 0
    hydroxy: int = 0
    double_bonds: int = 0
    methyls: int = 0


def _isoprenoid_chains(lipid):
    """(core type, chain blocks, the chains are positioned) of an isoprenoid core with the modifications of the
    lipid, None for other cores"""
    from LipidCalculator.structures.isoprenoid.resolve import isoprenoid_spec
    from LipidCalculator.structures.isoprenoid.cores import parse_isoprenoid_spec, \
        parse_isoprenoid_chains
    spec = isoprenoid_spec(lipid.core)
    if spec is None:
        return None
    core_type, chains, _ = parse_isoprenoid_spec(spec)
    if lipid.core_chains:
        chains = parse_isoprenoid_chains(lipid.core_chains)
    return core_type, chains


def features(lipid) -> StructureFeatures:
    from LipidCalculator.structures.isoprenoid.cores import parse_isoprenoid_chains
    from LipidCalculator.structures.pieces import ABBREVIATION_TO_GROUP, \
        ISOPRENOID_TEMPLATES
    from LipidCalculator.structures.chains import Chain
    mods = dict(hydroxy=lipid.core_hydroxy, double_bonds=lipid.core_double_bonds, methyls=lipid.core_methyls)
    if (iso := _isoprenoid_chains(lipid)) is not None:
        core_type, chains = iso
        return StructureFeatures('isoprenoid', core_type, sum(c.total_cyclopentanes for c in chains),
                        sum(c.total_cyclohexanes for c in chains),
                        mods['hydroxy'] + sum(c.n_hydroxy for c in chains),
                        mods['double_bonds'] + sum(c.n_double_bonds for c in chains),
                        mods['methyls'] + sum(len(c.methyls) for c in chains))
    if lipid.core in ISOPRENOID_TEMPLATES:
        template = ISOPRENOID_TEMPLATES[lipid.core]
        chains = parse_isoprenoid_chains(lipid.core_chains or template.isoprenoid_chains, in_units=template.in_units)
        kind = 'quinone' if ABBREVIATION_TO_GROUP.get(lipid.core) == 'quinones' else 'template'
        return StructureFeatures(kind, hydroxy=sum(c.n_hydroxy for c in chains),
                        double_bonds=sum(c.n_double_bonds for c in chains))
    if lipid.chains:
        chains = [Chain.parse(c) for c in lipid.chains]
        return StructureFeatures('fatty', hydroxy=sum(c.n_hydroxy for c in chains),
                        double_bonds=sum(c.double_bonds for c in chains))
    return StructureFeatures('other')


def _chain_sites(lipid):
    from LipidCalculator.structures.assembly import core_infos, head_chain_sites
    if lipid.core not in core_infos():
        return ()
    return core_infos()[lipid.core].chain_sites + tuple(s for h in lipid.heads for s in head_chain_sites(h))


def open_aspects(lipid) -> frozenset[str]:
    """Aspects of the structure that the building blocks and the name they were parsed from (Lipid.unspecified_aspects)
    leave open, the builder places them by its rules"""
    return _open_aspects(lipid, features(lipid))


def _open_aspects(lipid, f: StructureFeatures) -> frozenset[str]:
    from LipidCalculator.structures.isoprenoid.archlips_cores import archlips_core_specs
    from LipidCalculator.structures.chains import Chain
    from LipidCalculator.structures.isoprenoid.cores import is_isoprenoid_spec
    from LipidCalculator.structures.pieces import ISOPRENOID_TEMPLATES
    out = set()
    if f.kind == 'isoprenoid':
        core_type, chains = _isoprenoid_chains(lipid)
        # positions are defined by an ArchLips core (a modeled regioisomer, see the evidence) or by a block spec with
        # positions; presets of pieces.json (GDGT2) and numbers without position are representatives
        explicit_spec = is_isoprenoid_spec(lipid.core) and not any(
            c.n_cyclopentanes or c.n_cyclohexanes or c.hydroxy for c in chains)
        placed = (lipid.core in archlips_core_specs() or explicit_spec) and lipid.isomer is None
        if f.cyclopentanes + f.cyclohexanes and not placed:
            out.add('ring placement')
        if f.methyls and (lipid.core_methyls or not placed):
            out.add('methyl positions')
        # ArchLips writes hydroxyl groups and double bonds as numbers (OH-, Mono-uns-), only block specs place them
        if f.hydroxy and not (explicit_spec and not lipid.core_hydroxy):
            out.add('hydroxyl positions')
        if f.double_bonds and not (explicit_spec and not lipid.core_double_bonds):
            out.add('double bond positions')
        if lipid.core_chains and len(set(lipid.core_chains.split('_'))) > 1:
            out.add('sn positions')  # archaeols are written without sn positions (20:0_25:0)
        if core_type == 'GMGT' and not explicit_spec:
            out.add('crosslink position')  # names do not give it, the core type has a default
    elif f.kind in ('quinone', 'template'):
        template = ISOPRENOID_TEMPLATES[lipid.core]
        tokens = (lipid.core_chains or template.isoprenoid_chains).split('_')
        units = [int(t.split(':')[0]) for t in tokens]
        if f.kind == 'quinone' and f.double_bonds not in (0, sum(units)):
            out.add('double bond positions')  # partially saturated side chains (e.g. MK(8:7))
        if f.hydroxy:
            out.add('hydroxyl positions')
        if f.kind == 'template':
            if f.double_bonds:
                out.add('double bond positions')
            if len(set(tokens)) > 1:
                out.add('sn positions')
    elif f.kind == 'fatty':
        chains = [Chain.parse(c) for c in lipid.chains]
        sites = _chain_sites(lipid)
        implicit_db = sum(s.implicit[1] for s in sites)
        # chains given per site are at their sites, names without sn positions (PC 16:0_18:1) set
        # Lipid.unspecified_aspects
        if len(chains) == 1 and len(sites) > 1:
            out |= {'chain distribution', 'sn positions'}
        if f.double_bonds > implicit_db:
            out.add('double bond positions')
        if any(c.hydroxy for c in chains):
            out.add('hydroxyl positions')
    return frozenset(out | lipid.unspecified_aspects)


def required_level(lipid) -> str:
    """The finest level at which the structure of the lipid is defined by its building blocks"""
    open_ = open_aspects(lipid)
    return next(level for level, allowed in LEVELS.items() if allowed is None or open_ <= allowed)


# ---------------------------------------------------------------------------------------------------------------------
# structure keys
# ---------------------------------------------------------------------------------------------------------------------
def _fresh(mol):
    """A molecule parsed from its SMILES: built molecules carry explicit H counts and properties that change edits and
    the canonical ranking"""
    from rdkit import Chem
    return Chem.MolFromSmiles(Chem.MolToSmiles(mol))


def _chain_hydroxyls(mol) -> list[int]:
    """Hydroxyl O atoms on hydrocarbon chains: no other O or N within two bonds of their carbon (not glycerol,
    sugars, carbonyls, amides)"""
    from rdkit import Chem
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != 'O' or a.GetDegree() != 1 or a.GetFormalCharge():
            continue
        c = a.GetNeighbors()[0]
        if c.GetSymbol() != 'C' or c.IsInRing() or \
                mol.GetBondBetweenAtoms(a.GetIdx(), c.GetIdx()).GetBondType() != Chem.BondType.SINGLE:
            continue
        near = {n.GetIdx() for n in c.GetNeighbors()} | {m.GetIdx() for n in c.GetNeighbors()
                                                         for m in n.GetNeighbors()}
        if all(mol.GetAtomWithIdx(i).GetSymbol() not in ('O', 'N') for i in near - {a.GetIdx(), c.GetIdx()}):
            out.append(a.GetIdx())
    return out


def structure_key(mol, level: str) -> str:
    """Key of the molecule at a level (see the module docstring): equal keys mean equal structures at that level"""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    mol = _fresh(mol)
    if level == 'counts':
        rings = sorted(len(r) for r in mol.GetRingInfo().AtomRings())
        return f'{rdMolDescriptors.CalcMolFormula(mol).rstrip("+-")} rings {rings}'
    rw = Chem.RWMol(mol)
    touched = set()
    if level != 'structure':
        for b in rw.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic() and not b.IsInRing() and \
                    b.GetBeginAtom().GetSymbol() == 'C' and b.GetEndAtom().GetSymbol() == 'C':
                b.SetBondType(Chem.BondType.SINGLE)
                touched |= {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}
    if level == 'double bond and hydroxyl positions open':
        for i in sorted(_chain_hydroxyls(rw), reverse=True):
            touched.add(rw.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx())
            rw.RemoveAtom(i)
    for i in touched:
        if i < rw.GetNumAtoms():
            rw.GetAtomWithIdx(i).SetNoImplicit(False)
            rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    Chem.RemoveStereochemistry(out)
    return Chem.MolToSmiles(_fresh(out))


def finest_common_level(mol, reference) -> str | None:
    """The finest level at which two molecules agree, None if not even the counts agree"""
    return next((level for level in LEVELS if structure_key(mol, level) == structure_key(reference, level)), None)


def matches_reference(lipid, reference) -> tuple[bool, str | None, str]:
    """(agrees at the level the lipid defines, finest common level, required level)"""
    common = finest_common_level(lipid.mol(), reference)
    required = required_level(lipid)
    order = list(LEVELS)
    return common is not None and order.index(common) <= order.index(required), common, required


# ---------------------------------------------------------------------------------------------------------------------
# literature evidence
# ---------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _evidence() -> dict:
    with open(EVIDENCE_PATH, encoding='utf-8') as f:
        return json.load(f)


def _matches(match: dict, f: StructureFeatures, lipid) -> bool:
    rings = f.cyclopentanes + f.cyclohexanes
    checks = {
        'kind': lambda v: f.kind in v,
        'core_types': lambda v: f.core_type in v,
        'rings': lambda v: v[0] <= rings <= v[1],
        'cyclohexane': lambda v: bool(f.cyclohexanes) == v,
        'hydroxy': lambda v: bool(f.hydroxy) == v,
        'double_bonds': lambda v: bool(f.double_bonds) == v,
        'methyls': lambda v: bool(f.methyls) == v,
        'heads': lambda v: bool(lipid.heads) == v,
    }
    return all(checks[k](v) for k, v in match.items())


def evidence(lipid) -> list[dict]:
    """The entries of structure_evidence.json that apply to the lipid (name, aspects with status and note,
    references)"""
    f = features(lipid)
    return [e for e in _evidence()['families'] if _matches(e['match'], f, lipid)]


def present_aspects(lipid) -> frozenset[str]:
    """Aspects that the structure shows (e.g. ring placement only with rings)"""
    f = features(lipid)
    return _present_aspects(lipid, f, _open_aspects(lipid, f))


def _present_aspects(lipid, f: StructureFeatures, open_: frozenset[str]) -> frozenset[str]:
    out = {'head attachment'} if lipid.heads else set()
    if f.cyclopentanes + f.cyclohexanes:
        out.add('ring placement')
    if f.methyls:
        out.add('methyl positions')
    if f.hydroxy:
        out.add('hydroxyl positions')
    if f.double_bonds:
        out.add('double bond positions')
    if f.core_type == 'GMGT':
        out.add('crosslink position')
    if f.core_type in ('GDGT', 'BDGT', 'PDGT', 'GMGT'):
        out.add('glycerol configuration')
    return frozenset(out | open_)


def representative_aspects(lipid) -> dict[str, str]:
    """Aspects shown in the built structure that are only representative: left open by the name, or not established
    in the literature for the lipid's families (aspect -> reason)"""
    f = features(lipid)
    open_ = _open_aspects(lipid, f)
    present = _present_aspects(lipid, f, open_)
    out = {a: 'not defined by the name' for a in open_}
    for entry in _evidence()['families']:
        if not _matches(entry['match'], f, lipid):
            continue
        for aspect, info in entry['aspects'].items():
            if aspect in present and aspect not in out and info['status'] != 'established':
                out[aspect] = f'{info["status"]} ({entry["name"]}): {info["note"]}'
    return out
