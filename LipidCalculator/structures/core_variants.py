"""Glycerol and sphingoid cores for names that give the chains and the linkages (e.g. O- for ethers, d18:1 for the
sphingoid base): which core variant of pieces.json they are, and how a sum composition splits into the sphingoid base
and the N-acyl chain."""
from functools import lru_cache

from LipidCalculator.structures.backbones import BACKBONES, SPHINGOID_BASES, SphingoidBase
from LipidCalculator.structures.chains import Chain
from LipidCalculator.structures.lipid import NotSupported
from LipidCalculator.structures.pieces import CORE_VARIANTS, backbone_cores, core_with_sites, piece_smiles
from LipidCalculator.structures.placeholders import chain_placeholders

# sphingoid cores -> oxygens of their sphingoid base as written in LIPID MAPS names (O2 for sphingosine)
SPHINGO_CORES: dict[str, str] = {
    core: f'O{SPHINGOID_BASES[CORE_VARIANTS[core].variant("base")].n_oxygens}' for core in backbone_cores('sphingoid')
}


def glycerol_core(sn1: str = 'acyl', sn2: str = 'acyl') -> str:
    """Glycerol core with the linkages (backbones.LINKAGES) of the chains, e.g. ('alkyl', 'acyl') --> AEG"""
    return core_with_sites('glycerol', sn1=sn1, sn2=sn2)


def sphingoid_base(core: str) -> SphingoidBase:
    return SPHINGOID_BASES[CORE_VARIANTS[core].variant('base')]


@lru_cache(maxsize=None)
def sphingoid_base_double_bonds(core: str) -> int:
    """Double bonds of the sphingoid base that the core contains (1 for the 4E double bond of sphingosine)"""
    return chain_placeholders(piece_smiles(core))[BACKBONES['sphingoid'].chain_sites.index('base')][1]


@lru_cache(maxsize=None)
def sphingoid_core(n_oxygens: int, double_bonds: int, cls: str) -> str:
    """Core for a sphingoid base with n_oxygens and double_bonds: the sphingoid base with the most double bonds that
    fit (2O: sphingosine, sphinganine without double bond, 3O: phytosphingosine)"""
    if cls == 'SL':
        return 'SL'
    candidates = [core for core in SPHINGO_CORES if sphingoid_base(core).n_oxygens == n_oxygens
                  and sphingoid_base_double_bonds(core) <= double_bonds]
    if not candidates:
        raise NotSupported(f'sphingoid base with {n_oxygens} O')
    return max(candidates, key=sphingoid_base_double_bonds)


def split_sphingoid_sum(n: int, double_bonds: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Sum composition of sphingoid base and N-acyl chain: any valid split gives the same formula, 18 carbons (less
    for short totals) for the sphingoid base with at most one double bond, the remaining double bonds in the N-acyl
    chain if they fit"""
    n_sph = 18 if n >= 20 else max(6, n - 2)
    n_acyl = n - n_sph
    db_sph = min(double_bonds, 1)
    db_acyl = min(double_bonds - db_sph, max(n_acyl - 2, 0))
    return (n_sph, double_bonds - db_acyl), (n_acyl, db_acyl)


def sphingoid_species(core: str, n: int, double_bonds: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Sphingoid base and N-acyl chain of a sum composition on a sphingoid core, written so that the name is read back
    as this core: split_sphingoid_sum, but if that sphingoid base would be read as another core (e.g. 18:1;O2 is
    sphingosine, not sphinganine), the sphingoid base keeps the double bonds of the core and the others go to the
    N-acyl chain; None if they do not fit there"""
    (n_sph, db_sph), (n_acyl, db_acyl) = split_sphingoid_sum(n, double_bonds)
    if sphingoid_core(sphingoid_base(core).n_oxygens, db_sph, '') != core:
        db_sph = sphingoid_base_double_bonds(core)
        db_acyl = double_bonds - db_sph
        if db_acyl > max(n_acyl - 2, 0):
            return None
    return (n_sph, db_sph), (n_acyl, db_acyl)


def sum_composition(core: str, sphingoid: bool, carbons: int, double_bonds: int, hydroxy: int
                    ) -> tuple[str, ...] | None:
    """Sum composition of the chains of a lipid as the sum step of the assembly tree writes it: one chain, or for
    ceramides (sphingoid) the sphingoid base and the N-acyl chain like LIPID MAPS names (e.g. 18:1;O2/16:0, see
    sphingoid_species); None if they do not fit"""
    if not sphingoid:
        return (str(Chain(carbons, double_bonds, hydroxy=hydroxy)),)
    split = sphingoid_species(core, carbons, double_bonds)
    if split is None:
        return None
    (c_sph, db_sph), (c_acyl, db_acyl) = split
    return str(Chain(c_sph, db_sph)), str(Chain(c_acyl, db_acyl, hydroxy=hydroxy))

