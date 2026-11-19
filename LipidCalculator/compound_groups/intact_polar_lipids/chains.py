"""
Acyclic (fatty) chains of the building blocks: notation, sum compositions and structure.

NOTATION
========
- C<carbon atoms>:<double bonds>, optionally followed by hydroxyl groups, separated by ';'
    - C18:1;(2OH): hydroxyl group at C2
    - C24:0;O or C24:0;2O: hydroxyl group(s) without position
- C0:0 is an empty chain (e.g. lyso lipids)
- a single chain for a piece with several chain attachment points is a sum composition, it is split evenly over all
  of them, the remainders go to the last chains (split_sum_composition)

STRUCTURE
=========
- double bonds are spread evenly along the chain (double_bond_indices)
- hydroxyl groups without position are placed at the first free carbon atoms from C2 that are not part of a double
  bond (hydroxy_indices)
- positions are counted including the carbon atoms of the chain that are contained in the piece (e.g. the carbonyl
  carbon of acyl chains)
"""
import re
from typing import Iterable

import numpy as np

# placeholder of the chain SMILES, bonded to the chain placeholder of the piece
CHAIN_PLACEHOLDER: str = 'Cs'
CHAIN_RE = re.compile(r'C(\d+):(\d+)((?:;[^;]+)*)')
_POSITIONED_HYDROXY = re.compile(r'\((\d+)OH\)')
_UNSPECIFIED_HYDROXY = re.compile(r'(\d*)O')


def is_chain(name: str) -> bool:
    return CHAIN_RE.fullmatch(name) is not None


def parse_chain(chain: str) -> tuple[int, int, str]:
    """E.g., 'C18:1;(2OH)' --> (18, 1, ';(2OH)')"""
    match = CHAIN_RE.fullmatch(chain)
    assert match is not None, f'{chain} is not a valid chain (e.g. C18:1, C16:0;(2OH), C24:0;O)'
    return int(match.group(1)), int(match.group(2)), match.group(3)


def format_chain(carbons: int, double_bonds: int, hydroxy: int = 0) -> str:
    """E.g. (18, 1, 2) --> 'C18:1;2O' (hydroxyl groups without position)"""
    return f'C{carbons}:{double_bonds}' + {0: '', 1: ';O'}.get(hydroxy, f';{hydroxy}O')


def n_unspecified_hydroxy(modifications: str) -> int:
    """Hydroxyl groups without position, e.g. ';O' --> 1, ';2O' --> 2, ';(2OH)' --> 0"""
    return sum(int(m.group(1) or 1) for part in modifications.split(';')[1:]
               if (m := _UNSPECIFIED_HYDROXY.fullmatch(part)))


def max_double_bonds(carbons: int, n_chains: int = 1) -> int:
    """Most double bonds that n_chains chains with carbons atoms in total can have if they are methylene-interrupted
    (at most (length - 4) / 3 per chain, e.g. 18:3, 22:6), negative if the chains are too short"""
    return (carbons - 4 * n_chains) // 3


def spread(total: int, n_parts: int) -> list[int]:
    """Split total into n_parts nearly equal integers, the remainder goes to the last parts"""
    return [total // n_parts + (i >= n_parts - total % n_parts) for i in range(n_parts)]


def split_sum_composition(chain: str, n_parts: int) -> list[str]:
    """Split a sum composition into n_parts chains (see the module docstring), hydroxyl groups without position (e.g.
    C54:3;O2) are spread over the chains, positioned ones cannot be split"""
    carbons, double_bonds, modifications = parse_chain(chain)
    assert not _POSITIONED_HYDROXY.search(modifications), f'cannot split chain with positioned modifications {chain}'
    return [format_chain(c, db, oh) for c, db, oh in zip(spread(carbons, n_parts), spread(double_bonds, n_parts),
                                                         spread(n_unspecified_hydroxy(modifications), n_parts))]


def double_bond_indices(chain_length: int, double_bonds: int) -> set[int]:
    """Chain atom indices at which a double bond to the next atom starts, spaced equally along the chain"""
    return set(np.round(np.linspace(0, chain_length, double_bonds + 2)[1:-1]).astype(int) - 1)


def hydroxy_indices(modifications: str, chain_length: int, double_bonds: int, n_core_carbons: int) -> list[int]:
    """Chain atom indices of the hydroxyl groups, the numbering of the modifications includes the carbon atoms of
    the core (C2 of an acyl chain is the first atom of the chain if the core contains the carbonyl carbon)"""
    positions: list[int] = []
    n_unspecified = 0
    for part in modifications.split(';')[1:]:
        if m := _POSITIONED_HYDROXY.fullmatch(part):
            positions.append(int(m.group(1)))
        elif m := _UNSPECIFIED_HYDROXY.fullmatch(part):
            n_unspecified += int(m.group(1) or 1)
        else:
            raise ValueError(f'unknown chain modification {part}')
    indices = [pos - 1 - n_core_carbons for pos in positions]
    # unspecified hydroxyl groups at the first free carbon atoms (from C2), avoiding double bonds
    db = double_bond_indices(chain_length, double_bonds)
    candidates = [i for i in range(max(1 - n_core_carbons, 0), chain_length)
                  if i not in indices and i not in db and i - 1 not in db]
    assert len(candidates) >= n_unspecified, f'chain too short for {n_unspecified} hydroxyl groups'
    return indices + candidates[:n_unspecified]


def chain_smiles(chain_length: int, double_bonds: int, hydroxy: Iterable[int] = ()) -> str:
    """
    SMILES of a chain with chain_length carbon atoms and double bonds spaced equally along the chain, with the
    placeholder CHAIN_PLACEHOLDER at its start. hydroxy are the indices of chain atoms (starting at 0 for the atom
    bonded to the placeholder) with an OH group."""
    assert chain_length >= double_bonds, f'Cannot fit {double_bonds} in chain of length {chain_length}'
    idcs_double_bonds = double_bond_indices(chain_length, double_bonds)
    hydroxy = set(hydroxy)
    assert all(0 <= i < chain_length for i in hydroxy), f'hydroxyl groups {hydroxy} outside of chain'

    chain = f'[{CHAIN_PLACEHOLDER}]'
    for i in range(chain_length):
        chain += 'C'
        if i in hydroxy:
            chain += '(O)'
        if i in idcs_double_bonds:
            chain += '='
    return chain


def chain_name_smiles(chain: str) -> str:
    """SMILES of a chain given by name, without carbon atoms in a piece, e.g. 'C18:1;(2OH)'"""
    length, double_bonds, modifications = parse_chain(chain)
    return chain_smiles(length, double_bonds, hydroxy_indices(modifications, length, double_bonds, 0))
