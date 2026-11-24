"""
Acyclic (fatty) chains of the building blocks: notation, sum compositions and structure (Chain).

NOTATION
========
- building blocks: C<carbon atoms>:<double bonds>, optionally followed by hydroxyl groups, separated by ';'
    - C18:1;(2OH): hydroxyl group at C2
    - C24:0;O or C24:0;2O: hydroxyl group(s) without position
- LIPID MAPS shorthand (Chain.from_lipidmaps, Chain.lipidmaps): without C, hydroxyl groups without position as ;O2
  (MS-DIAL: ;2O)
- C0:0 is an empty chain (e.g. lyso lipids)
- a single chain for a piece with several chain attachment points is a sum composition, it is split evenly over all
  of them, the remainders go to the last chains (Chain.split)

STRUCTURE
=========
- double bonds are spread evenly along the chain (double_bond_indices)
- hydroxyl groups without position are placed at the first free carbon atoms from C2 that are not part of a double
  bond
- positions are counted including the carbon atoms of the chain that are contained in the piece (e.g. the carbonyl
  carbon of acyl chains), they are passed to Chain.smiles
"""
import re
from dataclasses import dataclass

import numpy as np

# placeholder of the chain SMILES, bonded to the chain placeholder of the piece
CHAIN_PLACEHOLDER: str = 'Cs'
CHAIN_RE = re.compile(r'C(\d+):(\d+)((?:;[^;]+)*)')
_LIPIDMAPS_RE = re.compile(r'(\d+):(\d+)((?:;[^;]+)*)')
_POSITIONED_HYDROXY = re.compile(r'\((\d+)OH\)')
_UNSPECIFIED_HYDROXY = re.compile(r'(\d*)O')
# LIPID MAPS (O2) or MS-DIAL (2O)
_UNSPECIFIED_HYDROXY_LIPIDMAPS = re.compile(r'(\d*)O(\d*)')
# patterns of chains inside names (Chain.parse / Chain.from_lipidmaps read the matched chains):
# a chain without C with hydroxyl groups with position (;(2OH)) or without in building block / MS-DIAL notation (;O,
# ;2O), but not the LIPID MAPS ;O2 (sphingolipid and skeleton classes of lipidmaps.py, piece_list.py with 'C?')
CHAIN_PATTERN: str = r'\d+:\d+(?:;(?:\(\d+OH\)|\d*O))*'
# the same, also with LIPID MAPS hydroxyl groups without position (;O2), the chains of glycerolipids in lipidmaps.py
LIPIDMAPS_CHAIN_PATTERN: str = r'\d+:\d+(?:;(?:\(\d+OH\)|\d*O\d*))*'
# chains separated by '/' with any modification (everything up to the next '/' or space, checked when building), the
# chains after the space of LipidCalculator names (PC-DAG 16:0/18:1)
CHAIN_LIST_PATTERN: str = r'\d+:\d+(?:;[^/ ]+)*(?:/\d+:\d+(?:;[^/ ]+)*)*'


def is_chain(name: str) -> bool:
    """Whether the name has the form of a chain in building block notation (modifications are not checked)"""
    return CHAIN_RE.fullmatch(name) is not None


def _n_hydroxy(part: str) -> int | None:
    """Hydroxyl groups without position in building block notation: O, 2O"""
    m = _UNSPECIFIED_HYDROXY.fullmatch(part)
    return None if m is None else int(m.group(1) or 1)


def _n_hydroxy_lipidmaps(part: str) -> int | None:
    """Hydroxyl groups without position in LIPID MAPS (O, O2) or MS-DIAL (2O) notation"""
    m = _UNSPECIFIED_HYDROXY_LIPIDMAPS.fullmatch(part)
    if m is None or (m.group(1) and m.group(2)):
        return None
    return int(m.group(1) or m.group(2) or 1)


def _hydroxy_suffix(n: int, lipidmaps: bool = False) -> str:
    if n <= 1:
        return ';O' * n
    return f';O{n}' if lipidmaps else f';{n}O'


@dataclass(frozen=True)
class Chain:
    """
    An acyclic chain: carbon atoms, double bonds and hydroxyl groups (with positions, counted from the C atom bonded to
    the core, and without position)

        Chain.parse('C18:1;(2OH)')        # Chain(18, 1, hydroxy_positions=(2,))
        str(Chain(24, 0, hydroxy=2))       # 'C24:0;2O'
        Chain(24, 0, hydroxy=2).lipidmaps()  # '24:0;O2'
    """
    carbons: int
    double_bonds: int
    hydroxy_positions: tuple[int, ...] = ()
    hydroxy: int = 0  # hydroxyl groups without position

    @classmethod
    def parse(cls, name: str) -> 'Chain':
        """Chain in building block notation, e.g. 'C18:1;(2OH)', 'C24:0;2O', raises ValueError otherwise"""
        return cls._parse(name, CHAIN_RE, _n_hydroxy, 'C18:1, C16:0;(2OH), C24:0;O')

    @classmethod
    def from_lipidmaps(cls, name: str) -> 'Chain':
        """Chain in LIPID MAPS (18:1;O2) or MS-DIAL (18:1;2O) notation, raises ValueError otherwise"""
        return cls._parse(name, _LIPIDMAPS_RE, _n_hydroxy_lipidmaps, '18:1, 16:0;(2OH), 24:0;O2')

    @classmethod
    def _parse(cls, name: str, pattern: re.Pattern, n_hydroxy, examples: str) -> 'Chain':
        """Carbons, double bonds and the modifications after ';': hydroxyl groups with position, e.g. (2OH), or
        without, counted by n_hydroxy (None if the modification is not a hydroxyl group without position)"""
        match = pattern.fullmatch(name)
        if match is None:
            raise ValueError(f'{name} is not a valid chain (e.g. {examples})')
        positions, n_unspecified = [], 0
        for part in match.group(3).split(';')[1:]:
            if m := _POSITIONED_HYDROXY.fullmatch(part):
                positions.append(int(m.group(1)))
            elif (n := n_hydroxy(part)) is not None:
                n_unspecified += n
            else:
                raise ValueError(f'unknown chain modification {part}')
        return cls(int(match.group(1)), int(match.group(2)), tuple(positions), n_unspecified)

    def __str__(self) -> str:
        """Building block notation, e.g. C18:1;(2OH)"""
        return f'C{self._body()}{_hydroxy_suffix(self.hydroxy)}'

    def lipidmaps(self) -> str:
        """LIPID MAPS notation, e.g. 18:1;(2OH), 24:0;O2"""
        return f'{self._body()}{_hydroxy_suffix(self.hydroxy, lipidmaps=True)}'

    def _body(self) -> str:
        return f'{self.carbons}:{self.double_bonds}' + ''.join(f';({p}OH)' for p in self.hydroxy_positions)

    @property
    def is_empty(self) -> bool:
        """C0:0 (lyso lipids)"""
        return self.carbons == 0 and self.double_bonds == 0

    @property
    def is_modified(self) -> bool:
        return bool(self.hydroxy_positions or self.hydroxy)

    @property
    def n_hydroxy(self) -> int:
        """All hydroxyl groups (with and without position)"""
        return len(self.hydroxy_positions) + self.hydroxy

    def __add__(self, other: 'Chain') -> 'Chain':
        """Sum composition, the positions of hydroxyl groups are not defined there"""
        return Chain(self.carbons + other.carbons, self.double_bonds + other.double_bonds,
                     hydroxy=self.n_hydroxy + other.n_hydroxy)

    def split(self, n_parts: int) -> list['Chain']:
        """Split a sum composition into n_parts chains (see the module docstring), hydroxyl groups without position
        are spread over the chains, positioned ones cannot be split"""
        assert not self.hydroxy_positions, f'cannot split chain with positioned modifications {self}'
        return [Chain(c, db, hydroxy=oh) for c, db, oh in zip(spread(self.carbons, n_parts),
                                                              spread(self.double_bonds, n_parts),
                                                              spread(self.hydroxy, n_parts))]

    def _hydroxy_indices(self, length: int, double_bonds: int, core_carbons: int) -> list[int]:
        """Indices of the chain atoms (length atoms with double_bonds, not counting those in the piece) with a
        hydroxyl group"""
        indices = [p - 1 - core_carbons for p in self.hydroxy_positions]
        # unspecified hydroxyl groups at the first free carbon atoms (from C2), avoiding double bonds
        db = double_bond_indices(length, double_bonds)
        candidates = [i for i in range(max(1 - core_carbons, 0), length)
                      if i not in indices and i not in db and i - 1 not in db]
        assert len(candidates) >= self.hydroxy, f'chain too short for {self.hydroxy} hydroxyl groups'
        return indices + candidates[:self.hydroxy]

    def smiles(self, core_carbons: int = 0, core_double_bonds: int = 0) -> str:
        """
        SMILES of the chain atoms that are not contained in the piece (core_carbons carbon atoms and
        core_double_bonds double bonds, e.g. the carbonyl carbon of acyl chains), with the placeholder
        CHAIN_PLACEHOLDER at its start. Double bonds are spaced equally along the chain."""
        length, double_bonds = self.carbons - core_carbons, self.double_bonds - core_double_bonds
        assert length >= 0, f'chain {self} is shorter than the {core_carbons} carbon atom(s) included in the piece'
        assert double_bonds >= 0, f'chain {self} has less double bonds than included in the piece'
        assert length >= double_bonds, f'Cannot fit {double_bonds} in chain of length {length}'
        idcs_double_bonds = double_bond_indices(length, double_bonds)
        hydroxy = set(self._hydroxy_indices(length, double_bonds, core_carbons))
        assert all(0 <= i < length for i in hydroxy), f'hydroxyl groups {hydroxy} outside of chain'

        chain = f'[{CHAIN_PLACEHOLDER}]'
        for i in range(length):
            chain += 'C'
            if i in hydroxy:
                chain += '(O)'
            if i in idcs_double_bonds:
                chain += '='
        return chain


def max_double_bonds(carbons: int, n_chains: int = 1) -> int:
    """Most double bonds that n_chains chains with carbons atoms in total can have if they are methylene-interrupted
    (at most (length - 4) / 3 per chain, e.g. 18:3, 22:6), negative if the chains are too short"""
    return (carbons - 4 * n_chains) // 3


def spread(total: int, n_parts: int) -> list[int]:
    """Split total into n_parts nearly equal integers, the remainder goes to the last parts"""
    return [total // n_parts + (i >= n_parts - total % n_parts) for i in range(n_parts)]


def double_bond_indices(chain_length: int, double_bonds: int) -> set[int]:
    """Chain atom indices at which a double bond to the next atom starts, spaced equally along the chain"""
    return set(np.round(np.linspace(0, chain_length, double_bonds + 2)[1:-1]).astype(int) - 1)
