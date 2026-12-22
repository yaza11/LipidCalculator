"""Names of the cores that are variants of the structural backbones (backbones.py): steroids in LIPID MAPS shorthand,
carotenoids (two halves) in the semi-systematic carotenoid nomenclature. Used for the variants that pieces.json does
not list (pieces.GENERATED_CORES)."""
import re

from LipidCalculator.structures.backbones import BACKBONES, CAROTENOID_HALVES, CoreVariant


def steroid_name(sites: dict[str, str]) -> str:
    """LIPID MAPS shorthand of a steroid core (sites of the steroid backbone), without the acyl chain: sterol esters
    SE C:DB, the others ST C:DB;On with the conjugate (G, T) of bile acids and the substituent of O3 (Hex, S), e.g.
    SE 29:1 (sitosteryl ester), ST 27:1;O;S, ST 24:1;O4;G (3-O-acyl glycodeoxycholic acid)"""
    backbone = BACKBONES['steroid'].sites
    nucleus = backbone['nucleus'].variants[sites['nucleus']].attributes
    side = backbone['side chain'].variants[sites['side chain']].attributes
    carbons = nucleus['carbons'] + side['carbons']
    double_bonds = nucleus['double_bonds'] + side['double_bonds']
    if nucleus['steroid_class'] == 'sterol' and sites['3-O'] == 'acyl':
        return f'SE {carbons}:{double_bonds}'
    oxygens = nucleus['oxygens'] + side['oxygens']
    parts = [f'ST {carbons}:{double_bonds}', 'O' if oxygens == 1 else f'O{oxygens}']
    if side['conjugate']:
        parts.append(side['conjugate'])
    parts += {'acyl': [], 'sulfate': ['S'], 'acyl-hexoside': ['Hex']}[sites['3-O']]
    return ';'.join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# carotenoid names from the attributes of the halves (structures/data/carotenoid_halves.json)
# ---------------------------------------------------------------------------------------------------------------------
_MULTIPLIERS: dict[int, str] = {1: '', 2: 'di', 3: 'tri', 4: 'tetra', 5: 'penta', 6: 'hexa', 7: 'hepta', 8: 'octa'}
_COMPOUND_MULTIPLIERS: dict[int, str] = {1: '', 2: 'bis', 3: 'tris', 4: 'tetrakis'}
# principal characteristic groups of apo ends, highest first; the others become prefixes
_SUFFIXES: dict[str, str | None] = {'oate': None, 'al': 'oxo', 'one': 'oxo', 'ol': 'hydroxy'}


def _primed(locants: str) -> str:
    return re.sub(r'(\d+)', r"\1'", locants)


def _multiplied(word: str, count: int) -> str:
    if word.startswith('('):
        return _COMPOUND_MULTIPLIERS[count] + word
    return _MULTIPLIERS[count] + word


def _carotenoid_parts(halves: list[dict]) -> tuple[str, str, list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """(stereo, prefixes, end groups, suffixes (locant, word), esters (locant, alkyl)) of halves (attributes), the
    locants of the second half primed"""
    words: dict[str, list] = {}
    stereo, ends, suffixes, esters = [], [], [], []

    def add(word: str, locants: str, count: int) -> None:
        entry = words.setdefault(word, [[], 0])
        entry[0].append(locants)
        entry[1] += count

    for k, half in enumerate(halves):
        prime = _primed if k == 1 else (lambda locants: locants)
        for locants, word, count in half['prefixes']:
            add(word, prime(locants), count)
        if half['apo'] is not None:
            add('apo', prime(str(half['apo'])), 1)
        stereo += [prime(re.match(r'\d+', d)[0]) + d[len(re.match(r'\d+', d)[0]):] for d in half['stereo']]
        if half['suffix']:
            suffixes.append((prime(half['suffix'][0]), half['suffix'][1]))
            if half['ester']:
                esters.append((prime(half['suffix'][0]), half['ester']))
        if half['end']:
            ends.append(half['end'])
    # one kind of suffix, the others as prefixes
    if len({word for _, word in suffixes}) > 1:
        principal = next(w for w in _SUFFIXES if any(word == w for _, word in suffixes))
        for locants, word in suffixes:
            if word != principal:
                add(_SUFFIXES[word], locants, 1)
        suffixes = [(locants, word) for locants, word in suffixes if word == principal]

    def key(word: str) -> tuple[bool, str]:
        # detachable prefixes alphabetically, then the non-detachable ones next to the parent
        return word in ('nor', 'apo'), word.strip('(')

    prefixes = '-'.join(f'{(":" if word == "epoxy" else ",").join(words[word][0])}-'
                        f'{_multiplied(word, words[word][1])}' for word in sorted(words, key=key))
    return f'({",".join(stereo)})-' if stereo else '', prefixes, ends, suffixes, esters


# end groups in the order of the Greek alphabet (cited in this order, the first one is unprimed)
_END_ORDER: dict[str, int] = {end: k for k, end in enumerate('βγεκφχψ')}


def carotenoid_name(halves: list[dict]) -> str:
    """Semi-systematic name of a carotenoid from the attributes of its halves (one or two), e.g.
    3-hydroxy-β,ψ-carotene, 8'-apo-β-caroten-8'-al, 8,8'-diapocarotene-8,8'-dial. The end groups are
    cited in alphabetical order, the half of the first one is unprimed (for equal end groups the half that gives the
    fewer primed locants)"""
    names = [_carotenoid_name(order) for order in ([halves, halves[::-1]] if len(halves) == 2 else [halves])]
    ends = [[_END_ORDER.get(h['end'], len(_END_ORDER)) for h in order]
            for order in ([halves, halves[::-1]] if len(halves) == 2 else [halves])]
    return min(zip(ends, names), key=lambda x: (x[0], x[1].count("'"), x[1]))[1]


def _carotenoid_name(halves: list[dict]) -> str:
    stereo, prefixes, ends, suffixes, esters = _carotenoid_parts(halves)
    parent = f'{",".join(ends)}-carotene' if ends else 'carotene'
    name = f'{prefixes}-{parent}' if prefixes and ends else prefixes + parent
    if suffixes:
        multiplier = _MULTIPLIERS[len(suffixes)]
        word = suffixes[0][1]
        if not multiplier and word[0] in 'aeiou':
            name = name[:-1]
        name += f'-{",".join(locants for locants, _ in suffixes)}-{multiplier}{word}'
    if len(esters) == 1:
        name = f'{esters[0][1]} {name}'
    elif esters:
        name = ' '.join(f'{locants}-{alkyl}' for locants, alkyl in esters) + ' ' + name
    return stereo + name if not esters else name.replace(' ', ' ' + stereo, 1) if stereo else name


def carotenoid_half_name(half: dict) -> str:
    """Name of a half (the variants of the carotenoid backbone), e.g. (3R)-3-hydroxy-β, 4-apo-ψ, 8-apo-8-al"""
    stereo, prefixes, ends, suffixes, esters = _carotenoid_parts([half])
    name = '-'.join(part for part in (prefixes, *ends) if part)
    if suffixes:
        name += f'-{suffixes[0][0]}-{suffixes[0][1]}'
    if esters:
        name = f'{esters[0][1]} {name}'
    return stereo + name if not esters else name.replace(' ', ' ' + stereo, 1) if stereo else name



def variant_name(variant: CoreVariant) -> str:
    """Name of a variant of the steroid or carotenoid backbone"""
    if variant.backbone == 'steroid':
        return steroid_name(dict(variant.sites))
    if variant.backbone == 'carotenoid':
        return carotenoid_name([CAROTENOID_HALVES[half].attributes for _, half in variant.sites])
    raise ValueError(f'no names for variants of the backbone {variant.backbone}')
