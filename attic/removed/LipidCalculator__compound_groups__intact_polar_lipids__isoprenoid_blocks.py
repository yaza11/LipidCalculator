# Removed from LipidCalculator/compound_groups/intact_polar_lipids/isoprenoid_blocks.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def positioned_spec(spec: str) -> str:
    """Spec with the modifications given as numbers at the positions where they are placed"""
    a = _assemble(spec)
    return format_block_core(a.core_type, a.chains, a.options)
