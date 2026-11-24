def recursively_merge_peaks_to_resolution(mzs, intensities, mz_tol: float = None, resolution: int = None) -> tuple[
    list, list]:
    """
    Merge peaks closer than mz_tol (absolute) or m/z / resolution: the pair (i, j) with the smallest index i and then
    the smallest j is replaced by one peak (intensity-weighted m/z, summed intensity) appended at the end, repeated
    until no pair is close. Returns mzs and intensities sorted by m/z (and intensity).
    """
    assert (tol_is_abs := (mz_tol is not None)) ^ (resolution is not None)

    intensities = list(intensities)
    mzs = list(mzs)

    def is_close(idx1: int, idx2: int) -> bool:
        mz1, mz2 = mzs[idx1], mzs[idx2]
        dmz = abs(mz1 - mz2)
        if tol_is_abs:
            return not dmz > mz_tol
        # merge if R < m / dm ==> dm < m / R
        return not dmz > (mz1 / 2 + mz2 / 2) / resolution

    def merge(idx1: int, idx2: int) -> None:
        """replace the peaks idx1 < idx2 by the merged peak at the end"""
        mz1, mz2, i1, i2 = mzs[idx1], mzs[idx2], intensities[idx1], intensities[idx2]
        mz_new = (mz1 * i1 + mz2 * i2) / (i1 + i2)
        i_new = i1 + i2
        for idx in (idx2, idx1):
            intensities.pop(idx)
            mzs.pop(idx)
        intensities.append(i_new)
        mzs.append(mz_new)

    # closeness is symmetric, so the first peak with a close partner merges with the first close peak after it;
    # the peaks before start have no close partner
    start = 0
    while (pair := next(((idx1, idx2) for idx1 in range(start, len(mzs)) for idx2 in range(idx1 + 1, len(mzs))
                         if is_close(idx1, idx2)), None)) is not None:
        start = pair[0]
        merge(*pair)
        # the merged peak (at the end) is the only possible partner of the peaks before start
        while (idx0 := next((idx for idx in range(start) if is_close(idx, len(mzs) - 1)), None)) is not None:
            start = idx0
            merge(idx0, len(mzs) - 1)

    # sort by masses
    #  this first pairs each mz and intensity, sorts by mass (and intensity on second order)
    s = tuple(zip(*sorted(zip(mzs, intensities))))
    return list(s[0]), list(s[1])
