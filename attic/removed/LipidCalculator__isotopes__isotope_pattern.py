# Removed from LipidCalculator/isotopes/isotope_pattern.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def predict_deltas_for_ms1(
        ms1_pattern: "PeakList",
        formula: str,
        adduct_type,
        atoms_to_fit: list[str],
        plts=False
) -> dict[str, float]:
    # we need to account for the fact that the MS1 spectrum contains IONS
    #  generally, we assume that peaks in the MS1 spectrum are the [M+adduct]+ masses, so it is easiest to convert the
    #  m/z values to M using the adduct type
    ...
    mzs = ms1_pattern.mzs
    # convert to M using adduct_type
    adduct = Adduct(adduct_type)
    Ms = [adduct.mz_to_mass(mz) for mz in mzs]
    iso_pattern = IsotopePattern(
        masses=Ms,
        intensities=ms1_pattern.intensities
    )
    model = IsoPatternFit(formula=formula, atoms_fit=atoms_to_fit, measured_isotope_pattern=iso_pattern)
    model.fit_spectrum(scalar_min=False)
    if plts:
        ax = model.iso_pattern.plot(linefmt='blue')
        iso_pattern.plot(ax=ax, shift=1, linefmt='orange')
        # plt.legend(['measured', 'fitted'])
        plt.show()

    return model.iso_table.dataframe.delta.to_dict()


def direct_predict_d13C_exact(formula, iso_pattern: IsotopePattern, d2H: float = -200) -> float:
    parsed = ParseFormula(formula)
    nH = parsed.get('H', 0)
    nC = parsed.get('C', 0)
    nO = parsed.get('O', 0)
    nN = parsed.get('N', 0)

    if nC == 0:
        raise ValueError('cannot calculate d13C for molecule without carbon')

    M0 = iso_pattern.intensities[0]
    M1 = iso_pattern.intensities[1]

    if nH > 0:
        f_H = f_VSMOV_H2 * (d2H / 1000 + 1) * (nH - 1)
    else:
        f_H = 0
    if nO > 0:
        f_O = (nO - 1) * isotope_properties.loc['O[17]', 'Isotopic Composition'] / isotope_properties.loc[
            'O[16]', 'Isotopic Composition']
    else:
        f_O = 0
    if nN > 0:
        f_N = (nN - 1) * isotope_properties.loc['N[15]', 'Isotopic Composition'] / isotope_properties.loc[
            'N[14]', 'Isotopic Composition']
    else:
        f_N = 0

    fC = (M1 / M0 - f_H - f_O - f_N) / (nC - 1)
    return (fC / f_VPDB_C13 - 1) * 1000


def test_archaeol():
    formula = 'C43H88O3'

    _pH1 = isotope_properties.loc['H[1]', 'Isotopic Composition']
    _pH2 = isotope_properties.loc['H[2]', 'Isotopic Composition']
    _pC12 = isotope_properties.loc['C[12]', 'Isotopic Composition']
    _pC13 = isotope_properties.loc['C[13]', 'Isotopic Composition']
    _pN14 = isotope_properties.loc['N[14]', 'Isotopic Composition']
    _pN15 = isotope_properties.loc['N[15]', 'Isotopic Composition']
    _pO16 = isotope_properties.loc['O[16]', 'Isotopic Composition']
    _pO17 = isotope_properties.loc['O[17]', 'Isotopic Composition']
    # _pO18 = isotope_properties.loc['O[18]', 'Isotopic Composition']
    # P has only one stable isotope
    # _pS32 = isotope_properties.loc['S[32]', 'Isotopic Composition']
    # _pS33 = isotope_properties.loc['S[33]', 'Isotopic Composition']
    # _pS34 = isotope_properties.loc['S[34]', 'Isotopic Composition']
    # _pS36 = isotope_properties.loc['S[36]', 'Isotopic Composition']

    parsed = ParseFormula(formula)
    nH = parsed.get('H', 0)
    nC = parsed.get('C', 0)
    nO = parsed.get('O', 0)
    nN = parsed.get('N', 0)

    use_one_correc = False
    I0_th = _pC12 ** nC * _pO16 ** nO * _pH1 ** nH * _pN14 ** nN
    I1_C = _pC12 ** (nC - 1) * _pC13 * _pO16 ** nO * _pH1 ** nH * _pN14 ** nN * (nC - use_one_correc)
    I1_C2 = _pC13 / _pC12 * nC * I0_th
    I1_H = _pC12 ** nC * _pO16 ** nO * _pH1 ** (nH - 1) * _pH2 * _pN14 ** nN * (nH - use_one_correc)
    I1_H2 = _pH2 / _pH1 * nH * I0_th
    I1_O = _pC12 ** nC * _pO16 ** (nO - 1) * _pO17 * _pH1 ** nH * _pN14 ** nN * (nO - use_one_correc)
    I1_O2 = _pO17 / _pO16 * nO * I0_th
    I1_N = _pC12 ** nC * _pO16 ** nO * _pH1 ** nH * _pN14 ** (nN - 1) * _pN15 * (nN - use_one_correc)
    I1_N2 = _pN15 / _pN14 * nN * I0_th

    I1_th = I1_C + I1_H + I1_O + I1_N
    I1_th2 = (_pC13 / _pC12 * nC + _pO17 / _pO16 * nO + _pH2 / _pH1 * nH + _pN15 / _pN14 * nN) * I0_th

    print((_pH2 / _pH1 / f_VSMOV_H2 - 1) * 1000)
    print((_pC13 / _pC12 / f_VPDB_C13 - 1) * 1000)

    rC = 1 / nC * (I1_th / I0_th - _pH2 / _pH1 * nH - _pO17 / _pO16 * nO - _pN15 / _pN14 * nN)
    print((rC / f_VPDB_C13 - 1) * 1000)

    # print(I1_C2 - I1_C)
    # print(I1_H2 - I1_H)
    # print(I1_O2 - I1_O)
    # print(I1_N2 - I1_N)

    # predict the pattern
    iso_table = IsoTable(atoms_in_table='C H O'.split())
    iso_table._set_natural_probabilities()
    iso_fit = IsoPatternFit(formula=formula, iso_table=iso_table, atoms_fit='C H O'.split())
    iso_pattern = iso_fit.iso_pattern

    # predicted_pattern = isospec.IsoThreshold(
    #     formula=formula,
    #     threshold=.05
    # )

    print(iso_pattern)
    print(I0_th)
    print(I1_th)


def test_multi_delta_fit():
    formula = 'C30H58O5S'

    # generate artificial spectrum
    actual_deltaC13 = -100
    actual_deltaH2 = -200
    actual_deltaS34 = 50

    fit_elements = ['C', 'S', 'H']

    iso_table = IsoTable(
        ('H', 'delta', actual_deltaH2),
        ('C', 'delta', actual_deltaC13),
        ('S', 'delta', actual_deltaS34)
    )

    # natural abundance
    unbiased_pattern = IsoPatternFit(
        formula=formula, atoms_fit=fit_elements)
    # actual (synthetic) pattern
    measured_pattern = IsoPatternFit(
        formula=formula, atoms_fit=fit_elements, iso_table=iso_table)

    fitted_pattern = IsoPatternFit(
        formula=formula,
        atoms_fit=fit_elements,
        measured_isotope_pattern=measured_pattern.iso_pattern)
    deltas_fit = fitted_pattern.fit_spectrum(scalar_min=False)

    print('unbiased:', unbiased_pattern.iso_table.dataframe.delta.to_dict())
    print('measured:', measured_pattern.iso_table.dataframe.delta.to_dict())
    print('fitted:', fitted_pattern.iso_table.dataframe.delta.to_dict())

    ax = unbiased_pattern.iso_pattern.plot()
    measured_pattern.iso_pattern.plot(ax=ax, linefmt='orange', shift=1)
    # iso_fit3.iso_pattern.plot(ax=ax, linefmt='green', shift=2)
    fitted_pattern.iso_pattern.plot(ax=ax, linefmt='red', shift=2)
    ax.legend(['unbiased', 'measured', 'predicted', 'predicted scalar'])
    plt.show()
