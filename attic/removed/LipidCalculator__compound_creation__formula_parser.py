# Removed from LipidCalculator/compound_creation/formula_parser.py during the restructure (unused or broken).
# Kept for reference only, not importable as is.


def is_part_of_numeric(x: str) -> bool:
    return x.isdigit() or (x == '.')


def test_performance():
    import time
    from tqdm import tqdm

    C_range = range(-10, 31)
    H_range = range(10, 81, 2)
    O_range = range(0, 21)
    N_range = range(11)
    charges = [2, 1, -1, -2]

    n_iter = len(C_range) * len(H_range) * len(O_range) * len(N_range) * len(charges)

    t0 = time.time()
    for c in tqdm(C_range, 'running test', total=len(C_range)):
        for h in H_range:
            for o in O_range:
                for n in N_range:
                    for charge in charges:
                        d = dict(C=c, H=h, O=o, N=n)
                        d['+'] = charge
                        cd = CompoundDict(d)
                        cd.formula
    t1 = time.time()
    print(f'took {t1 - t0:.3f} s for {n_iter} iterations')
