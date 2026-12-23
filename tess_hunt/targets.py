"""The star pools, and random sky positions to draw them from.

recent     newest TESS sectors (TESS-SPOC full-frame-image light curves)
oldest     Year 1, sectors 1-13 (TESS-SPOC FFI)
unsearched faint stars (Tmag 13.5-16), below the QLP search limit, using TGLC
           light curves; still checked against TOI and CTOI lists
deep       bright, small stars seen in at least 24 sectors, all searched
           together; finds smaller planets (scripts/more_sectors_test_tess.py)

Stars are drawn with a fixed seed, so a run can be repeated: from the file
lists of the sectors, or from random sky patches for the unsearched pool. Anything already a TOI, CTOI or known planet is skipped.
"""
from __future__ import annotations

import numpy as np

POOLS = {
    "recent": dict(author="TESS-SPOC", tmag=(9.0, 13.5), sectors=None),
    "oldest": dict(author="TESS-SPOC", tmag=(9.0, 13.5), sectors=range(1, 14)),
    "unsearched": dict(author="TGLC", tmag=(13.5, 16.0), sectors=None),
    "deep": dict(author="TESS-SPOC", tmag=(6.0, 11.5), sectors=range(1, 87), radius=(0.3, 1.5), n_sectors=24),
}


def _random_coord(rng):
    ra = rng.uniform(0, 360)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1)))
    return ra, dec
