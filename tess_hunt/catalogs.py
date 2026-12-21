"""Known-object lists: TOIs, CTOIs (ExoFOP) and confirmed planets (NASA archive).

Downloaded once and cached as CSV. If you cannot reach a site, download the
file by hand and pass its path.
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
PS_URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
          "select+pl_name,tic_id,ra,dec,pl_orbper+from+pscomppars&format=csv")


def _get(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    return pd.read_csv(path, comment="#", low_memory=False)


def _col(df, *names):
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in low:
            return df[low[n.lower()]]
    return pd.Series([np.nan] * len(df))


def _coord(series, hours):
    """Degrees from a column that may hold numbers or 'hh:mm:ss' / 'dd:mm:ss' strings."""
    num = pd.to_numeric(series, errors="coerce")
    out = num.to_numpy(dtype=float).copy()
    for i, v in enumerate(series.astype(str)):
        if np.isnan(out[i]) and ":" in v:
            try:
                sign = -1.0 if v.strip().startswith("-") else 1.0
                a, b, c = (abs(float(x)) for x in v.split(":"))
                out[i] = sign * (a + b / 60 + c / 3600) * (15.0 if hours else 1.0)
            except ValueError:
                pass
    return out


class KnownObjects:
    def __init__(self, cache_dir="data/catalogs"):
        c = Path(cache_dir)
        toi = _get(TOI_URL, c / "toi.csv")
        ctoi = _get(CTOI_URL, c / "ctoi.csv")
        ps = _get(PS_URL, c / "pscomppars.csv")
        frames = []
        for df, label, name_cols in ((toi, "TOI", ("TOI",)), (ctoi, "CTOI", ("CTOI",)),
                                     (ps, "planet", ("pl_name",))):
            tic = _col(df, "TIC ID", "TIC", "tic_id").astype(str).str.extract(r"(\d+)")[0]
            frames.append(pd.DataFrame({
                "tic": pd.to_numeric(tic, errors="coerce"),
                "name": label + " " + _col(df, *name_cols).astype(str),
                "ra": _coord(_col(df, "RA", "ra"), hours=True),
                "dec": _coord(_col(df, "Dec", "dec"), hours=False),
                "period": pd.to_numeric(_col(df, "Period (days)", "pl_orbper",
                                             "Period"), errors="coerce"),
            }))
        self.df = pd.concat(frames, ignore_index=True)
        self.tics = set(self.df["tic"].dropna().astype(np.int64))
        # ExoFOP RA/Dec may be sexagesimal strings; keep only numeric rows for cone checks
        self.pos = self.df.dropna(subset=["ra", "dec"])

    def is_known(self, tic):
        return int(tic) in self.tics

    def nearby(self, ra, dec, radius_arcmin=2.0):
        if ra is None or dec is None or not len(self.pos):
            return []
        d = self.pos
        cosd = np.cos(np.radians(dec))
        sep = np.hypot((d["ra"] - ra) * cosd, d["dec"] - dec) * 60
        hit = d[sep < radius_arcmin]
        return list(zip(hit["name"], hit["period"]))
