"""Download every long-cadence Kepler quarter for each star in the KOI catalog.

Source: the public MAST bucket on AWS (no account needed). One compressed file
per star is written to --out, so an interrupted run resumes where it stopped.

python scripts/download_kepler_full.py --catalog data/splits/koi_catalog_raw.csv
"""
from __future__ import annotations

import argparse
import io
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.catalog import fetch_koi_catalog

BUCKET = "https://stpubdata.s3.amazonaws.com/"
ATTEMPTS = 4
COLUMNS = {"flux": "PDCSAP_FLUX", "cx": "MOM_CENTR1", "cy": "MOM_CENTR2"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("kepler_full")


def get(session: requests.Session, url: str) -> bytes:
    for attempt in range(ATTEMPTS):
        try:
            r = session.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def quarter_keys(session: requests.Session, kepid: int) -> list[str]:
    kic = f"{kepid:09d}"
    prefix = f"kepler/public/lightcurves/{kic[:4]}/{kic}/"
    listing = get(session, f"{BUCKET}?list-type=2&prefix={prefix}").decode()
    return sorted(re.findall(r"<Key>([^<]*_llc\.fits)</Key>", listing))


def read_quarter(raw: bytes) -> dict[str, np.ndarray]:
    with fits.open(io.BytesIO(raw)) as hdul:
        data = hdul[1].data
        t = np.asarray(data["TIME"], np.float64)
        ok = np.isfinite(t) & np.isfinite(data["PDCSAP_FLUX"]) & (data["SAP_QUALITY"] == 0)
        columns = {k: np.asarray(data[c], np.float32)[ok] for k, c in COLUMNS.items()}
        return {"time": t[ok], **columns}


def fetch_star(session: requests.Session, files: ThreadPoolExecutor, kepid: int, out: Path) -> int:
    path = out / f"{kepid:09d}.npz"
    if path.exists():
        return 0
    keys = quarter_keys(session, kepid)
    quarters = [read_quarter(raw) for raw in files.map(lambda k: get(session, BUCKET + k), keys)]
    quarters = [q for q in quarters if len(q["time"])]
    if not quarters:
        raise ValueError("no usable long-cadence quarters")
    merged = {k: np.concatenate([q[k] for q in quarters]) for k in quarters[0]}
    lengths = np.array([len(q["time"]) for q in quarters])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, quarter_lengths=lengths, **merged)
    tmp.replace(path)
    return len(quarters)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", default="data/splits/koi_catalog_raw.csv")
    ap.add_argument("--out", default="data/kepler_full")
    ap.add_argument("--star-workers", type=int, default=6)
    ap.add_argument("--file-workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(a.catalog).exists():
        fetch_koi_catalog(a.catalog, yaml.safe_load((ROOT / "configs" / "data_config.yaml").read_text()))
    stars = sorted(pd.read_csv(a.catalog)["kepid"].unique())
    stars = [int(s) for s in np.random.default_rng(0).permutation(stars)][: a.limit]
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=a.file_workers + a.star_workers))

    failed, start = [], time.time()
    with ThreadPoolExecutor(a.file_workers) as files, ThreadPoolExecutor(a.star_workers) as ex:
        jobs = {ex.submit(fetch_star, session, files, s, out): s for s in stars}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as e:
                failed.append(jobs[job])
                log.warning("KIC %d failed: %s", jobs[job], e)
            if n % 100 == 0 or n == len(stars):
                log.info("%d/%d stars, %d failed, %.0f min", n, len(stars), len(failed), (time.time() - start) / 60)
    (out / "failed.txt").write_text("\n".join(map(str, failed)))


if __name__ == "__main__":
    main()
