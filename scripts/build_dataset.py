"""Build model inputs for every labelled KOI from all available Kepler quarters.

1. python scripts/download_kepler_full.py      (about 3.5 GB, resumable)
2. python scripts/build_dataset.py

Writes star-disjoint CSVs: train, val (stopping and thresholds), cal (conformal
quantiles) and test (scored once), and for each KOI a folder with
image.npy (4, 64, 64), views.npy (2, 2001) and features.npy (N_FEATURES,).
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from src.data.catalog import create_splits, fetch_koi_catalog, filter_dispositions, halve_by_star
from src.data.views import make_views

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)


def process_star(job: tuple[int, list[dict], str, str]) -> list[tuple[str, str]]:
    """Build inputs for all KOIs of one star. Returns (koi, reason) for each failure."""
    kepid, kois, lightcurve_dir, output_dir = job
    path = Path(lightcurve_dir) / f"{kepid:09d}.npz"
    if not path.exists():
        return [(k["kepoi_name"], "no light curve") for k in kois]
    with np.load(path) as f:
        lc = {k: f[k] for k in f.files}
    failures = []
    for koi in kois:
        try:
            result = make_views(lc["time"], lc["flux"], koi["koi_period"], koi["koi_time0bk"],
                                koi["koi_duration"] / 24, lc["cx"], lc["cy"], lc["quarter_lengths"],
                                koi["koi_srad"], koi["koi_steff"])
        except ValueError as e:
            failures.append((koi["kepoi_name"], str(e)))
            continue
        sample = Path(output_dir) / koi["kepoi_name"].replace(".", "_")
        sample.mkdir(parents=True, exist_ok=True)
        np.save(sample / "image.npy", result.image)
        np.save(sample / "views.npy", result.views)
        np.save(sample / "features.npy", result.features)
    return failures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(_REPO_ROOT / "configs" / "data_config.yaml"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="only the first N stars (testing)")
    a = ap.parse_args()
    config = yaml.safe_load(Path(a.config).read_text())
    splits_dir, output_dir = Path(config["splits_dir"]), Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    catalog = splits_dir / "koi_catalog_raw.csv"
    raw = pd.read_csv(catalog) if catalog.exists() else fetch_koi_catalog(str(catalog), config)
    df = filter_dispositions(raw)
    train, held, test = create_splits(df, config)
    val, cal = halve_by_star(held, config["random_seed"])
    for name, part in (("train", train), ("val", val), ("cal", cal), ("test", test)):
        part.to_csv(splits_dir / f"{name}.csv", index=False)
        logger.info("%s: %d KOIs, %d stars, %.1f%% planets", name, len(part), part["kepid"].nunique(),
                    100 * (part["koi_disposition"] == "CONFIRMED").mean())

    jobs = [(int(kepid), g.to_dict("records"), config["lightcurve_dir"], str(output_dir))
            for kepid, g in df.groupby("kepid")][: a.limit]
    failures = []
    with ProcessPoolExecutor(a.workers) as ex:
        for n, failed in enumerate(ex.map(process_star, jobs, chunksize=4), 1):
            failures += failed
            if n % 500 == 0 or n == len(jobs):
                logger.info("%d/%d stars, %d KOIs failed", n, len(jobs), len(failures))
    pd.DataFrame(failures, columns=["kepoi_name", "reason"]).to_csv(splits_dir / "build_failures.csv", index=False)


if __name__ == "__main__":
    main()
