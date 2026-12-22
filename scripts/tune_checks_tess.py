"""How strict should the "clear peak" and "odd/even" checks be?

Searches the validation and calibration stars of scripts/train_tess.py, never
the test stars, and tries limits for the two checks with everything after them
(pixel check, trees + CNN average, image model) in place. The best limits have
the most accepted planets minus accepted false positives minus accepted signals
that match nothing in the catalogue; ties go to the stricter limits.

python scripts/tune_checks_tess.py
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from blind_recovery_tess import MIN_SNR, matches
from check_pixels_tess import nearest_sectors
from run_tess_benchmark import score_signals
from tess_hunt.image_model import ImageModel
from tess_hunt.pixels import pixel_check_with_images
from tess_hunt.sectors import search_star

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("tune")

TUNED = {"sde>=8", "odd_even_equal"}
SDE_LIMITS = (9.0, 8.0, 7.0, 6.0, 5.0, 4.0)
ODD_EVEN_LIMITS = (0.10, 0.15, 0.20, 0.30, 0.50, np.inf)  # fraction of the depth
ODD_EVEN_SIGMA = 3.0


def search(job) -> list[dict]:
    row, files = job
    try:
        star, _, found = search_star({"tic": row["tic"]}, files)
    except Exception as e:
        log.warning("TIC %s: %s", row["tic"], e)
        return []
    out = []
    for rank, (r, s, (*_, checks)) in enumerate(found):
        hard = {name for name, check in checks.items() if check[2] == "hard" and not check[0]}
        odd, even = s.stats["depth_odd"][0], s.stats["depth_even"][0]
        out.append({"tic": row["tic"], "rank": rank, "ra": row["ra"], "dec": row["dec"], "label": row["label"],
                    **{k: r[k] for k in ("sector", "camera", "ccd")}, "period": s.period, "epoch": s.t0, "duration": s.duration, "snr": s.snr,
                    "radius": star["radius"], "teff": star["teff"], "sde": s.sde, "odd_even_sigma": checks["odd_even_equal"][1],
                    "odd_even_difference": abs(odd - even) / abs(s.depth), "other_checks_passed": hard <= TUNED,
                    "match": matches({"period": s.period, "epoch": s.t0, "duration": s.duration}, row)})
    return out


def accepted(signals: pd.DataFrame, sde: float, odd_even: float) -> dict:
    different = (signals["odd_even_sigma"] >= ODD_EVEN_SIGMA) & (signals["odd_even_difference"] > odd_even)
    kept = signals[signals["accepted_later"] & (signals["sde"] >= sde) & ~different]
    known = (kept["match"] != "none") & (kept["snr"] >= MIN_SNR)
    counts = {"planets": int(kept.loc[known & (kept["label"] == 1), "tic"].nunique()),
              "false_positives": int(kept.loc[known & (kept["label"] == 0), "tic"].nunique()), "unmatched": int((~known).sum())}
    return {"sde": sde, "odd_even": odd_even, **counts, "value": counts["planets"] - counts["false_positives"] - counts["unmatched"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-sectors", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=Path("data/tess_benchmark"))
    ap.add_argument("--results", type=Path, default=Path("results/tess"))
    ap.add_argument("--models", type=Path, default=Path("models/tess"))
    a = ap.parse_args()

    stars = pd.read_csv(a.results / "signals.csv")
    stars = stars[stars["split"].isin(["val", "cal"])]
    folder, sectors = a.cache / "lightcurves", nearest_sectors(a.cache / "lightcurves")
    files = {t: {s: str(next(folder.glob(f"*_{t:016d}-s{s:04d}_*"))) for s in sorted(sectors[t])[:a.max_sectors]} for t in stars["tic"]}
    with ProcessPoolExecutor(a.workers) as pool:
        found = []
        for rows in pool.map(search, [(r, files[r["tic"]]) for r in stars.to_dict("records")]):
            found += rows
    signals = pd.DataFrame(found)
    signals.to_csv(a.results / "check_tuning.csv", index=False)
    log.info("%d signals, %d reach the models", len(signals), signals["other_checks_passed"].sum())

    open_ = signals[signals["other_checks_passed"]]
    base = score_signals(open_, {t: list(f.values()) for t, f in files.items()}, {"tess": a.models}, a.workers)["tess"]["trees_cnn"].reindex(open_.index)
    with ThreadPoolExecutor(8) as pool:
        pixels = list(pool.map(lambda r: pixel_check_with_images(r, r["period"], r["epoch"], r["duration"]), open_.to_dict("records")))
    model, known = ImageModel(a.models, a.results / "pixel_vit.json"), base.notna().to_numpy()
    score = pd.Series(np.nan, index=open_.index)
    score[known] = model.combine(base[known], [i for (_, i), k in zip(pixels, known) if k])
    signals["pixel"] = pd.Series([p["verdict"] for p, _ in pixels], index=open_.index)
    signals["score"] = score
    signals["accepted_later"] = (signals["score"] >= model.threshold) & (signals["pixel"] != "off_target")
    signals.to_csv(a.results / "check_tuning.csv", index=False)

    grid = [accepted(signals, sde, odd_even) for sde in SDE_LIMITS for odd_even in ODD_EVEN_LIMITS]  # strictest first, so max keeps it on ties
    report = {"stars": {"planets": int((stars["label"] == 1).sum()), "false_positives": int((stars["label"] == 0).sum())},
              "failed_pixels": sum("error" in p for p, _ in pixels), "current": grid[0], "best": max(grid, key=lambda g: g["value"]), "grid": grid}
    (a.results / "check_tuning.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "grid"}, indent=2))


if __name__ == "__main__":
    main()
