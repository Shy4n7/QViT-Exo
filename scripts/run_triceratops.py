"""How likely is each candidate of the hunt to be a false positive? Asks TRICERATOPS (Giacalone et al. 2021).

TRICERATOPS needs older packages than this project, so it gets its own environment:

python -m venv triceratops-env
triceratops-env/Scripts/python -m pip install triceratops      (bin/ instead of Scripts/ on Linux)
triceratops-env/Scripts/python scripts/run_triceratops.py results/tess_hunt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# limits for a statistically validated planet and for a likely neighbour, from Giacalone et al. (2021)
MAX_FPP, MAX_NEIGHBOUR, LIKELY_NEIGHBOUR = 0.015, 1e-3, 0.1


def verdict(fpp: float, neighbour: float) -> str:
    if not np.isfinite(fpp):
        return "unknown"
    if neighbour > LIKELY_NEIGHBOUR:
        return "likely a neighbour"
    if fpp < MAX_FPP and neighbour < MAX_NEIGHBOUR:
        return "likely a planet"
    return "likely a false positive" if fpp > 0.5 else "unclear"


def false_alarm(candidate: dict, runs: int, draws: int) -> dict:
    from triceratops.triceratops import target

    field = target(ID=candidate["tic"], sectors=np.array([candidate["sector"]]))
    pixels = candidate["aperture"]
    if pixels is None:  # TGLC light curves come from the 3x3 pixels around the star
        column, row = np.round(field.pix_coords[0][0]).astype(int)
        pixels = [[column + i, row + j] for i in (-1, 0, 1) for j in (-1, 0, 1)]
    field.calc_depths(candidate["depth"], [np.array(pixels)])
    results = []
    for _ in range(runs):
        field.calc_probs(time=np.array(candidate["time"]), flux_0=np.array(candidate["flux"]), flux_err_0=candidate["error"],
                         P_orb=candidate["period"], N=draws, exptime=candidate["exposure"], parallel=True, verbose=0)
        results.append((field.FPP, field.NFPP, field.probs.sort_values("prob").scenario.iloc[-1]))
    fpp, neighbour = (float(np.mean([r[i] for r in results])) for i in (0, 1))
    return {"fpp": fpp, "fpp_spread": float(np.std([r[0] for r in results])), "neighbour_probability": neighbour,
            "best_explanation": results[-1][2], "triceratops": verdict(fpp, neighbour)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hunt", type=Path, help="output folder of run_tess_hunt.py")
    ap.add_argument("--runs", type=int, default=5, help="the answer varies between runs, so the mean is reported")
    ap.add_argument("--draws", type=int, default=1_000_000)
    a = ap.parse_args()
    hunt = a.hunt.resolve()
    downloads = hunt / "triceratops_downloads"
    downloads.mkdir(exist_ok=True)
    os.chdir(downloads)  # TRICERATOPS writes its files to the current folder

    candidates, answers = pd.read_csv(hunt / "candidates.csv"), []
    for tic, period in zip(candidates["tic"], candidates["period"]):
        try:
            answer = false_alarm(json.loads((hunt / "folded" / f"TIC{tic}_P{period:.3f}.json").read_text()), a.runs, a.draws)
        except Exception as e:
            answer = {"triceratops": "unknown", "error": str(e)[:200]}
        answers.append({"tic": tic, "period": period, **answer})
        print(answers[-1], flush=True)
        pd.DataFrame(answers).to_csv(hunt / "triceratops.csv", index=False)


if __name__ == "__main__":
    main()
