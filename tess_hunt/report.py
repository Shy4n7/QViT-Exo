"""Plots and text for signals worth a human look."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def fold(time, period, t0):
    return ((time - t0 + 0.5 * period) % period) / period - 0.5


def plot_signal(path, star, sig, time, flux, flat, pgram, checks):
    fig, ax = plt.subplots(4, 1, figsize=(9, 11))
    ax[0].plot(time, flux, ",k")
    ax[0].set_title(f"TIC {star['tic']}  sector {star['sector']}  {star['author']}  Tmag {star['tmag']:.1f}")
    ax[1].plot(*pgram, "-k", lw=0.5)
    ax[1].axvline(sig.period, color="r", alpha=0.4)
    ax[1].set_xscale("log"); ax[1].set_xlabel("period (d)"); ax[1].set_ylabel("BLS power (log-likelihood)")
    ph = fold(time, sig.period, sig.t0)
    n = np.floor((time - sig.t0) / sig.period + 0.5).astype(int)
    w = 3 * sig.duration / sig.period
    for parity, c in ((0, "tab:blue"), (1, "tab:orange")):
        m = (n % 2 == parity) & (np.abs(ph) < w)
        ax[2].plot(ph[m] * sig.period * 24, flat[m], ".", ms=2, color=c,
                   label="even" if parity == 0 else "odd")
    ax[2].legend(); ax[2].set_xlabel("hours from mid-transit")
    ax[2].set_title(f"P={sig.period:.4f} d  depth={sig.depth*1e6:.0f} ppm  SNR={sig.snr:.1f}")
    ph2 = ((ph + 1.0) % 1.0) - 0.5  # centred on phase 0.5 (secondary)
    m2 = np.abs(ph2) < w
    ax[3].plot(ph2[m2] * sig.period * 24, flat[m2], ".k", ms=2)
    ax[3].set_xlabel("hours from phase 0.5 (secondary eclipse window)")
    fails = [k for k, v in checks.items() if not v[0]]
    fig.suptitle("failed: " + (", ".join(fails) if fails else "none"), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


ANSWER = {True: "yes", False: "no", None: "unknown"}


def write_summary(out_dir, rows, n_by_pool, candidates):
    out = Path(out_dir) / "SUMMARY.md"
    lines = ["# TESS hunt summary", "",
             "Stars searched per pool: " + ", ".join(f"{k}: {v}" for k, v in n_by_pool.items()),
             f"Signals found: {len(rows)}. Passed every hard check: {len(candidates)}.", ""]
    if candidates:
        lines += ["| list | TIC | pool | sector | period (d) | T0 (BTJD) | depth (ppm) | dur (h) | SNR | score | neighbour ruled out | signs of a second star | known double star | dips repeat in other sectors |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in candidates:
            signs, known = r.get("double_star_signs"), r.get("known_double_star")
            lines.append(f"| {r.get('list', '')} | {r['tic']} | {r['pool']} | {r['sector']} | {r['period']:.5f} | "
                         f"{r['t0']:.4f} | {r['depth_ppm']:.0f} | {r['dur_h']:.2f} | "
                         f"{r['snr']:.1f} | {r['score']:.2f} | {ANSWER[r.get('neighbour_ruled_out')]} | "
                         f"{'unknown' if signs is None else signs or 'none'} | "
                         f"{'unknown' if known is None else known or 'no'} | {ANSWER[r.get('repeats')]} |")
    else:
        lines.append("Nothing survived vetting. That is the usual first-pass result.")
    lines += ["", "Before any CTOI: inspect plots, check the target pixel file for a nearby",
              "eclipsing binary, rerun with a second pipeline (QLP or eleanor), and look the",
              "star up on ExoFOP by TIC ID."]
    out.write_text("\n".join(lines) + "\n")
    return out
