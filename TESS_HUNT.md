# TESS hunt: searching new stars for planet candidates

`tess_hunt/` searches TESS light curves of stars that are not yet TOIs, CTOIs
or known planets, and vets every signal it finds for false positives.

## Four pools

| Pool | Light curves | Brightness | Why |
|---|---|---|---|
| `recent` | TESS-SPOC FFI, newest sectors | Tmag 9-13.5 | fresh data, little time for others to search |
| `oldest` | TESS-SPOC FFI, sectors 1-13 | Tmag 9-13.5 | Year 1, now with 6 years of later sectors to confirm |
| `unsearched` | TGLC FFI | Tmag 13.5-16 | below the QLP search limit, rarely searched |
| `deep` | TESS-SPOC FFI, 24 sectors together | Tmag 6-11.5, 0.3-1.5 solar radii | finds smaller planets |

"Unsearched" means no TOI or CTOI and fainter than the main QLP search; it
does not prove no one has ever looked.

## Run

```bash
pip install lightkurve astroquery matplotlib pandas
python scripts/run_tess_hunt.py --per-pool 30 --out results/tess_hunt
# with your trained QViT-Exo weights as a second opinion
python scripts/run_tess_hunt.py --per-pool 30 --checkpoint models/quantum_vit/best_model.pt
# new stars only: leave out those of earlier hunts
python scripts/run_tess_hunt.py --per-pool 30 --out results/hunt2 --skip results/tess_hunt/stars_searched.csv
# search on an NVIDIA GPU: same results, faster for many sectors
python scripts/run_tess_hunt.py --pools deep --per-pool 30 --gpu --workers 2
```

Needs network access to `mast.stsci.edu`, `exofop.ipac.caltech.edu` and
`exoplanetarchive.ipac.caltech.edu`. Outputs go to `results/tess_hunt/`:
`SUMMARY.md`, `candidates.csv`, `all_signals.csv`, `stars_searched.csv`, and a
plot per strong signal in `plots/`.

Tests (no network): `pytest tests/test_tess_hunt.py --noconftest -o addopts=""`

## One shared list, two machines

| Where | What | How |
|---|---|---|
| GitHub, every night | 100 new stars from the newest sectors, then 50 from the `deep` pool | `.github/workflows/nightly-search.yml` |
| Laptop, when started | 1,000 stars per start from the `deep` and `oldest` pools, on the GPU | double-click `big_search.bat` |

Both run `scripts/shared_hunt.py`. It keeps every searched star on the branch
[`hunt-log`](../../tree/hunt-log), leaves those out of the next search, and saves after
every 50 stars, so stopping loses one batch at most. `big_search.bat` also adds the lists
of earlier searches from `../_bighunt`. Options after its name go to the scripts, for example
`big_search.bat --stars 3000 --pools deep`.

On that branch, `totals.json` has the number of different stars searched so far, `batches.csv` one line per
batch, and `signals_rejected.csv` the strongest rejected signal of each star.

GitHub sometimes skips a scheduled night. `.github/workflows/missed-search.yml` checks twice a day and
messages the owner in the issue "Run updates" if the last search on GitHub is 30 or more hours old.

A signal that passes every check becomes a draft release with its plot and numbers.
Drafts are visible only to people who can write to this repository, and the public totals
only count them. It is a signal to look at, nothing more, until the steps under
"Before submitting a CTOI" are done.

The nightly job uses the trained models if they were sent to it as a private draft:
`python scripts/shared_hunt.py --stars 0 --send-models`. Without them the strict checks
decide alone, so more false alarms get through. The column `judge` says which of the two it was.

## What the pipeline does

1. Clean: drop flagged cadences, normalise.
2. Detrend: sliding quadratic fit (0.75-day window) with clipping.
3. Search: Box Least Squares, 0.5 d to half the observed time (at most 55 d), up to 2 signals per star.
4. Refit: re-detrend with transits masked, fine period/duration grid, so depths
   are not biased low.
5. Vet (hard checks must all pass): SNR >= 7.1, SDE >= 8, >= 2 transits, no
   single event dominates, odd/even depth < 3 sigma or 15%, secondary eclipse < 3 sigma,
   depth < 5%, implied radius < 2 Jupiter radii, duty cycle < 0.15, box beats a
   sinusoid and any wave at 1/2 to 1/6 of the period, centroid shift < 8 sigma (when centroids exist),
   no catalogued object within 2' at the same period or a simple multiple. Soft flags:
   duration too long for the star, transits at data-gap edges. A dip shorter than a
   quarter of a central transit is rejected too.
   For stars with more than four sectors, more than the models learned from, every dip is also
   compared with the days around it (`tess_hunt/steady.py`): the dips must stand out from the
   star's own changes and be alike. On 28 test stars this kept 157 of 169 recovered artificial
   planets, and it rejected all 3 signals that the models had accepted in the first nightly deep
   search (`results/tess/steady_check.json`).
   If `scripts/train_weighed.py` has been run, only SNR, the number of transits, the
   orbit, the sinusoid and faster-wave tests, the too-short test, the neighbour match and a looser
   size limit of 3 Jupiter radii stay strict (`STRICT` in `tess_hunt/weighed.py`). The trained
   model weighs the other checks together with the light curve and the camera images.
   The faster-wave test and the 3 Jupiter radii limit reject none of 206 known planets outside the blind test.
   A star without a listed radius gets one from its colour, brightness and distance; most of these are large stars.
   A candidate whose dips keep less than half their depth in other sectors is not put on the strong
   list, unless the dips are still clear there.
6. Score: transparent baseline score from SNR and checks. If a checkpoint is
   given, QViT-Exo also scores the folded light curve. It was trained on Kepler
   DR25, so its TESS scores are a second opinion.

## Before submitting a CTOI

A signal that passes is only worth a human look. Before uploading:

- Look at the plot: clear dips in both odd and even transits, flat secondary window.
- Check the target pixel file (lightkurve `search_targetpixelfile`) for a nearby
  star that dims instead, and look at the star's neighbours on ExoFOP.
- Recover the same signal in a second pipeline (QLP or eleanor) or another sector.
- Search ExoFOP for the TIC ID once more in case it became a TOI meanwhile.

CTOIs are uploaded on ExoFOP-TESS with a free ExoFOP account. The upload asks for
the TIC ID, period, epoch (BJD), depth (ppm), duration (hours) with
uncertainties, and notes; check the current form for the exact fields.
`candidates.csv` has these numbers. T0 in the CSV is BTJD = BJD - 2457000.
