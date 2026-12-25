<img width="1672" height="941" alt="QViT-Exo banner" src="https://github.com/user-attachments/assets/b9361900-b92b-442e-adc7-86f29b07a3b5" />




# QViT-Exo: Exoplanet Transit Classification with Conformal Prediction and a Controlled Test of a Quantum Layer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21867286.svg)](https://doi.org/10.5281/zenodo.21867286)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![Tests](https://github.com/Shy4n7/QViT-Exo/actions/workflows/tests.yml/badge.svg)](https://github.com/Shy4n7/QViT-Exo/actions/workflows/tests.yml)
![PyTorch](https://img.shields.io/badge/PyTorch-ViT--B%2F16-EE4C2C)
![PennyLane](https://img.shields.io/badge/PennyLane-QONN-6C3FB5)

> A controlled comparison of boosted trees, a CNN and Vision Transformers, with and without a simulated quantum layer, for telling exoplanet transits from false positives.

This repository accompanies the paper:

> **Exoplanet Transit Classification with Conformal Prediction and a Controlled Test of a Quantum Layer**
> Shyan Paul

**Author:** [Shyan Paul](https://github.com/Shy4n7), ML researcher and quantum computing enthusiast.

> **Corrected results.** Earlier versions reported 91.2% recall for the quantum model, and a benefit from the quantum layer. A review found errors in the data preparation and evaluation. Everything was rebuilt and retrained, and the numbers below replace the earlier ones. The quantum benefit did not hold up. Files in `results/` and `figures/` outside `results/viability/` and `results/tess/` are from the earlier version.

## Key results

Kepler confirmed planets against false positives: 1,138 test signals (413 planets). No star appears in more than one split. Average of three seeds; the threshold is set for 95% recall on validation stars.

| Model | PR-AUC (95% interval) | Recall | Precision | False positive rate |
|---|---|---|---|---|
| Boosted trees | 0.988 (0.981 to 0.995) | 93.5% | 96.0% | 2.2% |
| 1D CNN | 0.992 (0.987 to 0.996) | 95.2% | 97.0% | 1.7% |
| Trees + CNN average | 0.993 (0.988 to 0.996) | 93.5% | 97.0% | 1.7% |
| ViT | 0.974 (0.964 to 0.983) | 94.4% | 85.3% | 9.2% |
| ViT + quantum layer | 0.976 (0.967 to 0.984) | 94.4% | 85.7% | 9.0% |
| ViT + ordinary layer | 0.976 (0.966 to 0.984) | 95.6% | 85.3% | 9.4% |

- **Boosted trees are the recommended model.** The rule was fixed before testing: take the simplest model within 0.005 validation PR-AUC of the best.
- **The quantum layer does not help.** Against an ordinary layer of the same shape, the PR-AUC difference is +0.0003 (95% interval -0.0022 to +0.0026).
- **The ViT is worse than boosted trees on Kepler**, by 0.014 PR-AUC.

### TESS, without retraining

543 TESS signals (291 confirmed planets, the rest known false positives), scored with the Kepler models and Kepler thresholds.

| Model | PR-AUC | ROC-AUC (95% interval) | Recall | False positive rate |
|---|---|---|---|---|
| Boosted trees | 0.822 | 0.801 (0.764 to 0.838) | 56.4% | 13.5% |
| 1D CNN | 0.856 | 0.843 (0.809 to 0.877) | 51.5% | 8.3% |
| Trees + CNN average | 0.850 | 0.832 (0.798 to 0.866) | 53.3% | 8.3% |
| ViT | 0.861 | 0.850 (0.816 to 0.881) | 73.5% | 22.2% |
| ViT + quantum layer | 0.863 | 0.853 (0.819 to 0.884) | 72.9% | 21.0% |
| ViT + ordinary layer | 0.867 | 0.857 (0.824 to 0.887) | 73.5% | 21.4% |

The Kepler models transfer only partly, and the quantum layer gives no benefit here either.

### TESS, after training on TESS

The same 543 test signals, scored by models trained on 1,221 other TESS signals. Every model did better on validation when it started from its Kepler version, so that version is shown. Thresholds are set for 95% recall on validation stars.

| Model | PR-AUC | ROC-AUC (95% interval) | Recall | False positive rate |
|---|---|---|---|---|
| Boosted trees | 0.935 | 0.929 (0.907 to 0.950) | 94.2% | 26.6% |
| 1D CNN | 0.918 | 0.913 (0.886 to 0.937) | 90.4% | 28.6% |
| Trees + CNN average | 0.932 | 0.931 (0.907 to 0.951) | 93.8% | 29.8% |
| ViT | 0.897 | 0.899 (0.870 to 0.925) | 91.8% | 32.1% |
| ViT + quantum layer | 0.906 | 0.900 (0.873 to 0.924) | 91.4% | 32.1% |
| ViT + ordinary layer | 0.900 | 0.896 (0.868 to 0.921) | 92.4% | 32.9% |

- **Training on TESS helps every model.** The recommended one here is the trees + CNN average, by the same rule as on Kepler.
- **Do not let a model decide alone.** At these thresholds 27% to 33% of false positives are accepted.
- **The quantum layer still does not help.** Against the ordinary layer, the ROC-AUC difference is +0.004 (95% interval -0.004 to +0.013).

### Do the camera images help?

A small ViT (60 thousand weights) and a small CNN were trained on 15x15-pixel images of the same TESS stars: the dip, the average image and the position of the star. Validation stars chose the CNN (PR-AUC 0.837 against 0.814 for the ViT). Its score was combined with the trees + CNN average on calibration stars. In this table each model's score is averaged over the three seeds.

| Test stars | ROC-AUC | Recall | False positive rate |
|---|---|---|---|
| Trees + CNN average | 0.931 | 93.8% | 29.0% |
| With the image model | 0.943 | 94.5% | 21.4% |

- **The images help.** The ROC-AUC gain is +0.013 (95% interval +0.005 to +0.020).
- **The ViT is not better than the CNN.** On images alone the test ROC-AUC is 0.832 (0.795 to 0.866) for the ViT and 0.819 (0.783 to 0.852) for the CNN.
- The hunt uses the image model for every signal that passes the checks. Without usable images only the light curve counts.

### Does the search rediscover known planets?

The whole search was run on raw light curves of the test stars, without the catalog period, epoch or label. "Before" is the original checks with the Kepler boosted trees on one sector. The later versions use the current checks and the TESS-trained trees + CNN average. All columns count the same stars: those with at least two transits in the first sector.

| Planets (259) | Before | Looser checks, TESS-trained models | Also up to four sectors | Also the image model | Also looser peak and odd/even limits (now) |
|---|---|---|---|---|---|
| Signal found | 211 (81%) | 211 (81%) | 242 (93%) | 242 (93%) | 242 (93%) |
| Passes the vetting checks | 135 (52%) | 177 (68%) | 200 (77%) | 200 (77%) | 207 (80%) |
| Model also says planet | 105 (41%) | 173 (67%) | 194 (75%) | 197 (76%) | 204 (79%) |

| False positives (242) | Before | Looser checks, TESS-trained models | Also up to four sectors | Also the image model | Also looser peak and odd/even limits (now) |
|---|---|---|---|---|---|
| Signal found | 195 (81%) | 195 (81%) | 211 (87%) | 211 (87%) | 211 (87%) |
| Passes the vetting checks | 64 (26%) | 81 (33%) | 83 (34%) | 83 (34%) | 90 (37%) |
| Model also says planet | 22 (9%) | 41 (17%) | 37 (15%) | 34 (14%) | 39 (16%) |

Compared with "before", far more planets are kept, but more false positives get through. Two checks (odd/even depth and centroid shift) were loosened because the first run showed that they rejected real planets. Their new limits were tuned on training stars, but the choice of which checks to change came from these test stars, so the later figures may be slightly optimistic. The last column uses limits for the strength of the peak and the odd/even difference that `scripts/tune_checks_tess.py` chose on validation and calibration stars.

The same comparison of one and up to four sectors for all test stars, including those with fewer than two transits in the data:

| Step | Planets (293), one sector | Planets, up to four | False positives (253), one sector | False positives, up to four |
|---|---|---|---|---|
| Signal found | 212 (72%) | 256 (87%) | 195 (77%) | 216 (85%) |
| Passes the vetting checks | 177 (60%) | 209 (71%) | 81 (32%) | 87 (34%) |
| Model also says planet | 173 (59%) | 203 (69%) | 41 (16%) | 41 (16%) |

With the image model, the last row for up to four sectors becomes 206 planets (70%) and 37 false positives (15%), and with the looser limits as well 214 planets (73%) and 42 false positives (17%).

**The hunt now uses a different judge** (`scripts/train_weighed.py`). Six rules can still reject a signal alone, among them a new one for dips too short for their orbit. A trained model weighs all the other checks. It averages boosted trees, boosted trees that also see the values of the checks, and a small network with one branch per kind of evidence (odd and even dips, second dip, moving star, single dips), modelled on [ExoMiner](https://arxiv.org/abs/2502.09790v3). It also learned from the noise signals that the search finds. Design and limit were fixed on other stars, and then the blind test was run once, on the same signals as before:

| All test stars, up to four sectors | Before | Now |
|---|---|---|
| Planets accepted (293) | 214 (73%) | **227 (77%)** |
| False positives accepted (253) | 42 (17%) | **25 (10%)** |
| Other signals accepted (noise, or a second dip of the star) | 46 | **41** |

The drop in false positives is clear (4 new, 21 gone, p < 0.001). The gain in planets is likely but not certain (29 new, 16 lost, p = 0.07).

The pixel check compares images in and out of transit to see whether the dip comes from a neighbouring star. On 150 planets and 150 known neighbour cases it had not been tuned on, it blamed a neighbour for 3 planets (2%) and caught 64 neighbour cases (43%). Passing it does not prove that the dip is on the target.

For signals that pass everything, the hunt also reports whether a neighbouring star can be ruled out: even if the neighbour vanished completely, the dip would be shallower than the one seen. On the test stars this cleared 90 of 291 planets (31%), and wrongly cleared 3 of 85 known neighbour cases (4%). It is information only and rejects nothing, because most real planets cannot be cleared this way.

The hunt sorts what it accepts into two lists. "Strong" candidates have a model score of at least 0.5 and no sign in Gaia DR3 that the star is really two stars (a wobble, a changing velocity, or an entry as a double star). The rest is "worth a look", including everything the models or Gaia know nothing about. The Gaia limits were chosen on training stars and the score on validation and calibration stars. In the blind test:

| | Planets (293) | False positives (253) |
|---|---|---|
| Accepted | 227 (77%) | 25 (10%) |
| On the strong list | 178 (61%) | 13 (5%) |

Two more checks put a candidate on a third list, "ruled out":

- **Known double stars.** The variable star index lists the star, or a neighbour with a matching period, as an eclipsing pair. On the training, validation and calibration stars this marks 122 of 891 false positives and 3 of 838 planets.
- **The dips do not come back.** Every sector that the search did not use is checked at the predicted times, leaving out the deepest dip so that a single glitch does not count. Sectors that TESS-SPOC does not have come from the separate QLP light curves. On validation and calibration stars (`scripts/check_repeats_tess.py`) all 128 planet signals with enough unused data passed, and 7 of 22 unexplained signals were ruled out. Only 7 of those planet signals have a signal strength below 15, so the check is less certain for weak ones. It does not catch double stars, whose dips do come back.

Retraining the boosted trees with the Gaia values was tried on validation and calibration stars. It was not clearly better than this simple rule, so the rule was kept.

`scripts/run_triceratops.py` asks a second opinion about the final candidates from [TRICERATOPS](https://github.com/stevengiacalone/triceratops), which calculates how likely a false positive is from the shape of the dip and the stars nearby. It needs its own Python environment (see the script). On 8 known planets and 8 false positives it called 3 planets likely and left 5 unclear, and it flagged 6 false positives and left 2 unclear. Its answer varies from run to run, so the script reports a mean. It is information only: "likely a planet" is not a confirmation.

`run_tess_hunt.py` searches up to four TESS-SPOC sectors per star (`--max-sectors`; 24 in the `deep` pool), applies the checks and the pixel check, then the TESS-trained trees + CNN average combined with the image model, if `models/tess/` exists. TGLC light curves, used for the faint stars, are not scored because the models were not trained on them.

The largest search so far covered 2,653 stars: 1,000 from the newest sectors, 1,000 from the oldest and 653 faint ones. 28 signals on 25 stars passed the first checks, and the two checks above ruled out 14 of them. None of the rest is convincing: the clearest, on TIC 461713703, is most likely a pair of eclipsing stars according to TRICERATOPS (false positive probability 99%).

A later search covered 2,597 more stars with the new judge. It flagged signals on 11 stars, and none of them passed every check. All searches together cover 7,194 different stars.

Two signals from the other searches are described in a [short report](https://doi.org/10.5281/zenodo.25612862) as planet candidates. The radii assume that the dip is a planet crossing that star.

| Star | Period | Radius (Earth = 1) | False positive probability |
|---|---|---|---|
| TIC 93011440 | 4.7900 days | about 2.8 | about 2% |
| TIC 219816151 | 1.53331 days | about 1.1 | 7.2% |

The TESS pipeline had already detected the second signal automatically. The report is not peer-reviewed, and neither candidate is validated or confirmed. **No new planet has been confirmed.**

### How small a planet can the search find?

580 artificial planets with periods of 1 to 13 days were hidden in the light curves of 290 test stars, whose real transits were cut out, and searched with up to four sectors. The pixel check and the image model are left out, because the camera images do not contain the planet.

| Planet radius (Earth = 1) | Hidden | Signal found | Passes the vetting checks | Model also says planet |
|---|---|---|---|---|
| 0.8 to 1.5 | 117 | 8 (7%) | 7 (6%) | 7 (6%) |
| 1.5 to 2.5 | 101 | 40 (40%) | 28 (28%) | 28 (28%) |
| 2.5 to 4 | 94 | 59 (63%) | 49 (52%) | 47 (50%) |
| 4 to 7 | 142 | 125 (88%) | 114 (80%) | 110 (77%) |
| 7 to 12 | 126 | 122 (97%) | 106 (84%) | 106 (84%) |

Most planets below 2.5 Earth radii are lost in the search itself: their dips are too faint in four sectors.

Searching more sectors helps. 200 artificial planets with periods of 1 to 25 days were hidden in 50 bright, small stars without known planets, and the same light curves were searched with 4, 12 and 24 sectors. The numbers are planets that were found and passed the vetting checks; the models were not used here.

| Planet radius (Earth = 1) | Hidden | 4 sectors | 12 sectors | 24 sectors |
|---|---|---|---|---|
| 0.8 to 1.25 | 58 | 2 | 5 | 10 |
| 1.25 to 1.75 | 41 | 1 | 3 | 10 |
| 1.75 to 2.5 | 49 | 19 | 25 | 30 |
| 2.5 to 4 | 52 | 33 | 37 | 39 |
| All | 200 | 55 (28%) | 70 (35%) | 89 (45%) |

Without a hidden planet, the same 50 stars gave 10, 6 and 11 signals that pass these checks, so the number of false alarms stays about the same. The `deep` pool of the hunt uses this: bright, small stars, with 24 sectors searched together.

### Conformal prediction sets on Kepler (90% target)

| Model | ECE | Coverage | Abstained | FPR, all | FPR, when confident |
|---|---|---|---|---|---|
| Boosted trees | 0.024 | 89.0% | 9.9% | 2.5% | 0.9% |
| 1D CNN | 0.012 | 87.9% | 11.4% | 2.6% | 0.5% |
| Trees + CNN average | 0.015 | 87.1% | 12.4% | 2.6% | 0.3% |
| ViT | 0.036 | 89.5% | 6.2% | 7.7% | 3.8% |
| ViT + quantum layer | 0.044 | 88.9% | 6.9% | 6.5% | 4.0% |
| ViT + ordinary layer | 0.033 | 89.7% | 5.8% | 7.6% | 5.0% |

Coverage of the CNN and of the trees + CNN average is slightly below the target; their 95% intervals end just under 90%.

### Limits

- Except in the rediscovery test, the period, epoch and duration come from a catalog. This measures vetting of known signals, not detection.
- Catalog labels were partly decided with diagnostics similar to our features, which may make the task easier than real vetting.
- Undecided candidates are left out of training and testing.
- The quantum layer is simulated. It was not run on quantum hardware.

---

## How it works

1. **Light curves.** All available Kepler quarters are detrended with the transits masked, then folded on the catalog period.
2. **Three inputs per signal.** The folded curve (whole orbit and zoom), a 4-channel image (recurrence plot and GADF of each), and 18 measured features such as depth, odd/even difference, secondary eclipse, centroid shift and star size.
3. **Models.** Boosted trees use the features. The CNN uses the curves and features. The ViT-B/16 uses the images and features, optionally with a 4-qubit simulated layer or an ordinary layer of the same shape.
4. **Uncertainty.** Split conformal prediction, with one threshold per class, marks signals that a person should check.

## Quickstart

```bash
pip install -r requirements.txt

python scripts/download_kepler_full.py            # catalog and light curves, about 3.5 GB, resumable
python scripts/build_dataset.py                   # inputs for every signal
python scripts/run_comparison.py --seeds 0 1 2    # trains and tests every model
python scripts/run_tess_benchmark.py              # known-answer test on TESS
python scripts/train_tess.py                      # trains and tests every model on TESS
python scripts/build_pixel_inputs.py              # downloads the camera images (about 20 GB of traffic)
python scripts/train_pixel_vit.py                 # trains and tests the image models
python scripts/train_weighed.py                   # trains the hunt's judge, which weighs the checks
python scripts/blind_recovery_tess.py             # does the search rediscover known planets?
python scripts/check_pixels_tess.py               # tests the pixel check
python scripts/check_neighbours_tess.py           # tests the neighbour check
python scripts/injection_test_tess.py             # how small a planet can the search find?
python scripts/more_sectors_test_tess.py results/tess_hunt  # do more sectors help? Needs a finished hunt
```

Results are written to `results/viability/` (Kepler, and Kepler models on TESS) and `results/tess/`. On an RTX 3050 Laptop GPU (4 GB), the Kepler training takes about two and a half hours. Each script lists its options with `--help`.

Other scripts: `train_vit.py` and `train_quantum_vit.py` train one model, `run_uq.py` makes conformal sets for a checkpoint, `run_interpretability.py` draws attention maps, and `run_tess_hunt.py` searches TESS stars for new signals. `shared_hunt.py` runs it every night on GitHub, and on demand on a laptop, with one shared list of searched stars (see [TESS_HUNT.md](TESS_HUNT.md)).

## Repository structure

```
configs/                 data, model and uncertainty settings
src/data/                catalog, splits, light curve views, images, dataset
src/models/              CNN, ViT, quantum ViT, checkpoint loading
src/training/            trainer and the shared training session
src/uq/                  conformal prediction and calibration
src/interpretability/    attention analysis
tess_hunt/               TESS search: download, detection, vetting
scripts/                 the commands above
tests/                   run with: pytest tests/
paper/                   paper source
```

---

## What I learned

- Two models with nearly the same F1 can look very different at one threshold, so precision-recall curves say more than a single recall figure.
- Conformal prediction gives a coverage target you can check, but the abstention rate has to be reported next to it.
- A null result needs a sanity check on the test itself. In an earlier version, a correlation of exactly 0.0000 was a sign that the mask was empty.
- Most periodic dips in TESS data are variable stars or noise, so vetting matters as much as detection.

## License

[MIT](LICENSE)

Data: Kepler and TESS data are publicly available from the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and
[MAST](https://mast.stsci.edu/) under their respective open-data policies.
