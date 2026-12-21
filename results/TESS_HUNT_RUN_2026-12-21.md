# TESS hunt, first run (2026-12-21)

**Result: 0 new planet candidates.** 90 stars searched, none with a TOI, CTOI or
known planet. Every signal failed at least one false-positive check.

| Pool | Stars | Data |
|---|---|---|
| Newest | 30 | TESS-SPOC FFI, sector 86 (newest TESS-SPOC sector at MAST on this date) |
| Oldest | 30 | TESS-SPOC FFI, sectors 1-13 |
| Faint / rarely searched | 30 | TGLC FFI, Tmag 13.5-16 |

Signals worth noting (all rejected, none are planets):

- TIC 219895032 (sector 86, Tmag 11.5): 0.637-day, 2,165 ppm signal passed the
  first version of the checks. The folded light curve is a smooth wave with two
  dips per cycle, and the star is a 6,900 K, 3.2 solar-radius subgiant, so it is
  almost certainly pulsating. A planet at that period would orbit at about 1.1
  stellar radii, inside the star in practice. Added the `orbit_outside_star`
  check (a/R* > 2), which now rejects it.
- TIC 101652198 (sector 13, Tmag 12.2): 0.823-day, 1.6% variation, fails the
  sinusoid test. Looks like a contact binary or ellipsoidal variable.
- TIC 176305187 (sector 8, Tmag 15.2, TGLC): 0.689-day, 3.5% variation,
  implied size above 2 Jupiter radii and a sinusoidal shape. Stellar variability.

Files: `results/tess_hunt/` (oldest and faint pools) and
`results/tess_hunt_recent/` (newest pool): `SUMMARY.md`, `all_signals.csv`,
`stars_searched.csv`, and plots of the strongest signals.

Notes on this run:
- QViT-Exo did not score these signals; the trained checkpoint is not in git.
- The faint pool draws up to 15 stars per sky patch, so its 30 stars come from
  a few patches. TGLC aperture flux on Tmag 15-16 stars is noisy; many faint
  signals were artefacts that the depth and radius checks removed.
