# Hunt log

Written by `scripts/shared_hunt.py` on the main branch. Do not edit by hand.

- `stars_searched.csv`: every star searched so far, by the nightly job on GitHub or on the laptop. New searches leave these out.
- `signals_rejected.csv`: the strongest signal of each star that did not pass the checks.
- `batches.csv`: one line per search: how many stars, dips and passed signals.
- `totals.json`: how many different stars have been searched, how many signals passed the automatic checks, and when each machine last searched.

A signal that passes the automatic checks is not a planet, and not a planet candidate until a person has looked at it.
