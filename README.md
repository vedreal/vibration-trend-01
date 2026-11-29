[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vedreal/vibration-trend-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vedreal/vibration-trend-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

`main.py` (Python 3.13, standard library only) reads one UTF-8 JSON line per
`.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) with keys `timestamps`
and `values`, and writes one UTF-8 JSON line per matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`) with keys `label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data` (rules A/B/C from the competition spec).

Method, all in log space where multiplicative changes are additive:

- Inactive floor readings are removed (largest gap in sorted log values,
  plus a local rule against time neighbours), then isolated sensor glitches.
- Rules A/B (`<15` active readings, active span `<14` days) give
  `insufficient_data`.
- Departure is found from a smoothed level grid plus a raw elevated-reading
  path, skipping brief restart transients; rule C covers tail-only
  departures.
- Shape comes from peak / end / middle levels and the post-onset slope;
  onset from a piecewise flat+linear fit (rise), level crossings plus a
  changepoint scan (step), or a half-peak crossing (spike).
- Fully deterministic (no randomness, no wall-clock) and fast: a 30,000
  reading series classifies in ~0.4 s, well under the 1.2 s cap.

Dev examples: 8/8 pass the kit's reference checker.
