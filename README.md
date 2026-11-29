# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vip-mts/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vip-mts/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation". `main.py` (Python 3.13, standard library only) reads one `.in`
JSON per run from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one
`.out` JSON to `MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem,
containing exactly `{"label": ..., "onset_time": ...}`.

It classifies a vibration time series into `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and
estimates the onset time of the change. The classifier is robust to the
temporary effects in the data — sensor floors, restart transients,
recurring operating levels, glitches, and daily/weekly cycles — by working
on a refined upper-envelope of the series: floor stretches are excluded,
short transients and glitches are removed from the envelope, long gaps are
bridged by interpolation, and steps are separated from sustained rises by
whether the level keeps climbing after the transition.

## Run

```sh
MAKEFUN_INPUT_DIR=/path/to/in MAKEFUN_OUTPUT_DIR=/path/to/out python3 main.py
```
