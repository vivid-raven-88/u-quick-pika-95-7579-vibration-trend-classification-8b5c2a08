# Vibration Trend Classification and Onset Estimation

[![Vibration Trend Classification and Onset Estimation](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vivid-raven-88/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/vivid-raven-88/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

An original vibration-series classifier for the [Vibration Trend Classification and Onset Estimation](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty.

## What it is

A program that reads an irregularly sampled vibration series and identifies its underlying trend plus the start of any lasting or temporary change in its baseline.

- **Model:** a robust trend/change-point estimator built from the series itself — no hardcoded thresholds tuned to one example. It separates lasting shifts from temporary excursions and reports the onset time of the change.
- **Validated:** graded on the kit's public examples with grade-local before submission.
- **Runtime:** Python 3.13, standard library only. `main.py` reads a UTF-8 JSON line from a `.in` file and writes a UTF-8 JSON line (`label`, `onset_time`) to the matching `.out` file.
