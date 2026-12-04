# Final publication verification

Checked December 4, 2026 on Windows with Python 3.12.14.

## Clean environment

A new virtual environment with system-site packages disabled installed all dependencies from `requirements.txt`. `pip check` reported no broken requirements. This check used the published version pins, with no local library overrides or machine-specific application paths in project setup instructions.

The following completed successfully in that environment:

```sh
python -m unittest discover -v
python download_data.py --offline --as-of 2026-11-10
python train.py --as-of 2026-11-10
python predict.py --home Arsenal --away Chelsea --date 2026-11-21 --output work/predictions.csv
```

All 56 tests passed. Regenerated `selection.json` and `evaluation.json` matched the original package exactly, and all 380 held-out prediction rows matched. The final training run also rebuilt `dashboard.html` using the included template. Models remain generated local files; the dashboard embeds its report and requires no Python installation to view.

## Dashboard check

The local HTML dashboard loaded in headless Microsoft Edge. Team selection and home/away swapping worked; same-team options were disabled; no JavaScript errors occurred. The layout fit a 390-pixel-wide mobile viewport without horizontal overflow. Desktop and mobile screenshots were inspected during publication; the desktop screenshot is included in `docs/dashboard.png`.

## Boundaries

This verifies reproducibility of the previously inspected historical experiment, not a new untouched holdout or live predictive performance. Data still ends September 20, 2026; future-dated example forecasts use that stale snapshot. Exact-score and goal-total performance was not separately backtested. No market edge is claimed. macOS/Linux setup commands are documented but were not executed in this Windows verification. The upstream dataset's CC0 terms are preserved; a separate code license has not been selected.
