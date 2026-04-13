# Risk-Aware PM2.5 Map

This project explores risk-aware spatial interpolation for PM2.5 over a synthetic city grid. The model fits a local Gaussian-process ensemble over `(lon, lat)` coordinates, then shifts predictions upward inside residential zones so costly underestimates happen less often.

The repo is intentionally scoped like an experiment-driven side project, not a product demo: it trains locally, writes reproducible artifacts, and makes the model tradeoff visible through holdout diagnostics and an uplift sweep.

## Project snapshot

- Local-expert Gaussian process regression over a 2D grid.
- Cost-aware prediction rule: `prediction = mean + a * std` in residential zones, `prediction = mean` elsewhere.
- Reproducible experiment runner that writes metrics, predictions, and README-ready figures.
- Docker path included for isolated runs.

## Why the model is structured this way

Underprediction is much more expensive in residential areas than overprediction. Instead of changing the GP itself, the project treats posterior uncertainty as a risk dial and applies a configurable uplift only where the cost function demands it.

That keeps the workflow simple:

1. Split the labeled data into a stratified holdout set using the residential flag.
2. Partition the coordinate space with k-means.
3. Fit one Gaussian process expert per local region.
4. Predict the posterior mean and standard deviation.
5. Convert that uncertainty into a conservative residential-zone adjustment.

## Dataset notes

- `train_x.csv`: 15,189 feature rows.
- `train_y.csv`: 15,189 PM2.5 targets.
- `test_x.csv`: 3,311 unlabeled rows for inference.
- Feature rows actually contain `(lon, lat, residential_flag)` even though the CSV header only lists `lon,lat`.

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the default local experiment:

```bash
python scripts/run_experiment.py --output-dir outputs
```

Generate the richer diagnostics used in this README:

```bash
python scripts/run_experiment.py \
  --output-dir docs/assets \
  --seed 0 \
  --n-clusters 12 \
  --gp-restarts 0 \
  --grid-points 220
```

Run the Dockerized version:

```bash
./runner.sh
```

## Generated artifacts

Each run writes:

- `holdout_metrics.json`: metrics, config, runtime, and artifact paths.
- `test_predictions.csv`: final predictions plus raw GP mean and standard deviation.
- `holdout_diagnostics.png`: calibration and residual plots for the holdout split.
- `uplift_sweep.png`: weighted-cost curve across different residential uplift values.
- `pm25_surfaces.png`: predicted pollution, posterior mean, and posterior uncertainty over the full city grid.

## Example outputs

The figures below were generated from the current codebase with `seed=0`, `n_clusters=12`, `gp_restarts=0`, and a `220 x 220` evaluation grid. On that run, the holdout split finished in about `34.46s` and produced:

- `RMSE = 3.08`
- `MAE = 2.21`
- `Weighted MSE = 60.98`
- Best uplift on the `0.0 -> 3.0` sweep landed at the top of the tested range, which suggests the current `1.44` uplift is a readable baseline rather than a tuned optimum.

![Prediction surfaces](docs/assets/pm25_surfaces.png)

![Holdout diagnostics](docs/assets/holdout_diagnostics.png)

![Residential uplift sweep](docs/assets/uplift_sweep.png)

## Project layout

- `src/risk_aware_pm25/`: reusable model, evaluation, and plotting code.
- `scripts/run_experiment.py`: CLI entrypoint for local experiments.
- `solution.py`: compatibility wrapper around the packaged model.
- `legacy/submission_bundle/`: archived compatibility artifacts that are not part of the main workflow.

## Scope

This is a compact modeling project, not a production air-quality system. It does not use live sensors, weather signals, time-series forecasting, or causal analysis. The value here is the modeling and evaluation loop: a spatial baseline, a risk-aware adjustment, and artifacts that make the tradeoff inspectable.
