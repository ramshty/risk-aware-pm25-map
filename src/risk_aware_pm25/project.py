from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


EVALUATION_GRID_POINTS = 300
COST_W_UNDERPREDICT = 50.0
COST_W_NORMAL = 1.0


@dataclass
class PredictionBundle:
    predictions: np.ndarray
    mean: np.ndarray
    std: np.ndarray


class NeighborhoodAwareLocalGP:
    """Local Gaussian-process ensemble with a residential-area safety margin."""

    def __init__(
        self,
        n_clusters: int = 8,
        noise_std: float = 0.1,
        residential_uplift: float = 1.44,
        gp_restarts_optimizer: int = 1,
        random_state: int = 0,
    ) -> None:
        self.n_clusters = n_clusters
        self.noise_std = noise_std
        self.residential_uplift = residential_uplift
        self.gp_restarts_optimizer = gp_restarts_optimizer
        self.random_state = random_state
        self.kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=[0.2, 0.2],
            length_scale_bounds=(1e-3, 10.0),
            nu=1.5,
        )

        self.clusterer: KMeans | None = None
        self.experts: list[GaussianProcessRegressor] = []
        self.centroids: np.ndarray | None = None

    def fit(
        self,
        coordinates: np.ndarray,
        targets: np.ndarray,
        area_flags: np.ndarray | None = None,
    ) -> "NeighborhoodAwareLocalGP":
        del area_flags  # The current model only uses the flags during prediction time.

        coordinates = np.asarray(coordinates, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("coordinates must be a 2D array with shape (n_samples, 2)")
        if targets.ndim != 1 or targets.shape[0] != coordinates.shape[0]:
            raise ValueError("targets must be a 1D array aligned with coordinates")

        self.clusterer = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        labels = self.clusterer.fit_predict(coordinates)
        self.centroids = self.clusterer.cluster_centers_
        self.experts = []

        for cluster_id in range(self.n_clusters):
            cluster_mask = labels == cluster_id
            cluster_coordinates = coordinates[cluster_mask]
            cluster_targets = targets[cluster_mask]

            expert = GaussianProcessRegressor(
                kernel=self.kernel,
                alpha=self.noise_std ** 2,
                normalize_y=True,
                optimizer=None if self.gp_restarts_optimizer == 0 else "fmin_l_bfgs_b",
                n_restarts_optimizer=self.gp_restarts_optimizer,
                random_state=self.random_state,
            )
            expert.fit(cluster_coordinates, cluster_targets)
            self.experts.append(expert)

        return self

    def predict_bundle(
        self,
        coordinates: np.ndarray,
        area_flags: np.ndarray,
    ) -> PredictionBundle:
        if self.centroids is None or not self.experts:
            raise RuntimeError("fit must be called before predict_bundle")

        coordinates = np.asarray(coordinates, dtype=float)
        area_flags = np.asarray(area_flags, dtype=bool)
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("coordinates must be a 2D array with shape (n_samples, 2)")
        if area_flags.ndim != 1 or area_flags.shape[0] != coordinates.shape[0]:
            raise ValueError("area_flags must be a 1D array aligned with coordinates")

        gp_mean = np.zeros(coordinates.shape[0], dtype=float)
        gp_std = np.zeros(coordinates.shape[0], dtype=float)
        predictions = np.zeros(coordinates.shape[0], dtype=float)

        for row_index, point in enumerate(coordinates):
            cluster_id = int(np.argmin(np.sum((self.centroids - point) ** 2, axis=1)))
            expert = self.experts[cluster_id]
            mean, observed_std = expert.predict(point.reshape(1, -1), return_std=True)
            mean_value = float(mean.ravel()[0])
            std_value = float(observed_std.ravel()[0])

            gp_mean[row_index] = mean_value
            gp_std[row_index] = std_value
            if area_flags[row_index]:
                predictions[row_index] = mean_value + self.residential_uplift * std_value
            else:
                predictions[row_index] = mean_value

        return PredictionBundle(predictions=predictions, mean=gp_mean, std=gp_std)

    def predict(self, coordinates: np.ndarray, area_flags: np.ndarray) -> np.ndarray:
        return self.predict_bundle(coordinates, area_flags).predictions


def apply_residential_uplift(
    mean: np.ndarray,
    std: np.ndarray,
    area_flags: np.ndarray,
    uplift: float,
) -> np.ndarray:
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    area_flags = np.asarray(area_flags, dtype=bool)

    predictions = mean.copy()
    predictions[area_flags] = mean[area_flags] + uplift * std[area_flags]
    return predictions


def load_feature_matrix(path: str | Path) -> np.ndarray:
    matrix = np.loadtxt(path, delimiter=",", skiprows=1)
    return np.atleast_2d(matrix)


def split_feature_matrix(feature_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    feature_matrix = np.atleast_2d(np.asarray(feature_matrix, dtype=float))
    if feature_matrix.shape[1] == 3:
        return feature_matrix[:, :2], feature_matrix[:, 2].astype(bool)
    if feature_matrix.shape[1] == 2:
        coordinates = feature_matrix[:, :2]
        return coordinates, identify_city_area_flags(coordinates).astype(bool)
    raise ValueError(
        "feature_matrix must have either 2 columns (lon, lat) or 3 columns (lon, lat, residential_flag)"
    )


def calculate_cost(
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    area_flags: np.ndarray,
) -> float:
    ground_truth = np.asarray(ground_truth, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    area_flags = np.asarray(area_flags, dtype=bool)

    if ground_truth.ndim != 1 or predictions.ndim != 1 or ground_truth.shape != predictions.shape:
        raise ValueError("ground_truth and predictions must be 1D arrays with matching shapes")
    if area_flags.ndim != 1 or area_flags.shape != ground_truth.shape:
        raise ValueError("area_flags must be a 1D array aligned with ground_truth")

    cost = (ground_truth - predictions) ** 2
    weights = np.ones_like(cost) * COST_W_NORMAL
    weights[(predictions < ground_truth) & area_flags] = COST_W_UNDERPREDICT
    return float(np.mean(cost * weights))


def check_within_circle(coordinate: np.ndarray, circle_parameters: np.ndarray) -> bool:
    return bool(
        (coordinate[0] - circle_parameters[0]) ** 2
        + (coordinate[1] - circle_parameters[1]) ** 2
        < circle_parameters[2] ** 2
    )


def identify_city_area_flags(grid_coordinates: np.ndarray) -> np.ndarray:
    circles = np.array(
        [
            [0.5488135, 0.71518937, 0.17167342],
            [0.79915856, 0.46147936, 0.1567626],
            [0.26455561, 0.77423369, 0.10298338],
            [0.6976312, 0.06022547, 0.04015634],
            [0.31542835, 0.36371077, 0.17985623],
            [0.15896958, 0.11037514, 0.07244247],
            [0.82099323, 0.09710128, 0.08136552],
            [0.41426299, 0.0641475, 0.04442035],
            [0.09394051, 0.5759465, 0.08729856],
            [0.84640867, 0.69947928, 0.04568374],
            [0.23789282, 0.934214, 0.04039037],
            [0.82076712, 0.90884372, 0.07434012],
            [0.09961493, 0.94530153, 0.04755969],
            [0.88172021, 0.2724369, 0.04483477],
            [0.9425836, 0.6339977, 0.04979664],
        ]
    )

    area_flags = np.zeros((grid_coordinates.shape[0],), dtype=bool)
    for row_index, coordinate in enumerate(grid_coordinates):
        area_flags[row_index] = any(
            check_within_circle(coordinate, circle_parameters)
            for circle_parameters in circles
        )
    return area_flags


def render_prediction_surfaces(
    model: NeighborhoodAwareLocalGP,
    output_dir: str | Path,
    grid_points: int = EVALUATION_GRID_POINTS,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    grid_lat, grid_lon = np.meshgrid(
        np.linspace(0, grid_points - 1, num=grid_points) / grid_points,
        np.linspace(0, grid_points - 1, num=grid_points) / grid_points,
    )
    visualization_grid = np.stack((grid_lon.flatten(), grid_lat.flatten()), axis=1)
    grid_area_flags = identify_city_area_flags(visualization_grid)
    prediction_bundle = model.predict_bundle(visualization_grid, grid_area_flags)

    prediction_surface = prediction_bundle.predictions.reshape(grid_points, grid_points)
    mean_surface = prediction_bundle.mean.reshape(grid_points, grid_points)
    std_surface = prediction_bundle.std.reshape(grid_points, grid_points)
    zone_surface = grid_area_flags.reshape(grid_points, grid_points)

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    plots = [
        ("Risk-aware prediction", prediction_surface, {"vmin": 0.0, "vmax": 65.0, "cmap": "viridis"}),
        ("Posterior mean", mean_surface, {"vmin": 0.0, "vmax": 65.0, "cmap": "viridis"}),
        ("Posterior std", std_surface, {"cmap": "magma"}),
    ]

    for axis, (title, surface, kwargs) in zip(axes, plots):
        image = axis.imshow(surface, origin="lower", extent=(0.0, 1.0, 0.0, 1.0), **kwargs)
        axis.contour(
            zone_surface.astype(float),
            levels=[0.5],
            colors="white",
            linewidths=0.8,
            origin="lower",
            extent=(0.0, 1.0, 0.0, 1.0),
        )
        axis.set_title(title)
        axis.set_xlabel("lon")
        axis.set_ylabel("lat")
        figure.colorbar(image, ax=axis, shrink=0.82)

    figure.tight_layout()
    destination = output_path / "pm25_surfaces.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def render_holdout_diagnostics(
    coordinates: np.ndarray,
    ground_truth: np.ndarray,
    area_flags: np.ndarray,
    prediction_bundle: PredictionBundle,
    output_dir: str | Path,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    coordinates = np.asarray(coordinates, dtype=float)
    ground_truth = np.asarray(ground_truth, dtype=float)
    area_flags = np.asarray(area_flags, dtype=bool)
    predictions = np.asarray(prediction_bundle.predictions, dtype=float)
    residuals = ground_truth - predictions
    absolute_error = np.abs(residuals)

    residential_color = "#d97706"
    background_color = "#1f6f8b"
    zone_colors = np.where(area_flags, residential_color, background_color)
    value_min = float(min(np.min(ground_truth), np.min(predictions)))
    value_max = float(max(np.max(ground_truth), np.max(predictions)))
    residual_limit = float(np.percentile(np.abs(residuals), 98))

    figure, axes = plt.subplots(2, 2, figsize=(12, 9))

    scatter_axis = axes[0, 0]
    scatter_axis.scatter(
        ground_truth,
        predictions,
        s=18,
        c=zone_colors,
        alpha=0.6,
        edgecolors="none",
    )
    scatter_axis.plot(
        [value_min, value_max],
        [value_min, value_max],
        linestyle="--",
        color="#4b5563",
        linewidth=1.2,
    )
    scatter_axis.set_title("Holdout actual vs prediction")
    scatter_axis.set_xlabel("Observed PM2.5")
    scatter_axis.set_ylabel("Predicted PM2.5")

    uncertainty_axis = axes[0, 1]
    uncertainty_axis.scatter(
        prediction_bundle.std,
        absolute_error,
        s=18,
        c=zone_colors,
        alpha=0.55,
        edgecolors="none",
    )
    uncertainty_axis.set_title("Uncertainty tracks larger misses")
    uncertainty_axis.set_xlabel("Posterior std")
    uncertainty_axis.set_ylabel("Absolute error")

    map_axis = axes[1, 0]
    map_image = map_axis.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=residuals,
        s=18,
        cmap="coolwarm",
        alpha=0.8,
        edgecolors="none",
        vmin=-residual_limit,
        vmax=residual_limit,
    )
    map_axis.set_title("Holdout residuals across the city grid")
    map_axis.set_xlabel("lon")
    map_axis.set_ylabel("lat")
    figure.colorbar(map_image, ax=map_axis, shrink=0.86, label="Observed - predicted")

    summary_axis = axes[1, 1]
    zone_labels = ["Non-residential", "Residential"]
    zone_masks = [~area_flags, area_flags]
    mae_values = [float(np.mean(absolute_error[mask])) for mask in zone_masks]
    rmse_values = [float(np.sqrt(np.mean(residuals[mask] ** 2))) for mask in zone_masks]
    x_positions = np.arange(len(zone_labels))
    width = 0.34
    summary_axis.bar(x_positions - width / 2, mae_values, width=width, color="#6baed6", label="MAE")
    summary_axis.bar(x_positions + width / 2, rmse_values, width=width, color="#fd8d3c", label="RMSE")
    summary_axis.set_xticks(x_positions)
    summary_axis.set_xticklabels(zone_labels, rotation=10)
    summary_axis.set_ylabel("PM2.5 error")
    summary_axis.set_title("Error profile by zone type")
    summary_axis.legend(frameon=False)

    for axis in axes.flat:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    figure.tight_layout()
    destination = output_path / "holdout_diagnostics.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def render_uplift_sweep(
    ground_truth: np.ndarray,
    area_flags: np.ndarray,
    prediction_bundle: PredictionBundle,
    output_dir: str | Path,
    default_uplift: float,
) -> Tuple[Path, Dict[str, float]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    uplift_values = np.linspace(0.0, 3.0, 31)
    weighted_mse_values = []
    residential_mse_values = []
    residential_mask = area_flags.astype(bool)

    for uplift in uplift_values:
        predictions = apply_residential_uplift(
            prediction_bundle.mean,
            prediction_bundle.std,
            area_flags,
            uplift=float(uplift),
        )
        weighted_mse_values.append(calculate_cost(ground_truth, predictions, area_flags))
        residential_residuals = ground_truth[residential_mask] - predictions[residential_mask]
        residential_mse_values.append(float(np.mean(residential_residuals ** 2)))

    weighted_mse_array = np.asarray(weighted_mse_values, dtype=float)
    residential_mse_array = np.asarray(residential_mse_values, dtype=float)
    best_index = int(np.argmin(weighted_mse_array))
    best_uplift = float(uplift_values[best_index])

    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    axis.plot(uplift_values, weighted_mse_array, color="#0f766e", linewidth=2.2, label="Weighted holdout MSE")
    axis.axvline(default_uplift, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Default uplift ({default_uplift:.2f})")
    axis.axvline(best_uplift, color="#2563eb", linestyle=":", linewidth=1.6, label=f"Best uplift on sweep ({best_uplift:.2f})")
    axis.set_xlabel("Residential uplift multiplier")
    axis.set_ylabel("Weighted MSE")
    axis.set_title("Risk dial sweep on the holdout split")

    twin_axis = axis.twinx()
    twin_axis.plot(uplift_values, residential_mse_array, color="#f59e0b", linewidth=1.8, alpha=0.85, label="Residential MSE")
    twin_axis.set_ylabel("Residential-only MSE")

    handles, labels = axis.get_legend_handles_labels()
    twin_handles, twin_labels = twin_axis.get_legend_handles_labels()
    axis.legend(handles + twin_handles, labels + twin_labels, frameon=False, loc="upper right")

    axis.spines["top"].set_visible(False)
    twin_axis.spines["top"].set_visible(False)
    figure.tight_layout()

    destination = output_path / "uplift_sweep.png"
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "default_uplift": float(default_uplift),
        "best_uplift_on_sweep": best_uplift,
        "best_weighted_mse_on_sweep": float(weighted_mse_array[best_index]),
        "default_weighted_mse_on_sweep": float(
            weighted_mse_array[int(np.argmin(np.abs(uplift_values - default_uplift)))]
        ),
    }
    return destination, summary


def _build_stratified_split(
    area_flags: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    rng = np.random.default_rng(seed)
    all_indices = np.arange(area_flags.shape[0])
    train_parts = []
    validation_parts = []

    for flag_value in (False, True):
        subgroup = all_indices[area_flags == flag_value]
        shuffled = rng.permutation(subgroup)
        validation_size = max(1, int(round(shuffled.shape[0] * validation_fraction)))
        validation_size = min(validation_size, max(1, shuffled.shape[0] - 1))
        validation_parts.append(shuffled[:validation_size])
        train_parts.append(shuffled[validation_size:])

    train_indices = np.concatenate(train_parts)
    validation_indices = np.concatenate(validation_parts)
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return train_indices, validation_indices


def _compute_metrics(
    ground_truth: np.ndarray,
    prediction_bundle: PredictionBundle,
    area_flags: np.ndarray,
) -> Dict[str, float]:
    residuals = ground_truth - prediction_bundle.predictions
    metrics: Dict[str, float] = {
        "weighted_mse": calculate_cost(ground_truth, prediction_bundle.predictions, area_flags),
        "mse": float(np.mean(residuals ** 2)),
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "mae": float(np.mean(np.abs(residuals))),
        "mean_prediction": float(np.mean(prediction_bundle.predictions)),
        "mean_target": float(np.mean(ground_truth)),
    }

    for label, mask in (
        ("residential_mse", area_flags.astype(bool)),
        ("non_residential_mse", ~area_flags.astype(bool)),
    ):
        metrics[label] = float(np.mean(residuals[mask] ** 2)) if np.any(mask) else float("nan")

    return metrics


def _write_predictions_csv(
    destination: Path,
    coordinates: np.ndarray,
    area_flags: np.ndarray,
    prediction_bundle: PredictionBundle,
) -> None:
    with destination.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "lon",
                "lat",
                "residential_flag",
                "pm25_prediction",
                "gp_mean",
                "gp_std",
            ]
        )
        for row_index in range(coordinates.shape[0]):
            writer.writerow(
                [
                    float(coordinates[row_index, 0]),
                    float(coordinates[row_index, 1]),
                    int(area_flags[row_index]),
                    float(prediction_bundle.predictions[row_index]),
                    float(prediction_bundle.mean[row_index]),
                    float(prediction_bundle.std[row_index]),
                ]
            )


def run_side_project(
    train_x_path: str | Path = "train_x.csv",
    train_y_path: str | Path = "train_y.csv",
    test_x_path: str | Path = "test_x.csv",
    output_dir: str | Path = "outputs",
    validation_fraction: float = 0.2,
    seed: int = 0,
    render_surfaces: bool = True,
    n_clusters: int = 8,
    noise_std: float = 0.1,
    residential_uplift: float = 1.44,
    gp_restarts_optimizer: int = 1,
    grid_points: int = EVALUATION_GRID_POINTS,
) -> Dict[str, object]:
    started_at = time.perf_counter()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_features = load_feature_matrix(train_x_path)
    train_targets = np.loadtxt(train_y_path, delimiter=",", skiprows=1)
    test_features = load_feature_matrix(test_x_path)

    train_coordinates, train_area_flags = split_feature_matrix(train_features)
    test_coordinates, test_area_flags = split_feature_matrix(test_features)

    train_indices, validation_indices = _build_stratified_split(
        train_area_flags,
        validation_fraction=validation_fraction,
        seed=seed,
    )

    holdout_model = NeighborhoodAwareLocalGP(
        n_clusters=n_clusters,
        noise_std=noise_std,
        residential_uplift=residential_uplift,
        gp_restarts_optimizer=gp_restarts_optimizer,
        random_state=seed,
    )
    holdout_model.fit(
        train_coordinates[train_indices],
        train_targets[train_indices],
        train_area_flags[train_indices],
    )
    validation_predictions = holdout_model.predict_bundle(
        train_coordinates[validation_indices],
        train_area_flags[validation_indices],
    )
    metrics = _compute_metrics(
        train_targets[validation_indices],
        validation_predictions,
        train_area_flags[validation_indices],
    )

    full_model = NeighborhoodAwareLocalGP(
        n_clusters=n_clusters,
        noise_std=noise_std,
        residential_uplift=residential_uplift,
        gp_restarts_optimizer=gp_restarts_optimizer,
        random_state=seed,
    )
    full_model.fit(train_coordinates, train_targets, train_area_flags)
    test_predictions = full_model.predict_bundle(test_coordinates, test_area_flags)

    predictions_path = output_path / "test_predictions.csv"
    _write_predictions_csv(predictions_path, test_coordinates, test_area_flags, test_predictions)

    diagnostics_path = render_holdout_diagnostics(
        train_coordinates[validation_indices],
        train_targets[validation_indices],
        train_area_flags[validation_indices],
        validation_predictions,
        output_path,
    )
    uplift_sweep_path, uplift_summary = render_uplift_sweep(
        train_targets[validation_indices],
        train_area_flags[validation_indices],
        validation_predictions,
        output_path,
        default_uplift=residential_uplift,
    )

    surfaces_path = None
    if render_surfaces:
        surfaces_path = render_prediction_surfaces(full_model, output_path, grid_points=grid_points)

    elapsed_seconds = time.perf_counter() - started_at

    summary = {
        "project": "risk-aware-pm25-map",
        "train_rows": int(train_coordinates.shape[0]),
        "test_rows": int(test_coordinates.shape[0]),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "config": {
            "n_clusters": n_clusters,
            "noise_std": noise_std,
            "residential_uplift": residential_uplift,
            "gp_restarts_optimizer": gp_restarts_optimizer,
            "grid_points": grid_points,
        },
        "metrics": metrics,
        "analysis": uplift_summary,
        "timing": {
            "wall_clock_seconds": float(round(elapsed_seconds, 2)),
        },
        "artifacts": {
            "holdout_metrics": str(output_path / "holdout_metrics.json"),
            "test_predictions": str(predictions_path),
            "holdout_diagnostics": str(diagnostics_path),
            "uplift_sweep": str(uplift_sweep_path),
            "prediction_surfaces": str(surfaces_path) if surfaces_path is not None else None,
        },
        "notes": [
            "This is a spatial interpolation experiment, not a real-time forecasting system.",
            "The residential flag is used to apply a conservative uplift at prediction time.",
            "train_x.csv and test_x.csv contain a third feature column even though their headers only list lon and lat.",
        ],
    }

    metrics_path = output_path / "holdout_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
