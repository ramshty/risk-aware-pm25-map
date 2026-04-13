from __future__ import annotations

import sys
import typing
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from risk_aware_pm25 import (
    COST_W_NORMAL,
    COST_W_UNDERPREDICT,
    EVALUATION_GRID_POINTS,
    NeighborhoodAwareLocalGP,
    calculate_cost,
    check_within_circle,
    identify_city_area_flags,
    render_prediction_surfaces,
    split_feature_matrix,
)


EXTENDED_EVALUATION = False


class Model(NeighborhoodAwareLocalGP):
    """Compatibility wrapper around the side-project model."""

    def __init__(self, k: int = 8):
        super().__init__(n_clusters=k, random_state=0)
        self.rng = np.random.default_rng(seed=0)
        self.k = k
        self.a_star = self.residential_uplift

    def predict_pollution_concentration(
        self,
        test_coordinates: np.ndarray,
        test_area_flags: np.ndarray,
    ) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray]:
        prediction_bundle = self.predict_bundle(test_coordinates, test_area_flags)
        return (
            prediction_bundle.predictions,
            prediction_bundle.mean,
            prediction_bundle.std,
        )

    def fit_model_on_training_data(
        self,
        train_targets: np.ndarray,
        train_coordinates: np.ndarray,
        train_area_flags: np.ndarray,
    ):
        self.fit(train_coordinates, train_targets, train_area_flags)
        return self


def perform_extended_model_evaluation(model: Model, output_dir: str = "/results"):
    print("Performing extended evaluation")
    figure_path = render_prediction_surfaces(model, output_dir, grid_points=EVALUATION_GRID_POINTS)
    print(f"Saved extended evaluation to {figure_path}")


def get_city_area_data(
    train_x: np.ndarray,
    test_x: np.ndarray,
) -> typing.Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_coordinates, train_area_flags = split_feature_matrix(train_x)
    test_coordinates, test_area_flags = split_feature_matrix(test_x)

    assert train_coordinates.shape[0] == train_area_flags.shape[0] and test_coordinates.shape[0] == test_area_flags.shape[0]
    assert train_coordinates.shape[1] == 2 and test_coordinates.shape[1] == 2
    assert train_area_flags.ndim == 1 and test_area_flags.ndim == 1

    return train_coordinates, train_area_flags, test_coordinates, test_area_flags


def main():
    train_x = np.loadtxt("train_x.csv", delimiter=",", skiprows=1)
    train_y = np.loadtxt("train_y.csv", delimiter=",", skiprows=1)
    test_x = np.loadtxt("test_x.csv", delimiter=",", skiprows=1)

    train_coordinates, train_area_flags, test_coordinates, test_area_flags = get_city_area_data(train_x, test_x)

    print("Training model")
    model = Model()
    model.fit_model_on_training_data(train_y, train_coordinates, train_area_flags)

    print("Predicting on test features")
    predictions = model.predict_pollution_concentration(test_coordinates, test_area_flags)
    print(predictions)

    if EXTENDED_EVALUATION:
        perform_extended_model_evaluation(model, output_dir=".")


if __name__ == "__main__":
    main()
