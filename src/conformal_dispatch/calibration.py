from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Mapping, Sequence

import numpy as np

from .data import SnapshotRecord, feature_matrix, target_matrix


@dataclass(frozen=True)
class FeatureScaler:
    means: np.ndarray
    scales: np.ndarray

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        return (matrix - self.means) / self.scales


@dataclass(frozen=True)
class LinearPointModel:
    weights: np.ndarray
    bias: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=float)
        return matrix @ self.weights + self.bias


@dataclass(frozen=True)
class ResidualQuantileModel:
    point_model: LinearPointModel
    lower_offset: float
    upper_offset: float

    def predict_point(self, features: np.ndarray) -> np.ndarray:
        return self.point_model.predict(features)

    def predict_interval(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        center = self.predict_point(features)
        return center + self.lower_offset, center + self.upper_offset


@dataclass(frozen=True)
class OneSidedConformalCalibrator:
    miscoverage_alpha: float
    q_hat: float

    def calibrate_upper(self, raw_upper: np.ndarray) -> np.ndarray:
        return np.asarray(raw_upper, dtype=float) + self.q_hat


@dataclass(frozen=True)
class BuswiseConformalBundle:
    bus_ids: tuple[str, ...]
    feature_keys: tuple[str, ...]
    scaler: FeatureScaler
    point_models: Mapping[str, LinearPointModel]
    quantile_models: Mapping[str, ResidualQuantileModel]
    upper_calibrators: Mapping[str, OneSidedConformalCalibrator]
    miscoverage_alpha: float
    raw_upper_quantile_level: float


@dataclass(frozen=True)
class IntervalDiagnostics:
    empirical_upper_coverage: float
    mean_raw_upper_margin: float
    mean_calibrated_upper_margin: float


def _fit_scaler(matrix: np.ndarray) -> FeatureScaler:
    means = np.mean(matrix, axis=0)
    scales = np.std(matrix, axis=0)
    scales[scales == 0.0] = 1.0
    return FeatureScaler(means=means, scales=scales)


def _fit_linear_point_model(features: np.ndarray, targets: np.ndarray) -> LinearPointModel:
    x_aug = np.c_[features, np.ones(len(features))]
    coeffs, *_ = np.linalg.lstsq(x_aug, targets, rcond=None)
    return LinearPointModel(weights=coeffs[:-1], bias=float(coeffs[-1]))


def _fit_residual_quantile_model(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    alpha_low: float = 0.05,
    alpha_high: float = 0.95,
) -> ResidualQuantileModel:
    if not 0 < alpha_low < alpha_high < 1:
        raise ValueError("quantile levels must satisfy 0 < alpha_low < alpha_high < 1")
    point_model = _fit_linear_point_model(features, targets)
    center = point_model.predict(features)
    residuals = np.asarray(targets, dtype=float) - center
    return ResidualQuantileModel(
        point_model=point_model,
        lower_offset=float(np.quantile(residuals, alpha_low)),
        upper_offset=float(np.quantile(residuals, alpha_high)),
    )


def _fit_one_sided_conformal_calibrator(
    raw_upper: np.ndarray,
    targets: np.ndarray,
    *,
    miscoverage_alpha: float,
) -> OneSidedConformalCalibrator:
    if not 0 < miscoverage_alpha < 1:
        raise ValueError("miscoverage_alpha must lie in (0, 1)")
    scores = np.maximum(np.asarray(targets, dtype=float) - np.asarray(raw_upper, dtype=float), 0.0)
    if len(scores) == 0:
        raise ValueError("calibration set must be non-empty")
    sorted_scores = np.sort(scores)
    rank = ceil((len(sorted_scores) + 1) * (1 - miscoverage_alpha))
    index = min(max(rank - 1, 0), len(sorted_scores) - 1)
    return OneSidedConformalCalibrator(
        miscoverage_alpha=miscoverage_alpha,
        q_hat=float(sorted_scores[index]),
    )


def fit_buswise_conformal_bundle(
    train_records: Sequence[SnapshotRecord],
    calibration_records: Sequence[SnapshotRecord],
    *,
    bus_ids: Sequence[str],
    feature_keys: Sequence[str],
    miscoverage_alpha: float = 0.1,
    raw_upper_quantile_level: float = 0.95,
) -> BuswiseConformalBundle:
    if not train_records:
        raise ValueError("train_records must be non-empty")
    if not calibration_records:
        raise ValueError("calibration_records must be non-empty")
    if not 0 < raw_upper_quantile_level < 1:
        raise ValueError("raw_upper_quantile_level must lie in (0, 1)")
    bus_ids_tuple = tuple(bus_ids)
    feature_keys_tuple = tuple(feature_keys)
    train_features_raw = feature_matrix(train_records, feature_keys_tuple)
    calibration_features_raw = feature_matrix(calibration_records, feature_keys_tuple)
    scaler = _fit_scaler(train_features_raw)
    train_features = scaler.transform(train_features_raw)
    calibration_features = scaler.transform(calibration_features_raw)
    train_targets = target_matrix(train_records, bus_ids_tuple)
    calibration_targets = target_matrix(calibration_records, bus_ids_tuple)

    point_models: dict[str, LinearPointModel] = {}
    quantile_models: dict[str, ResidualQuantileModel] = {}
    upper_calibrators: dict[str, OneSidedConformalCalibrator] = {}
    for bus_index, bus_id in enumerate(bus_ids_tuple):
        targets_train = train_targets[:, bus_index]
        targets_calibration = calibration_targets[:, bus_index]
        quantile_model = _fit_residual_quantile_model(
            train_features,
            targets_train,
            alpha_high=raw_upper_quantile_level,
        )
        _, raw_upper = quantile_model.predict_interval(calibration_features)
        calibrator = _fit_one_sided_conformal_calibrator(
            raw_upper,
            targets_calibration,
            miscoverage_alpha=miscoverage_alpha,
        )
        point_models[bus_id] = quantile_model.point_model
        quantile_models[bus_id] = quantile_model
        upper_calibrators[bus_id] = calibrator

    return BuswiseConformalBundle(
        bus_ids=bus_ids_tuple,
        feature_keys=feature_keys_tuple,
        scaler=scaler,
        point_models=point_models,
        quantile_models=quantile_models,
        upper_calibrators=upper_calibrators,
        miscoverage_alpha=miscoverage_alpha,
        raw_upper_quantile_level=raw_upper_quantile_level,
    )


def _scaled_feature_row(bundle: BuswiseConformalBundle, record: SnapshotRecord) -> np.ndarray:
    raw = np.asarray([[float(record.features[key]) for key in bundle.feature_keys]], dtype=float)
    return bundle.scaler.transform(raw)


def predict_point_net_load(bundle: BuswiseConformalBundle, record: SnapshotRecord) -> np.ndarray:
    features = _scaled_feature_row(bundle, record)
    values = [float(bundle.point_models[bus_id].predict(features)[0]) for bus_id in bundle.bus_ids]
    return np.asarray(values, dtype=float)


def predict_raw_upper_net_load(bundle: BuswiseConformalBundle, record: SnapshotRecord) -> np.ndarray:
    features = _scaled_feature_row(bundle, record)
    values = []
    for bus_id in bundle.bus_ids:
        _, upper = bundle.quantile_models[bus_id].predict_interval(features)
        values.append(float(upper[0]))
    return np.asarray(values, dtype=float)


def predict_calibrated_upper_net_load(bundle: BuswiseConformalBundle, record: SnapshotRecord) -> np.ndarray:
    raw_upper = predict_raw_upper_net_load(bundle, record)
    values = []
    for bus_index, bus_id in enumerate(bundle.bus_ids):
        calibrated = bundle.upper_calibrators[bus_id].calibrate_upper(np.asarray([raw_upper[bus_index]], dtype=float))
        values.append(float(calibrated[0]))
    return np.asarray(values, dtype=float)


def interval_diagnostics(
    bundle: BuswiseConformalBundle,
    records: Sequence[SnapshotRecord],
) -> IntervalDiagnostics:
    if not records:
        raise ValueError("records must be non-empty")
    raw_margins: list[float] = []
    calibrated_margins: list[float] = []
    covered = 0
    total = 0
    for record in records:
        point = predict_point_net_load(bundle, record)
        raw_upper = predict_raw_upper_net_load(bundle, record)
        calibrated_upper = predict_calibrated_upper_net_load(bundle, record)
        realized = np.asarray([float(record.net_bus_loads[bus_id]) for bus_id in bundle.bus_ids], dtype=float)
        raw_margins.extend((raw_upper - point).tolist())
        calibrated_margins.extend((calibrated_upper - point).tolist())
        covered += int(np.sum(realized <= calibrated_upper))
        total += len(bundle.bus_ids)
    return IntervalDiagnostics(
        empirical_upper_coverage=float(covered / total),
        mean_raw_upper_margin=float(np.mean(raw_margins)),
        mean_calibrated_upper_margin=float(np.mean(calibrated_margins)),
    )
