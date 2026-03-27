from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .dispatch_eval import Generator, GridCase


@dataclass(frozen=True)
class SplitFractions:
    train: float
    calibration: float
    validation: float

    def validate(self) -> None:
        total = self.train + self.calibration + self.validation
        if not 0 < total < 1:
            raise ValueError("train + calibration + validation must be in (0, 1)")


@dataclass(frozen=True)
class ProcessedArtifactMetadata:
    source: str
    raw_base_url: str
    raw_files: tuple[str, ...]
    interval_limit: int | None
    snapshot_record_count: int
    bus_count: int
    generator_count: int
    line_count: int
    default_feature_keys: tuple[str, ...]


@dataclass(frozen=True)
class SnapshotRecord:
    timestamp: int
    record_id: str
    features: Mapping[str, float]
    net_bus_loads: Mapping[str, float]
    line_limits: Mapping[str, float]


@dataclass(frozen=True)
class NominalDataset:
    metadata: ProcessedArtifactMetadata
    grid_case: GridCase
    feature_keys: tuple[str, ...]
    records: tuple[SnapshotRecord, ...]


@dataclass(frozen=True)
class NominalSplits:
    train: tuple[SnapshotRecord, ...]
    calibration: tuple[SnapshotRecord, ...]
    validation: tuple[SnapshotRecord, ...]
    test: tuple[SnapshotRecord, ...]


def build_nominal_dataset(
    *,
    metadata: ProcessedArtifactMetadata,
    grid_case: GridCase,
    feature_keys: Sequence[str],
    records: Sequence[SnapshotRecord],
) -> NominalDataset:
    return NominalDataset(
        metadata=metadata,
        grid_case=grid_case,
        feature_keys=tuple(str(value) for value in feature_keys),
        records=tuple(records),
    )


def load_grid_case_from_json(grid_case_path: str | Path) -> GridCase:
    payload = json.loads(Path(grid_case_path).read_text(encoding="utf-8"))
    line_ids = tuple(str(value) for value in payload["line_ids"])
    raw_line_limits = payload["line_limits"]
    if isinstance(raw_line_limits, Mapping):
        line_limits = np.asarray([float(raw_line_limits[line_id]) for line_id in line_ids], dtype=float)
    else:
        line_limits = np.asarray(raw_line_limits, dtype=float)
    return GridCase(
        buses=tuple(str(value) for value in payload["buses"]),
        generators=tuple(
            Generator(
                name=str(generator["name"]),
                bus=str(generator["bus"]),
                cost=float(generator["cost"]),
                max_output=float(generator["max_output"]),
                min_output=float(generator.get("min_output", 0.0)),
            )
            for generator in payload["generators"]
        ),
        line_ids=line_ids,
        ptdf_matrix=np.asarray(payload["ptdf_matrix"], dtype=float),
        line_limits=line_limits,
    )


def load_processed_metadata(metadata_path: str | Path) -> ProcessedArtifactMetadata:
    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    return ProcessedArtifactMetadata(
        source=str(payload["source"]),
        raw_base_url=str(payload["raw_base_url"]),
        raw_files=tuple(str(value) for value in payload["raw_files"]),
        interval_limit=None if payload.get("interval_limit") is None else int(payload["interval_limit"]),
        snapshot_record_count=int(payload["snapshot_record_count"]),
        bus_count=int(payload["bus_count"]),
        generator_count=int(payload["generator_count"]),
        line_count=int(payload["line_count"]),
        default_feature_keys=tuple(str(value) for value in payload["default_feature_keys"]),
    )


def load_snapshot_records_from_json(
    snapshot_records_path: str | Path,
    *,
    feature_keys: Sequence[str],
    grid_case: GridCase,
    max_records: int | None = None,
) -> tuple[SnapshotRecord, ...]:
    payload = json.loads(Path(snapshot_records_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("snapshot_records_path must point to a JSON array")
    expected_bus_ids = set(grid_case.buses)
    expected_line_ids = set(grid_case.line_ids)
    records: list[SnapshotRecord] = []
    for index, raw_record in enumerate(payload):
        if max_records is not None and index >= max_records:
            break
        if not isinstance(raw_record, Mapping):
            raise ValueError("each snapshot record must be a JSON object")
        features = raw_record.get("features", {})
        if not isinstance(features, Mapping):
            raise ValueError("record.features must be a mapping")
        net_bus_loads = raw_record.get("net_bus_loads")
        if not isinstance(net_bus_loads, Mapping):
            raise ValueError("record.net_bus_loads must be a mapping")
        if set(net_bus_loads) != expected_bus_ids:
            raise ValueError("record.net_bus_loads keys must match the grid case buses exactly")
        line_limits = raw_record.get("line_limits")
        if not isinstance(line_limits, Mapping):
            raise ValueError("record.line_limits must be a mapping")
        if not expected_line_ids.issubset(set(line_limits)):
            raise ValueError("record.line_limits must include every grid-case line id")
        record_features = {str(feature_key): float(features[feature_key]) for feature_key in feature_keys}
        records.append(
            SnapshotRecord(
                timestamp=int(raw_record["timestamp"]),
                record_id=str(raw_record["record_id"]),
                features=record_features,
                net_bus_loads={str(key): float(value) for key, value in net_bus_loads.items()},
                line_limits={str(key): float(value) for key, value in line_limits.items()},
            )
        )
    return tuple(records)


def load_processed_dataset(
    processed_root: str | Path,
    *,
    feature_keys: Sequence[str] | None = None,
    require_full_archive: bool = False,
    max_records: int | None = None,
) -> NominalDataset:
    processed_dir = Path(processed_root)
    metadata = load_processed_metadata(processed_dir / "metadata.json")
    if require_full_archive and metadata.interval_limit is not None:
        raise ValueError("paper-grade experiments require a full processed archive with interval_limit = null")
    active_feature_keys = (
        metadata.default_feature_keys if feature_keys is None else tuple(str(value) for value in feature_keys)
    )
    grid_case = load_grid_case_from_json(processed_dir / "grid-case.json")
    records = load_snapshot_records_from_json(
        processed_dir / "preprocessed-snapshots.json",
        feature_keys=active_feature_keys,
        grid_case=grid_case,
        max_records=max_records,
    )
    return build_nominal_dataset(
        metadata=metadata,
        grid_case=grid_case,
        feature_keys=tuple(active_feature_keys),
        records=records,
    )


def load_processed_rts_gmlc_dataset(
    processed_root: str | Path,
    *,
    feature_keys: Sequence[str] | None = None,
    require_full_archive: bool = False,
    max_records: int | None = None,
) -> NominalDataset:
    return load_processed_dataset(
        processed_root,
        feature_keys=feature_keys,
        require_full_archive=require_full_archive,
        max_records=max_records,
    )


def create_nominal_splits(
    records: Sequence[SnapshotRecord],
    fractions: SplitFractions,
) -> NominalSplits:
    fractions.validate()
    ordered = tuple(sorted(records, key=lambda record: record.timestamp))
    n_records = len(ordered)
    if n_records < 4:
        raise ValueError("need at least 4 records to create nominal splits")
    n_train = max(1, int(n_records * fractions.train))
    n_calibration = max(1, int(n_records * fractions.calibration))
    n_validation = max(1, int(n_records * fractions.validation))
    if n_train + n_calibration + n_validation >= n_records:
        raise ValueError("split fractions leave no room for a nominal test split")
    return NominalSplits(
        train=ordered[:n_train],
        calibration=ordered[n_train : n_train + n_calibration],
        validation=ordered[n_train + n_calibration : n_train + n_calibration + n_validation],
        test=ordered[n_train + n_calibration + n_validation :],
    )


def feature_matrix(records: Sequence[SnapshotRecord], feature_keys: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[float(record.features[key]) for key in feature_keys] for record in records],
        dtype=float,
    )


def target_matrix(records: Sequence[SnapshotRecord], bus_ids: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [[float(record.net_bus_loads[bus_id]) for bus_id in bus_ids] for record in records],
        dtype=float,
    )
