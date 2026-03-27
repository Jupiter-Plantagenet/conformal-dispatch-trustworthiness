from __future__ import annotations

import json
import math
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .data import NominalDataset, ProcessedArtifactMetadata, SnapshotRecord, build_nominal_dataset, load_processed_dataset
from .dispatch_eval import Generator, GridCase


SHARED_COPPERPLATE_FEATURE_KEYS = (
    "period_sin",
    "period_cos",
    "month_sin",
    "month_cos",
    "lag_1",
    "lag_2",
    "lag_4",
    "rolling_mean_4",
)

_PGLIB_UC_FERC_FILES = (
    "2015-01-01_hw.json",
    "2015-01-01_lw.json",
    "2015-02-01_hw.json",
    "2015-02-01_lw.json",
    "2015-03-01_hw.json",
    "2015-03-01_lw.json",
    "2015-04-01_hw.json",
    "2015-04-01_lw.json",
    "2015-05-01_hw.json",
    "2015-05-01_lw.json",
    "2015-06-01_hw.json",
    "2015-06-01_lw.json",
    "2015-07-01_hw.json",
    "2015-07-01_lw.json",
    "2015-08-01_hw.json",
    "2015-08-01_lw.json",
    "2015-09-01_hw.json",
    "2015-09-01_lw.json",
    "2015-10-01_hw.json",
    "2015-10-01_lw.json",
    "2015-11-02_hw.json",
    "2015-11-02_lw.json",
    "2015-12-01_hw.json",
    "2015-12-01_lw.json",
)

_PGLIB_UC_FERC_BASE_URL = "https://raw.githubusercontent.com/power-grid-lib/pglib-uc/master/ferc"


@dataclass(frozen=True)
class CopperplateSeriesPoint:
    timestamp: int
    record_id: str
    system_net_load_mw: float


@dataclass(frozen=True)
class CopperplateCase:
    case_id: str
    date_text: str
    variant: str
    grid_case: GridCase
    records: tuple[SnapshotRecord, ...]


@dataclass(frozen=True)
class CopperplateCaseCollection:
    source: str
    raw_base_url: str
    raw_files: tuple[str, ...]
    feature_keys: tuple[str, ...]
    cases: tuple[CopperplateCase, ...]


def _system_grid_case(generators: Sequence[Generator]) -> GridCase:
    return GridCase(
        buses=("system",),
        generators=tuple(generators),
        line_ids=tuple(),
        ptdf_matrix=np.zeros((0, 1), dtype=float),
        line_limits=np.zeros((0,), dtype=float),
    )


def _date_token(record_id: str) -> str:
    return record_id[:8]


def _build_shared_feature_records(points: Sequence[CopperplateSeriesPoint]) -> tuple[SnapshotRecord, ...]:
    ordered = tuple(sorted(points, key=lambda point: point.timestamp))
    if not ordered:
        raise ValueError("points must be non-empty")
    day_counts = Counter(_date_token(point.record_id) for point in ordered)
    day_offsets: dict[str, int] = {}
    loads = [float(point.system_net_load_mw) for point in ordered]
    records: list[SnapshotRecord] = []
    for index, point in enumerate(ordered):
        date_text = _date_token(point.record_id)
        day_offset = day_offsets.get(date_text, 0)
        day_offsets[date_text] = day_offset + 1
        periods_in_day = max(day_counts[date_text], 1)
        dt = datetime.strptime(date_text, "%Y%m%d")
        period_phase = 2.0 * math.pi * (day_offset / periods_in_day)
        month_phase = 2.0 * math.pi * ((dt.month - 1) / 12.0)
        lag_1 = loads[index - 1] if index >= 1 else loads[index]
        lag_2 = loads[index - 2] if index >= 2 else lag_1
        lag_4 = loads[index - 4] if index >= 4 else lag_2
        rolling_window = loads[max(0, index - 4) : index]
        rolling_mean = float(np.mean(rolling_window)) if rolling_window else loads[index]
        records.append(
            SnapshotRecord(
                timestamp=int(point.timestamp),
                record_id=str(point.record_id),
                features={
                    "period_sin": math.sin(period_phase),
                    "period_cos": math.cos(period_phase),
                    "month_sin": math.sin(month_phase),
                    "month_cos": math.cos(month_phase),
                    "lag_1": float(lag_1),
                    "lag_2": float(lag_2),
                    "lag_4": float(lag_4),
                    "rolling_mean_4": float(rolling_mean),
                },
                net_bus_loads={"system": float(point.system_net_load_mw)},
                line_limits={},
            )
        )
    return tuple(records)


def _generator_cost_from_piecewise_curve(piecewise_curve: Sequence[dict[str, object]]) -> float:
    points = sorted(
        (
            (float(point["mw"]), float(point["cost"]))
            for point in piecewise_curve
            if float(point["mw"]) > 0.0
        ),
        key=lambda value: value[0],
    )
    if not points:
        return 0.0
    if len(points) == 1:
        mw, cost = points[0]
        return cost / max(mw, 1.0)
    low_mw, low_cost = points[0]
    high_mw, high_cost = points[-1]
    delta_mw = high_mw - low_mw
    if delta_mw <= 0.0:
        return high_cost / max(high_mw, 1.0)
    return (high_cost - low_cost) / delta_mw


def _download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response:
        path.write_bytes(response.read())


def _ensure_pglib_uc_ferc_files(root: Path, *, download_if_missing: bool, file_names: Sequence[str]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for file_name in file_names:
        path = root / file_name
        if not path.exists():
            if not download_if_missing:
                raise FileNotFoundError(path)
            _download_file(f"{_PGLIB_UC_FERC_BASE_URL}/{file_name}", path)
        paths.append(path)
    return tuple(paths)


def _ferc_file_sort_key(path: Path) -> tuple[str, int]:
    stem = path.stem
    date_text, variant = stem.rsplit("_", 1)
    variant_rank = {"lw": 0, "hw": 1}.get(variant, 99)
    return date_text, variant_rank


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _thermal_generators_to_grid_case(thermal_generators: dict[str, dict[str, object]]) -> GridCase:
    generators = tuple(
        Generator(
            name=str(name),
            bus="system",
            cost=float(_generator_cost_from_piecewise_curve(generator_payload.get("piecewise_production", []))),
            max_output=float(generator_payload["power_output_maximum"]),
            min_output=0.0,
        )
        for name, generator_payload in sorted(thermal_generators.items())
    )
    return _system_grid_case(generators)


def _grid_cases_equivalent(left: GridCase, right: GridCase) -> bool:
    if left.buses != right.buses or left.line_ids != right.line_ids:
        return False
    if not np.array_equal(left.ptdf_matrix, right.ptdf_matrix):
        return False
    if not np.array_equal(left.line_limits, right.line_limits):
        return False
    if len(left.generators) != len(right.generators):
        return False
    for left_generator, right_generator in zip(left.generators, right.generators):
        if left_generator != right_generator:
            return False
    return True


def _flatten_case_records(cases: Sequence[CopperplateCase]) -> tuple[SnapshotRecord, ...]:
    return tuple(record for case in cases for record in case.records)


def load_rts_aggregated_copperplate_dataset(
    processed_root: str | Path,
    *,
    require_full_archive: bool = True,
    max_records: int | None = None,
) -> NominalDataset:
    base_dataset = load_processed_dataset(
        processed_root,
        require_full_archive=require_full_archive,
        max_records=max_records,
    )
    generators = tuple(
        Generator(
            name=generator.name,
            bus="system",
            cost=float(generator.cost),
            max_output=float(generator.max_output),
            min_output=0.0,
        )
        for generator in base_dataset.grid_case.generators
    )
    points = tuple(
        CopperplateSeriesPoint(
            timestamp=record.timestamp,
            record_id=record.record_id,
            system_net_load_mw=float(sum(record.net_bus_loads.values())),
        )
        for record in base_dataset.records
    )
    metadata = ProcessedArtifactMetadata(
        source="rts-gmlc-aggregated-copperplate",
        raw_base_url=base_dataset.metadata.raw_base_url,
        raw_files=base_dataset.metadata.raw_files,
        interval_limit=base_dataset.metadata.interval_limit,
        snapshot_record_count=len(points),
        bus_count=1,
        generator_count=len(generators),
        line_count=0,
        default_feature_keys=SHARED_COPPERPLATE_FEATURE_KEYS,
    )
    return build_nominal_dataset(
        metadata=metadata,
        grid_case=_system_grid_case(generators),
        feature_keys=SHARED_COPPERPLATE_FEATURE_KEYS,
        records=_build_shared_feature_records(points),
    )


def load_pglib_uc_ferc_copperplate_dataset(
    root: str | Path,
    *,
    download_if_missing: bool = True,
    file_names: Sequence[str] = _PGLIB_UC_FERC_FILES,
) -> NominalDataset:
    case_collection = load_pglib_uc_ferc_copperplate_case_collection(
        root,
        download_if_missing=download_if_missing,
        file_names=file_names,
    )
    reference_grid_case = case_collection.cases[0].grid_case
    for case in case_collection.cases[1:]:
        if not _grid_cases_equivalent(reference_grid_case, case.grid_case):
            raise ValueError(
                "PGLib-UC FERC monthly cases do not share a single thermal fleet; "
                "use load_pglib_uc_ferc_copperplate_case_collection for case-wise evaluation"
            )
    metadata = ProcessedArtifactMetadata(
        source="pglib-uc-ferc-copperplate",
        raw_base_url=case_collection.raw_base_url,
        raw_files=case_collection.raw_files,
        interval_limit=None,
        snapshot_record_count=sum(len(case.records) for case in case_collection.cases),
        bus_count=1,
        generator_count=len(reference_grid_case.generators),
        line_count=0,
        default_feature_keys=case_collection.feature_keys,
    )
    return build_nominal_dataset(
        metadata=metadata,
        grid_case=reference_grid_case,
        feature_keys=case_collection.feature_keys,
        records=_flatten_case_records(case_collection.cases),
    )


def load_pglib_uc_ferc_copperplate_case_collection(
    root: str | Path,
    *,
    download_if_missing: bool = True,
    file_names: Sequence[str] = _PGLIB_UC_FERC_FILES,
) -> CopperplateCaseCollection:
    root_path = Path(root)
    json_paths = tuple(sorted(_ensure_pglib_uc_ferc_files(root_path, download_if_missing=download_if_missing, file_names=file_names), key=_ferc_file_sort_key))
    if not json_paths:
        raise ValueError("at least one PGLib-UC FERC case file is required")
    cases: list[CopperplateCase] = []
    for path in json_paths:
        payload = _load_json(path)
        file_name = path.name
        date_text, variant = file_name.replace(".json", "").rsplit("_", 1)
        compact_date = date_text.replace("-", "")
        grid_case = _thermal_generators_to_grid_case(payload["thermal_generators"])
        demand = [float(value) for value in payload["demand"]]
        renewable_total = np.zeros(len(demand), dtype=float)
        for generator_payload in payload["renewable_generators"].values():
            renewable_total += np.asarray(generator_payload["power_output_maximum"], dtype=float)
        net_load = np.asarray(demand, dtype=float) - renewable_total
        if np.any(net_load < -1e-9):
            raise ValueError(f"{file_name} produced negative system net load in the shared copperplate abstraction")
        points = [
                CopperplateSeriesPoint(
                    timestamp=period_index,
                    record_id=f"{compact_date}_{variant}_p{period_index:03d}",
                    system_net_load_mw=float(value),
                )
            for period_index, value in enumerate(net_load.tolist(), start=1)
        ]
        cases.append(
            CopperplateCase(
                case_id=file_name.replace(".json", ""),
                date_text=compact_date,
                variant=variant,
                grid_case=grid_case,
                records=_build_shared_feature_records(points),
            )
        )
    return CopperplateCaseCollection(
        source="pglib-uc-ferc-copperplate-case-collection",
        raw_base_url=_PGLIB_UC_FERC_BASE_URL,
        raw_files=tuple(path.name for path in json_paths),
        feature_keys=SHARED_COPPERPLATE_FEATURE_KEYS,
        cases=tuple(cases),
    )
