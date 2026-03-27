# Conformal Dispatch Trustworthiness

This repository contains the code, data slices, saved numerical results, and plotting assets for the Applied Energy submission:

`Validation Success Does Not Guarantee Operational Trustworthiness: Networked Failure and Cross-Family Transfer Checks for Conformal Load Inflation`

## Repository Layout

- `src/conformal_dispatch/`: core experimental code
- `scripts/`: reproducible runners for the reported studies and artifact generation
- `tests/`: unit and regression tests
- `data/`: public benchmark inputs used in the cross-family study
- `results/`: saved numerical outputs, tables, and figures used in the manuscript
- `results/paper-tables/`: tables reported in the manuscript
- `results/paper-figures/`: figures reported in the manuscript

## Main Study Components

- Primary networked study on `RTS-GMLC`
- Deterministic temporal replication
- Synthetic operational stress tests
- Full-archive quarter-start calendar-block replication
- Secondary cross-family transfer check on aggregated `RTS-GMLC` and `PGLib-UC FERC`

## Running the Tests

From the repository root:

```bash
pytest tests -q
```

## Key Entry Points

- `python scripts/run_stress_study.py`
- `python scripts/run_nominal_study.py`
- `python scripts/run_temporal_replication.py`
- `python scripts/run_calibration_analysis.py`
- `python scripts/run_calendar_block_replication.py`
- `python scripts/run_cross_family_replication.py`
- `python scripts/run_validation_strategy_comparison.py`

## Notes

- The repository is arranged as a standalone companion artifact package rather than as an internal workspace.
- Manuscript source files are intentionally excluded from this public code-and-data repository.
- The outer project history is intentionally not required to understand or run the material in this directory.
- Public `PGLib-UC FERC` inputs are included directly. The larger processed `RTS-GMLC` artifact should be placed under `data/rts-gmlc/processed`; see `data/rts-gmlc/README.md`.

