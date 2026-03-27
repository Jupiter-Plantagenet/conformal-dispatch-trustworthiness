# Submission Tables V1

## Key Files

- `nominal_policy_table.csv`
- `stress_high_severity_table.csv`
- `temporal_replication_overview.csv`
- `calibration_to_operations_table.csv`
- `strengthening_baseline_fairness.csv`
- `strengthening_sensitivity_table.csv`
- `calendar_block_replication.csv`
- `cross_family_summary.csv`

Calibration table note: raw-risk and conformal-risk values are defined only on successful-selection windows.

## Headline Numbers

- `2048`-record temporal replication: `0/3` successful validation windows
- `4096`-record temporal replication: `2/6` successful validation windows
- stress prototype nominal conformal violation: `0.1667`
- stress prototype nominal raw-risk violation: `0.1562`
- calibration analysis failed-window mean point violation: `0.5312`
- strengthening fairness sweep (`q=0.90,0.95,0.99`) successful selections: `0/3`
- strengthening larger-slice (`8192`) alpha-0.05/window-128 success rate: `0.0000`
- quarter-start calendar blocks with zero conformal successes: `1/4`
- quarter-start January block mean point-test violation: `0.8724`
- quarter-start April block mean conformal-risk violation on successful windows: `0.1276`
- cross-family temporal conformal success: `RTS=1.0000`, `FERC=1.0000`
- cross-family quarter mean point operating cost: `RTS=37261.64`, `FERC=1962247.86`
- cross-family quarter mean conformal operating cost: `RTS=35979.82`, `FERC=1909833.74`
