# PGLib-UC Cache

This directory is used as a local cache for the public `PGLib-UC` files needed by the cross-family transfer check.

- Source family used in this paper: `ferc`
- Upstream repository: `https://github.com/power-grid-lib/pglib-uc`
- The replication runner downloads missing `ferc/*.json` files here automatically when they are not already present.

The manuscript-level evidence uses the dated monthly `FERC` instances only as a shared one-bus transfer check, not as a direct replacement for the primary networked `RTS-GMLC` study.
