# pipeline Specification

## Purpose
TBD - created by archiving change reproducibility-package. Update Purpose after archive.

## Requirements

### Requirement: Saved fitted parameters

The training step SHALL save every fitted quantity needed for inference (driver coefficients, per-cell monthly
patterns, template draws, settings and seed) to a model directory, and inference SHALL use only that directory plus
the ClimX data.

#### Scenario: Inference from a saved model

- **WHEN** `scripts/predict.py --model models/<tag>` runs
- **THEN** it fits nothing and its per-chunk index means equal those of the run that fitted in place

### Requirement: Daily fields can be saved

Inference SHALL be able to write the daily tas, tasmax, tasmin and pr of chosen realizations on all land cells.

#### Scenario: Saving one realization

- **WHEN** `scripts/predict.py --save-daily 1` runs
- **THEN** each chunk writes a netCDF file per realization with dimensions (cell, time) and cell latitude and longitude
