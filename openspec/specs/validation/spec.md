# validation Specification

## Purpose
TBD - created by archiving change ssp245-proxy-screen. Update Purpose after archive.

## Requirements

### Requirement: SSP2-4.5 proxy criterion

Variant screening for the test scenario SHALL use the mean of the SSP1-2.6 and SSP3-7.0 leave-one-out folds with the
driver fitted on all runs and the patterns and template pool fitted without the held-out run, alongside the standard
three-fold mean.

#### Scenario: Adopting a variant

- **WHEN** a variant's proxy mean exceeds the baseline's by more than 0.002
- **AND** its standard three-fold mean is at least the baseline's minus 0.002
- **THEN** it may be trained, predicted and submitted
