# Data

Measured facts only (label each MEASURED, with the command or file). No values that identify the data beyond
shapes, units and summary statistics.

## Files

Kaggle lite release (`kaggle competitions download climx-main-track`, 730 MB zip, 2026-12-08), unpacked under
`data/raw/archive/`: 16x spatially coarsened, 12 x 18 grid.

| File (suffix after `NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_`) | Size | Content |
|---|---|---|
| `hist_train_1850_1931.nc` | 131 MB | historical daily fields 1850-1931 (29,930 days) + forcings |
| `hist_train_1932_2014.nc` | 132 MB | historical 1932-2014 + forcings |
| `train_ssp126.nc`, `train_ssp370.nc`, `train_ssp585.nc` | 137 MB each | 2015-2100 (31,389 days) + forcings |
| `forcings_all.nc` | 26 MB | forcings of all four SSPs |
| `test_forcings_ssp245.nc` | 6 MB | SSP2-4.5 forcings only |
| `sample_submission.parquet` (in `data/raw/`) | 90 MB | 4,755,456 rows x 16 columns, climatology example |

Full release: Hugging Face `isp-uv-es/ClimX`, `full/` (MEASURED from the HF API, 2026-12-08): forcings 6.47 GB,
historical 31.58 + 31.94 GB, each SSP 33.1 GB, test forcings 1.38 GB; about 202 GB. The community Kaggle dataset
`dtdoww/climx-full-resolution-data` lists the same seven files with byte-identical sizes (hashes not checked).

## Structure (MEASURED, `xr.open_dataset`, lite files)

- Dimensions: `forcing_scenario` (1, or 4 in `forcings_all`), `time` (daily, cftime objects, noon timestamps,
  365-day calendar: 31,389 days in 2015-2100, the last being 2100-12-30), `time_month`, `time_year`, `lat`, `lon`.
- Daily variables `tas, tasmax, tasmin, pr, huss, psl, sfcWind` (float32), dims (scenario, time, lat, lon).
- Global forcings yearly (`CO2_LBC, N2O_LBC, CH4_LBC, CFC11eq_LBC, CF2CL2_LBC`); aerosols monthly per cell
  (`BC_AX, BC_N, SO2, SO4_PR, OM_NI`).

## Official indices and the sample file (MEASURED, `scripts/analysis/official_indices_lite_probe.py`)

The official functions (`SELECTED_INDICES`, historical 1932-2014 as the percentile base, `format_indices` for the
monthly TXx, TNn, Rx5day) run on the lite SSP1-2.6 file in about 10 s for 216 cells and return 86 years per index.
Units: TXx and TNn in K, Rx5day and R95p in mm (pr converted from kg m-2 s-1 by the code), SDII in mm/day, counts
in days. Lite SSP1-2.6 means: TXx 290.3, TNn 265.5, WSDI 95.0, CDD 40.5, Rx5day 38.0, R95p 162.4, SDII 3.28,
R10mm 11.0.

The sample submission is NOT a climatology of indices: its precipitation columns (R95p mean 6.6e-7, Rx5day 8.66,
R10mm 0.39, CDD 241) and WSDI (6.8) fit indices computed from a smooth daily climatology (the hosts' climatology
model), where extremes and spells are missing. Do not read units or ranges from it.

Requires numpy 2.1.1 and pandas 2.2.3 (the hosts' pins): with pandas 3, xclim's `percentile_doy` fails on Arrow
strings.

## To measure

- Per-index share of interannual variance explained by the forced signal on a training scenario (the ceiling).
- How much the nearest-neighbour upscaling of lite predictions costs against native predictions (needs full-grid
  truth of one training scenario).
