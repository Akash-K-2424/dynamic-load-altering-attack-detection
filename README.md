# StoreNet load-altering attack detection study

This repository contains the code and result files for a reproducible baseline study of statistical detectors on measured household electricity data. The study injects controlled load changes into public StoreNet measurements; the source data has no cyberattack labels, so the injected events are simulated and are not observed attacks.

## Study scope

The evaluation uses one-minute measurements from 20 Irish energy-community households. It tests three residual detectors on 30-minute positive step, negative step, and gradual increase events at two magnitudes: 20% and 100% of measured consumption. Five fixed placement seeds (2026–2030) produce 300 injected events per magnitude.

The study is a household-trace detector baseline. It does not model a feeder, power flow, grid telemetry, or physical grid stability. It does not evaluate attacks observed in the field.

## Results summary

Values are mean ± sample standard deviation across five placement seeds. Event detection is the fraction of injected events with at least one detector flag during the event interval.

| Detector | F1, 20% change | Events detected, 20% | F1, 100% change | Events detected, 100% |
|---|---:|---:|---:|---:|
| Rolling median/MAD | 0.060 ± 0.109% | 0.67 ± 0.91% | 0.020 ± 0.027% | 0.67 ± 0.91% |
| Rolling mean/standard deviation | 0.040 ± 0.042% | 1.33 ± 1.39% | 0.110 ± 0.109% | 3.67 ± 3.61% |
| Absolute residual | 0.071 ± 0.135% | 1.00 ± 1.49% | 0.865 ± 0.478% | 6.00 ± 2.53% |

At the 20% magnitude, the rolling median/MAD detector's clean holdout false-alarm rate averaged 0.052% across homes. Valid net-load coverage averaged 98.99% (range 92.25–99.79%). Sensitivity to the simulated household-level events was low; the best event detection rate was 6% at the 100% magnitude. The detailed metrics and event-level results are in `outputs/`.

## Data and method

The primary source is the public [StoreNet Irish energy-community collection](https://springernature.figshare.com/collections/Comprehensive_Dataset_on_Electrical_Load_Profiles_for_Energy_Community_in_Ireland/6829134), DOI [10.6084/m9.figshare.c.6829134.v1](https://doi.org/10.6084/m9.figshare.c.6829134.v1), released under CC0. Dataset details and processing notes are in [data/README.md](data/README.md). The large source measurements are not stored in this repository; the downloader retrieves and checksum-verifies them.

Household net load is calculated as:

```text
net load (W) = consumption + battery charge - battery discharge - PV production
```

For each home, the expected value is the median at the same minute of day from the previous four same-weekday observations (7, 14, 21, and 28 days earlier). The three scores are rolling median/MAD, rolling mean/standard deviation, and absolute residual. Thresholds are calibrated per home and detector at the 99.95th percentile of the first 60% of dates; the last 40% are held out for evaluation. Missing input samples are not interpolated.

## Reproduce

Python 3.10 or later is recommended.

```bash
python3 -m pip install -r requirements.txt
python3 src/download_real_data.py
python3 src/run_real_data_experiment.py --attack-fraction 0.20
python3 src/run_real_data_experiment.py --attack-fraction 1.00
```

The experiment writes magnitude-suffixed metrics, event-level CSVs, representative figures, and figure data under `outputs/`. To generate the editable manuscript draft from the experiment reports, run:

```bash
python3 src/create_real_data_paper.py
```

## Repository files

- `src/download_real_data.py` retrieves StoreNet records and checks publisher-provided sizes and MD5 checksums.
- `src/run_real_data_experiment.py` runs the detector comparison and writes the reports and figures.
- `src/create_real_data_paper.py` generates an editable manuscript draft from the results.
- `outputs/real_data_metrics_{20pct,100pct}.json` contains aggregate and per-seed metrics.
- `outputs/real_data_event_results_{20pct,100pct}.csv` contains event-level detections and delays.
- `outputs/real_data_figure_{20pct,100pct}.png` contains representative measured traces and detector scores.

## Dataset citation

Trivedi et al., “A comprehensive dataset on electrical load profiles for energy community in Ireland,” *Scientific Data* 11, 621 (2024), [doi:10.1038/s41597-024-03454-2](https://doi.org/10.1038/s41597-024-03454-2).
