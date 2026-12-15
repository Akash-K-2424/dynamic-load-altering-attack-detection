"""Evaluate preset detectors on real StoreNet load/PV traces with injected attacks.

The background measurements are real. Attack labels come only from controlled
load perturbations inserted by this script; the source contains no cyberattack
labels. A past-only, same-weekday four-week median supplies the net-load
baseline. Detector thresholds are calibrated on the first 60% of dates, then
held fixed on the remaining dates.
"""

from __future__ import annotations

import csv
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "storenet"
OUTPUTS = ROOT / "outputs"
START = datetime(2020, 1, 1, 1, 0)
MINUTES_PER_DAY = 1440
DAYS = 366
MINUTES = DAYS * MINUTES_PER_DAY
ROLLING_WINDOW = 60
TRAIN_FRACTION = 0.60
TARGET_CALIBRATION_FAR = 0.0005
ATTACK_SEEDS = (2026, 2027, 2028, 2029, 2030)
ATTACK_DURATION = 30
ATTACK_FRACTION = 0.20
METHODS = ("rolling_median_mad", "rolling_mean_std", "fixed_residual_threshold")
EVENTS = ("sudden_load_increase", "sudden_load_decrease", "gradual_load_increase")
FIELD_MAP = {
    "consumption_w": "Consumption(W)",
    "production_w": "Production(W)",
    "charge_w": "Charge(W)",
    "discharge_w": "Discharge(W)",
}


def number(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def load_house(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    arrays = {name: np.full(MINUTES, np.nan, dtype=float) for name in FIELD_MAP}
    seen = np.zeros(MINUTES, dtype=bool)
    rows = 0
    outside = 0
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        expected = {"date", *FIELD_MAP.values()}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Unexpected columns in {path.name}: {reader.fieldnames}")
        for row in reader:
            rows += 1
            stamp = datetime.strptime(row["date"].strip(), "%Y-%m-%d %H:%M:%S")
            offset = int((stamp - START).total_seconds() // 60)
            if not 0 <= offset < MINUTES:
                outside += 1
                continue
            if seen[offset]:
                raise ValueError(f"Duplicate timestamp in {path.name}: {stamp}")
            seen[offset] = True
            for key, column in FIELD_MAP.items():
                arrays[key][offset] = number(row.get(column))

    valid = np.ones(MINUTES, dtype=bool)
    for values in arrays.values():
        valid &= np.isfinite(values)
    net_load = arrays["consumption_w"] + arrays["charge_w"] - arrays["discharge_w"] - arrays["production_w"]
    net_load[~valid] = np.nan
    arrays["net_load_w"] = net_load
    summary = {
        "household": path.stem.removesuffix("_W"),
        "source_file": str(path.relative_to(ROOT)),
        "rows_in_file": rows,
        "unique_timestamps": int(seen.sum()),
        "missing_minutes": int(MINUTES - seen.sum()),
        "valid_net_load_minutes": int(np.isfinite(net_load).sum()),
        "valid_net_load_fraction": float(np.isfinite(net_load).mean()),
        "timestamps_outside_2020_window": outside,
        "consumption_median_w": float(np.nanmedian(arrays["consumption_w"])),
        "consumption_p95_w": float(np.nanpercentile(arrays["consumption_w"], 95)),
        "pv_p95_w": float(np.nanpercentile(arrays["production_w"], 95)),
    }
    return arrays, summary


def load_weather_summary(path: Path) -> dict:
    rows = 0
    first = last = None
    required = ("date", "speed", "dir", "drybulb", "cbl", "soltot", "rain")
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        if not set(required).issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Unexpected weather columns: {reader.fieldnames}")
        for row in reader:
            rows += 1
            first = first or row["date"]
            last = row["date"]
    return {"source_file": str(path.relative_to(ROOT)), "rows": rows, "first_timestamp": first, "last_timestamp": last}


def historical_baseline(net_load: np.ndarray) -> np.ndarray:
    daily = net_load.reshape(DAYS, MINUTES_PER_DAY)
    forecast = np.full_like(daily, np.nan)
    for day in range(28, DAYS):
        history = daily[np.asarray([day - 7, day - 14, day - 21, day - 28])]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            expected = np.nanmedian(history, axis=0)
        enough_history = np.isfinite(history).sum(axis=0) >= 2
        forecast[day, enough_history] = expected[enough_history]
    return forecast.reshape(-1)


def rolling_scores(residual: np.ndarray) -> dict[str, np.ndarray]:
    scores = {method: np.full(residual.size, np.nan, dtype=float) for method in METHODS}
    block_size = 8192
    for start in range(ROLLING_WINDOW, residual.size, block_size):
        end = min(residual.size, start + block_size)
        history_source = residual[start - ROLLING_WINDOW : end]
        windows = np.lib.stride_tricks.sliding_window_view(history_source, ROLLING_WINDOW)
        windows = windows[: end - start]
        current = residual[start:end]
        count = np.isfinite(windows).sum(axis=1)
        valid = (count >= 45) & np.isfinite(current)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median = np.nanmedian(windows, axis=1)
            mad = np.nanmedian(np.abs(windows - median[:, None]), axis=1)
            mean = np.nanmean(windows, axis=1)
            std = np.nanstd(windows, axis=1)

        denom_mad = np.maximum(1.0, 1.4826 * mad)
        denom_std = np.maximum(1.0, std)
        target = slice(start, end)
        scores["rolling_median_mad"][target] = np.where(valid, np.abs(current - median) / denom_mad, np.nan)
        scores["rolling_mean_std"][target] = np.where(valid, np.abs(current - mean) / denom_std, np.nan)
        scores["fixed_residual_threshold"][target] = np.where(valid, np.abs(current), np.nan)
    return scores


def calibrate_threshold(scores: np.ndarray, split_index: int) -> float:
    start_index = 28 * MINUTES_PER_DAY
    calibration = scores[start_index:split_index]
    calibration = calibration[np.isfinite(calibration)]
    if calibration.size < 1000:
        raise ValueError("Insufficient valid calibration scores")
    return float(np.quantile(calibration, 1.0 - TARGET_CALIBRATION_FAR, method="higher"))


def make_events(consumption: np.ndarray, household: str, seed: int, split_day: int,
                attack_fraction: float) -> list[dict]:
    daily_load = consumption.reshape(DAYS, MINUTES_PER_DAY)
    available_days = [day for day in range(split_day + 7, DAYS - 1) if np.isfinite(daily_load[day]).sum()]
    rng = np.random.default_rng(seed + int(household.removeprefix("H")) * 1009)
    rng.shuffle(available_days)
    chosen_days: set[int] = set()
    events = []

    for event_name in EVENTS:
        selected = None
        for day in available_days:
            if day in chosen_days:
                continue
            slots = np.arange(8 * 60, 18 * 60 - ATTACK_DURATION, 5)
            rng.shuffle(slots)
            for slot_value in slots:
                slot = int(slot_value)
                window = daily_load[day, slot : slot + ATTACK_DURATION]
                finite = window[np.isfinite(window)]
                if finite.size < 29 or np.count_nonzero(finite > 0) < 27:
                    continue
                selected = day, slot, window.copy()
                break
            if selected:
                break
        if selected is None:
            raise ValueError(f"Could not find an observed 30-minute window for {household} {event_name}")

        day, slot, window = selected
        chosen_days.add(day)
        start = day * MINUTES_PER_DAY + slot
        end = start + ATTACK_DURATION
        factor = {
            "sudden_load_increase": np.full(ATTACK_DURATION, attack_fraction),
            "sudden_load_decrease": np.full(ATTACK_DURATION, -attack_fraction),
            "gradual_load_increase": np.linspace(attack_fraction / ATTACK_DURATION, attack_fraction, ATTACK_DURATION),
        }[event_name]
        delta = window * factor
        events.append({
            "household": household,
            "event": event_name,
            "start_index": start,
            "end_index": end,
            "date": (START + timedelta(minutes=start)).strftime("%Y-%m-%d"),
            "time_from_dataset_start": f"{slot // 60:02d}:{slot % 60:02d}",
            "median_consumption_w": float(np.nanmedian(window)),
            "median_absolute_injection_w": float(np.nanmedian(np.abs(delta))),
            "load_fraction": attack_fraction,
            "delta_w": delta,
            "truth": np.isfinite(window) & (np.abs(delta) > 0),
        })
    return events


def metrics_for_seed(truth: np.ndarray, predictions: dict[str, np.ndarray], scored: np.ndarray,
                     events_by_method: dict[str, list[dict]]) -> dict:
    results = {}
    for method, predicted in predictions.items():
        pred = predicted & scored
        actual = truth & scored
        tp = int(np.sum(pred & actual))
        fp = int(np.sum(pred & ~actual))
        fn = int(np.sum(~pred & actual))
        tn = int(np.sum(~pred & ~actual))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        far = fp / (fp + tn) if fp + tn else 0.0
        event_rows = events_by_method[method]
        detected = [row for row in event_rows if row["detected"]]
        results[method] = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "scored_minutes": int(scored.sum()),
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "false_alarm_rate": far,
            "events_detected": len(detected),
            "events_total": len(event_rows),
            "event_detection_rate": len(detected) / len(event_rows) if event_rows else 0.0,
            "mean_detection_delay_minutes": float(np.mean([row["delay_minutes"] for row in detected])) if detected else None,
        }
    return results


def summarize_methods(seed_results: list[dict], event_records: dict[str, list[dict]]) -> dict:
    summary = {}
    metric_keys = ("precision", "recall", "f1_score", "false_alarm_rate", "event_detection_rate", "mean_detection_delay_minutes")
    for method in METHODS:
        aggregate = {}
        for key in metric_keys:
            values = [row[method][key] for row in seed_results if row[method][key] is not None]
            aggregate[key] = {
                "mean": float(np.mean(values)) if values else None,
                "sample_standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "minimum": float(np.min(values)) if values else None,
                "maximum": float(np.max(values)) if values else None,
            }
        per_event = {}
        for event_name in EVENTS:
            records = [row for row in event_records[method] if row["event"] == event_name]
            detected = [row for row in records if row["detected"]]
            delays = [row["delay_minutes"] for row in detected]
            per_event[event_name] = {
                "detected": len(detected),
                "total": len(records),
                "detection_rate": len(detected) / len(records) if records else 0.0,
                "mean_delay_when_detected_minutes": float(np.mean(delays)) if delays else None,
            }
        summary[method] = {"metrics_across_attack_placements": aggregate, "event_type_summary": per_event}
    return summary


def plot_representative(output: Path, sample: dict) -> None:
    if not sample:
        return
    start = sample["start_index"] - ROLLING_WINDOW
    end = sample["end_index"] + 30
    indices = np.arange(start, end)
    times = [START + timedelta(minutes=int(i)) for i in indices]
    relative = np.arange(indices.size) - ROLLING_WINDOW
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    axes[0].plot(relative, sample["observed_net_load_w"][start:end] / 1000, label="Measured net load", lw=1.2)
    axes[0].plot(relative, sample["expected_net_load_w"][start:end] / 1000, label="Past-only expected net load", lw=1.0)
    axes[0].axvspan(0, ATTACK_DURATION, color="#e15759", alpha=0.18, label="Injected attack")
    axes[0].set_ylabel("Net load (kW)")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8)
    for method, score in sample["scores"].items():
        threshold = sample["thresholds"][method]
        axes[1].plot(relative, score[start:end] / threshold, lw=1.0, label=method.replace("_", " "))
    axes[1].axhline(1.0, color="#444444", lw=0.8, ls="--", label="Calibrated threshold")
    axes[1].axvspan(0, ATTACK_DURATION, color="#e15759", alpha=0.18)
    axes[1].set_ylabel("Score / calibrated threshold")
    axes[1].set_xlabel("Minutes from attack start")
    axes[1].legend(loc="upper left", ncol=3, fontsize=7)
    fig.suptitle(f"{sample['household']} measured net load with injected load change")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_experiment(attack_fraction: float = ATTACK_FRACTION) -> dict:
    if attack_fraction <= 0:
        raise ValueError("attack_fraction must be positive")
    suffix = f"{round(attack_fraction * 100)}pct"
    power_files = sorted((RAW / "power").glob("H*_W.csv"), key=lambda path: int(path.stem[1:].split("_")[0]))
    if len(power_files) != 20:
        raise FileNotFoundError(f"Expected 20 StoreNet power files in {RAW / 'power'}, found {len(power_files)}")
    weather_files = list((RAW / "weather").glob("*"))
    if len(weather_files) != 1:
        raise FileNotFoundError(f"Expected one StoreNet weather file, found {len(weather_files)}")

    split_day = int(DAYS * TRAIN_FRACTION)
    split_index = split_day * MINUTES_PER_DAY
    eval_start = split_index
    household_summaries = []
    all_thresholds = {method: [] for method in METHODS}
    seed_aggregates = {seed: {method: {"counts": np.zeros(4, dtype=np.int64), "events": []} for method in METHODS} for seed in ATTACK_SEEDS}
    clean_test_far = {method: [] for method in METHODS}
    representative = None

    for path in power_files:
        arrays, home_summary = load_house(path)
        household_summaries.append(home_summary)
        baseline = historical_baseline(arrays["net_load_w"])
        clean_residual = arrays["net_load_w"] - baseline
        clean_scores = rolling_scores(clean_residual)
        thresholds = {method: calibrate_threshold(clean_scores[method], split_index) for method in METHODS}
        for method in METHODS:
            all_thresholds[method].append(thresholds[method])
            heldout = clean_scores[method][eval_start:]
            heldout = heldout[np.isfinite(heldout)]
            clean_test_far[method].append(float(np.mean(heldout > thresholds[method])) if heldout.size else 0.0)

        clean_valid = np.isfinite(arrays["net_load_w"]) & np.isfinite(baseline)
        scored = np.zeros(MINUTES, dtype=bool)
        all_clean_scores_finite = np.logical_and.reduce(
            [np.isfinite(clean_scores[method]) for method in METHODS]
        )
        scored[eval_start:] = clean_valid[eval_start:] & all_clean_scores_finite[eval_start:]
        household = home_summary["household"]

        for seed in ATTACK_SEEDS:
            events = make_events(arrays["consumption_w"], household, seed, split_day, attack_fraction)
            truth = np.zeros(MINUTES, dtype=bool)
            predictions = {
                method: np.isfinite(clean_scores[method]) & (clean_scores[method] > thresholds[method])
                for method in METHODS
            }
            event_rows_by_method = {method: [] for method in METHODS}

            for event in events:
                start = event["start_index"]
                end = event["end_index"]
                truth[start:end] |= event["truth"]
                local_start = start - ROLLING_WINDOW
                score_end = min(MINUTES, end + ROLLING_WINDOW)
                local_residual = clean_residual[local_start:score_end].copy()
                offset = start - local_start
                local_residual[offset : offset + ATTACK_DURATION] += event["delta_w"]
                local_scores = rolling_scores(local_residual)
                score_slice = slice(offset, offset + ATTACK_DURATION)
                affected_score_slice = slice(offset, offset + (score_end - start))

                for method in METHODS:
                    affected_predictions = np.isfinite(local_scores[method][affected_score_slice]) & (
                        local_scores[method][affected_score_slice] > thresholds[method]
                    )
                    event_predictions = np.isfinite(local_scores[method][score_slice]) & (
                        local_scores[method][score_slice] > thresholds[method]
                    )
                    predictions[method][start:score_end] = affected_predictions
                    locations = np.flatnonzero(event_predictions & event["truth"])
                    detected = bool(locations.size)
                    delay = int(locations[0]) if detected else None
                    row = {
                        "seed": seed,
                        "household": household,
                        "event": event["event"],
                        "date": event["date"],
                        "time_from_dataset_start": event["time_from_dataset_start"],
                        "median_consumption_w": event["median_consumption_w"],
                        "median_absolute_injection_w": event["median_absolute_injection_w"],
                        "load_fraction": event["load_fraction"],
                        "detector": method,
                        "detected": detected,
                        "delay_minutes": delay,
                    }
                    event_rows_by_method[method].append(row)
                    seed_aggregates[seed][method]["events"].append(row)

                    if representative is None and household == "H1" and seed == ATTACK_SEEDS[0] and event["event"] == "sudden_load_increase":
                        representative = {
                            "household": household,
                            "event": event["event"],
                            "start_index": start,
                            "end_index": end,
                            "observed_net_load_w": arrays["net_load_w"].copy(),
                            "expected_net_load_w": baseline.copy(),
                            "scores": {name: clean_scores[name].copy() for name in METHODS},
                            "thresholds": thresholds.copy(),
                            "delta_w": event["delta_w"].copy(),
                        }
                        representative["observed_net_load_w"][start:end] += event["delta_w"]
                        for method in METHODS:
                            representative["scores"][method][start:score_end] = local_scores[method][affected_score_slice]

            scored &= np.isfinite(clean_residual)
            results = metrics_for_seed(truth, predictions, scored, event_rows_by_method)
            for method in METHODS:
                result = results[method]
                seed_aggregates[seed][method]["counts"] += np.asarray([
                    result["true_positives"], result["false_positives"],
                    result["false_negatives"], result["true_negatives"],
                ])

    seed_results = []
    combined_event_records = {method: [] for method in METHODS}
    for seed in ATTACK_SEEDS:
        one_seed = {"seed": seed, "methods": {}}
        for method in METHODS:
            counts = seed_aggregates[seed][method]["counts"]
            tp, fp, fn, tn = (int(x) for x in counts)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            far = fp / (fp + tn) if fp + tn else 0.0
            events = seed_aggregates[seed][method]["events"]
            detected = [event for event in events if event["detected"]]
            one_seed["methods"][method] = {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "true_negatives": tn,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "false_alarm_rate": far,
                "events_detected": len(detected),
                "events_total": len(events),
                "event_detection_rate": len(detected) / len(events) if events else 0.0,
                "mean_detection_delay_minutes": float(np.mean([event["delay_minutes"] for event in detected])) if detected else None,
            }
            combined_event_records[method].extend(events)
        seed_results.append(one_seed)

    comparison = {}
    for method in METHODS:
        method_seed_rows = [{"seed": row["seed"], **row["methods"][method]} for row in seed_results]
        comparison[method] = {
            "metrics_across_attack_placements": summarize_seed_metrics(method_seed_rows),
            "event_type_summary": summarize_event_types(combined_event_records[method]),
            "clean_holdout_false_alarm_rate_across_homes": {
                "mean": float(np.mean(clean_test_far[method])),
                "sample_standard_deviation": float(np.std(clean_test_far[method], ddof=1)),
            },
            "calibrated_threshold_across_homes": {
                "mean": float(np.mean(all_thresholds[method])),
                "sample_standard_deviation": float(np.std(all_thresholds[method], ddof=1)),
            },
        }

    event_csv = OUTPUTS / f"real_data_event_results_{suffix}.csv"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with event_csv.open("w", newline="", encoding="utf-8") as dest:
        fields = ["seed", "household", "event", "date", "time_from_dataset_start", "median_consumption_w", "median_absolute_injection_w", "load_fraction", "detector", "detected", "delay_minutes"]
        writer = csv.DictWriter(dest, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            writer.writerows(combined_event_records[method])

    if representative:
        plot_representative(OUTPUTS / f"real_data_figure_{suffix}.png", representative)
        demo_start = representative["start_index"] - ROLLING_WINDOW
        demo_end = representative["end_index"] + 30
        with (OUTPUTS / f"real_data_demo_{suffix}.csv").open("w", newline="", encoding="utf-8") as dest:
            writer = csv.writer(dest)
            writer.writerow(["timestamp", "observed_net_load_w", "expected_net_load_w", *[f"{method}_score" for method in METHODS]])
            for index in range(demo_start, demo_end):
                writer.writerow([
                    (START + timedelta(minutes=index)).strftime("%Y-%m-%d %H:%M:%S"),
                    representative["observed_net_load_w"][index],
                    representative["expected_net_load_w"][index],
                    *[representative["scores"][method][index] for method in METHODS],
                ])

    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    report = {
        "study_type": "real household load/PV background with synthetic injected events",
        "dataset": {
            "name": "StoreNet Comprehensive Dataset on Electrical Load Profiles for Energy Community in Ireland",
            "collection_doi": manifest["collection_doi"],
            "license": manifest["license"],
            "source": "20 real households, 1-minute power traces and 1-minute local weather, 2020",
            "weather_summary": load_weather_summary(weather_files[0]),
            "households": household_summaries,
            "household_count": len(household_summaries),
            "nominal_days": DAYS,
            "minute_resolution": True,
            "net_load_definition": "Consumption + battery charge - battery discharge - PV production (W)",
        },
        "protocol": {
            "baseline_forecast": "past-only median at the same within-day minute from the previous four same-weekday observations",
            "baseline_history_days": [7, 14, 21, 28],
            "detector_rolling_window_minutes": ROLLING_WINDOW,
            "calibration_split_day_index": split_day,
            "training_fraction": TRAIN_FRACTION,
            "target_calibration_false_alarm_rate": TARGET_CALIBRATION_FAR,
            "attack_placement_seeds": list(ATTACK_SEEDS),
            "attacks_per_household_per_seed": len(EVENTS),
            "attack_event_count_per_seed": len(power_files) * len(EVENTS),
            "attack_duration_minutes": ATTACK_DURATION,
            "attack_magnitude": f"{attack_fraction:.0%} of measured consumption during the event; positive and negative steps and a linear increase ramp",
            "attack_fraction": attack_fraction,
            "attack_labels": "generated by this experiment, not observed in the dataset",
            "methods": list(METHODS),
            "threshold_calibration": "per-household 99.95th percentile of each method's training residual score",
        },
        "method_comparison": comparison,
        "per_attack_placement_seed": seed_results,
        "event_results_csv": str(event_csv.relative_to(ROOT)),
        "figure": f"outputs/real_data_figure_{suffix}.png" if representative else None,
    }
    report["metrics_file"] = f"outputs/real_data_metrics_{suffix}.json"
    (OUTPUTS / f"real_data_metrics_{suffix}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def summarize_seed_metrics(rows: list[dict]) -> dict:
    keys = ("precision", "recall", "f1_score", "false_alarm_rate", "event_detection_rate", "mean_detection_delay_minutes")
    summary = {}
    for key in keys:
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = {
            "mean": float(np.mean(values)) if values else None,
            "sample_standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "minimum": float(np.min(values)) if values else None,
            "maximum": float(np.max(values)) if values else None,
        }
    return summary


def summarize_event_types(rows: list[dict]) -> dict:
    summary = {}
    for event_name in EVENTS:
        events = [row for row in rows if row["event"] == event_name]
        detected = [row for row in events if row["detected"]]
        delays = [row["delay_minutes"] for row in detected]
        summary[event_name] = {
            "detected": len(detected),
            "total": len(events),
            "detection_rate": len(detected) / len(events) if events else 0.0,
            "mean_delay_when_detected_minutes": float(np.mean(delays)) if delays else None,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-fraction", type=float, default=ATTACK_FRACTION,
                        help="load change as a fraction of measured consumption (default: 0.20)")
    args = parser.parse_args()
    report = run_experiment(args.attack_fraction)
    print(json.dumps({"households": report["dataset"]["household_count"], "methods": report["method_comparison"]}, indent=2))
