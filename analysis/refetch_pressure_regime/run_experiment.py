"""Resumable CPU-only runner for Experiment 5B."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from build_prefix_features import build_feature_row
from grouped_splits import (
    assert_no_group_leakage,
    cross_model_splits,
    fold_manifest,
    grouped_cv_splits,
    grouped_leave_one_suite_out_splits,
    leave_one_value_out_splits,
)
from load_immutable_inputs import (
    BLOCK_BYTES,
    CHECKPOINTS,
    EXPERIMENT5A,
    HORIZONS,
    HERE,
    RESULTS,
    ROOT,
    SUITES,
    RequestRecord,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    capacity_oracle_request_h2d,
    checkpoint_metadata,
    checkpoint_valid,
    code_fingerprint,
    curve_lookup,
    experiment5a_suite_reference,
    frozen_full_layer_request_h2d,
    input_fingerprint,
    load_plan,
    load_request_events,
    plan_hash,
    read_csv,
    request_records,
    source_relative,
    verify_immutable_inputs,
)
from regime_models import (
    PREDICTOR_FEATURES,
    REGIME_NAMES,
    calibration_deciles,
    classification_metrics,
    continuous_metrics,
    fit_predict_split,
    grouped_bootstrap_intervals,
    target_regimes,
)
from render_figures import render_confusion, render_horizon_sensitivity, render_pressure_scatter


EXPERIMENT5 = ROOT / "analysis" / "placement_headroom_consolidation"
if str(EXPERIMENT5) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT5))
from compulsory_floor import demand_only_infinite_retention  # noqa: E402
from replacement_replay import replay_belady, replay_lru  # noqa: E402


PREDICTORS = tuple(PREDICTOR_FEATURES)
IMPLEMENTATION_PATHS = (
    HERE / "load_immutable_inputs.py",
    HERE / "build_prefix_features.py",
    HERE / "grouped_splits.py",
    HERE / "regime_models.py",
    HERE / "render_figures.py",
    HERE / "run_experiment.py",
)


def implementation_hash() -> str:
    return code_fingerprint(IMPLEMENTATION_PATHS)


def fraction(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def checkpoint_path(record: RequestRecord) -> Path:
    return CHECKPOINTS / f"request_{record.suite_id}_{int(record.request_id):03d}.json"


def replay_request(record: RequestRecord, impl_hash: str) -> dict[str, Any]:
    request = load_request_events(record)
    feature_rows = [build_feature_row(request, horizon) for horizon in HORIZONS]
    lru_total = belady_total = floor_total = 0
    frozen_lookup, frozen_layers = curve_lookup(record.suite_id)
    if set(frozen_layers) != set(request.events_by_layer):
        raise ValueError(f"layer population mismatch {record.suite_id}/{record.request_id}")
    domain_rows = []
    for layer, events in request.events_by_layer.items():
        lru = replay_lru(events, record.capacity, request.block_names)
        belady = replay_belady(events, record.capacity, request.block_names)
        floor = demand_only_infinite_retention(events)
        frozen_lru = frozen_lookup[(record.request_id, layer, record.capacity)]
        if lru.h2d_blocks != frozen_lru:
            raise ValueError(
                f"frozen curve LRU mismatch {record.suite_id}/{record.request_id}/layer={layer}: "
                f"{lru.h2d_blocks}!={frozen_lru}"
            )
        lru_total += lru.h2d_blocks
        belady_total += belady.h2d_blocks
        floor_total += floor.first_touch_demand_blocks
        domain_rows.append({
            "layer_id": layer,
            "lru_h2d_blocks": lru.h2d_blocks,
            "belady_h2d_blocks": belady.h2d_blocks,
            "first_touch_h2d_blocks": floor.first_touch_demand_blocks,
        })
    full_layer = frozen_full_layer_request_h2d(record)
    capacity_oracle = capacity_oracle_request_h2d(record)
    belady_reduction = fraction(lru_total - belady_total, lru_total)
    target = {
        "suite_id": record.suite_id,
        "request_id": record.request_id,
        "pool_id": record.pool_id,
        "dataset": record.dataset,
        "workload_class": record.workload_class,
        "model": record.model,
        "context_tokens": record.context_tokens,
        "k_bound": record.k_bound,
        "fold_id": record.fold_id,
        "horizon_decode_steps": 128,
        "lru_h2d_blocks": lru_total,
        "lru_h2d_bytes": lru_total * BLOCK_BYTES,
        "belady_h2d_blocks": belady_total,
        "belady_h2d_bytes": belady_total * BLOCK_BYTES,
        "demand_only_first_touch_h2d_blocks": floor_total,
        "demand_only_first_touch_h2d_bytes": floor_total * BLOCK_BYTES,
        "capacity_oracle_h2d_blocks": capacity_oracle,
        "capacity_oracle_h2d_bytes": capacity_oracle * BLOCK_BYTES,
        "frozen_full_layer_h2d_blocks": full_layer,
        "frozen_full_layer_h2d_bytes": full_layer * BLOCK_BYTES,
        "full_belady_reduction": belady_reduction,
        "full_removable_fraction": fraction(lru_total - floor_total, lru_total),
        "full_capacity_oracle_reduction": fraction(lru_total - capacity_oracle, lru_total),
        "full_frozen_full_layer_reduction": fraction(lru_total - full_layer, lru_total),
        "regime": REGIME_NAMES[int(target_regimes([belady_reduction])[0])],
        "targets_are_offline_labels_only": True,
        "belady_uses_future_information": True,
        "capacity_oracle_uses_full_horizon_curves": True,
        "frozen_full_layer_assignment_uses_heldout_data": False,
    }
    return {
        "complete": True,
        "metadata": checkpoint_metadata("request_replay_and_prefix", record, impl_hash),
        "feature_rows": feature_rows,
        "target": target,
        "domain_rows": domain_rows,
    }


def write_feature_contract() -> None:
    text = """# Experiment 5B causal feature contract

Every prefix includes exactly the events with `decode_step < H`; the feature code stops before dereferencing the payload of the first excluded event. Ordinary event-atomic LRU is replayed independently per layer at `2*k_bound`. A demanded block born in the current event is not charged as H2D.

The primary feature is:

`prefix_refetch_pressure = (prefix_lru_h2d_blocks - prefix_first_touch_h2d_blocks) / prefix_lru_h2d_blocks`

with zero when prefix LRU H2D is zero.

Diagnostics are fixed by the sealed JSON plan: charged LRU miss fraction, first-touch fraction, unique chargeable demand over total Uniform2K capacity, mean post-event occupancy, capacity evictions per chargeable demand reference, reuse-hit fraction, consecutive-set Jaccard and p95 churn, generated-page-write fraction, model ID, context tokens, and context/k-bound.

No feature reads events at or after the prefix boundary, future demand/reuse, Belady, full-trace K-peak, miss curves, a full-horizon label, or any request/sample identifier as a predictor. Offline 128-step values are joined only after `prefix_features.csv` is complete and only as prediction labels.
"""
    atomic_write_text(RESULTS / "feature_contract.md", text)


def run_integrity(*, verify_payloads: bool = True) -> dict[str, Any]:
    audit = verify_immutable_inputs(verify_payloads=verify_payloads)
    atomic_write_csv(RESULTS / "input_integrity_audit.csv", audit["top_level"])
    payload_count = len(audit["event_payloads"])
    payload_bytes = sum(int(row["events_bytes"]) + int(row["block_map_bytes"]) for row in audit["event_payloads"])
    lines = [
        "# Experiment 5B immutable-input audit",
        "",
        f"- Status: **{audit['status']}**",
        f"- Sealed plan: `{plan_hash()}`",
        f"- Top-level artifacts: {len(audit['top_level'])}",
        f"- Selected event payloads verified through the checksum chain: {payload_count}",
        f"- Verified selected payload bytes: {payload_bytes}",
        "- GPU traces collected or regenerated: no",
        "",
    ]
    atomic_write_text(RESULTS / "input_integrity_audit.md", "\n".join(lines))
    print(f"immutable_integrity=PASS top_level={len(audit['top_level'])} payloads={payload_count}")
    return audit


def validate_reproduction(target_rows: Sequence[Mapping[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
    reference = experiment5a_suite_reference()
    checks: list[dict[str, Any]] = []
    mapping = {
        "lru_h2d_blocks": "lru_h2d_blocks",
        "belady_h2d_blocks": "belady_h2d_blocks",
        "demand_only_first_touch_h2d_blocks": "first_touch_demand_blocks",
        "frozen_full_layer_h2d_blocks": "full_layer_h2d_blocks",
    }
    for suite_id in SUITES:
        suite_rows = [row for row in target_rows if row["suite_id"] == suite_id]
        for observed_field, expected_field in mapping.items():
            observed = sum(int(row[observed_field]) for row in suite_rows)
            expected = int(reference[suite_id][expected_field])
            checks.append({
                "suite_id": suite_id,
                "metric": observed_field,
                "expected": expected,
                "observed": observed,
                "difference": observed - expected,
                "status": "PASS" if observed == expected else "FAIL",
            })
        lru = sum(int(row["lru_h2d_blocks"]) for row in suite_rows)
        belady = sum(int(row["belady_h2d_blocks"]) for row in suite_rows)
        floor = sum(int(row["demand_only_first_touch_h2d_blocks"]) for row in suite_rows)
        full = sum(int(row["frozen_full_layer_h2d_blocks"]) for row in suite_rows)
        derived = {
            "compulsory_fraction": fraction(floor, lru),
            "belady_reduction": fraction(lru - belady, lru),
            "deployable_reduction": fraction(lru - full, lru),
        }
        for metric, observed in derived.items():
            expected = float(reference[suite_id][metric])
            passed = math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-15)
            checks.append({
                "suite_id": suite_id,
                "metric": metric,
                "expected": expected,
                "observed": observed,
                "difference": observed - expected,
                "status": "PASS" if passed else "FAIL",
            })
    return not any(row["status"] == "FAIL" for row in checks), checks


def run_reproduction(*, resume: bool, integrity_already_checked: bool = False) -> None:
    if not integrity_already_checked:
        run_integrity(verify_payloads=True)
    impl_hash = implementation_hash()
    feature_rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    records = request_records()
    for index, record in enumerate(records, start=1):
        path = checkpoint_path(record)
        expected = checkpoint_metadata("request_replay_and_prefix", record, impl_hash)
        if resume and checkpoint_valid(path, expected):
            payload = json.loads(path.read_text(encoding="utf-8"))
            source = "resume"
        else:
            payload = replay_request(record, impl_hash)
            atomic_write_json(path, payload)
            source = "computed"
        feature_rows.extend(payload["feature_rows"])
        target_rows.append(payload["target"])
        print(f"request_replay={index}/{len(records)} suite={record.suite_id} request={record.request_id} source={source}", flush=True)
    feature_rows.sort(key=lambda row: (SUITES.index(str(row["suite_id"])), int(row["request_id"]), int(row["prefix_horizon"])))
    target_rows.sort(key=lambda row: (SUITES.index(str(row["suite_id"])), int(row["request_id"])))
    passed, checks = validate_reproduction(target_rows)
    status = "PASS" if passed else "INPUT_REPRODUCTION_FAILED"
    lines = ["# Experiment 5A immutable reproduction", "", f"Status: **{status}**", "", "| Suite | Metric | Expected | Observed | Status |", "|---|---|---:|---:|---|"]
    for row in checks:
        lines.append(f"| {row['suite_id']} | {row['metric']} | {row['expected']} | {row['observed']} | {row['status']} |")
    lines.extend(["", "All integer event and traffic counts are exact. Prefix predictors were not evaluated before this gate.", ""])
    atomic_write_text(RESULTS / "input_reproduction.md", "\n".join(lines))
    if not passed:
        failures = [row for row in checks if row["status"] == "FAIL"]
        atomic_write_text(RESULTS / "validation_failures.jsonl", "".join(json.dumps(row, sort_keys=True) + "\n" for row in failures))
        raise RuntimeError("INPUT_REPRODUCTION_FAILED")
    atomic_write_csv(RESULTS / "prefix_features.csv", feature_rows)
    atomic_write_csv(RESULTS / "full_horizon_targets.csv", target_rows)
    atomic_write_csv(RESULTS / "fold_manifest.csv", fold_manifest(records))
    write_feature_contract()
    atomic_write_text(RESULTS / "validation_failures.jsonl", "")
    print(f"input_reproduction=PASS requests={len(target_rows)} prefix_rows={len(feature_rows)}")


def merged_rows(horizon: int) -> list[dict[str, Any]]:
    features = [row for row in read_csv(RESULTS / "prefix_features.csv") if int(row["prefix_horizon"]) == horizon]
    targets = {(row["suite_id"], row["request_id"]): row for row in read_csv(RESULTS / "full_horizon_targets.csv")}
    rows = []
    for feature in features:
        key = (feature["suite_id"], feature["request_id"])
        target = targets[key]
        merged = dict(target)
        merged.update(feature)
        rows.append(merged)
    rows.sort(key=lambda row: (SUITES.index(str(row["suite_id"])), int(row["request_id"])))
    if len(rows) != 84:
        raise ValueError(f"merged prediction population {len(rows)} != 84")
    return rows


def prediction_row(
    row: Mapping[str, Any],
    evaluation: str,
    split: str,
    predictor: str,
    horizon: int,
    predicted: float,
    predicted_regime: int,
) -> dict[str, Any]:
    actual = float(row["full_belady_reduction"])
    actual_regime = int(target_regimes([actual])[0])
    return {
        "evaluation": evaluation,
        "split": split,
        "predictor": predictor,
        "prefix_horizon": horizon,
        "suite_id": row["suite_id"],
        "request_id": row["request_id"],
        "pool_id": row["pool_id"],
        "dataset": row["dataset"],
        "model": row["model"],
        "context_tokens": row["context_tokens"],
        "fold_id": row["fold_id"],
        "prefix_refetch_pressure": row["prefix_refetch_pressure"],
        "actual_full_belady_reduction": actual,
        "predicted_full_belady_reduction": float(predicted),
        "absolute_error_percentage_points": 100 * abs(actual - float(predicted)),
        "actual_regime": REGIME_NAMES[actual_regime],
        "predicted_regime": REGIME_NAMES[int(predicted_regime)],
        "correct_regime": actual_regime == int(predicted_regime),
    }


def grouped_evaluation() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[tuple[int, str], dict[str, Any]]]:
    continuous_rows: list[dict[str, Any]] = []
    classification_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    cache: dict[tuple[int, str], dict[str, Any]] = {}
    for horizon in HORIZONS:
        rows = merged_rows(horizon)
        y = np.asarray([float(row["full_belady_reduction"]) for row in rows], dtype=np.float64)
        for predictor in PREDICTORS:
            predicted = np.full(len(rows), np.nan, dtype=np.float64)
            regimes = np.full(len(rows), -1, dtype=np.int64)
            split_names = [""] * len(rows)
            metadata = []
            for train, test, split_name in grouped_cv_splits(rows):
                fold_predicted, fold_regimes, fold_metadata = fit_predict_split(rows, y, predictor, train, test)
                predicted[test] = fold_predicted
                regimes[test] = fold_regimes
                metadata.append({"split": split_name, **fold_metadata})
                for index in test:
                    split_names[int(index)] = split_name
            if np.isnan(predicted).any() or (regimes < 0).any():
                raise AssertionError(f"incomplete grouped predictions H={horizon}/{predictor}")
            continuous = continuous_metrics(y, predicted)
            classes = classification_metrics(target_regimes(y), regimes)
            groups = [str(row["pool_id"]) for row in rows]
            intervals = grouped_bootstrap_intervals(y, predicted, regimes, groups, f"grouped:H{horizon}:{predictor}")
            continuous_summary = {
                "record_type": "summary",
                "evaluation": "balanced_grouped_cv",
                "prefix_horizon": horizon,
                "predictor": predictor,
                "requests": len(rows),
                "source_groups": len(set(groups)),
                **continuous,
                **{f"{name}_ci_low": bounds[0] for name, bounds in intervals.items() if name in continuous},
                **{f"{name}_ci_high": bounds[1] for name, bounds in intervals.items() if name in continuous},
            }
            continuous_rows.append(continuous_summary)
            for decile in calibration_deciles(y, predicted):
                continuous_rows.append({
                    "record_type": "calibration_decile",
                    "evaluation": "balanced_grouped_cv",
                    "prefix_horizon": horizon,
                    "predictor": predictor,
                    "requests": len(rows),
                    "source_groups": len(set(groups)),
                    **decile,
                })
            classification_rows.append({
                "evaluation": "balanced_grouped_cv",
                "prefix_horizon": horizon,
                "predictor": predictor,
                "requests": len(rows),
                "source_groups": len(set(groups)),
                **classes,
                **{f"{name}_ci_low": bounds[0] for name, bounds in intervals.items() if name in classes},
                **{f"{name}_ci_high": bounds[1] for name, bounds in intervals.items() if name in classes},
            })
            for index, row in enumerate(rows):
                predictions.append(prediction_row(row, "balanced_grouped_cv", split_names[index], predictor, horizon, predicted[index], regimes[index]))
            cache[(horizon, predictor)] = {
                "rows": rows,
                "actual": y,
                "predicted": predicted,
                "regimes": regimes,
                "continuous": continuous,
                "classes": classes,
                "intervals": intervals,
                "metadata": metadata,
            }
            print(f"grouped_evaluation horizon={horizon} predictor={predictor} spearman={continuous['spearman']:.4f} macro_f1={classes['macro_f1']:.4f}")
    return continuous_rows, classification_rows, predictions, cache


def _crossfit_evaluate(
    rows: Sequence[Mapping[str, Any]],
    y: np.ndarray,
    predictor: str,
    splits: Sequence[tuple[np.ndarray, np.ndarray, str]],
    evaluation: str,
    target_indices: Sequence[int],
    *,
    bootstrap_key: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    target = np.asarray(sorted(int(index) for index in target_indices), dtype=np.int64)
    target_position = {int(index): position for position, index in enumerate(target)}
    predicted = np.full(len(target), np.nan, dtype=np.float64)
    regimes = np.full(len(target), -1, dtype=np.int64)
    split_names = [""] * len(target)
    for train, test, split_name in splits:
        fold_predicted, fold_regimes, _ = fit_predict_split(rows, y, predictor, train, test)
        for offset, global_index in enumerate(test):
            position = target_position[int(global_index)]
            predicted[position] = fold_predicted[offset]
            regimes[position] = fold_regimes[offset]
            split_names[position] = split_name
    if np.isnan(predicted).any() or (regimes < 0).any():
        raise AssertionError(f"incomplete cross-fit evaluation {evaluation}/{predictor}")
    actual = y[target]
    continuous = continuous_metrics(actual, predicted)
    classes = classification_metrics(target_regimes(actual), regimes)
    groups = [str(rows[int(index)]["pool_id"]) for index in target]
    intervals = grouped_bootstrap_intervals(actual, predicted, regimes, groups, bootstrap_key) if predictor == "pressure_primary" else {}
    summary = {
        "evaluation": evaluation,
        "predictor": predictor,
        "prefix_horizon": 32,
        "requests": len(target),
        "source_groups": len(set(groups)),
        **continuous,
        **classes,
        **{f"{name}_ci_low": bounds[0] for name, bounds in intervals.items()},
        **{f"{name}_ci_high": bounds[1] for name, bounds in intervals.items()},
    }
    prediction_rows = [
        prediction_row(rows[int(index)], evaluation, split_names[position], predictor, 32, predicted[position], regimes[position])
        for position, index in enumerate(target)
        if predictor == "pressure_primary"
    ]
    return summary, prediction_rows


def leave_out_evaluations() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = merged_rows(32)
    y = np.asarray([float(row["full_belady_reduction"]) for row in rows], dtype=np.float64)
    suite_rows: list[dict[str, Any]] = []
    workload_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for suite_id in SUITES:
        splits = grouped_leave_one_suite_out_splits(rows, suite_id)
        target = [index for index, row in enumerate(rows) if row["suite_id"] == suite_id]
        for predictor in PREDICTORS:
            summary, prediction = _crossfit_evaluate(
                rows, y, predictor, splits, f"leave_one_suite_out:{suite_id}", target,
                bootstrap_key=f"loso:{suite_id}:{predictor}",
            )
            summary["held_out_suite"] = suite_id
            suite_rows.append(summary)
            predictions.extend(prediction)
    for dataset in ("qasper", "hotpotqa", "gov_report"):
        split = leave_one_value_out_splits(rows, "dataset", (dataset,), "leave_workload")[0]
        train, test, split_name = split
        assert_no_group_leakage(rows, train, test)
        for predictor in PREDICTORS:
            summary, prediction = _crossfit_evaluate(
                rows, y, predictor, (split,), f"leave_one_workload_out:{dataset}", test,
                bootstrap_key=f"lowo:{dataset}:{predictor}",
            )
            summary["held_out_workload"] = dataset
            workload_rows.append(summary)
            predictions.extend(prediction)
    for source, target_model in (("model_a", "model_b"), ("model_b", "model_a")):
        direction = f"{source}_to_{target_model}"
        splits = [split for split in cross_model_splits(rows) if split[2].startswith(direction)]
        target = [index for index, row in enumerate(rows) if row["model"] == target_model]
        for predictor in PREDICTORS:
            summary, prediction = _crossfit_evaluate(
                rows, y, predictor, splits, f"cross_model:{direction}", target,
                bootstrap_key=f"cross:{direction}:{predictor}",
            )
            summary["train_model"] = source
            summary["test_model"] = target_model
            cross_rows.append(summary)
            predictions.extend(prediction)
    return suite_rows, workload_rows, cross_rows, predictions


def context_comparison(cache: Mapping[tuple[int, str], Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float | str]]:
    context_predictors = ("context_only", "model_context", "context_over_k")
    best_mae_predictor = min(context_predictors, key=lambda name: float(cache[(32, name)]["continuous"]["mae_percentage_points"]))
    best_f1_predictor = max(context_predictors, key=lambda name: float(cache[(32, name)]["classes"]["macro_f1"]))
    best_mae = float(cache[(32, best_mae_predictor)]["continuous"]["mae_percentage_points"])
    best_f1 = float(cache[(32, best_f1_predictor)]["classes"]["macro_f1"])
    pressure_mae = float(cache[(32, "pressure_primary")]["continuous"]["mae_percentage_points"])
    pressure_f1 = float(cache[(32, "pressure_primary")]["classes"]["macro_f1"])
    rows = []
    for predictor in PREDICTORS:
        item = cache[(32, predictor)]
        rows.append({
            "prefix_horizon": 32,
            "predictor": predictor,
            **item["continuous"],
            **item["classes"],
            "mae_relative_improvement_over_strongest_context_baseline": fraction(best_mae - float(item["continuous"]["mae_percentage_points"]), best_mae),
            "macro_f1_absolute_improvement_over_strongest_context_baseline": float(item["classes"]["macro_f1"]) - best_f1,
            "strongest_context_mae_predictor": best_mae_predictor,
            "strongest_context_f1_predictor": best_f1_predictor,
        })
    comparison = {
        "strongest_context_mae_predictor": best_mae_predictor,
        "strongest_context_f1_predictor": best_f1_predictor,
        "best_context_mae": best_mae,
        "best_context_macro_f1": best_f1,
        "pressure_mae": pressure_mae,
        "pressure_macro_f1": pressure_f1,
        "pressure_mae_relative_improvement": fraction(best_mae - pressure_mae, best_mae),
        "pressure_macro_f1_absolute_improvement": pressure_f1 - best_f1,
    }
    return rows, comparison


def statistical_summary(cache: Mapping[tuple[int, str], Mapping[str, Any]]) -> list[dict[str, Any]]:
    item = cache[(32, "pressure_primary")]
    rows = item["rows"]
    actual = np.asarray(item["actual"], dtype=np.float64)
    predicted = np.asarray(item["predicted"], dtype=np.float64)
    regimes = np.asarray(item["regimes"], dtype=np.int64)
    scopes: list[tuple[str, str, list[int]]] = [("overall", "all", list(range(len(rows))))]
    for field, values in (
        ("suite_id", SUITES),
        ("dataset", ("qasper", "hotpotqa", "gov_report")),
        ("model", ("model_a", "model_b")),
    ):
        for value in values:
            scopes.append((field, value, [index for index, row in enumerate(rows) if row[field] == value]))
    output = []
    for scope, value, indices in scopes:
        y = actual[indices]
        p = predicted[indices]
        r = regimes[indices]
        continuous = continuous_metrics(y, p)
        classes = classification_metrics(target_regimes(y), r)
        groups = [str(rows[index]["pool_id"]) for index in indices]
        intervals = grouped_bootstrap_intervals(y, p, r, groups, f"summary:{scope}:{value}")
        for metric, estimate in {**continuous, **classes}.items():
            if metric not in intervals:
                continue
            output.append({
                "scope": scope,
                "scope_value": value,
                "predictor": "pressure_primary",
                "prefix_horizon": 32,
                "metric": metric,
                "estimate": estimate,
                "bootstrap_ci_low": intervals[metric][0],
                "bootstrap_ci_high": intervals[metric][1],
                "requests": len(indices),
                "source_groups": len(set(groups)),
                "bootstrap_resamples": 10000,
                "bootstrap_seed_base": 55002,
                "statistical_unit": "pool_id_group",
            })
    return output


def regime_class_counts() -> list[dict[str, Any]]:
    targets = read_csv(RESULTS / "full_horizon_targets.csv")
    output = []
    dimensions = [
        ("overall", lambda row: "all"),
        ("suite", lambda row: row["suite_id"]),
        ("model", lambda row: row["model"]),
        ("context", lambda row: row["context_tokens"]),
        ("workload", lambda row: row["dataset"]),
    ]
    for dimension, key_fn in dimensions:
        grouped: dict[str, Counter[str]] = defaultdict(Counter)
        for row in targets:
            grouped[str(key_fn(row))][row["regime"]] += 1
        for key, counts in sorted(grouped.items()):
            output.append({
                "dimension": dimension,
                "value": key,
                "LOW": counts["LOW"],
                "MEDIUM": counts["MEDIUM"],
                "HIGH": counts["HIGH"],
                "requests": sum(counts.values()),
            })
    return output


def architecture_rule(cache: Mapping[tuple[int, str], Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = merged_rows(32)
    y = np.asarray([float(row["full_belady_reduction"]) for row in rows], dtype=np.float64)
    development = np.asarray([index for index, row in enumerate(rows) if int(row["fold_id"]) in {0, 1, 2, 3}], dtype=np.int64)
    heldout = np.asarray([index for index, row in enumerate(rows) if int(row["fold_id"]) == 4], dtype=np.int64)
    assert_no_group_leakage(rows, development, heldout)

    validation: dict[str, dict[str, float]] = {}
    for predictor in ("pressure_primary", "pressure_plus_unique"):
        predicted = np.full(len(development), np.nan)
        regimes = np.full(len(development), -1, dtype=np.int64)
        position = {int(index): offset for offset, index in enumerate(development)}
        for fold in range(4):
            validation_indices = np.asarray([index for index in development if int(rows[int(index)]["fold_id"]) == fold], dtype=np.int64)
            training_indices = np.asarray([index for index in development if int(rows[int(index)]["fold_id"]) != fold], dtype=np.int64)
            fold_predicted, fold_regimes, _ = fit_predict_split(rows, y, predictor, training_indices, validation_indices)
            for offset, global_index in enumerate(validation_indices):
                predicted[position[int(global_index)]] = fold_predicted[offset]
                regimes[position[int(global_index)]] = fold_regimes[offset]
        validation[predictor] = {
            **continuous_metrics(y[development], predicted),
            **classification_metrics(target_regimes(y[development]), regimes),
        }
    pressure = validation["pressure_primary"]
    two = validation["pressure_plus_unique"]
    mae_improvement = fraction(float(pressure["mae_percentage_points"]) - float(two["mae_percentage_points"]), float(pressure["mae_percentage_points"]))
    f1_improvement = float(two["macro_f1"]) - float(pressure["macro_f1"])
    selected = "pressure_plus_unique" if mae_improvement >= 0.10 or f1_improvement >= 0.05 else "pressure_primary"
    predicted, regimes, metadata = fit_predict_split(rows, y, selected, development, heldout)
    heldout_continuous = continuous_metrics(y[heldout], predicted)
    heldout_classes = classification_metrics(target_regimes(y[heldout]), regimes)
    decision_rows = []
    for offset, index in enumerate(heldout):
        row = rows[int(index)]
        state_bytes = 16 + math.ceil(int(row["prefix_observed_block_universe"]) / 8)
        decision = prediction_row(row, "architecture_rule_heldout", "fold_4", selected, 32, predicted[offset], regimes[offset])
        decision["per_request_state_bytes"] = state_bytes
        decision_rows.append(decision)
    result = {
        "selected_predictor": selected,
        "development_folds": [0, 1, 2, 3],
        "heldout_fold": 4,
        "development_pressure_metrics": pressure,
        "development_two_feature_metrics": two,
        "two_feature_mae_relative_improvement": mae_improvement,
        "two_feature_macro_f1_improvement": f1_improvement,
        "material_benefit_gate": mae_improvement >= 0.10 or f1_improvement >= 0.05,
        "metadata": metadata,
        "heldout_continuous": heldout_continuous,
        "heldout_classes": heldout_classes,
        "runtime_counters": ["prefix_lru_h2d_blocks:uint64", "prefix_first_touch_h2d_blocks:uint64"],
        "additional_state": "one dynamically grown first-touch bitmap bit per observed request block; ordinary LRU state excluded",
        "decisions": len(decision_rows),
    }
    if selected == "pressure_primary":
        thresholds = metadata["classification"]
        rule_lines = [
            f"if prefix_refetch_pressure_32 < {thresholds['low_threshold']:.17g}: LOW / use ordinary LRU",
            f"elif prefix_refetch_pressure_32 < {thresholds['high_threshold']:.17g}: MEDIUM / placement headroom is moderate",
            "else: HIGH / request is placement-sensitive",
        ]
    else:
        coefficients = metadata["coefficients"]
        means = metadata["mean"]
        scales = metadata["scale"]
        raw = [float(coefficients[index + 1]) / float(scales[index]) for index in range(2)]
        intercept = float(coefficients[0]) - sum(raw[index] * float(means[index]) for index in range(2))
        result["raw_linear_rule"] = {
            "intercept": intercept,
            "pressure_coefficient": raw[0],
            "unique_over_capacity_coefficient": raw[1],
            "low_boundary": 0.02,
            "high_boundary": 0.08,
        }
        rule_lines = [
            f"score = {intercept:.17g} + {raw[0]:.17g}*prefix_refetch_pressure_32 + {raw[1]:.17g}*prefix_unique_demand_over_capacity_32",
            "if score < 0.02: LOW / use ordinary LRU",
            "elif score < 0.08: MEDIUM / placement headroom is moderate",
            "else: HIGH / request is placement-sensitive",
        ]
    lines = [
        "# Frozen human-readable architecture rule",
        "",
        f"Selected training-only form: **{selected}**",
        "",
        "```text",
        *rule_lines,
        "```",
        "",
        "Selection used only folds 0–3. Fold 4 was evaluated once after the form and parameters were frozen.",
        "",
        f"Training-validation two-feature material-benefit gate: **{result['material_benefit_gate']}** (MAE relative improvement {100*mae_improvement:.3f}%; macro-F1 improvement {f1_improvement:.4f}).",
        f"Held-out fold-4 MAE: {heldout_continuous['mae_percentage_points']:.4f} percentage points; macro F1: {heldout_classes['macro_f1']:.4f}.",
        "",
        "Runtime counters: two uint64 traffic counters (16 bytes). Exact first-touch accounting additionally requires a dynamically grown one-bit-per-observed-block bitmap. Reported per-request bytes are `16 + ceil(prefix_observed_block_universe/8)`; existing ordinary-LRU state is excluded.",
        "",
        f"Decisions on held-out requests: {len(decision_rows)}.",
        "",
        "This is a characterization rule only. No replacement or prefetch policy is implemented.",
        "",
    ]
    atomic_write_text(RESULTS / "decision_rule.md", "\n".join(lines))
    atomic_write_json(RESULTS / "decision_rule.json", result)
    return result, decision_rows


def apply_verdict(
    cache: Mapping[tuple[int, str], Mapping[str, Any]],
    suite_rows: Sequence[Mapping[str, Any]],
    cross_rows: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, float | str],
    statistical_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    primary = cache[(32, "pressure_primary")]
    continuous = primary["continuous"]
    classes = primary["classes"]
    within_model = {
        model: float(next(row["estimate"] for row in statistical_rows if row["scope"] == "model" and row["scope_value"] == model and row["metric"] == "spearman"))
        for model in ("model_a", "model_b")
    }
    pressure_loso = [row for row in suite_rows if row["predictor"] == "pressure_primary"]
    loso_passing = sum(float(row["macro_f1"]) >= 0.70 for row in pressure_loso)
    pressure_cross = [row for row in cross_rows if row["predictor"] == "pressure_primary"]
    no_future = all(row["uses_future_information"] == "False" for row in read_csv(RESULTS / "prefix_features.csv"))
    gates = {
        "overall_spearman_ge_0_75": float(continuous["spearman"]) >= 0.75,
        "each_model_spearman_ge_0_60": all(value >= 0.60 for value in within_model.values()),
        "grouped_mae_le_2_5pp": float(continuous["mae_percentage_points"]) <= 2.5,
        "macro_f1_ge_0_80": float(classes["macro_f1"]) >= 0.80,
        "high_recall_ge_0_85": float(classes["high_recall"]) >= 0.85,
        "false_high_on_low_le_0_10": float(classes["false_high_rate_on_low"]) <= 0.10,
        "loso_four_of_five_macro_f1_ge_0_70": loso_passing >= 4,
        "beats_context_by_20pct_mae_or_0_10_f1": float(comparison["pressure_mae_relative_improvement"]) >= 0.20 or float(comparison["pressure_macro_f1_absolute_improvement"]) >= 0.10,
        "no_future_information": no_future,
    }
    cross_weak = any(float(row["spearman"]) < 0.50 or float(row["macro_f1"]) < 0.65 for row in pressure_cross)
    narrow_range = (0.50 <= float(continuous["spearman"]) < 0.75) or (0.65 <= float(classes["macro_f1"]) < 0.80)
    adds_some_value = float(comparison["pressure_mae_relative_improvement"]) >= 0.05 or float(comparison["pressure_macro_f1_absolute_improvement"]) >= 0.03
    if all(gates.values()):
        verdict = "GO_CAL_PRESSURE_REGIME_CHARACTERIZATION"
    elif all(value >= 0.60 for value in within_model.values()) and cross_weak:
        verdict = "INCONCLUSIVE_NEED_CROSS_FAMILY"
    elif narrow_range and adds_some_value:
        verdict = "GO_CAL_NARROW_DESCRIPTIVE_CHARACTERIZATION"
    else:
        verdict = "NO_GO_CAL_CHARACTERIZATION"
    plan = load_plan()
    result = {
        "research_verdict": verdict,
        "recommendation": plan["recommendation_mapping"][verdict],
        "experiment_plan_sha256": plan_hash(),
        "input_reproduction": "PASS",
        "primary_horizon": 32,
        "primary_predictor": "pressure_primary",
        "continuous": continuous,
        "classification": classes,
        "within_model_spearman": within_model,
        "leave_one_suite_passing_count": loso_passing,
        "context_baseline_comparison": dict(comparison),
        "cross_model_weak": cross_weak,
        "go_gates": gates,
        "narrow_range": narrow_range,
        "adds_some_value_over_context": adds_some_value,
        "no_future_information": no_future,
    }
    lines = [
        "# Experiment 5B go/no-go decision",
        "",
        f"Research verdict: **{verdict}**",
        "",
        f"Recommendation: **{result['recommendation']}**",
        "",
        f"H=32 pressure Spearman: {float(continuous['spearman']):.4f}; MAE: {float(continuous['mae_percentage_points']):.4f} percentage points.",
        f"Macro F1: {float(classes['macro_f1']):.4f}; balanced accuracy: {float(classes['balanced_accuracy']):.4f}; HIGH recall: {float(classes['high_recall']):.4f}; false-HIGH-on-LOW: {float(classes['false_high_rate_on_low']):.4f}.",
        f"Within-model Spearman: Model A {within_model['model_a']:.4f}, Model B {within_model['model_b']:.4f}.",
        f"Leave-one-suite-out macro-F1 gate passed in {loso_passing}/5 suites.",
        f"Pressure versus strongest context baseline: MAE relative improvement {100*float(comparison['pressure_mae_relative_improvement']):.3f}%; macro-F1 difference {float(comparison['pressure_macro_f1_absolute_improvement']):.4f}.",
        "",
        "## Frozen GO gates",
        "",
    ]
    lines.extend(f"- {name}: **{'PASS' if passed else 'FAIL'}**" for name, passed in gates.items())
    lines.extend(["", "No future information entered a prefix feature. No replacement policy was implemented.", ""])
    atomic_write_text(RESULTS / "go_no_go_decision.md", "\n".join(lines))
    atomic_write_json(RESULTS / "decision.json", result)
    if verdict in {"GO_CAL_PRESSURE_REGIME_CHARACTERIZATION", "GO_CAL_NARROW_DESCRIPTIVE_CHARACTERIZATION"}:
        positioning = """# Conditional CAL paper positioning

Narrow claim: **Placement headroom is a pressure-dependent regime, not a universal property.**

The paper may characterize the reproduced compulsory–Belady–deployable ladder, the causal prefix-pressure association, and the frozen grouped decision rule. It must not claim universal placement ineffectiveness, static-profile effectiveness, serving-performance improvement, official Quest-kernel results, or priority/first characterization. No paper draft has been started.
"""
        evidence = """# Four-page CAL evidence plan

1. Figure 1: A1/A2/A3/B1/B2 compulsory–Belady–deployable ladder.
2. Figure 2: H=32 causal prefix refetch pressure versus full-horizon Belady headroom.
3. Table 1: grouped regime accuracy, leave-out robustness, and frozen architecture rule.

The complete paper, including references, must fit four pages. This file is an evidence plan, not a draft.
"""
        atomic_write_text(RESULTS / "paper_positioning.md", positioning)
        atomic_write_text(RESULTS / "cal_evidence_plan.md", evidence)
    return result


def run_analysis() -> None:
    verify_immutable_inputs(verify_payloads=False)
    passed, _ = validate_reproduction(read_csv(RESULTS / "full_horizon_targets.csv"))
    if not passed:
        raise RuntimeError("INPUT_REPRODUCTION_FAILED")
    continuous, classification, predictions, cache = grouped_evaluation()
    suite_rows, workload_rows, cross_rows, leave_predictions = leave_out_evaluations()
    predictions.extend(leave_predictions)
    context_rows, comparison = context_comparison(cache)
    stats = statistical_summary(cache)
    rule, rule_predictions = architecture_rule(cache)
    predictions.extend(rule_predictions)
    counts = regime_class_counts()

    atomic_write_csv(RESULTS / "continuous_prediction.csv", continuous)
    atomic_write_csv(RESULTS / "regime_classification.csv", classification)
    atomic_write_csv(RESULTS / "leave_one_suite_out.csv", suite_rows)
    atomic_write_csv(RESULTS / "leave_one_workload_out.csv", workload_rows)
    atomic_write_csv(RESULTS / "cross_model_results.csv", cross_rows)
    atomic_write_csv(RESULTS / "context_baseline_comparison.csv", context_rows)
    atomic_write_csv(RESULTS / "per_request_predictions.csv", predictions)
    atomic_write_csv(RESULTS / "statistical_summary.csv", stats)
    atomic_write_csv(RESULTS / "regime_class_counts.csv", counts)

    verdict = apply_verdict(cache, suite_rows, cross_rows, comparison, stats)
    scatter_rows = cache[(32, "pressure_primary")]["rows"]
    render_pressure_scatter(scatter_rows)
    summaries = [row for row in continuous if row["record_type"] == "summary"]
    render_horizon_sensitivity(summaries)
    confusion = next(row for row in classification if int(row["prefix_horizon"]) == 32 and row["predictor"] == "pressure_primary")
    render_confusion(confusion)
    atomic_write_text(RESULTS / "validation_failures.jsonl", "")
    print(
        f"research_verdict={verdict['research_verdict']} recommendation={verdict['recommendation']} "
        f"rule={rule['selected_predictor']}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("integrity", "reproduce", "analyze", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    load_plan()
    try:
        if args.stage == "integrity":
            run_integrity(verify_payloads=True)
        elif args.stage == "reproduce":
            run_reproduction(resume=args.resume)
        elif args.stage == "analyze":
            run_analysis()
        else:
            run_integrity(verify_payloads=True)
            run_reproduction(resume=args.resume, integrity_already_checked=True)
            run_analysis()
    except Exception as error:
        failure = {
            "error_type": type(error).__name__,
            "message": str(error),
            "experiment_plan_sha256": plan_hash(),
        }
        atomic_write_text(RESULTS / "validation_failures.jsonl", json.dumps(failure, sort_keys=True) + "\n")
        print(f"experiment5b_failure={type(error).__name__}:{error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
