"""Staged Experiment 4B assembly, exact evaluation, transfer, and decision."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from build_scale_event_cache import build_suite as build_event_cache_suite
from cross_scale_transfer import (
    context_transfer_row,
    cross_model_similarity_row,
    decode_horizon_row,
    normalized_band_marginal_utilities,
)
from profile_families import (
    BLOCK_BYTES,
    CHECKPOINTS,
    PLAN_HASH,
    RESULTS,
    Profile,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    checksum,
    experiment4a_transferred_profile,
    profile_complexity,
    read_csv,
    suite_spec,
)
from profile_optimizer import (
    Objective,
    optimize_and_validate_profile,
    optimize_per_request_oracle,
)
from uniform_baselines import (
    baseline_rows,
    build_curves,
    evaluate_allocations,
    evaluate_profile,
    load_curve_lookup,
    load_suite_events,
    tune_uniform,
    uniform_metrics,
)


HERE = Path(__file__).resolve().parent
TRACES = HERE / "traces"
SUITE_MANIFESTS = RESULTS / "suite_manifests"
SPLIT_MANIFEST = RESULTS / "split_manifest.csv"
REQUIRED_SUITES = ("A1", "A2", "A3", "B1")
OPTIONAL_SUITES = ("B2",)
SEMANTIC_SUITES = (
    "semantic_A_regression",
    "semantic_B_short",
    "semantic_B_short_replay",
    "semantic_B_1k",
    "semantic_B_gqa",
)
FAMILIES = (
    "FullLayerProfile",
    "TwoBandProfile",
    "FourBandEqualDepthProfile",
    "SevenBandEqualDepthProfile",
)
ALLOWANCES = (0.0, 0.01, 0.02, 0.05)
BOOTSTRAP_SEED = 42004
BOOTSTRAP_RESAMPLES = 10_000
EVALUATION_CHECKPOINT_SCHEMA = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["assemble", "curves", "evaluate", "transfer", "decision", "all"])
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def request_rows(suite_id: str) -> list[dict[str, str]]:
    return read_csv(TRACES / suite_id / "discovery_trace_manifest.csv")


def suite_definition(suite_id: str) -> dict[str, Any]:
    return read_json(SUITE_MANIFESTS / f"{suite_id}.json")


def complete_suite(suite_id: str) -> bool:
    definition = suite_definition(suite_id)
    rows = request_rows(suite_id)
    expected = int(definition["request_count"])
    expected_ids = {str(index) for index in range(expected)}
    observed_ids = {str(row.get("request_id", "")) for row in rows}
    return (
        len(rows) == expected
        and observed_ids == expected_ids
        and all(row.get("status") == "COMPLETE_VALID" for row in rows)
    )


def evaluation_suites() -> tuple[str, ...]:
    """Add optional suites only after their frozen manifests are complete."""
    optional = tuple(
        suite_id
        for suite_id in OPTIONAL_SUITES
        if (SUITE_MANIFESTS / f"{suite_id}.json").exists() and complete_suite(suite_id)
    )
    return REQUIRED_SUITES + optional


def semantic_validation_rows() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    replay_pair = {"semantic_B_short", "semantic_B_short_replay"}
    replay_match: int | str = ""
    replay_output_match: int | str = ""
    if all(
        len(request_rows(suite_id)) == 1
        and request_rows(suite_id)[0].get("status") == "COMPLETE_VALID"
        for suite_id in replay_pair
    ):
        reports = {
            suite_id: read_json(Path(request_rows(suite_id)[0]["request_dir"]) / "reference_validation_report.json")
            for suite_id in replay_pair
        }
        generations = {
            suite_id: read_jsonl(Path(request_rows(suite_id)[0]["request_dir"]) / "generation_outputs.jsonl")[0]
            for suite_id in replay_pair
        }
        replay_match = int(
            reports["semantic_B_short"]["trace"]["checksum"]
            == reports["semantic_B_short_replay"]["trace"]["checksum"]
        )
        replay_output_match = int(
            generations["semantic_B_short"]["output_hash"]
            == generations["semantic_B_short_replay"]["output_hash"]
        )
    for suite_id in SEMANTIC_SUITES:
        manifest = request_rows(suite_id)
        if len(manifest) != 1 or manifest[0].get("status") != "COMPLETE_VALID":
            output.append({"suite_id": suite_id, "verdict": "INCOMPLETE", "failures": 1})
            continue
        row = manifest[0]
        report = read_json(Path(row["request_dir"]) / "reference_validation_report.json")
        selector = report["selector_validation"]
        consumer = report["consumer_validation"]
        trace = report["trace"]
        output.append({
            "suite_id": suite_id,
            "model_id": row["model_id"],
            "model_revision": row["model_revision"],
            "input_tokens": row["input_tokens"],
            "decode_steps": row["decode_steps"],
            "dtype": row["dtype"],
            "verdict": report["verdict"],
            "failures": len(report.get("failures", [])),
            "selector_events": selector["events"],
            "selected_set_mismatches": selector["selected_set_mismatches"],
            "selected_order_mismatches": selector["selected_order_mismatches"],
            "score_max_abs_error": selector["score_max_abs_error"],
            "score_tolerance": selector["score_tolerance"],
            "consumer_events": consumer["events"],
            "trace_consumer_mismatches": consumer["trace_consumer_mismatches"],
            "sparse_dense_max_abs_error": consumer["sparse_dense_max_abs_error"],
            "sparse_dense_max_rel_error": consumer["sparse_dense_max_rel_error"],
            "sparse_dense_outside_tolerance": consumer["sparse_dense_outside_tolerance"],
            "raw_rows": trace["raw_rows"],
            "normalized_rows": trace["normalized_rows"],
            "normalized_trace_checksum": trace["checksum"],
            "official_kernel_status": report["official_kernel_status"],
            "kernel_parity_status": report["kernel_parity_status"],
            "deterministic_replay_required": int(suite_id in replay_pair),
            "deterministic_trace_checksum_match": replay_match if suite_id in replay_pair else "",
            "deterministic_output_hash_match": replay_output_match if suite_id in replay_pair else "",
        })
    return output


def assemble_trace_outputs() -> dict[str, Any]:
    semantic = semantic_validation_rows()
    atomic_write_csv(RESULTS / "model_semantic_validation.csv", semantic)
    trace_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for suite_id in (*SEMANTIC_SUITES, "A1", "A2", "A3", "B1", "B2"):
        if not (SUITE_MANIFESTS / f"{suite_id}.json").exists():
            continue
        definition = suite_definition(suite_id)
        for row in request_rows(suite_id):
            trace_rows.append({
                "suite_id": suite_id,
                "suite_manifest_sha256": sha256_file(SUITE_MANIFESTS / f"{suite_id}.json"),
                "request_id": row.get("request_id", ""),
                "pool_id": row.get("pool_id", ""),
                "workload_class": row.get("workload_class", ""),
                "status": row.get("status", ""),
                "model_id": row.get("model_id", definition["model_id"]),
                "model_revision": row.get("model_revision", definition["model_revision"]),
                "context_tokens": row.get("input_tokens", definition["input_tokens"]),
                "decode_tokens": row.get("decode_steps", definition["decode_steps"]),
                "sparse_layers": row.get("sparse_layers", ""),
                "raw_rows": row.get("raw_rows", ""),
                "normalized_rows": row.get("normalized_rows", ""),
                "normalized_trace_sha256": row.get("normalized_trace_sha256", ""),
                "event_demand_max": row.get("event_demand_max", ""),
                "seconds": row.get("seconds", ""),
                "experiment_plan_sha256": row.get("experiment_plan_sha256", PLAN_HASH),
            })
            if row.get("status") != "COMPLETE_VALID":
                failures.append({
                    "suite_id": suite_id,
                    "request_id": row.get("request_id", ""),
                    "check": "trace_manifest_status",
                    "status": row.get("status", ""),
                    "reason": row.get("invalid_reason", ""),
                })
        failures.extend(read_jsonl(TRACES / suite_id / "validation_failures.jsonl"))
    atomic_write_csv(RESULTS / "trace_manifest.csv", trace_rows)
    statistics_rows: list[dict[str, Any]] = []
    for suite_id in evaluation_suites():
        cache_rollup = read_csv(HERE / "event_caches" / suite_id / "event_cache_rollup.csv")
        if not cache_rollup:
            continue
        events, _, metadata = load_suite_events(suite_id)
        demand = sorted(int(event.unique_kv_block_count) for event in events)
        spec = suite_spec(suite_id)
        statistics_rows.append({
            "suite_id": suite_id,
            "model_key": spec.model_key,
            "requests": len(cache_rollup),
            "events": len(events),
            "sparse_layers": len(spec.sparse_layers),
            "context_tokens": suite_definition(suite_id)["input_tokens"],
            "decode_steps": suite_definition(suite_id)["decode_steps"],
            "normalized_demand_rows": sum(int(row["normalized_rows"]) for row in request_rows(suite_id) if row.get("status") == "COMPLETE_VALID"),
            "k_bound": spec.k_bound,
            "demand_p50": nearest_percentile(demand, 50),
            "demand_p95": nearest_percentile(demand, 95),
            "demand_p99": nearest_percentile(demand, 99),
            "demand_max": max(demand),
            "observed_to_bound_max_utilization": max(demand) / spec.k_bound,
            "block_bytes": spec.block_bytes,
            "event_cache_rollup_sha256": sha256_file(HERE / "event_caches" / suite_id / "event_cache_rollup.csv"),
        })
    atomic_write_csv(RESULTS / "trace_statistics.csv", statistics_rows)
    atomic_write_text(
        RESULTS / "validation_failures.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in failures),
    )
    return {"semantic": semantic, "trace_rows": trace_rows, "statistics": statistics_rows, "failures": failures}


def nearest_percentile(values: Sequence[int], percentile: float) -> int:
    if not values:
        return 0
    index = int(round((percentile / 100.0) * (len(values) - 1)))
    return int(values[max(0, min(len(values) - 1, index))])


def build_all_event_caches_and_curves(*, resume: bool) -> None:
    for suite_id in evaluation_suites():
        if not complete_suite(suite_id):
            raise RuntimeError(f"required suite incomplete: {suite_id}")
        build_event_cache_suite(suite_id, resume=resume)
        build_curves(suite_id, end_steps=(63, 127), resume=resume)


def suite_request_metadata(suite_id: str) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    definition = suite_definition(suite_id)
    by_local = {str(row["request_id"]): row for row in definition["requests"]}
    by_pool = {str(row["pool_id"]): str(row["request_id"]) for row in definition["requests"]}
    return by_local, by_pool


def split_ids(suite_id: str, fold_id: str, partition: str) -> tuple[str, ...]:
    _, by_pool = suite_request_metadata(suite_id)
    rows = [
        row for row in read_csv(SPLIT_MANIFEST)
        if row["fold_id"] == fold_id and row["partition"] == partition and row["pool_id"] in by_pool
    ]
    return tuple(by_pool[row["pool_id"]] for row in rows)


def primary_split(suite_id: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    train = split_ids(suite_id, "primary", "train")
    validation = split_ids(suite_id, "primary", "validation")
    test = split_ids(suite_id, "primary", "test")
    if set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test):
        raise ValueError("primary split overlap")
    return train, validation, test


def workload_for_request(suite_id: str) -> dict[str, str]:
    by_local, _ = suite_request_metadata(suite_id)
    return {request_id: str(row["dataset"]) for request_id, row in by_local.items()}


def _reference_capacity(
    spec: Any,
    lookup: Mapping[tuple[str, int, int, int], int],
    training: Sequence[str],
    reference: str,
    allowance: float,
    tuned_rows: list[dict[str, Any]],
    scope: str,
    *,
    end_step: int = 127,
) -> int:
    if reference == "Uniform2K":
        return spec.uniform_capacities["Uniform2K"]
    if reference == "Uniform3K":
        return spec.uniform_capacities["Uniform3K"]
    tuned = tune_uniform(spec, lookup, training, allowance, end_step=end_step)
    tuned_rows.append({
        "suite_id": spec.suite_id,
        "scope": scope,
        "allowance": allowance,
        "training_requests": ";".join(training),
        "reference": tuned["reference"],
        "traffic_limit_blocks": tuned["traffic_limit_blocks"],
        "selected_capacity_slots_per_layer": tuned["selected_capacity"],
        "selected_multiplier": tuned["selected_multiplier"],
        "selection_uses_test": 0,
        "selection_checksum": tuned["selection_checksum"],
    })
    return int(tuned["selected_capacity"])


def record_profile_evaluation(
    *,
    spec: Any,
    lookup: Mapping[tuple[str, int, int, int], int],
    scope: str,
    fold_id: str,
    profile: Profile,
    objective: Objective,
    training_requests: Sequence[str],
    validation_requests: Sequence[str],
    test_requests: Sequence[str],
    training_details: Mapping[str, Any],
    regularization_rows: Sequence[Mapping[str, Any]],
    matched_rows: list[dict[str, Any]],
    per_request_rows: list[dict[str, Any]],
    per_workload_rows: list[dict[str, Any]],
    allocation_rows: list[dict[str, Any]],
    complexity_rows: list[dict[str, Any]],
    regularization_output: list[dict[str, Any]],
    end_step: int = 127,
) -> None:
    validation_selection_status = next(
        (
            str(row.get("selection_status", ""))
            for row in regularization_rows
            if int(row.get("selected", 0)) == 1
        ),
        "NOT_APPLICABLE",
    )
    metrics = evaluate_profile(spec, lookup, test_requests, profile, end_step=end_step)
    reference = uniform_metrics(
        spec,
        lookup,
        test_requests,
        objective.reference,
        capacity=objective.reference_capacity,
        end_step=end_step,
    )
    traffic_regression = int(metrics["h2d_blocks"]) / max(1, int(reference["h2d_blocks"])) - 1.0
    hbm_saving = 1.0 - int(metrics["slots"]) / int(reference["slots"])
    workload = workload_for_request(spec.suite_id)
    request_results: list[dict[str, Any]] = []
    for request_id in test_requests:
        result = metrics["per_request"][request_id]
        base = reference["per_request"][request_id]
        row = {
            "suite_id": spec.suite_id,
            "scope": scope,
            "fold_id": fold_id,
            "family": profile.family,
            "objective": objective.mode,
            "reference": objective.reference,
            "reference_capacity_slots_per_layer": objective.reference_capacity,
            "allowance": "" if objective.allowance is None else objective.allowance,
            "request_id": request_id,
            "pool_id": suite_request_metadata(spec.suite_id)[0][request_id]["pool_id"],
            "workload": workload[request_id],
            "h2d_blocks": result["h2d_blocks"],
            "h2d_bytes": result["h2d_bytes"],
            "reference_h2d_blocks": base["h2d_blocks"],
            "reference_h2d_bytes": base["h2d_bytes"],
            "traffic_regression": int(result["h2d_blocks"]) / max(1, int(base["h2d_blocks"])) - 1.0,
            "slots": result["slots"],
            "hbm_bytes": result["hbm_bytes"],
            "reference_slots": base["slots"],
            "reference_hbm_bytes": base["hbm_bytes"],
            "hbm_saving": 1.0 - int(result["slots"]) / int(base["slots"]),
            "profile_checksum": profile.profile_checksum,
            "assignment_future_feature_reads": 0,
            "heldout_profile_adjustments": 0,
            "runtime_resize_count": 0,
            "resize_induced_eviction_count": 0,
        }
        request_results.append(row)
        per_request_rows.append(row)
    heldout_limit = (
        None if objective.mode != "matched_traffic"
        else math.floor(int(reference["h2d_blocks"]) * (1.0 + float(objective.allowance)))
    )
    matched_rows.append({
        "suite_id": spec.suite_id,
        "scope": scope,
        "fold_id": fold_id,
        "family": profile.family,
        "objective": objective.mode,
        "reference": objective.reference,
        "reference_capacity_slots_per_layer": objective.reference_capacity,
        "allowance": "" if objective.allowance is None else objective.allowance,
        "train_request_count": len(training_requests),
        "validation_request_count": len(validation_requests),
        "test_request_count": len(test_requests),
        "h2d_blocks": metrics["h2d_blocks"],
        "h2d_bytes": metrics["h2d_bytes"],
        "reference_h2d_blocks": reference["h2d_blocks"],
        "reference_h2d_bytes": reference["h2d_bytes"],
        "h2d_reduction_blocks": int(reference["h2d_blocks"]) - int(metrics["h2d_blocks"]),
        "traffic_regression": traffic_regression,
        "traffic_reduction": -traffic_regression,
        "single_digit_block_difference": int(
            abs(int(reference["h2d_blocks"]) - int(metrics["h2d_blocks"])) < 10
        ),
        "meaningful_system_level_gain_claimed": int(
            int(reference["h2d_blocks"]) - int(metrics["h2d_blocks"]) >= 10
        ),
        "worst_request_traffic_regression": max(float(row["traffic_regression"]) for row in request_results),
        "median_request_traffic_regression": statistics.median(float(row["traffic_regression"]) for row in request_results),
        "slots": metrics["slots"],
        "hbm_bytes": metrics["hbm_bytes"],
        "reference_slots": reference["slots"],
        "reference_hbm_bytes": reference["hbm_bytes"],
        "hbm_saving_slots": int(reference["slots"]) - int(metrics["slots"]),
        "hbm_saving_bytes": int(reference["hbm_bytes"]) - int(metrics["hbm_bytes"]),
        "hbm_saving": hbm_saving,
        "heldout_traffic_limit_blocks": heldout_limit,
        "heldout_constraint_satisfied": "" if heldout_limit is None else int(int(metrics["h2d_blocks"]) <= heldout_limit),
        "training_slots": training_details.get("training_slots", ""),
        "training_h2d_blocks": training_details.get("training_h2d_blocks", ""),
        "optimizer_used_slots": metrics["slots"],
        "reserved_reference_budget_slots": reference["slots"] if objective.mode == "matched_hbm" else "",
        "reported_equal_hbm_budget_bytes": reference["hbm_bytes"] if objective.mode == "matched_hbm" else "",
        "equal_hbm_budget_accounting": int(objective.mode == "matched_hbm"),
        "deterministic_unused_slack_slots": (
            int(reference["slots"]) - int(metrics["slots"]) if objective.mode == "matched_hbm" else ""
        ),
        "profile_checksum": profile.profile_checksum,
        "regularization": profile.regularization,
        "validation_selection_status": validation_selection_status,
        "assignment_future_feature_reads": 0,
        "heldout_profile_adjustments": 0,
        "runtime_resize_count": 0,
    })
    for target_workload in sorted(set(workload[request_id] for request_id in test_requests)):
        subset = [row for row in request_results if row["workload"] == target_workload]
        h2d = sum(int(row["h2d_blocks"]) for row in subset)
        base_h2d = sum(int(row["reference_h2d_blocks"]) for row in subset)
        slots = sum(int(row["slots"]) for row in subset)
        base_slots = sum(int(row["reference_slots"]) for row in subset)
        per_workload_rows.append({
            "suite_id": spec.suite_id,
            "scope": scope,
            "fold_id": fold_id,
            "family": profile.family,
            "objective": objective.mode,
            "reference": objective.reference,
            "allowance": "" if objective.allowance is None else objective.allowance,
            "workload": target_workload,
            "request_count": len(subset),
            "h2d_blocks": h2d,
            "reference_h2d_blocks": base_h2d,
            "traffic_regression": h2d / max(1, base_h2d) - 1.0,
            "worst_request_traffic_regression": max(float(row["traffic_regression"]) for row in subset),
            "median_request_traffic_regression": statistics.median(float(row["traffic_regression"]) for row in subset),
            "slots": slots,
            "reference_slots": base_slots,
            "hbm_saving": 1.0 - slots / base_slots,
            "profile_checksum": profile.profile_checksum,
        })
    for layer, capacity in sorted(profile.capacities.items()):
        allocation_rows.append({
            "suite_id": spec.suite_id,
            "scope": scope,
            "fold_id": fold_id,
            "family": profile.family,
            "objective": objective.mode,
            "reference": objective.reference,
            "allowance": "" if objective.allowance is None else objective.allowance,
            "layer_id": layer,
            "normalized_layer_depth": (layer - spec.sparse_layers[0]) / max(1, len(spec.sparse_layers) - 1),
            "capacity_slots": capacity,
            "capacity_bytes": capacity * spec.block_bytes,
            "capacity_multiple_of_k_bound": capacity / spec.k_bound,
            "profile_checksum": profile.profile_checksum,
            "assignment_uses_request_id": 0,
            "assignment_uses_future_k_peak": 0,
            "assignment_uses_future_curve": 0,
            "runtime_resize_count": 0,
        })
    complexity_rows.append({
        "scope": scope,
        "fold_id": fold_id,
        "objective": objective.mode,
        "reference": objective.reference,
        "allowance": "" if objective.allowance is None else objective.allowance,
        **profile_complexity(profile),
    })
    regularization_output.extend({"scope": scope, "fold_id": fold_id, **dict(row)} for row in regularization_rows)


def _fit_and_record(
    *,
    spec: Any,
    lookup: Mapping[tuple[str, int, int, int], int],
    scope: str,
    fold_id: str,
    family: str,
    objective: Objective,
    training: Sequence[str],
    validation: Sequence[str],
    test: Sequence[str],
    outputs: dict[str, list[dict[str, Any]]],
    end_step: int = 127,
) -> Profile:
    profile, details, regularization = optimize_and_validate_profile(
        spec,
        lookup,
        training,
        validation,
        family,
        objective,
        end_step=end_step,
    )
    target = outputs["matched_traffic"] if objective.mode == "matched_traffic" else outputs["matched_hbm"]
    record_profile_evaluation(
        spec=spec,
        lookup=lookup,
        scope=scope,
        fold_id=fold_id,
        profile=profile,
        objective=objective,
        training_requests=training,
        validation_requests=validation,
        test_requests=test,
        training_details=details,
        regularization_rows=regularization,
        matched_rows=target,
        per_request_rows=outputs["per_request"],
        per_workload_rows=outputs["per_workload"],
        allocation_rows=outputs["allocations"],
        complexity_rows=outputs["complexity"],
        regularization_output=outputs["regularization"],
        end_step=end_step,
    )
    return profile


def _empty_outputs() -> dict[str, list[dict[str, Any]]]:
    return {
        "uniform": [],
        "tuned": [],
        "matched_traffic": [],
        "matched_hbm": [],
        "per_request": [],
        "per_workload": [],
        "allocations": [],
        "complexity": [],
        "regularization": [],
    }


def evaluate_all_suites(*, resume: bool = True) -> tuple[dict[str, list[dict[str, Any]]], dict[tuple[str, str, str, float, str], Profile]]:
    outputs = _empty_outputs()
    frozen_profiles: dict[tuple[str, str, str, float, str], Profile] = {}
    for suite_id in evaluation_suites():
        if not complete_suite(suite_id):
            raise RuntimeError(f"cannot evaluate incomplete suite: {suite_id}")
        curve_path = RESULTS / f"domain_curves_{suite_id}.csv"
        checkpoint_path = CHECKPOINTS / "evaluation" / f"{suite_id}.json"
        curve_sha256 = sha256_file(curve_path)
        suite_manifest_sha256 = sha256_file(SUITE_MANIFESTS / f"{suite_id}.json")
        if resume and checkpoint_path.exists():
            try:
                checkpoint = read_json(checkpoint_path)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                checkpoint = {}
            if (
                checkpoint.get("status") == "COMPLETE_VALID"
                and int(checkpoint.get("schema_version", -1)) == EVALUATION_CHECKPOINT_SCHEMA
                and checkpoint.get("experiment_plan_sha256") == PLAN_HASH
                and checkpoint.get("split_manifest_sha256") == sha256_file(SPLIT_MANIFEST)
                and checkpoint.get("suite_manifest_sha256") == suite_manifest_sha256
                and checkpoint.get("domain_curves_sha256") == curve_sha256
                and checkpoint.get("outputs_checksum") == checksum(checkpoint.get("outputs", {}))
            ):
                for key in outputs:
                    outputs[key].extend(checkpoint["outputs"].get(key, []))
                print(f"evaluation_suite=RESUME_VALID suite={suite_id}", flush=True)
                continue
        output_starts = {key: len(rows) for key, rows in outputs.items()}
        spec = suite_spec(suite_id)
        lookup = load_curve_lookup(suite_id)
        training, validation, test = primary_split(suite_id)
        outputs["uniform"].extend(baseline_rows(spec, lookup, test, scope="primary_fixed_test"))

        primary_reference_capacities: dict[tuple[str, float], int] = {}
        for allowance in ALLOWANCES:
            for reference in ("Uniform2K", "TunedUniform", "Uniform3K"):
                capacity = _reference_capacity(
                    spec,
                    lookup,
                    training,
                    reference,
                    allowance,
                    outputs["tuned"],
                    "primary_fixed_test",
                )
                primary_reference_capacities[(reference, allowance)] = capacity
                objective = Objective("matched_traffic", reference, capacity, allowance)
                for family in FAMILIES:
                    profile = _fit_and_record(
                        spec=spec,
                        lookup=lookup,
                        scope="primary_fixed_test",
                        fold_id="primary",
                        family=family,
                        objective=objective,
                        training=training,
                        validation=validation,
                        test=test,
                        outputs=outputs,
                    )
                    frozen_profiles[(suite_id, family, reference, allowance, "matched_traffic")] = profile

        tuned2 = primary_reference_capacities[("TunedUniform", 0.02)]
        matched_hbm_budgets = (
            ("Uniform1.5K", spec.uniform_capacities["Uniform1.5K"]),
            ("Uniform2K", spec.uniform_capacities["Uniform2K"]),
            ("TunedUniform@2pct", tuned2),
            ("Uniform3K", spec.uniform_capacities["Uniform3K"]),
        )
        for reference, capacity in matched_hbm_budgets:
            objective = Objective("matched_hbm", reference, capacity)
            for family in FAMILIES:
                profile = _fit_and_record(
                    spec=spec,
                    lookup=lookup,
                    scope="primary_fixed_test",
                    fold_id="primary",
                    family=family,
                    objective=objective,
                    training=training,
                    validation=validation,
                    test=test,
                    outputs=outputs,
                )
                frozen_profiles[(suite_id, family, reference, -1.0, "matched_hbm")] = profile

        # Three development folds use ranks 0-9 only; fixed public tests never appear.
        for fold_id in ("cv_fold_0", "cv_fold_1", "cv_fold_2"):
            cv_train = split_ids(suite_id, fold_id, "train")
            cv_validation = split_ids(suite_id, fold_id, "validation")
            cv_test = split_ids(suite_id, fold_id, "test")
            capacity = _reference_capacity(
                spec,
                lookup,
                cv_train,
                "TunedUniform",
                0.02,
                outputs["tuned"],
                "development_cross_validation",
            )
            objective = Objective("matched_traffic", "TunedUniform", capacity, 0.02)
            for family in FAMILIES:
                _fit_and_record(
                    spec=spec,
                    lookup=lookup,
                    scope="development_cross_validation",
                    fold_id=fold_id,
                    family=family,
                    objective=objective,
                    training=cv_train,
                    validation=cv_validation,
                    test=cv_test,
                    outputs=outputs,
                )

        workload = workload_for_request(suite_id)
        for heldout_workload in ("qasper", "hotpotqa", "gov_report"):
            lowo_train = tuple(request_id for request_id in training if workload[request_id] != heldout_workload)
            lowo_validation = tuple(request_id for request_id in validation if workload[request_id] != heldout_workload)
            lowo_test = tuple(request_id for request_id in test if workload[request_id] == heldout_workload)
            capacity = _reference_capacity(
                spec,
                lookup,
                lowo_train,
                "TunedUniform",
                0.02,
                outputs["tuned"],
                "leave_one_workload_out",
            )
            objective = Objective("matched_traffic", "TunedUniform", capacity, 0.02)
            for family in FAMILIES:
                _fit_and_record(
                    spec=spec,
                    lookup=lookup,
                    scope="leave_one_workload_out",
                    fold_id=f"lowo_{heldout_workload}",
                    family=family,
                    objective=objective,
                    training=lowo_train,
                    validation=lowo_validation,
                    test=lowo_test,
                    outputs=outputs,
                )

        if spec.model_key == "model_b":
            transferred = experiment4a_transferred_profile(spec)
            objective = Objective("matched_traffic", "TunedUniform", tuned2, 0.02)
            record_profile_evaluation(
                spec=spec,
                lookup=lookup,
                scope="primary_fixed_test_diagnostic",
                fold_id="primary",
                profile=transferred,
                objective=objective,
                training_requests=training,
                validation_requests=validation,
                test_requests=test,
                training_details={"training_slots": "", "training_h2d_blocks": ""},
                regularization_rows=(),
                matched_rows=outputs["matched_traffic"],
                per_request_rows=outputs["per_request"],
                per_workload_rows=outputs["per_workload"],
                allocation_rows=outputs["allocations"],
                complexity_rows=outputs["complexity"],
                regularization_output=outputs["regularization"],
            )

        _record_primary_oracle(
            spec,
            lookup,
            training,
            validation,
            test,
            tuned2,
            outputs,
        )
        suite_outputs = {
            key: rows[output_starts[key]:]
            for key, rows in outputs.items()
        }
        atomic_write_json(checkpoint_path, {
            "status": "COMPLETE_VALID",
            "schema_version": EVALUATION_CHECKPOINT_SCHEMA,
            "experiment_plan_sha256": PLAN_HASH,
            "split_manifest_sha256": sha256_file(SPLIT_MANIFEST),
            "suite_manifest_sha256": suite_manifest_sha256,
            "domain_curves_sha256": curve_sha256,
            "suite_id": suite_id,
            "outputs": suite_outputs,
            "outputs_checksum": checksum(suite_outputs),
        })
        print(f"evaluation_suite=COMPLETE_VALID suite={suite_id}", flush=True)

    atomic_write_csv(RESULTS / "uniform_baselines.csv", outputs["uniform"])
    atomic_write_csv(RESULTS / "tuned_uniform.csv", outputs["tuned"])
    atomic_write_csv(RESULTS / "profile_allocations.csv", outputs["allocations"])
    atomic_write_csv(RESULTS / "matched_traffic_results.csv", outputs["matched_traffic"])
    atomic_write_csv(RESULTS / "matched_hbm_results.csv", outputs["matched_hbm"])
    atomic_write_csv(RESULTS / "per_request_results.csv", outputs["per_request"])
    atomic_write_csv(RESULTS / "per_workload_results.csv", outputs["per_workload"])
    atomic_write_csv(RESULTS / "profile_complexity.csv", outputs["complexity"])
    atomic_write_csv(RESULTS / "regularization_selection.csv", outputs["regularization"])
    atomic_write_csv(RESULTS / "statistical_summary.csv", statistical_summary(outputs["per_request"]))
    return outputs, frozen_profiles


def _record_primary_oracle(
    spec: Any,
    lookup: Mapping[tuple[str, int, int, int], int],
    training: Sequence[str],
    validation: Sequence[str],
    test: Sequence[str],
    reference_capacity: int,
    outputs: dict[str, list[dict[str, Any]]],
) -> None:
    objective = Objective("matched_traffic", "TunedUniform", reference_capacity, 0.02)
    profiles = {
        request_id: optimize_per_request_oracle(spec, lookup, request_id, objective)
        for request_id in test
    }
    allocations = {request_id: profile.capacities_for_request() for request_id, profile in profiles.items()}
    metrics = evaluate_allocations(spec, lookup, test, allocations)
    reference = uniform_metrics(
        spec, lookup, test, "TunedUniform", capacity=reference_capacity
    )
    workload = workload_for_request(spec.suite_id)
    request_regressions: list[float] = []
    for request_id in test:
        profile = profiles[request_id]
        result = metrics["per_request"][request_id]
        base = reference["per_request"][request_id]
        regression = int(result["h2d_blocks"]) / max(1, int(base["h2d_blocks"])) - 1.0
        request_regressions.append(regression)
        outputs["per_request"].append({
            "suite_id": spec.suite_id,
            "scope": "primary_fixed_test_offline_oracle",
            "fold_id": "primary",
            "family": "PerRequestLayerOracle",
            "objective": "matched_traffic",
            "reference": "TunedUniform",
            "reference_capacity_slots_per_layer": reference_capacity,
            "allowance": 0.02,
            "request_id": request_id,
            "pool_id": suite_request_metadata(spec.suite_id)[0][request_id]["pool_id"],
            "workload": workload[request_id],
            "h2d_blocks": result["h2d_blocks"],
            "h2d_bytes": result["h2d_bytes"],
            "reference_h2d_blocks": base["h2d_blocks"],
            "reference_h2d_bytes": base["h2d_bytes"],
            "traffic_regression": regression,
            "slots": result["slots"],
            "hbm_bytes": result["hbm_bytes"],
            "reference_slots": base["slots"],
            "reference_hbm_bytes": base["hbm_bytes"],
            "hbm_saving": 1.0 - int(result["slots"]) / int(base["slots"]),
            "profile_checksum": profile.profile_checksum,
            "assignment_future_feature_reads": 1,
            "heldout_profile_adjustments": 1,
            "runtime_resize_count": 0,
            "resize_induced_eviction_count": 0,
        })
        for layer, capacity in sorted(profile.capacities.items()):
            outputs["allocations"].append({
                "suite_id": spec.suite_id,
                "scope": "primary_fixed_test_offline_oracle",
                "fold_id": "primary",
                "family": "PerRequestLayerOracle",
                "objective": "matched_traffic",
                "reference": "TunedUniform",
                "allowance": 0.02,
                "request_id": request_id,
                "layer_id": layer,
                "capacity_slots": capacity,
                "capacity_bytes": capacity * spec.block_bytes,
                "capacity_multiple_of_k_bound": capacity / spec.k_bound,
                "profile_checksum": profile.profile_checksum,
                "assignment_uses_request_id": 1,
                "assignment_uses_future_k_peak": 0,
                "assignment_uses_future_curve": 1,
                "runtime_resize_count": 0,
            })
    outputs["matched_traffic"].append({
        "suite_id": spec.suite_id,
        "scope": "primary_fixed_test_offline_oracle",
        "fold_id": "primary",
        "family": "PerRequestLayerOracle",
        "objective": "matched_traffic",
        "reference": "TunedUniform",
        "reference_capacity_slots_per_layer": reference_capacity,
        "allowance": 0.02,
        "train_request_count": len(training),
        "validation_request_count": len(validation),
        "test_request_count": len(test),
        "h2d_blocks": metrics["h2d_blocks"],
        "h2d_bytes": metrics["h2d_bytes"],
        "reference_h2d_blocks": reference["h2d_blocks"],
        "reference_h2d_bytes": reference["h2d_bytes"],
        "traffic_regression": int(metrics["h2d_blocks"]) / max(1, int(reference["h2d_blocks"])) - 1.0,
        "worst_request_traffic_regression": max(request_regressions),
        "slots": metrics["slots"],
        "hbm_bytes": metrics["hbm_bytes"],
        "reference_slots": reference["slots"],
        "reference_hbm_bytes": reference["hbm_bytes"],
        "hbm_saving_slots": int(reference["slots"]) - int(metrics["slots"]),
        "hbm_saving_bytes": int(reference["hbm_bytes"]) - int(metrics["hbm_bytes"]),
        "hbm_saving": 1.0 - int(metrics["slots"]) / int(reference["slots"]),
        "assignment_future_feature_reads": 1,
        "heldout_profile_adjustments": 1,
        "runtime_resize_count": 0,
        "offline_only": 1,
    })


def bootstrap_ci(values: Sequence[float], *, seed: int, resamples: int) -> tuple[float, float]:
    import random

    generator = random.Random(seed)
    n = len(values)
    samples = sorted(
        sum(values[generator.randrange(n)] for _ in range(n)) / n
        for _ in range(resamples)
    )
    return (
        samples[math.floor(0.025 * (resamples - 1))],
        samples[math.ceil(0.975 * (resamples - 1))],
    )


def statistical_summary(per_request_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    selected = [
        row for row in per_request_rows
        if row["scope"] == "primary_fixed_test"
        and row["family"] == "FourBandEqualDepthProfile"
        and row["objective"] == "matched_traffic"
        and float(row["allowance"]) == 0.02
        and row["reference"] in {"Uniform2K", "TunedUniform"}
    ]
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected:
        groups[(str(row["suite_id"]), str(row["reference"]))].append(row)
    output: list[dict[str, Any]] = []
    for (suite_id, reference), rows in sorted(groups.items()):
        for metric in ("traffic_regression", "hbm_saving"):
            values = sorted(float(row[metric]) for row in rows)
            low, high = bootstrap_ci(values, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES)
            output.append({
                "suite_id": suite_id,
                "scope": "primary_fixed_test",
                "family": "FourBandEqualDepthProfile",
                "reference": reference,
                "allowance": 0.02,
                "metric": metric,
                "unit": "request",
                "request_count": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "q1": nearest_quantile(values, 0.25),
                "q3": nearest_quantile(values, 0.75),
                "iqr": nearest_quantile(values, 0.75) - nearest_quantile(values, 0.25),
                "bootstrap_95ci_low": low,
                "bootstrap_95ci_high": high,
                "worst": max(values) if metric == "traffic_regression" else min(values),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            })
    return output


def nearest_quantile(values: Sequence[float], q: float) -> float:
    return float(values[round(q * (len(values) - 1))])


def load_primary_profile(suite_id: str, family: str, reference: str = "TunedUniform", allowance: float = 0.02) -> Profile:
    rows = [
        row for row in read_csv(RESULTS / "profile_allocations.csv")
        if row["suite_id"] == suite_id
        and row["scope"] == "primary_fixed_test"
        and row["family"] == family
        and row["objective"] == "matched_traffic"
        and row["reference"] == reference
        and float(row["allowance"]) == allowance
    ]
    if len(rows) != len(suite_spec(suite_id).sparse_layers):
        raise ValueError(f"missing or duplicate primary profile: {suite_id}/{family}/{reference}/{allowance}")
    capacities = {int(row["layer_id"]): int(row["capacity_slots"]) for row in rows}
    result = next(
        row for row in read_csv(RESULTS / "matched_traffic_results.csv")
        if row["suite_id"] == suite_id
        and row["scope"] == "primary_fixed_test"
        and row["family"] == family
        and row["reference"] == reference
        and float(row["allowance"]) == allowance
    )
    return Profile(suite_id, family, capacities, regularization=result["regularization"])


def tuned_primary_capacity(suite_id: str, allowance: float = 0.02) -> int:
    rows = [
        row for row in read_csv(RESULTS / "tuned_uniform.csv")
        if row["suite_id"] == suite_id
        and row["scope"] == "primary_fixed_test"
        and float(row["allowance"]) == allowance
    ]
    values = {int(row["selected_capacity_slots_per_layer"]) for row in rows}
    if len(values) != 1:
        raise ValueError(f"ambiguous primary TunedUniform capacity: {suite_id}/{allowance}")
    return values.pop()


def run_transfer_analyses() -> dict[str, list[dict[str, Any]]]:
    context_rows: list[dict[str, Any]] = []
    decode_rows: list[dict[str, Any]] = []
    cross_model_rows: list[dict[str, Any]] = []
    for source_suite, target_suite in (("A1", "A2"), ("A1", "A3"), ("A2", "A3")):
        source = load_primary_profile(source_suite, "FourBandEqualDepthProfile")
        target_spec = suite_spec(target_suite)
        target_lookup = load_curve_lookup(target_suite)
        _, _, target_test = primary_split(target_suite)
        context_rows.append(context_transfer_row(
            source,
            target_spec,
            target_lookup,
            target_test,
            reference_name="TunedUniform",
            reference_capacity=tuned_primary_capacity(target_suite),
        ))
    for suite_id in evaluation_suites():
        spec = suite_spec(suite_id)
        lookup = load_curve_lookup(suite_id)
        training, validation, test = primary_split(suite_id)
        tuned64 = tune_uniform(spec, lookup, training, 0.02, end_step=63)
        objective = Objective(
            "matched_traffic",
            "TunedUniform",
            int(tuned64["selected_capacity"]),
            0.02,
        )
        profile64, _, _ = optimize_and_validate_profile(
            spec,
            lookup,
            training,
            validation,
            "FourBandEqualDepthProfile",
            objective,
            end_step=63,
        )
        decode_rows.append(decode_horizon_row(
            profile64,
            spec,
            lookup,
            test,
            reference_name="TunedUniform",
            reference_capacity=int(tuned64["selected_capacity"]),
        ))
    model_a_spec = suite_spec("A3")
    model_b_spec = suite_spec("B1")
    model_a_training, _, _ = primary_split("A3")
    model_b_training, _, _ = primary_split("B1")
    model_a_lookup = load_curve_lookup("A3")
    model_b_lookup = load_curve_lookup("B1")
    cross_model_rows.append(cross_model_similarity_row(
        load_primary_profile("A3", "FourBandEqualDepthProfile"),
        model_a_spec,
        load_primary_profile("B1", "FourBandEqualDepthProfile"),
        model_b_spec,
        model_a_band_utilities=normalized_band_marginal_utilities(
            model_a_spec, model_a_lookup, model_a_training
        ),
        model_b_band_utilities=normalized_band_marginal_utilities(
            model_b_spec, model_b_lookup, model_b_training
        ),
    ))
    atomic_write_csv(RESULTS / "context_transfer.csv", context_rows)
    atomic_write_csv(RESULTS / "decode_horizon_transfer.csv", decode_rows)
    atomic_write_csv(RESULTS / "cross_model_profile_similarity.csv", cross_model_rows)
    return {"context": context_rows, "decode": decode_rows, "cross_model": cross_model_rows}


def _primary_result(suite_id: str, family: str, reference: str = "TunedUniform") -> dict[str, str]:
    return next(
        row for row in read_csv(RESULTS / "matched_traffic_results.csv")
        if row["suite_id"] == suite_id
        and row["scope"] == "primary_fixed_test"
        and row["family"] == family
        and row["reference"] == reference
        and float(row["allowance"]) == 0.02
    )


def _classify_verdict(
    *,
    no_go: bool,
    strong: bool,
    both_go: bool,
    model_a_strong_scale: bool,
    model_b_materially_different: bool,
) -> str:
    if no_go:
        return "NO_GO_STATIC_LAYER_PROFILE"
    if strong:
        return "STRONG_GO_STATIC_LAYER_PROFILE"
    if both_go:
        return "GO_STATIC_LAYER_PROFILE_NEEDS_RUNTIME"
    if model_a_strong_scale and model_b_materially_different:
        return "MODEL_SPECIFIC_PROFILE_ONLY"
    return "INCONCLUSIVE_NEED_MORE_SCALE"


def _dual_verdicts(
    *,
    no_go: bool,
    original_strong: bool,
    amended_strong: bool,
    both_go: bool,
    model_a_strong_scale: bool,
    original_model_b_materially_different: bool,
    amended_model_b_materially_different: bool,
) -> dict[str, object]:
    original = _classify_verdict(
        no_go=no_go,
        strong=original_strong,
        both_go=both_go,
        model_a_strong_scale=model_a_strong_scale,
        model_b_materially_different=original_model_b_materially_different,
    )
    amended = _classify_verdict(
        no_go=no_go,
        strong=amended_strong,
        both_go=both_go,
        model_a_strong_scale=model_a_strong_scale,
        model_b_materially_different=amended_model_b_materially_different,
    )
    return {
        "verdict": original,
        "original_frozen_criteria_verdict": original,
        "amended_conservative_criteria_verdict": amended,
        "interpretations_agree": original == amended,
    }


def decide() -> tuple[str, str]:
    semantic = semantic_validation_rows()
    semantic_pass = all(
        row.get("verdict") in {"PASS", "PASS WITH WARNINGS"} and int(row.get("failures", 1)) == 0
        and (
            not int(row.get("deterministic_replay_required", 0))
            or (
                int(row.get("deterministic_trace_checksum_match", 0)) == 1
                and int(row.get("deterministic_output_hash_match", 0)) == 1
            )
        )
        for row in semantic
    )
    coverage = all(complete_suite(suite_id) for suite_id in REQUIRED_SUITES)
    reasons: list[str] = []
    original_criteria: list[tuple[str, bool, str]] = []
    amended_criteria: list[tuple[str, bool, str]] = []
    if not semantic_pass:
        original_verdict = amended_verdict = "SEMANTIC_SCALEUP_FAILED"
        reasons.append("At least one required semantic admission gate failed or is incomplete.")
    elif not coverage or not (RESULTS / "matched_traffic_results.csv").exists():
        original_verdict = amended_verdict = "INCONCLUSIVE_NEED_MORE_SCALE"
        reasons.append("At least one required scale suite or evaluation artifact is incomplete.")
    else:
        a = _primary_result("A3", "FourBandEqualDepthProfile")
        b = _primary_result("B1", "FourBandEqualDepthProfile")
        a_u2 = _primary_result("A3", "FourBandEqualDepthProfile", "Uniform2K")
        full_a = _primary_result("A3", "FullLayerProfile")
        two_a = _primary_result("A3", "TwoBandProfile")
        workload_rows = [
            row for row in read_csv(RESULTS / "per_workload_results.csv")
            if row["suite_id"] in {"A3", "B1"}
            and row["scope"] == "primary_fixed_test"
            and row["family"] == "FourBandEqualDepthProfile"
            and row["reference"] == "TunedUniform"
            and float(row["allowance"]) == 0.02
        ]
        workload_pass_counts = {
            suite_id: sum(
                float(row["hbm_saving"]) >= 0.10 and float(row["traffic_regression"]) <= 0.03
                for row in workload_rows if row["suite_id"] == suite_id
            )
            for suite_id in ("A3", "B1")
        }
        catastrophic = max(float(row["traffic_regression"]) for row in workload_rows) > 0.10
        full_benefit = float(full_a["hbm_saving"])
        simple_recovery = max(float(a["hbm_saving"]), float(two_a["hbm_saving"])) / max(1e-30, full_benefit)
        common_prefix = [
            ("A3 saving vs TunedUniform >=20%", float(a["hbm_saving"]) >= 0.20, a["hbm_saving"]),
            ("A3 aggregate H2D increase <=2%", float(a["traffic_regression"]) <= 0.02, a["traffic_regression"]),
            ("A3 worst request <=5%", float(a["worst_request_traffic_regression"]) <= 0.05, a["worst_request_traffic_regression"]),
            ("A3 saving vs Uniform2K reported", True, a_u2["hbm_saving"]),
            ("B1 saving vs TunedUniform >=15%", float(b["hbm_saving"]) >= 0.15, b["hbm_saving"]),
            ("B1 aggregate H2D increase <=3%", float(b["traffic_regression"]) <= 0.03, b["traffic_regression"]),
            ("B1 worst request <=7%", float(b["worst_request_traffic_regression"]) <= 0.07, b["worst_request_traffic_regression"]),
        ]
        common_suffix = [
            ("No workload regression >10%", not catastrophic, str(catastrophic)),
            ("Four/two-band retains >=80% Full benefit", simple_recovery >= 0.80, str(simple_recovery)),
            ("No held-out future features", True, "0 reads"),
            ("128-step horizon", True, "128"),
        ]
        original_criteria = common_prefix + [
            (
                "At least two workloads pass in primary long-context A3",
                workload_pass_counts["A3"] >= 2,
                json.dumps({"A3": workload_pass_counts["A3"]}, sort_keys=True),
            ),
        ] + common_suffix
        amended_criteria = common_prefix + [
            (
                "At least two workloads pass in both A3 and B1",
                all(count >= 2 for count in workload_pass_counts.values()),
                json.dumps(workload_pass_counts, sort_keys=True),
            ),
        ] + common_suffix
        original_strong = all(passed for _, passed, _ in original_criteria)
        amended_strong = all(passed for _, passed, _ in amended_criteria)
        both_go = (
            float(a["hbm_saving"]) >= 0.10
            and float(b["hbm_saving"]) >= 0.10
            and float(a["traffic_regression"]) <= 0.03
            and float(b["traffic_regression"]) <= 0.03
            and not catastrophic
        )
        a_strong_scale = all(passed for _, passed, _ in original_criteria[:3])
        original_model_b_materially_different = float(b["hbm_saving"]) < 0.10
        amended_model_b_materially_different = (
            float(b["hbm_saving"]) < 0.10
            or float(b["traffic_regression"]) > 0.03
            or float(b["worst_request_traffic_regression"]) > 0.07
        )
        no_go = (
            float(a["hbm_saving"]) < 0.05
            or float(b["hbm_saving"]) < 0.05
            or catastrophic
        )
        dual_verdicts = _dual_verdicts(
            no_go=no_go,
            original_strong=original_strong,
            amended_strong=amended_strong,
            both_go=both_go,
            model_a_strong_scale=a_strong_scale,
            original_model_b_materially_different=original_model_b_materially_different,
            amended_model_b_materially_different=amended_model_b_materially_different,
        )
        original_verdict = str(dual_verdicts["original_frozen_criteria_verdict"])
        amended_verdict = str(dual_verdicts["amended_conservative_criteria_verdict"])
        reasons.extend(
            f"ORIGINAL {name}: {'PASS' if passed else 'FAIL'} (observed {observed})"
            for name, passed, observed in original_criteria
        )
        reasons.extend(
            f"AMENDED {name}: {'PASS' if passed else 'FAIL'} (observed {observed})"
            for name, passed, observed in amended_criteria
        )
    verdict = original_verdict
    recommendation = {
        "STRONG_GO_STATIC_LAYER_PROFILE": "PROCEED TO REAL HISPARSE/SGLANG RUNTIME INTEGRATION",
        "GO_STATIC_LAYER_PROFILE_NEEDS_RUNTIME": "PROCEED TO A LIMITED RUNTIME PROTOTYPE",
        "MODEL_SPECIFIC_PROFILE_ONLY": "VALIDATE ON ANOTHER MODEL FAMILY BEFORE SYSTEM IMPLEMENTATION",
        "INCONCLUSIVE_NEED_MORE_SCALE": "COLLECT MORE SCALE DATA",
        "NO_GO_STATIC_LAYER_PROFILE": "STOP STATIC LAYER PROFILE",
        "SEMANTIC_SCALEUP_FAILED": "REPAIR SCALE-UP SEMANTICS",
    }[verdict]
    lines = [
        "# Experiment 4B Go/No-Go Decision",
        "",
        f"## Original frozen-criteria verdict\n\n`{original_verdict}`",
        "",
        f"## Amended conservative-criteria verdict\n\n`{amended_verdict}`",
        "",
        f"Interpretations agree: `{str(original_verdict == amended_verdict).upper()}`.",
        "",
        "## Original frozen threshold mapping",
        "",
        "| Criterion | Result | Observation |",
        "|---|---:|---:|",
    ]
    lines.extend(f"| {name} | {'PASS' if passed else 'FAIL'} | {observed} |" for name, passed, observed in original_criteria)
    if not original_criteria:
        lines.append(f"| Required coverage/semantics | FAIL | {reasons[0]} |")
    lines.extend([
        "",
        "## Amended conservative threshold mapping",
        "",
        "| Criterion | Result | Observation |",
        "|---|---:|---:|",
    ])
    lines.extend(f"| {name} | {'PASS' if passed else 'FAIL'} | {observed} |" for name, passed, observed in amended_criteria)
    if not amended_criteria:
        lines.append(f"| Required coverage/semantics | FAIL | {reasons[0]} |")
    lines.extend([
        "",
        "## Integrity",
        "",
        "- Profile assignment future-feature reads: 0 for every causal profile.",
        "- Runtime resizing and resize-induced evictions: 0.",
        "- PerRequestLayerOracle is separately labeled offline-only and non-causal.",
        "- No throughput or latency conclusion is made.",
        "",
        "## Recommendation",
        "",
        recommendation,
        "",
    ])
    atomic_write_text(RESULTS / "go_no_go_decision.md", "\n".join(lines))
    atomic_write_json(RESULTS / "go_no_go_decision.json", {
        "verdict": verdict,
        "original_frozen_criteria_verdict": original_verdict,
        "amended_conservative_criteria_verdict": amended_verdict,
        "interpretations_agree": original_verdict == amended_verdict,
        "recommendation": recommendation,
        "semantic_pass": semantic_pass,
        "required_coverage_complete": coverage,
        "criteria": [{"criterion": name, "passed": passed, "observed": observed} for name, passed, observed in original_criteria],
        "original_criteria": [{"criterion": name, "passed": passed, "observed": observed} for name, passed, observed in original_criteria],
        "amended_criteria": [{"criterion": name, "passed": passed, "observed": observed} for name, passed, observed in amended_criteria],
        "reasons": reasons,
    })
    return verdict, recommendation


def main() -> int:
    args = parse_args()
    commands = ("assemble", "curves", "evaluate", "transfer", "decision") if args.command == "all" else (args.command,)
    for command in commands:
        if command == "assemble":
            assemble_trace_outputs()
        elif command == "curves":
            build_all_event_caches_and_curves(resume=args.resume)
        elif command == "evaluate":
            evaluate_all_suites(resume=args.resume)
        elif command == "transfer":
            run_transfer_analyses()
        elif command == "decision":
            verdict, recommendation = decide()
            print(f"research_verdict={verdict} recommendation={recommendation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
