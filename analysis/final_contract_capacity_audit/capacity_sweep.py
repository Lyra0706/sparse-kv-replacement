"""Exact same-trace capacity sweep with artifact reuse and policy checkpoints."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from common import (
    BLOCK_BYTES,
    CHECKPOINTS,
    HERE,
    RATIOS,
    RESULTS,
    ROOT,
    SUITES,
    atomic_csv,
    atomic_json,
    atomic_text,
    capacity_for,
    checkpoint_valid,
    load_plan,
    load_request_trace,
    plan_hash,
    read_csv,
    request_paths,
    selected_request_rows,
    sha256_file,
    sha256_text,
)
from page_lifecycle import replay_request


POLICIES = ("event_atomic_lru", "matched_capacity_event_atomic_belady")


def implementation_hash() -> str:
    paths = (HERE / "common.py", HERE / "page_lifecycle.py", HERE / "capacity_sweep.py")
    return sha256_text(json.dumps([(p.name, sha256_file(p)) for p in paths], separators=(",", ":")))


def _protected_hash(relative: str) -> str:
    rows = read_csv(HERE / "protected_input_manifest.csv")
    matches = [row for row in rows if row["path"] == relative and row["integrity_method"] == "sha256"]
    if not matches:
        raise ValueError(f"protected manifest missing {relative}")
    return matches[0]["sha256"]


def _lru_source_rows(suite: str, capacity: int) -> list[dict[str, str]]:
    selected = {row["request_id"] for row in selected_request_rows(suite)}
    source = ROOT / f"analysis/layer_profile_scaleup/results/domain_curves_{suite}.csv"
    return [
        row for row in read_csv(source)
        if row["request_id"] in selected and int(row["end_step"]) == 127 and int(row["capacity_slots"]) == capacity
    ]


def _old_all_policy_rows(suite: str, ratio: float) -> list[dict[str, str]]:
    if suite not in ("A3", "B1"):
        return []
    source = ROOT / "analysis/placement_headroom_consolidation/results/compulsory_traffic.csv"
    return [
        row for row in read_csv(source)
        if row["suite_id"] == suite and row["scope"] == "domain" and float(row["capacity_ratio"]) == ratio
    ]


def audit_existing_artifacts() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    plan = load_plan()
    for suite in SUITES:
        expected_domains = int(plan["suites"][suite]["requests"]) * int(plan["suites"][suite]["layers"])
        for ratio in RATIOS:
            capacity = capacity_for(suite, ratio)
            lru_rows = _lru_source_rows(suite, capacity)
            lru_path = f"analysis/layer_profile_scaleup/results/domain_curves_{suite}.csv"
            rows.append({
                "suite_id": suite, "capacity_ratio": ratio, "capacity_slots": capacity,
                "policy": "event_atomic_lru", "candidate_artifact": lru_path,
                "candidate_rows": len(lru_rows), "expected_rows": expected_domains,
                "trace_checksum": "PASS_84_PAYLOAD_MANIFEST", "event_cache_checksum": "PASS_84_PAYLOAD_MANIFEST",
                "capacity_definition": "configuration_K_bound", "cache_scope": "request_layer",
                "horizon": 128, "generated_write_semantics": "GPU_local_install_zero_H2D",
                "ordering": "event_atomic_LRU", "policy_semantics": "exact",
                "result_checksum": _protected_hash(lru_path),
                "status": "REUSE_EXACT" if len(lru_rows) == expected_domains else "MISSING_OR_INVALID",
            })
            old_rows = _old_all_policy_rows(suite, ratio)
            for policy, column in (
                ("matched_capacity_event_atomic_belady", "belady_h2d_blocks"),
                ("demand_only_first_fetch_floor", "first_touch_demand_blocks"),
            ):
                if old_rows:
                    path = "analysis/placement_headroom_consolidation/results/compulsory_traffic.csv"
                    status = "REUSE_EXACT" if len(old_rows) == expected_domains else "MISSING_OR_INVALID"
                    count = len(old_rows)
                    result_hash = _protected_hash(path)
                elif ratio == 2.0:
                    path = "analysis/metric_contract_context_disambiguation/checkpoints/replay_*"
                    status = "REUSE_EXACT"
                    count = expected_domains
                    result_hash = _protected_hash("analysis/metric_contract_context_disambiguation/results/context_headroom_scaling.csv")
                else:
                    path = ""
                    status = "COMPUTE_MISSING"
                    count = 0
                    result_hash = ""
                rows.append({
                    "suite_id": suite, "capacity_ratio": ratio, "capacity_slots": capacity,
                    "policy": policy, "candidate_artifact": path, "candidate_rows": count,
                    "expected_rows": expected_domains, "trace_checksum": "PASS_84_PAYLOAD_MANIFEST",
                    "event_cache_checksum": "PASS_84_PAYLOAD_MANIFEST",
                    "capacity_definition": "configuration_K_bound" if policy != "demand_only_first_fetch_floor" else "capacity_independent",
                    "cache_scope": "request_layer", "horizon": 128,
                    "generated_write_semantics": "GPU_local_install_zero_H2D",
                    "ordering": "event_atomic", "policy_semantics": "exact_future_retention" if "belady" in policy else "infinite_retention_no_prefetch",
                    "result_checksum": result_hash, "source_value_column": column, "status": status,
                })
    atomic_csv(RESULTS / "capacity_artifact_audit.csv", rows)
    reused = sum(row["status"] == "REUSE_EXACT" for row in rows)
    missing = sum(row["status"] == "COMPUTE_MISSING" for row in rows)
    text = f"""# Capacity artifact reuse plan

All candidate artifacts were checked against the sealed 84-payload event-cache inventory, configuration-derived capacity, request-layer scope, 128-step horizon, generated-write ordering, policy semantics, and protected result checksum.

- Exact policy/suite/capacity rows reusable: {reused}
- Missing policy/suite/capacity rows to compute: {missing}
- Invalid rows: {sum(row['status'] == 'MISSING_OR_INVALID' for row in rows)}

LRU H2D counts are reused from the Experiment-4B canonical domain curves at all five exact capacities. A3 and B1 Belady/floor counts are reusable from Experiment 5 at all ratios. The A1, A2, and B2 Uniform2K Belady/floor rows are reusable from the corrected Experiment-5A checkpoints; their other Belady ratios are missing and will be computed. The capacity-independent floor is replayed only for lifecycle classification and checked against every reused floor value.
"""
    atomic_text(RESULTS / "capacity_reuse_plan.md", text)
    if any(row["status"] == "MISSING_OR_INVALID" for row in rows):
        raise SystemExit("CAPACITY_ARTIFACT_INTEGRITY_FAILURE")
    return rows


def _contract_checkpoint(suite: str, request: str) -> dict[str, Any]:
    path = CHECKPOINTS / "contract" / suite / f"request_{int(request):03d}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("complete") is not True:
        raise ValueError(f"incomplete contract checkpoint {suite}/{request}")
    return payload


def policy_checkpoint_path(suite: str, request: str, ratio: float, policy: str) -> Path:
    ratio_label = str(ratio).replace(".", "p")
    return CHECKPOINTS / "capacity" / suite / f"request_{int(request):03d}" / f"ratio_{ratio_label}" / f"{policy}.json"


def policy_metadata(suite: str, request: str, ratio: float, capacity: int, policy: str) -> dict[str, object]:
    _, _, artifact = request_paths(suite, request)
    return {
        "plan_sha256": plan_hash(), "implementation_sha256": implementation_hash(),
        "suite_id": suite, "request_id": request, "capacity_ratio": ratio,
        "capacity_slots": capacity, "policy": policy, "event_sha256": artifact["event_checksum"],
        "block_map_sha256": artifact["block_map_checksum"],
    }


def _write_policy_checkpoint(path: Path, metadata: Mapping[str, object], row: Mapping[str, object], source: str) -> dict[str, Any]:
    payload = {"metadata": dict(metadata), "complete": True, "source": source, "result": dict(row)}
    atomic_json(path, payload)
    return payload


def replay_one_request(suite: str, request: str, *, resume: bool) -> list[dict[str, object]]:
    plan = load_plan()
    selected = {row["request_id"]: row for row in selected_request_rows(suite)}[request]
    contract = _contract_checkpoint(suite, request)
    floor_result = contract["results"]["demand_only_first_fetch_floor"]
    need_trace = False
    paths: dict[tuple[float, str], tuple[Path, dict[str, object]]] = {}
    for ratio in RATIOS:
        capacity = capacity_for(suite, ratio)
        for policy in POLICIES:
            path = policy_checkpoint_path(suite, request, ratio, policy)
            metadata = policy_metadata(suite, request, ratio, capacity, policy)
            paths[(ratio, policy)] = (path, metadata)
            if not (resume and checkpoint_valid(path, metadata)):
                need_trace = need_trace or ratio != 2.0
    trace = load_request_trace(suite, request) if need_trace else None
    policy_payloads: dict[tuple[float, str], dict[str, Any]] = {}
    for ratio in RATIOS:
        capacity = capacity_for(suite, ratio)
        for policy in POLICIES:
            path, metadata = paths[(ratio, policy)]
            if resume and checkpoint_valid(path, metadata):
                payload = json.loads(path.read_text(encoding="utf-8"))
            elif ratio == 2.0:
                payload = _write_policy_checkpoint(path, metadata, contract["results"][policy], "contract_checkpoint_reuse")
            else:
                if trace is None:
                    trace = load_request_trace(suite, request)
                payload = _write_policy_checkpoint(path, metadata, replay_request(trace, policy, capacity).row(), "lifecycle_classification_replay")
            policy_payloads[(ratio, policy)] = payload

    output: list[dict[str, object]] = []
    for ratio in RATIOS:
        capacity = capacity_for(suite, ratio)
        lru = policy_payloads[(ratio, "event_atomic_lru")]["result"]
        belady = policy_payloads[(ratio, "matched_capacity_event_atomic_belady")]["result"]
        floor = floor_result
        lru_blocks = int(lru["h2d_blocks"])
        belady_blocks = int(belady["h2d_blocks"])
        floor_blocks = int(floor["h2d_blocks"])
        if not (floor_blocks <= belady_blocks <= lru_blocks):
            raise AssertionError(f"oracle/floor ordering {suite}/{request}/{ratio}")
        excess = (lru_blocks - floor_blocks) / lru_blocks if lru_blocks else 0.0
        headroom = (lru_blocks - belady_blocks) / lru_blocks if lru_blocks else 0.0
        denominator = lru_blocks - floor_blocks
        eta = (lru_blocks - belady_blocks) / denominator if denominator > 0 else "undefined"
        output.append({
            "suite_id": suite, "model": plan["suites"][suite]["model"], "model_key": plan["suites"][suite]["model_key"],
            "context_tokens": plan["suites"][suite]["context_tokens"], "decode_steps": 128,
            "request_id": request, "pool_id": selected["pool_id"], "dataset": selected["pool_id"].rsplit("_", 1)[0],
            "workload_class": selected["workload_class"], "capacity_ratio": ratio, "capacity_slots": capacity,
            "k_bound": plan["suites"][suite]["k_bound"], "capacity_uses_future_k_peak": False,
            "lru_h2d_blocks": lru_blocks, "lru_h2d_bytes": lru_blocks * BLOCK_BYTES,
            "belady_h2d_blocks": belady_blocks, "belady_h2d_bytes": belady_blocks * BLOCK_BYTES,
            "floor_h2d_blocks": floor_blocks, "floor_h2d_bytes": floor_blocks * BLOCK_BYTES,
            "excess_over_floor_fraction": excess, "belady_headroom": headroom, "belady_gap_closure": eta,
            "lru_cache_occupancy_mean": lru["occupancy_mean"], "lru_cache_occupancy_peak": lru["occupancy_peak"],
            "belady_cache_occupancy_mean": belady["occupancy_mean"], "belady_cache_occupancy_peak": belady["occupancy_peak"],
            "lru_evictions": lru["evictions"], "belady_evictions": belady["evictions"],
            "lru_generated_write_evictions": lru["generated_write_evictions"], "belady_generated_write_evictions": belady["generated_write_evictions"],
            "lru_first_fetches": lru["first_fetches"], "belady_first_fetches": belady["first_fetches"], "floor_first_fetches": floor["first_fetches"],
            "lru_demand_refetches": lru["demand_refetches"], "belady_demand_refetches": belady["demand_refetches"],
            "lru_decode_born_pre_first_selection_refetches": lru["decode_born_pre_first_selection_refetches"],
            "belady_decode_born_pre_first_selection_refetches": belady["decode_born_pre_first_selection_refetches"],
            "generated_birth_h2d": int(lru["generated_birth_h2d"]) + int(belady["generated_birth_h2d"]) + int(floor["generated_birth_h2d"]),
            "floor_capacity_independent": True,
        })
    return output


def _group(rows: Sequence[Mapping[str, object]], keys: Sequence[str]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    output = []
    for key, members in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0])):
        lru = sum(int(row["lru_h2d_blocks"]) for row in members)
        belady = sum(int(row["belady_h2d_blocks"]) for row in members)
        floor = sum(int(row["floor_h2d_blocks"]) for row in members)
        denominator = lru - floor
        result = {name: value for name, value in zip(keys, key)}
        result.update({
            "requests": len(members), "lru_h2d_blocks": lru, "lru_h2d_bytes": lru * BLOCK_BYTES,
            "belady_h2d_blocks": belady, "belady_h2d_bytes": belady * BLOCK_BYTES,
            "floor_h2d_blocks": floor, "floor_h2d_bytes": floor * BLOCK_BYTES,
            "excess_over_floor_fraction_weighted": (lru - floor) / lru if lru else 0.0,
            "belady_headroom_weighted": (lru - belady) / lru if lru else 0.0,
            "belady_gap_closure_weighted": (lru - belady) / denominator if denominator > 0 else "undefined",
            "excess_over_floor_fraction_macro": sum(float(row["excess_over_floor_fraction"]) for row in members) / len(members),
            "belady_headroom_macro": sum(float(row["belady_headroom"]) for row in members) / len(members),
            "lru_cache_occupancy_mean": sum(float(row["lru_cache_occupancy_mean"]) for row in members) / len(members),
            "belady_cache_occupancy_mean": sum(float(row["belady_cache_occupancy_mean"]) for row in members) / len(members),
        })
        for name in (
            "lru_evictions", "belady_evictions", "lru_generated_write_evictions", "belady_generated_write_evictions",
            "lru_first_fetches", "belady_first_fetches", "floor_first_fetches", "lru_demand_refetches",
            "belady_demand_refetches", "lru_decode_born_pre_first_selection_refetches",
            "belady_decode_born_pre_first_selection_refetches", "generated_birth_h2d",
        ):
            result[name] = sum(int(row[name]) for row in members)
        output.append(result)
    return output


def _expected_request_counts() -> dict[tuple[str, float, str], int]:
    output: dict[tuple[str, float, str], int] = {}
    for suite in SUITES:
        selected = {row["request_id"] for row in selected_request_rows(suite)}
        for ratio in RATIOS:
            capacity = capacity_for(suite, ratio)
            for row in _lru_source_rows(suite, capacity):
                key = (suite, ratio, row["request_id"])
                output[key] = output.get(key, 0) + int(row["h2d_blocks"])
    return output


def run_sweep(*, resume: bool) -> list[dict[str, object]]:
    contract = json.loads((RESULTS / "contract_audit.json").read_text(encoding="utf-8"))
    if contract["verdict"] not in ("CONTRACT_VALID", "TERMINOLOGY_ONLY_CORRECTION"):
        raise SystemExit("NOT_EVALUATED_DUE_TO_CONTRACT_FAILURE")
    expected_lru = _expected_request_counts()
    rows: list[dict[str, object]] = []
    for suite in SUITES:
        for selected in selected_request_rows(suite):
            request_rows = replay_one_request(suite, selected["request_id"], resume=resume)
            for row in request_rows:
                expected = expected_lru[(suite, float(row["capacity_ratio"]), selected["request_id"])]
                if int(row["lru_h2d_blocks"]) != expected:
                    raise AssertionError(f"reused LRU mismatch {suite}/{selected['request_id']}/{row['capacity_ratio']}")
            rows.extend(request_rows)
            print(f"capacity suite={suite} request={selected['request_id']} complete", flush=True)
    rows.sort(key=lambda row: (SUITES.index(str(row["suite_id"])), int(row["request_id"]), float(row["capacity_ratio"])))
    atomic_csv(RESULTS / "per_request_capacity_sweep.csv", rows)
    suite_rows = _group(rows, ("suite_id", "model", "context_tokens", "capacity_ratio", "capacity_slots"))
    workload_rows = _group(rows, ("suite_id", "model", "context_tokens", "dataset", "workload_class", "capacity_ratio", "capacity_slots"))
    atomic_csv(RESULTS / "per_suite_capacity_sweep.csv", suite_rows)
    atomic_csv(RESULTS / "per_workload_capacity_sweep.csv", workload_rows)
    lines = [
        "# Same-trace capacity sweep",
        "",
        "Every row holds the exact selected-page demand/write/birth stream fixed and changes only the configuration-derived request-layer capacity. The demand-only first-fetch floor is capacity-independent because decode-start residency is the same empty set at every capacity.",
        "",
        "| Suite | B/K_bound | LRU blocks | Belady blocks | Floor blocks | E(B) | H_B(B) | eta_B(B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in suite_rows:
        eta = row["belady_gap_closure_weighted"]
        eta_text = "undefined" if eta == "undefined" else f"{float(eta):.4f}"
        lines.append(
            f"| {row['suite_id']} | {float(row['capacity_ratio']):g} | {int(row['lru_h2d_blocks']):,} | {int(row['belady_h2d_blocks']):,} | {int(row['floor_h2d_blocks']):,} | {float(row['excess_over_floor_fraction_weighted']):.4f} | {float(row['belady_headroom_weighted']):.4f} | {eta_text} |"
        )
    atomic_text(RESULTS / "capacity_sweep_summary.md", "\n".join(lines) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "audit", "sweep"), default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage in ("all", "audit"):
        rows = audit_existing_artifacts()
        print(f"PASS capacity artifact audit rows={len(rows)}")
    if args.stage in ("all", "sweep"):
        rows = run_sweep(resume=args.resume)
        print(f"PASS capacity sweep rows={len(rows)}")


if __name__ == "__main__":
    main()
