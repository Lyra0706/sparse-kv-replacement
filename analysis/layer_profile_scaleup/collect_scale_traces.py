"""Prepare and collect atomic Experiment 4B Quest-reference trace suites."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch
from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PLAN_PATH = HERE / "experiment_plan.json"
PLAN_HASH = "d31858b7b5e87f0bb60a600877498d5e2bbb395614d878a90542f9a380203875"
RESULTS = HERE / "results"
TRACES = HERE / "traces"
SUITE_MANIFESTS = RESULTS / "suite_manifests"
POOL_PATH = RESULTS / "public_pool_manifest.json"
PRIOR = REPO / "analysis" / "promotion_regret_characterization"
QUEST = REPO / "analysis" / "quest_reference_trace"
sys.path.insert(0, str(PRIOR))
sys.path.insert(0, str(QUEST))
import collect_discovery_traces as legacy  # noqa: E402
from model_adapter import QuestReferenceConfig, QuestReferenceState, install_quest_reference_attention, packed_events_to_raw_rows  # noqa: E402
from normalize_trace import normalize_rows  # noqa: E402
from validate_reference import validate  # noqa: E402


SEMANTIC_SUITES = {
    "semantic_A_regression": {"model": "model_a", "setting": "a_1024", "pool_ids": ["qasper_00"], "decode_steps": 8, "validate_all": True},
    "semantic_B_short": {"model": "model_b", "setting": "b_128", "pool_ids": ["qasper_00"], "decode_steps": 4, "validate_all": True},
    "semantic_B_short_replay": {"model": "model_b", "setting": "b_128", "pool_ids": ["qasper_00"], "decode_steps": 4, "validate_all": True},
    "semantic_B_1k": {"model": "model_b", "setting": "b_1024", "pool_ids": ["hotpotqa_00"], "decode_steps": 8, "validate_all": True},
    "semantic_B_gqa": {"model": "model_b", "setting": "b_128", "pool_ids": ["gov_report_00"], "decode_steps": 4, "validate_all": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "collect", "status"])
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-partial", action="store_true")
    parser.add_argument("--max-new-requests", type=int, default=None)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_plan() -> dict[str, Any]:
    actual = sha256_file(PLAN_PATH)
    if actual != PLAN_HASH:
        raise ValueError(f"frozen plan changed: {actual}")
    return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def suite_definition(plan: Mapping[str, Any], suite_id: str) -> dict[str, Any]:
    if suite_id in SEMANTIC_SUITES:
        return dict(SEMANTIC_SUITES[suite_id])
    matrix = dict(plan["scale_matrix"])
    if suite_id not in matrix:
        raise KeyError(f"unknown suite: {suite_id}")
    row = dict(matrix[suite_id])
    lower, upper = (int(value) for value in row["pool_ranks_per_workload"])
    return {
        "model": row["model"],
        "setting": row["setting"],
        "pool_rank_range": [lower, upper],
        "decode_steps": int(row["decode_steps"]),
        "validate_all": False,
    }


def prepare_suite(suite_id: str) -> Path:
    plan = verify_plan()
    definition = suite_definition(plan, suite_id)
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    if "pool_ids" in definition:
        selected = [row for pool_id in definition["pool_ids"] for row in pool["requests"] if row["pool_id"] == pool_id]
    else:
        lower, upper = definition["pool_rank_range"]
        selected = [
            row for row in pool["requests"]
            if lower <= int(row["selection_rank_within_dataset"]) <= upper
        ]
    dataset_order = {name: index for index, name in enumerate(("qasper", "hotpotqa", "gov_report"))}
    selected.sort(key=lambda row: (dataset_order[row["dataset"]], int(row["selection_rank_within_dataset"])))
    model = dict(plan["models"][definition["model"]])
    setting = str(definition["setting"])
    requests = []
    for local_id, row in enumerate(selected):
        inputs = row["inputs"][setting]
        requests.append({
            "request_id": str(local_id),
            "pool_id": row["pool_id"],
            "dataset": row["dataset"],
            "workload_class": row["workload_class"],
            "public_id": row["public_id"],
            "source_row_index": row["source_row_index"],
            "source_row_checksum": row["source_row_checksum"],
            "prompt_template_checksum": row["prompt_template_checksum"],
            "original_formatted_token_length": inputs["original_formatted_token_length"],
            "final_input_token_checksum": inputs["final_input_token_checksum"],
            "formatted_prompt_sha256": inputs["formatted_prompt_sha256"],
            "final_prompt_text_sha256": inputs["final_prompt_text_sha256"],
            "question_instruction_survived": True,
            "target_context_tokens": inputs["context_tokens"],
            "model_id": model["model_id"],
            "model_revision": model["revision"],
            "source": "longbench_public_v1_pinned_experiment4b",
            "final_input_ids": inputs["final_input_ids"],
        })
    payload = {
        "schema_version": 1,
        "experiment_plan_sha256": PLAN_HASH,
        "public_pool_manifest_sha256": plan["inputs"]["public_pool_manifest_sha256"],
        "suite_id": suite_id,
        "model_key": definition["model"],
        "model_id": model["model_id"],
        "model_revision": model["revision"],
        "dtype": model["dtype"],
        "setting": setting,
        "input_tokens": int(requests[0]["target_context_tokens"]),
        "decode_steps": int(definition["decode_steps"]),
        "page_size": int(plan["selector_contract"]["page_size_tokens"]),
        "page_budget": int(plan["selector_contract"]["page_budget"]),
        "skip_layers": 2,
        "validate_all_events": bool(definition["validate_all"]),
        "request_count": len(requests),
        "requests": requests,
    }
    SUITE_MANIFESTS.mkdir(parents=True, exist_ok=True)
    path = SUITE_MANIFESTS / f"{suite_id}.json"
    legacy.write_json(path, payload)
    digest = sha256_file(path)
    (SUITE_MANIFESTS / f"{suite_id}.sha256").write_text(f"{digest}  {suite_id}.json\n", encoding="utf-8", newline="\n")
    print(f"suite_prepare=COMPLETE_VALID suite={suite_id} requests={len(requests)} sha256={digest}")
    return path


def atomic_suite_manifest(suite_id: str) -> tuple[Path, dict[str, Any]]:
    path = SUITE_MANIFESTS / f"{suite_id}.json"
    sidecar = SUITE_MANIFESTS / f"{suite_id}.sha256"
    if not path.exists() or not sidecar.exists():
        path = prepare_suite(suite_id)
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"suite manifest checksum mismatch: {suite_id}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["experiment_plan_sha256"] != PLAN_HASH:
        raise ValueError("suite manifest belongs to another plan")
    return path, payload


def collect_suite(
    suite_id: str,
    *,
    resume: bool,
    retry_partial: bool,
    max_new_requests: int | None,
) -> int:
    plan = verify_plan()
    manifest_path, suite = atomic_suite_manifest(suite_id)
    model = dict(plan["models"][suite["model_key"]])
    out_root = TRACES / suite_id
    out = out_root / "discovery_traces"
    out.mkdir(parents=True, exist_ok=True)
    manifest_csv = out_root / "discovery_trace_manifest.csv"
    failures_path = out_root / "validation_failures.jsonl"
    profile_path = out_root / "collection_profile.json"
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    if not torch.cuda.is_available():
        raise RuntimeError("the frozen scale trace plan requires CUDA")
    device = torch.device("cuda")
    dtype = torch.float16 if model["dtype"] == "float16" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model["model_id"], revision=model["revision"], trust_remote_code=False)
    specs = legacy.load_suite_manifest_specs(manifest_path)
    model_instance = legacy.load_model(model["model_id"], model["revision"], dtype=dtype, device=device)
    model_instance.eval()
    if suite["validate_all_events"]:
        validation_steps = list(range(int(suite["decode_steps"])))
        validation_events = []
    else:
        validation_steps = []
        validation_events = legacy.default_validation_event_keys(
            int(suite["decode_steps"]), int(suite["skip_layers"]), int(model["hidden_layers"])
        )
    config = QuestReferenceConfig(
        page_size=int(suite["page_size"]),
        page_budget=int(suite["page_budget"]),
        skip_layers=int(suite["skip_layers"]),
        trace_path=str(out / "per_request_only.jsonl"),
        model_id=model["model_id"],
        kernel_parity_status=legacy.KERNEL_PARITY_STATUS,
        collection_mode="fast",
        trace_format="packed",
        profile_enabled=True,
        validation_sample_steps=validation_steps,
        validation_sample_event_keys=validation_events,
    )
    state = QuestReferenceState(config=config, trace_writer=legacy.NullTraceWriter())
    patched_layers = install_quest_reference_attention(model_instance, state)
    expected_sparse_layers = patched_layers - int(suite["skip_layers"])
    if patched_layers != int(model["hidden_layers"]):
        raise ValueError(f"patched {patched_layers}/{model['hidden_layers']} layers")
    manifest_rows = legacy.read_csv_if_exists(manifest_csv) if resume else []
    completed = {
        str(row.get("request_id")) for row in manifest_rows
        if row.get("status") == "COMPLETE_VALID" and legacy.verify_completed_request(out, row)
    }
    failures = legacy.read_jsonl(failures_path) if resume and failures_path.exists() else []
    new_requests = 0
    suite_request_by_id = {str(row["request_id"]): row for row in suite["requests"]}
    for request_idx, spec in enumerate(specs):
        request_id = str(request_idx)
        final_dir = out / f"request_{request_idx:03d}"
        if request_id in completed:
            print(f"resume_skip suite={suite_id} request_id={request_id} pool_id={suite_request_by_id[request_id]['pool_id']}")
            continue
        existing_status = legacy.manifest_status(manifest_rows, request_id)
        if existing_status in {"PARTIAL", "FAILED", "COMPLETE_INVALID"} and not retry_partial:
            print(f"resume_skip_nonvalid suite={suite_id} request_id={request_id} status={existing_status}")
            continue
        attempt_dir = out / f"request_{request_idx:03d}.tmp_{os.getpid()}_{int(time.time())}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        request_start = time.perf_counter()
        suite_row = suite_request_by_id[request_id]
        request_manifest: dict[str, Any] = {
            "request_id": request_id,
            "pool_id": suite_row["pool_id"],
            "suite_id": suite_id,
            "status": "PARTIAL",
            "workload_class": spec.workload_class,
            "dataset": suite_row["dataset"],
            "sample_id": spec.sample_id,
            "source": spec.source,
            "context_length_target": spec.target_context_tokens,
            "model_key": suite["model_key"],
            "model_id": model["model_id"],
            "model_revision": model["revision"],
            "page_size": suite["page_size"],
            "page_budget": suite["page_budget"],
            "skip_layers": suite["skip_layers"],
            "sparse_layers": expected_sparse_layers,
            "dtype": str(dtype).replace("torch.", ""),
            "device": str(device),
            "request_dir": str(final_dir),
            "suite_manifest_sha256": sha256_file(manifest_path),
            "experiment_plan_sha256": PLAN_HASH,
            "source_row_checksum": suite_row["source_row_checksum"],
            "final_input_token_checksum": suite_row["final_input_token_checksum"],
        }
        legacy.upsert_manifest_row(manifest_rows, request_manifest)
        legacy.write_csv(manifest_csv, manifest_rows)
        selector_start = len(state.selector_rows)
        sparse_start = len(state.sparse_dense_rows)
        consumer_start = len(state.consumer_rows)
        status = "FAILED"
        try:
            state.reset_request_buffers()
            generation = legacy.run_one_prompt(
                model_instance,
                tokenizer,
                "",
                request_idx=request_idx,
                state=state,
                device=device,
                decode_steps=int(suite["decode_steps"]),
                input_ids_override=spec.frozen_input_ids,
            )
            packed_events = list(state.packed_events)
            raw_rows = packed_events_to_raw_rows(packed_events)
            normalized_rows, norm_summary = normalize_rows(raw_rows)
            selector_rows = state.selector_rows[selector_start:]
            sparse_rows = state.sparse_dense_rows[sparse_start:]
            consumer_rows = state.consumer_rows[consumer_start:]
            legacy.write_jsonl(attempt_dir / "packed_trace.jsonl", packed_events)
            legacy.write_jsonl(attempt_dir / "raw_trace.jsonl", raw_rows)
            legacy.write_jsonl(attempt_dir / "normalized_trace.jsonl", normalized_rows)
            legacy.write_json(attempt_dir / "normalized_trace_summary.json", norm_summary)
            legacy.write_jsonl(attempt_dir / "generation_outputs.jsonl", [generation])
            legacy.write_csv(attempt_dir / "selector_oracle_comparison.csv", selector_rows)
            legacy.write_csv(attempt_dir / "sparse_dense_output_comparison.csv", sparse_rows)
            legacy.write_csv(attempt_dir / "consumer_set_comparison.csv", consumer_rows)
            report, request_failures = validate(
                raw_rows,
                normalized_rows,
                selector_rows,
                sparse_rows,
                consumer_rows,
                normalized_path=attempt_dir / "normalized_trace.jsonl",
                official_kernel_status=legacy.OFFICIAL_STATUS,
                kernel_parity_status=legacy.KERNEL_PARITY_STATUS,
                tolerance=config.tolerance,
            )
            request_failures.extend(
                legacy.request_structural_failures(
                    raw_rows,
                    generation,
                    SimpleNamespace(
                        decode_steps=suite["decode_steps"],
                        page_budget=suite["page_budget"],
                    ),
                    expected_sparse_layers,
                )
            )
            if request_failures:
                report["failures"] = request_failures
                report["verdict"] = "FAIL"
            status = "COMPLETE_VALID" if report["verdict"] in {"PASS", "PASS WITH WARNINGS"} else "COMPLETE_INVALID"
            legacy.write_json(attempt_dir / "reference_validation_report.json", report)
            legacy.write_jsonl(attempt_dir / "validation_failures.jsonl", request_failures)
            checksums = legacy.request_checksums(attempt_dir)
            legacy.write_json(attempt_dir / "checksums.json", checksums)
            if status == "COMPLETE_VALID":
                if final_dir.exists():
                    raise FileExistsError(final_dir)
                attempt_dir.rename(final_dir)
                demand_counts = [
                    sum(len(pages) for pages in dict(row["kv_head_union_pages"]).values())
                    for row in packed_events
                ]
                request_manifest.update({
                    "status": status,
                    "invalid_reason": "",
                    "input_tokens": generation["input_tokens"],
                    "input_ids_sha256": generation["input_ids_sha256"],
                    "decode_steps": generation["decode_steps"],
                    "prompt_hash": generation["prompt_hash"],
                    "output_hash": generation["output_hash"],
                    "first_eos_position": generation.get("first_eos_position", ""),
                    "generated_repetition_ratio": generation.get("generated_repetition_ratio", ""),
                    "generated_token_ids": json.dumps(generation["generated_token_ids"]),
                    "raw_rows": len(raw_rows),
                    "normalized_rows": len(normalized_rows),
                    "attention_events": len(packed_events),
                    "normalized_trace_checksum": norm_summary.get("checksum", ""),
                    "packed_trace_sha256": checksums.get("packed_trace.jsonl", ""),
                    "raw_trace_sha256": checksums.get("raw_trace.jsonl", ""),
                    "normalized_trace_sha256": checksums.get("normalized_trace.jsonl", ""),
                    "event_demand_max": max(demand_counts, default=0),
                    "seconds": round(time.perf_counter() - request_start, 6),
                })
                print(
                    f"complete_request suite={suite_id} request_id={request_id} pool_id={suite_row['pool_id']} "
                    f"seconds={request_manifest['seconds']} checksum={request_manifest['normalized_trace_checksum']}",
                    flush=True,
                )
            else:
                invalid_dir = out / f"request_{request_idx:03d}.invalid_{os.getpid()}_{int(time.time())}"
                attempt_dir.rename(invalid_dir)
                request_manifest.update({"status": status, "invalid_reason": json.dumps(request_failures, sort_keys=True)[:2000], "request_dir": str(invalid_dir)})
                failures.extend({"suite_id": suite_id, "request_id": request_id, **failure} for failure in request_failures)
        except Exception as error:
            request_manifest.update({"status": "FAILED", "invalid_reason": f"{type(error).__name__}: {error}", "request_dir": str(attempt_dir)})
            failures.append({"suite_id": suite_id, "request_id": request_id, "check": "scale_collection_request", "error": request_manifest["invalid_reason"]})
        legacy.upsert_manifest_row(manifest_rows, request_manifest)
        legacy.write_csv(manifest_csv, manifest_rows)
        legacy.write_jsonl(failures_path, failures)
        if status != "COMPLETE_VALID":
            break
        new_requests += 1
        if max_new_requests is not None and new_requests >= max_new_requests:
            print(f"checkpoint_stop suite={suite_id} new_requests={new_requests}", flush=True)
            break
    summary = {
        "experiment_plan_sha256": PLAN_HASH,
        "suite_id": suite_id,
        "suite_manifest_sha256": sha256_file(manifest_path),
        "requests_requested": len(specs),
        "requests_complete_valid": sum(row.get("status") == "COMPLETE_VALID" for row in manifest_rows),
        "failures": len(failures),
        "model_id": model["model_id"],
        "model_revision": model["revision"],
        "dtype": str(dtype).replace("torch.", ""),
        "input_tokens": suite["input_tokens"],
        "decode_steps": suite["decode_steps"],
        "patched_layers": patched_layers,
        "sparse_layers": expected_sparse_layers,
        "validation_mode": "all_events" if suite["validate_all_events"] else "sampled_strict_events",
        "profile": state.profile,
        "profile_counts": state.profile_counts,
        "host_sync_count": state.host_sync_count,
    }
    legacy.write_json(out_root / "collection_summary.json", summary)
    legacy.write_json(out_root / "collection_profile.json", summary)
    state.close()
    print(
        f"collection_status={'COMPLETE_VALID' if summary['requests_complete_valid'] == len(specs) and not failures else 'INCOMPLETE'} "
        f"suite={suite_id} complete={summary['requests_complete_valid']}/{len(specs)} failures={len(failures)}"
    )
    return 0 if summary["requests_complete_valid"] == len(specs) and not failures else 1


def status(suite_id: str) -> int:
    _, suite = atomic_suite_manifest(suite_id)
    path = TRACES / suite_id / "discovery_trace_manifest.csv"
    rows = legacy.read_csv_if_exists(path)
    complete = [row for row in rows if row.get("status") == "COMPLETE_VALID"]
    invalid = [row for row in rows if row.get("status") != "COMPLETE_VALID"]
    print(f"suite_status suite={suite_id} requested={suite['request_count']} complete={len(complete)} nonvalid={len(invalid)}")
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "prepare":
        prepare_suite(args.suite_id)
        return 0
    if args.command == "status":
        return status(args.suite_id)
    return collect_suite(
        args.suite_id,
        resume=args.resume,
        retry_partial=args.retry_partial,
        max_new_requests=args.max_new_requests,
    )


if __name__ == "__main__":
    raise SystemExit(main())
