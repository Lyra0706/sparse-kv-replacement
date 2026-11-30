"""Collect expanded Quest-reference discovery traces for Experiment 2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
QUEST_REF = ROOT / "analysis" / "quest_reference_trace"
sys.path.insert(0, str(QUEST_REF))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_adapter import QuestReferenceConfig, QuestReferenceState, install_quest_reference_attention, packed_events_to_raw_rows
from normalize_trace import normalize_rows
from trace_writer import JsonlWriter, write_csv, write_json, write_jsonl
from validate_reference import validate, write_summary
from event_builder import trace_checksum


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
OFFICIAL_STATUS = "OFFICIAL_BUILD_NOT_SUPPORTED_IN_CURRENT_ENV"
KERNEL_PARITY_STATUS = "unavailable"


@dataclass
class WorkloadSpec:
    workload_class: str
    sample_id: str
    source: str
    material: str
    instruction: str
    target_context_tokens: int
    frozen_input_ids: Optional[List[int]] = None
    public_metadata: Optional[Dict[str, object]] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Quest-reference discovery traces.")
    parser.add_argument("--output-dir", default="analysis/promotion_regret_characterization/results/discovery_traces")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--workload-source", choices=["auto", "longbench", "fallback_local_template"], default="auto")
    parser.add_argument("--suite-manifest", default="", help="Optional frozen public suite manifest JSON with final_input_ids.")
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--context-lengths", default="1024")
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--page-budget", type=int, default=8)
    parser.add_argument("--skip-layers", type=int, default=26)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Append to an interrupted run and skip completed request IDs in the manifest.")
    parser.add_argument("--retry-partial", action="store_true", help="Retry requests marked PARTIAL, FAILED, or COMPLETE_INVALID.")
    parser.add_argument("--collection-mode", choices=["strict", "fast"], default="strict")
    parser.add_argument("--trace-format", choices=["rows", "packed"], default="rows")
    parser.add_argument("--validation-sample-steps", default="", help="Comma-separated decode steps sampled for strict validation in fast mode.")
    parser.add_argument("--validation-sample-events", default="", help="Comma-separated step:layer event keys sampled for strict validation in fast mode.")
    parser.add_argument("--profile-output", default="", help="Optional JSON path for collector profile counters.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.collection_mode == "fast":
        return main_fast(args)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_trace = out / "raw_discovery_trace.jsonl"
    normalized_trace = out / "normalized_discovery_trace.jsonl"
    manifest_csv = out.parent / "discovery_trace_manifest.csv"
    summary_md = out.parent / "discovery_trace_summary.md"
    report_path = out / "reference_validation_report.json"
    failures_path = out.parent / "validation_failures.jsonl"

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.dtype == "float16" and device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.model_revision, trust_remote_code=False)
    specs, source_status = load_workload_specs(tokenizer, args)
    specs = specs[: args.requests]
    model = load_model(args.model_id, args.model_revision, dtype=dtype, device=device)
    model.eval()

    if raw_trace.exists() and not args.resume:
        print(f"warning: {raw_trace} exists and will be overwritten because --resume was not set")
    trace_writer = AppendJsonlWriter(raw_trace, append=args.resume and raw_trace.exists())
    config = QuestReferenceConfig(
        page_size=args.page_size,
        page_budget=args.page_budget,
        skip_layers=args.skip_layers,
        trace_path=str(raw_trace),
        model_id=args.model_id,
        kernel_parity_status=KERNEL_PARITY_STATUS,
        collection_mode="strict",
        trace_format=args.trace_format,
        profile_enabled=bool(args.profile_output),
        validation_sample_steps=parse_int_list(args.validation_sample_steps),
        validation_sample_event_keys=parse_str_list(args.validation_sample_events),
    )
    state = QuestReferenceState(config=config, trace_writer=trace_writer)
    patched_layers = install_quest_reference_attention(model, state)
    selector_csv = out / "selector_oracle_comparison.csv"
    sparse_csv = out / "sparse_dense_output_comparison.csv"
    consumer_csv = out / "consumer_set_comparison.csv"
    generation_jsonl = out / "generation_outputs.jsonl"
    manifest_rows: List[Dict[str, object]] = read_csv_if_exists(manifest_csv) if args.resume else []
    generation_rows: List[Dict[str, object]] = read_jsonl(generation_jsonl) if args.resume else []
    if args.resume:
        state.selector_rows = read_csv_if_exists(selector_csv)
        state.sparse_dense_rows = read_csv_if_exists(sparse_csv)
        state.consumer_rows = read_csv_if_exists(consumer_csv)
    completed_request_ids = {str(row.get("request_id")) for row in manifest_rows}
    run_error = None

    try:
        for request_idx, spec in enumerate(specs):
            if str(request_idx) in completed_request_ids:
                continue
            prompt = "" if spec.frozen_input_ids is not None else make_prompt_to_target(tokenizer, spec)
            row = run_one_prompt(
                model,
                tokenizer,
                prompt,
                request_idx=request_idx,
                state=state,
                device=device,
                decode_steps=args.decode_steps,
                input_ids_override=spec.frozen_input_ids,
            )
            generation_rows.append(row)
            manifest_rows.append(
                {
                    "request_id": str(request_idx),
                    "valid": True,
                    "invalid_reason": "",
                    "workload_class": spec.workload_class,
                    "sample_id": spec.sample_id,
                    "source": spec.source,
                    "context_length_target": spec.target_context_tokens,
                    "input_tokens": row["input_tokens"],
                    "input_ids_sha256": row.get("input_ids_sha256", ""),
                    "decode_steps": row["decode_steps"],
                    "prompt_hash": row["prompt_hash"],
                    "output_hash": row["output_hash"],
                    "model_id": args.model_id,
                    "model_revision": args.model_revision,
                    "page_size": args.page_size,
                    "page_budget": args.page_budget,
                    "skip_layers": args.skip_layers,
                    "sparse_layers": max(0, patched_layers - args.skip_layers),
                    "dtype": str(dtype).replace("torch.", ""),
                    "device": str(device),
                    "generated_token_ids": json.dumps(row["generated_token_ids"]),
                    **(spec.public_metadata or {}),
                }
            )
            trace_writer.flush()
            write_csv(selector_csv, state.selector_rows)
            write_csv(sparse_csv, state.sparse_dense_rows)
            write_csv(consumer_csv, state.consumer_rows)
            write_jsonl(generation_jsonl, generation_rows)
            write_csv(manifest_csv, manifest_rows)
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
    finally:
        state.close()

    raw_rows = read_jsonl(raw_trace)
    normalized_rows, norm_summary = normalize_rows(raw_rows) if raw_rows else ([], {"checksum": "", "gqa_dedup_ratio": 0.0})
    write_jsonl(normalized_trace, normalized_rows)
    write_json(out / "normalized_trace_summary.json", norm_summary)
    write_csv(selector_csv, state.selector_rows)
    write_csv(sparse_csv, state.sparse_dense_rows)
    write_csv(consumer_csv, state.consumer_rows)
    write_jsonl(generation_jsonl, generation_rows)
    write_csv(manifest_csv, manifest_rows)

    report, failures = validate(
        raw_rows,
        normalized_rows,
        state.selector_rows,
        state.sparse_dense_rows,
        state.consumer_rows,
        normalized_path=normalized_trace,
        official_kernel_status=OFFICIAL_STATUS,
        kernel_parity_status=KERNEL_PARITY_STATUS,
        tolerance=config.tolerance,
    )
    report["discovery_suite"] = {
        "source_status": source_status,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "requests_attempted": len(specs),
        "requests_completed": len(manifest_rows),
        "decode_steps": args.decode_steps,
        "page_size": args.page_size,
        "page_budget": args.page_budget,
        "skip_layers": args.skip_layers,
        "patched_layers": patched_layers,
        "run_error": run_error,
        "raw_trace_checksum": trace_checksum(raw_trace) if raw_trace.exists() else "",
        "normalized_trace_checksum": norm_summary.get("checksum", ""),
    }
    if run_error:
        failures.append({"check": "discovery_closed_loop_decode", "error": run_error})
        report["failures"] = failures
        report["verdict"] = "FAIL"
    write_json(report_path, report)
    write_jsonl(failures_path, failures)
    write_summary(out / "reference_validation_summary.md", report)
    write_summary_md(summary_md, report, manifest_rows, raw_rows, normalized_rows, source_status)
    if args.profile_output:
        write_json(
            args.profile_output,
            {
                "mode": "strict",
                "profile": state.profile,
                "profile_counts": state.profile_counts,
                "host_sync_count": state.host_sync_count,
                "requests_completed": len(manifest_rows),
                "raw_rows": len(raw_rows),
                "normalized_rows": len(normalized_rows),
                "run_error": run_error,
            },
        )

    print(f"verdict={report['verdict']}")
    print(f"requests_completed={len(manifest_rows)}")
    print(f"normalized_trace={normalized_trace}")
    return 0 if report["verdict"] in {"PASS", "PASS WITH WARNINGS"} else 1


def main_fast(args) -> int:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_csv = out.parent / "discovery_trace_manifest.csv"
    summary_md = out.parent / "collection_summary.md"
    failures_path = out.parent / "validation_failures.jsonl"
    combined_raw_trace = out / "raw_discovery_trace.jsonl"
    combined_normalized_trace = out / "normalized_discovery_trace.jsonl"
    combined_generation_jsonl = out / "generation_outputs.jsonl"
    validation_steps = parse_int_list(args.validation_sample_steps)
    requested_validation_events = parse_str_list(args.validation_sample_events)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.dtype == "float16" and device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.model_revision, trust_remote_code=False)
    specs, source_status = load_workload_specs(tokenizer, args)
    specs = select_balanced_specs(specs, args.requests)
    model = load_model(args.model_id, args.model_revision, dtype=dtype, device=device)
    model.eval()

    config = QuestReferenceConfig(
        page_size=args.page_size,
        page_budget=args.page_budget,
        skip_layers=args.skip_layers,
        trace_path=str(combined_raw_trace),
        model_id=args.model_id,
        kernel_parity_status=KERNEL_PARITY_STATUS,
        collection_mode="fast",
        trace_format="packed",
        profile_enabled=bool(args.profile_output),
        validation_sample_steps=validation_steps,
        validation_sample_event_keys=requested_validation_events,
    )
    state = QuestReferenceState(config=config, trace_writer=NullTraceWriter())
    patched_layers = install_quest_reference_attention(model, state)
    expected_sparse_layers = max(0, patched_layers - args.skip_layers)
    if not config.validation_sample_event_keys and not validation_steps:
        config.validation_sample_event_keys = default_validation_event_keys(args.decode_steps, args.skip_layers, patched_layers)

    manifest_rows: List[Dict[str, object]] = read_csv_if_exists(manifest_csv) if args.resume else []
    failures: List[Dict[str, object]] = []
    completed_request_ids = {
        str(row.get("request_id"))
        for row in manifest_rows
        if row.get("status") == "COMPLETE_VALID" and verify_completed_request(out, row)
    }
    generation_rows: List[Dict[str, object]] = []
    combined_raw_rows: List[Dict[str, object]] = []
    combined_normalized_rows: List[Dict[str, object]] = []

    for request_idx, spec in enumerate(specs):
        request_id = str(request_idx)
        final_dir = out / f"request_{request_idx:03d}"
        if request_id in completed_request_ids:
            loaded = load_completed_request(final_dir)
            generation_rows.extend(loaded["generation_rows"])
            combined_raw_rows.extend(loaded["raw_rows"])
            combined_normalized_rows.extend(loaded["normalized_rows"])
            print(f"resume_skip request_id={request_id} path={final_dir}")
            continue
        existing_status = manifest_status(manifest_rows, request_id)
        if existing_status in {"PARTIAL", "FAILED", "COMPLETE_INVALID"} and not args.retry_partial:
            print(f"resume_skip_nonvalid request_id={request_id} status={existing_status} use --retry-partial to retry")
            continue

        attempt_dir = out / f"request_{request_idx:03d}.tmp_{os.getpid()}_{int(time.time())}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        prompt = "" if spec.frozen_input_ids is not None else make_prompt_to_target(tokenizer, spec)
        request_start = time.perf_counter()
        request_status = "FAILED"
        invalid_reason = ""
        request_manifest: Dict[str, object] = {
            "request_id": request_id,
            "status": "PARTIAL",
            "workload_class": spec.workload_class,
            "sample_id": spec.sample_id,
            "source": spec.source,
            "context_length_target": spec.target_context_tokens,
            "model_id": args.model_id,
            "model_revision": args.model_revision,
            "page_size": args.page_size,
            "page_budget": args.page_budget,
            "skip_layers": args.skip_layers,
            "sparse_layers": expected_sparse_layers,
            "dtype": str(dtype).replace("torch.", ""),
            "device": str(device),
            "request_dir": str(final_dir),
            **(spec.public_metadata or {}),
        }
        upsert_manifest_row(manifest_rows, request_manifest)
        write_csv(manifest_csv, manifest_rows)

        selector_start = len(state.selector_rows)
        sparse_start = len(state.sparse_dense_rows)
        consumer_start = len(state.consumer_rows)
        try:
            state.reset_request_buffers()
            row = run_one_prompt(
                model,
                tokenizer,
                prompt,
                request_idx=request_idx,
                state=state,
                device=device,
                decode_steps=args.decode_steps,
                input_ids_override=spec.frozen_input_ids,
            )
            packed_events = list(state.packed_events)
            raw_rows = packed_events_to_raw_rows(packed_events)
            normalized_rows, norm_summary = normalize_rows(raw_rows) if raw_rows else ([], {"checksum": "", "gqa_dedup_ratio": 0.0})
            selector_rows = state.selector_rows[selector_start:]
            sparse_rows = state.sparse_dense_rows[sparse_start:]
            consumer_rows = state.consumer_rows[consumer_start:]
            write_jsonl(attempt_dir / "packed_trace.jsonl", packed_events)
            write_jsonl(attempt_dir / "raw_trace.jsonl", raw_rows)
            write_jsonl(attempt_dir / "normalized_trace.jsonl", normalized_rows)
            write_json(attempt_dir / "normalized_trace_summary.json", norm_summary)
            write_jsonl(attempt_dir / "generation_outputs.jsonl", [row])
            write_csv(attempt_dir / "selector_oracle_comparison.csv", selector_rows)
            write_csv(attempt_dir / "sparse_dense_output_comparison.csv", sparse_rows)
            write_csv(attempt_dir / "consumer_set_comparison.csv", consumer_rows)
            report, request_failures = validate(
                raw_rows,
                normalized_rows,
                selector_rows,
                sparse_rows,
                consumer_rows,
                normalized_path=attempt_dir / "normalized_trace.jsonl",
                official_kernel_status=OFFICIAL_STATUS,
                kernel_parity_status=KERNEL_PARITY_STATUS,
                tolerance=config.tolerance,
            )
            structural_failures = request_structural_failures(raw_rows, row, args, expected_sparse_layers)
            request_failures.extend(structural_failures)
            if request_failures:
                report["failures"] = request_failures
                report["verdict"] = "FAIL"
            request_status = "COMPLETE_VALID" if report["verdict"] in {"PASS", "PASS WITH WARNINGS"} else "COMPLETE_INVALID"
            invalid_reason = "" if request_status == "COMPLETE_VALID" else json.dumps(request_failures, sort_keys=True)[:1000]

            write_json(attempt_dir / "reference_validation_report.json", report)
            write_jsonl(attempt_dir / "validation_failures.jsonl", request_failures)
            checksums = request_checksums(attempt_dir)
            write_json(attempt_dir / "checksums.json", checksums)

            if request_status == "COMPLETE_VALID":
                if final_dir.exists():
                    raise FileExistsError(f"completed request directory already exists: {final_dir}")
                attempt_dir.rename(final_dir)
                request_manifest.update(
                    {
                        "status": request_status,
                        "invalid_reason": "",
                        "input_tokens": row["input_tokens"],
                        "input_ids_sha256": row.get("input_ids_sha256", ""),
                        "decode_steps": row["decode_steps"],
                        "prompt_hash": row["prompt_hash"],
                        "output_hash": row["output_hash"],
                        "first_eos_position": row.get("first_eos_position", ""),
                        "generated_repetition_ratio": row.get("generated_repetition_ratio", ""),
                        "generated_token_ids": json.dumps(row["generated_token_ids"]),
                        "raw_rows": len(raw_rows),
                        "normalized_rows": len(normalized_rows),
                        "attention_events": len(packed_events),
                        "normalized_trace_checksum": norm_summary.get("checksum", ""),
                        "packed_trace_sha256": checksums.get("packed_trace.jsonl", ""),
                        "raw_trace_sha256": checksums.get("raw_trace.jsonl", ""),
                        "normalized_trace_sha256": checksums.get("normalized_trace.jsonl", ""),
                        "seconds": round(time.perf_counter() - request_start, 6),
                        **(spec.public_metadata or {}),
                    }
                )
                generation_rows.append(row)
                combined_raw_rows.extend(raw_rows)
                combined_normalized_rows.extend(normalized_rows)
                print(f"complete_request request_id={request_id} seconds={request_manifest['seconds']} checksum={request_manifest['normalized_trace_checksum']}")
            else:
                invalid_dir = out / f"request_{request_idx:03d}.invalid_{os.getpid()}_{int(time.time())}"
                attempt_dir.rename(invalid_dir)
                request_manifest.update({"status": request_status, "invalid_reason": invalid_reason, "request_dir": str(invalid_dir)})
                failures.extend({"request_id": request_id, **failure} for failure in request_failures)
        except Exception as exc:
            request_status = "FAILED"
            invalid_reason = f"{type(exc).__name__}: {exc}"
            request_manifest.update({"status": request_status, "invalid_reason": invalid_reason, "request_dir": str(attempt_dir)})
            failures.append({"request_id": request_id, "check": "fast_collection_request", "error": invalid_reason})
        upsert_manifest_row(manifest_rows, request_manifest)
        write_csv(manifest_csv, manifest_rows)
        if request_status != "COMPLETE_VALID":
            break

    combined_normalized_rows = sorted(
        combined_normalized_rows,
        key=lambda row: (str(row["request_id"]), int(row["decode_step"]), int(row["layer_id"]), int(row["kv_head_id"]), int(row["logical_page_index"])),
    )
    write_jsonl(combined_raw_trace, combined_raw_rows)
    write_jsonl(combined_normalized_trace, combined_normalized_rows)
    write_jsonl(combined_generation_jsonl, generation_rows)
    combined_checksum = hashlib.sha256(
        "\n".join(json.dumps(row, sort_keys=True) for row in combined_normalized_rows).encode("utf-8")
    ).hexdigest() if combined_normalized_rows else ""
    summary = {
        "source_status": source_status,
        "requests_requested": args.requests,
        "requests_complete_valid": sum(1 for row in manifest_rows if row.get("status") == "COMPLETE_VALID"),
        "manifest_rows": len(manifest_rows),
        "raw_rows": len(combined_raw_rows),
        "normalized_rows": len(combined_normalized_rows),
        "normalized_trace_checksum": combined_checksum,
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "page_size": args.page_size,
        "page_budget": args.page_budget,
        "skip_layers": args.skip_layers,
        "patched_layers": patched_layers,
        "expected_sparse_layers": expected_sparse_layers,
        "validation_sample_steps": validation_steps,
        "validation_sample_event_keys": config.validation_sample_event_keys,
        "profile": state.profile,
        "profile_counts": state.profile_counts,
        "host_sync_count": state.host_sync_count,
    }
    write_json(out.parent / "collection_summary.json", summary)
    write_collection_summary_md(summary_md, summary, manifest_rows, failures)
    write_jsonl(failures_path, failures)
    if args.profile_output:
        write_json(args.profile_output, summary)
    state.close()
    print(f"complete_valid={summary['requests_complete_valid']}")
    print(f"combined_normalized_trace={combined_normalized_trace}")
    return 0 if failures == [] else 1


def load_model(model_id: str, revision: str, *, dtype: torch.dtype, device: torch.device):
    kwargs = {"trust_remote_code": False, "attn_implementation": "eager", "revision": revision}
    if device.type == "cuda":
        kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.to(device)


class AppendJsonlWriter:
    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a" if append else "w", encoding="utf-8")

    def write(self, row: Dict[str, object]) -> None:
        self.handle.write(json.dumps(row, sort_keys=True) + "\n")

    def flush(self) -> None:
        self.handle.flush()

    def close(self) -> None:
        self.flush()
        self.handle.close()


class NullTraceWriter:
    def write(self, row: Dict[str, object]) -> None:
        return None

    def close(self) -> None:
        return None


def parse_int_list(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def default_validation_event_keys(decode_steps: int, skip_layers: int, patched_layers: int) -> List[str]:
    sparse_layers = list(range(int(skip_layers), int(patched_layers)))
    if not sparse_layers or decode_steps <= 0:
        return []
    all_events = [(step, layer) for step in range(int(decode_steps)) for layer in sparse_layers]
    selected = {
        all_events[0],
        all_events[len(all_events) // 2],
        all_events[-1],
    }
    for idx in range(0, len(all_events), 100):
        selected.add(all_events[idx])
    if len(selected) < 4 and len(all_events) > 1:
        selected.add(all_events[min(len(all_events) - 1, 1)])
    return [f"{step}:{layer}" for step, layer in sorted(selected)]


def select_balanced_specs(specs: List[WorkloadSpec], request_count: int) -> List[WorkloadSpec]:
    if request_count < 9:
        return specs[:request_count]
    target_classes = ["single_document_qa", "multi_document_qa", "long_document_summarization"]
    selected: List[WorkloadSpec] = []
    for workload_class in target_classes:
        selected.extend([spec for spec in specs if spec.workload_class == workload_class][:3])
    if len(selected) >= min(request_count, 9):
        return selected[:request_count]
    return specs[:request_count]


def upsert_manifest_row(rows: List[Dict[str, object]], row: Dict[str, object]) -> None:
    request_id = str(row.get("request_id"))
    for idx, existing in enumerate(rows):
        if str(existing.get("request_id")) == request_id:
            rows[idx] = row
            return
    rows.append(row)


def manifest_status(rows: List[Dict[str, object]], request_id: str) -> str:
    for row in rows:
        if str(row.get("request_id")) == str(request_id):
            return str(row.get("status", ""))
    return ""


def request_checksums(directory: Path) -> Dict[str, str]:
    checksums: Dict[str, str] = {}
    for name in [
        "packed_trace.jsonl",
        "raw_trace.jsonl",
        "normalized_trace.jsonl",
        "generation_outputs.jsonl",
        "reference_validation_report.json",
    ]:
        path = directory / name
        if path.exists():
            checksums[name] = trace_checksum(path)
    return checksums


def verify_completed_request(root: Path, row: Dict[str, object]) -> bool:
    request_dir_value = row.get("request_dir") or str(root / f"request_{int(row.get('request_id', 0)):03d}")
    request_dir = Path(request_dir_value)
    if not request_dir.exists():
        return False
    checksums_path = request_dir / "checksums.json"
    if not checksums_path.exists():
        return False
    try:
        checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    for name, expected in checksums.items():
        path = request_dir / name
        if not path.exists() or trace_checksum(path) != expected:
            return False
    return True


def load_completed_request(request_dir: Path) -> Dict[str, List[Dict[str, object]]]:
    return {
        "generation_rows": read_jsonl(request_dir / "generation_outputs.jsonl"),
        "raw_rows": read_jsonl(request_dir / "raw_trace.jsonl"),
        "normalized_rows": read_jsonl(request_dir / "normalized_trace.jsonl"),
    }


def request_structural_failures(raw_rows: List[Dict[str, object]], generation_row: Dict[str, object], args, expected_sparse_layers: int) -> List[Dict[str, object]]:
    failures: List[Dict[str, object]] = []
    decode_steps = {int(row["decode_step"]) for row in raw_rows}
    layers = {int(row["layer_id"]) for row in raw_rows}
    if int(generation_row.get("decode_steps", -1)) != int(args.decode_steps):
        failures.append({"check": "decode_steps", "expected": int(args.decode_steps), "actual": generation_row.get("decode_steps")})
    if decode_steps and (min(decode_steps) != 0 or max(decode_steps) != int(args.decode_steps) - 1 or len(decode_steps) != int(args.decode_steps)):
        failures.append({"check": "decode_step_coverage", "expected": int(args.decode_steps), "actual": sorted(decode_steps)})
    if len(layers) != expected_sparse_layers:
        failures.append({"check": "sparse_layer_coverage", "expected": expected_sparse_layers, "actual": sorted(layers)})
    if any(int(row.get("page_budget", -1)) != int(args.page_budget) for row in raw_rows):
        failures.append({"check": "page_budget_consistency", "expected": int(args.page_budget)})
    if any(str(row.get("trace_semantics")) != "demand_access" for row in raw_rows):
        failures.append({"check": "trace_semantics", "expected": "demand_access"})
    return failures


def write_collection_summary_md(path: Path, summary: Dict[str, object], manifest_rows: List[Dict[str, object]], failures: List[Dict[str, object]]) -> None:
    complete = [row for row in manifest_rows if row.get("status") == "COMPLETE_VALID"]
    classes = sorted({str(row.get("workload_class", "")) for row in complete})
    lengths = sorted({int(float(row.get("input_tokens", 0))) for row in complete if row.get("input_tokens", "") != ""})
    lines = [
        "# Collection Summary V2",
        "",
        "## Status",
        "",
        f"- Complete valid requests: {len(complete)}",
        f"- Manifest rows: {len(manifest_rows)}",
        f"- Workload classes represented: `{classes}`",
        f"- Input token lengths: `{lengths}`",
        f"- Raw rows: {summary['raw_rows']}",
        f"- Normalized rows: {summary['normalized_rows']}",
        f"- Combined normalized checksum: `{summary['normalized_trace_checksum']}`",
        "",
        "## Configuration",
        "",
        f"- Model: `{summary['model_id']}` revision `{summary['model_revision']}`",
        f"- Page size: {summary['page_size']}",
        f"- Page budget: {summary['page_budget']}",
        f"- Skip layers: {summary['skip_layers']}",
        f"- Patched layers: {summary['patched_layers']}",
        f"- Expected sparse layers: {summary['expected_sparse_layers']}",
        f"- Validation sample steps: `{summary['validation_sample_steps']}`",
        f"- Validation sample event keys: `{summary.get('validation_sample_event_keys', [])}`",
        "",
        "## Interpretation",
        "",
        "This is a Quest-reference trace-collection report only. Collector timing is not a Quest-kernel or serving-system performance claim.",
    ]
    if failures:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- `{item.get('check', 'unknown')}`: `{json.dumps(item, sort_keys=True)}`" for item in failures[:20])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one_prompt(
    model,
    tokenizer,
    prompt: str,
    *,
    request_idx: int,
    state: QuestReferenceState,
    device: torch.device,
    decode_steps: int,
    input_ids_override: Optional[List[int]] = None,
):
    t0 = time.perf_counter()
    encoded = None if input_ids_override is not None else tokenizer(prompt, return_tensors="pt", truncation=False)
    state.add_profile("tokenizer_input_seconds", time.perf_counter() - t0)
    if input_ids_override is None:
        input_ids = encoded.input_ids.to(device)
        prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        input_ids_sha256 = hashlib.sha256(json.dumps(input_ids[0].tolist(), separators=(",", ":")).encode("utf-8")).hexdigest()
    else:
        input_ids = torch.tensor([input_ids_override], dtype=torch.long, device=device)
        input_ids_sha256 = hashlib.sha256(json.dumps([int(item) for item in input_ids_override], separators=(",", ":")).encode("utf-8")).hexdigest()
        prompt_hash = input_ids_sha256[:16]
    state.current_request_id = str(request_idx)
    state.current_prompt_hash = prompt_hash
    state.current_decode_step = -1
    first_eos_position = None
    with torch.inference_mode():
        t0 = time.perf_counter()
        outputs = model(input_ids=input_ids, use_cache=True)
        state.add_profile("prefill_seconds", time.perf_counter() - t0)
        past = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated = []
        decode_t0 = time.perf_counter()
        for step in range(decode_steps):
            if tuple(next_token.shape) != (1, 1):
                raise ValueError(f"cached decode expected input_ids shape (1, 1), got {tuple(next_token.shape)}")
            generated.append(int(next_token.item()))
            state.host_sync_count += 1
            if first_eos_position is None and getattr(tokenizer, "eos_token_id", None) is not None and generated[-1] == tokenizer.eos_token_id:
                first_eos_position = step
            state.current_decode_step = step
            outputs = model(input_ids=next_token, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
            if past is None:
                raise ValueError("cached decode expected past_key_values, got None")
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        state.add_profile("decode_seconds", time.perf_counter() - decode_t0)
    decoded = tokenizer.decode(generated, skip_special_tokens=False)
    repetition_ratio = 0.0
    if generated:
        repetition_ratio = 1.0 - (len(set(generated)) / len(generated))
    return {
        "request_id": str(request_idx),
        "prompt_hash": prompt_hash,
        "input_ids_sha256": input_ids_sha256,
        "input_tokens": int(input_ids.shape[1]),
        "decode_steps": int(decode_steps),
        "generated_token_ids": generated,
        "generated_text": decoded,
        "output_hash": hashlib.sha256(json.dumps(generated).encode("utf-8")).hexdigest()[:16],
        "first_eos_position": "" if first_eos_position is None else int(first_eos_position),
        "generated_repetition_ratio": repetition_ratio,
    }


def load_workload_specs(tokenizer, args) -> tuple[List[WorkloadSpec], Dict[str, object]]:
    lengths = [int(item.strip()) for item in args.context_lengths.split(",") if item.strip()]
    if args.suite_manifest:
        specs = load_suite_manifest_specs(Path(args.suite_manifest))
        return specs, {"source": "longbench_public_manifest", "status": "loaded", "manifest_path": args.suite_manifest}
    if args.workload_source in {"auto", "longbench"}:
        try:
            specs = load_longbench_specs(lengths)
            if specs:
                return specs, {"source": "longbench", "status": "loaded"}
        except Exception as exc:
            if args.workload_source == "longbench":
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
        else:
            fallback_reason = "no rows loaded"
    else:
        fallback_reason = "explicit fallback_local_template"
    specs = fallback_specs(lengths)
    return specs, {"source": "fallback_local_template", "status": "used", "reason": fallback_reason}


def load_suite_manifest_specs(path: Path) -> List[WorkloadSpec]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    specs: List[WorkloadSpec] = []
    for row in payload.get("requests", []):
        input_ids = [int(item) for item in row["final_input_ids"]]
        public_metadata = {
            "dataset": row.get("dataset", ""),
            "public_id": row.get("public_id", ""),
            "source_row_index": row.get("source_row_index", ""),
            "source_row_checksum": row.get("source_row_checksum", ""),
            "prompt_template_checksum": row.get("prompt_template_checksum", ""),
            "original_formatted_token_length": row.get("original_formatted_token_length", ""),
            "final_input_token_checksum": row.get("final_input_token_checksum", ""),
            "formatted_prompt_sha256": row.get("formatted_prompt_sha256", ""),
            "final_prompt_text_sha256": row.get("final_prompt_text_sha256", ""),
            "question_instruction_survived": row.get("question_instruction_survived", ""),
        }
        specs.append(
            WorkloadSpec(
                workload_class=str(row.get("workload_class", "unknown")),
                sample_id=f"{row.get('dataset', 'unknown')}:{row.get('public_id', row.get('request_id', 'unknown'))}",
                source=str(row.get("source", "longbench_public_v1")),
                material="",
                instruction="",
                target_context_tokens=int(row.get("target_context_tokens", len(input_ids))),
                frozen_input_ids=input_ids,
                public_metadata=public_metadata,
            )
        )
    return specs


def load_longbench_specs(lengths: Sequence[int]) -> List[WorkloadSpec]:
    from datasets import load_dataset

    configs = [
        ("single_document_qa", "qasper", "Qasper"),
        ("multi_document_qa", "hotpotqa", "HotpotQA"),
        ("long_document_summarization", "gov_report", "GovReport"),
    ]
    specs: List[WorkloadSpec] = []
    for workload_class, config, label in configs:
        dataset = load_dataset("THUDM/LongBench", config, split="test")
        for target in lengths:
            taken = 0
            for idx, item in enumerate(dataset):
                context = str(item.get("context", ""))
                question = str(item.get("input", item.get("question", "Summarize the material.")))
                if not context.strip():
                    continue
                specs.append(
                    WorkloadSpec(
                        workload_class=workload_class,
                        sample_id=f"{label}:{idx}:target{target}",
                        source=f"THUDM/LongBench:{config}",
                        material=context,
                        instruction=question,
                        target_context_tokens=target,
                    )
                )
                taken += 1
                if taken >= 3:
                    break
    return specs


def fallback_specs(lengths: Sequence[int]) -> List[WorkloadSpec]:
    base = {
        "single_document_qa": (
            "A technical report describes a storage hierarchy with GPU HBM, CPU DRAM, sparse attention pages, page tables, and logical content identifiers. "
            "The report repeatedly contrasts demand access with persistent cache residence and gives examples where a page is fetched for one attention event but is not useful later. ",
            "Answer the question: why can demand fetch and long-term HBM residence be different decisions?",
        ),
        "multi_document_qa": (
            "Document A discusses cache admission. Document B discusses victim selection. Document C lists sparse attention page scores. "
            "Across the documents, some pages are touched once for verification while others are reused across many decode positions. ",
            "Using all documents, identify which pages should be retained and which should be bypassed.",
        ),
        "long_document_summarization": (
            "This long meeting transcript covers model serving, page budgets, generated key-value writes, current-event demand protection, and oracle decomposition. "
            "Participants revisit the same definitions in different sections while many implementation details appear only once. ",
            "Summarize the main engineering risks and research hypotheses.",
        ),
    }
    specs: List[WorkloadSpec] = []
    for target in lengths:
        for workload_class, (material, instruction) in base.items():
            for idx in range(4):
                specs.append(
                    WorkloadSpec(
                        workload_class=workload_class,
                        sample_id=f"fallback_{workload_class}_{idx}_target{target}",
                        source="fallback_local_template",
                        material=material + f" Section marker {idx}. ",
                        instruction=instruction,
                        target_context_tokens=target,
                    )
                )
    return specs


def make_prompt_to_target(tokenizer, spec: WorkloadSpec) -> str:
    prefix = "Material:\n"
    suffix = f"\n\nQuestion or instruction:\n{spec.instruction}\n\nAnswer:"
    material = spec.material.strip() + "\n"
    prompt = prefix + material + suffix
    while len(tokenizer(prompt, add_special_tokens=False).input_ids) < spec.target_context_tokens:
        material += spec.material.strip() + "\n"
        prompt = prefix + material + suffix
    suffix_ids = tokenizer(suffix, add_special_tokens=False).input_ids
    material_ids = tokenizer(prefix + material, add_special_tokens=False).input_ids
    material_budget = max(1, spec.target_context_tokens - len(suffix_ids))
    ids = material_ids[:material_budget] + suffix_ids
    return tokenizer.decode(ids, skip_special_tokens=False)


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv_if_exists(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary_md(path: Path, report: Dict[str, object], manifest_rows, raw_rows, normalized_rows, source_status) -> None:
    classes = sorted({row["workload_class"] for row in manifest_rows})
    lengths = sorted({int(row["input_tokens"]) for row in manifest_rows})
    lines = [
        "# Discovery Trace Summary",
        "",
        f"- Verdict: `{report['verdict']}`",
        f"- Source status: `{json.dumps(source_status, sort_keys=True)}`",
        f"- Requests completed: {len(manifest_rows)}",
        f"- Workload classes: `{classes}`",
        f"- Actual input token lengths: `{lengths}`",
        f"- Raw rows: {len(raw_rows)}",
        f"- Normalized rows: {len(normalized_rows)}",
        f"- Normalized checksum: `{report['discovery_suite']['normalized_trace_checksum']}`",
        f"- Page size: {report['discovery_suite']['page_size']}",
        f"- Page budget: {report['discovery_suite']['page_budget']}",
        f"- Skip layers: {report['discovery_suite']['skip_layers']}",
        "",
        "This suite is for promotion-regret characterization only. It is not a latency, throughput, or Quest-kernel benchmark.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
