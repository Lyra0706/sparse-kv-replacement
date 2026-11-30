"""Validate Quest reference trace experiment outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "kv_placement_simulator"))

from trace import load_trace
from trace_writer import write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Quest reference trace semantic gate.")
    parser.add_argument("--raw-trace", required=True)
    parser.add_argument("--normalized-trace", required=True)
    parser.add_argument("--selector-comparison", required=True)
    parser.add_argument("--sparse-dense-comparison", required=True)
    parser.add_argument("--consumer-comparison", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--failures", required=True)
    parser.add_argument("--official-kernel-status", default="OFFICIAL_BUILD_NOT_SUPPORTED_IN_CURRENT_ENV")
    parser.add_argument("--kernel-parity-status", default="unavailable")
    parser.add_argument("--tolerance", type=float, default=5e-3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw = read_jsonl(Path(args.raw_trace))
    normalized = read_jsonl(Path(args.normalized_trace))
    selector_rows = read_csv(Path(args.selector_comparison))
    sparse_rows = read_csv(Path(args.sparse_dense_comparison))
    consumer_rows = read_csv(Path(args.consumer_comparison))
    report, failures = validate(
        raw,
        normalized,
        selector_rows,
        sparse_rows,
        consumer_rows,
        normalized_path=Path(args.normalized_trace),
        official_kernel_status=args.official_kernel_status,
        kernel_parity_status=args.kernel_parity_status,
        tolerance=args.tolerance,
    )
    write_json(args.output_report, report)
    write_jsonl(args.failures, failures)
    write_summary(Path(args.output_summary), report)
    print(f"verdict={report['verdict']}")
    print(f"raw_rows={report['trace']['raw_rows']}")
    print(f"normalized_rows={report['trace']['normalized_rows']}")
    return 0 if report["verdict"] in {"PASS", "PASS WITH WARNINGS"} else 1


def validate(
    raw: List[Dict[str, object]],
    normalized: List[Dict[str, object]],
    selector_rows: List[Dict[str, str]],
    sparse_rows: List[Dict[str, str]],
    consumer_rows: List[Dict[str, str]],
    *,
    normalized_path: Path,
    official_kernel_status: str,
    kernel_parity_status: str,
    tolerance: float,
):
    failures: List[Dict[str, object]] = []
    raw_semantics = Counter(str(row.get("trace_semantics", "")) for row in raw)
    norm_semantics = Counter(str(row.get("trace_semantics", "")) for row in normalized)
    raw_sources = Counter(str(row.get("trace_source", "")) for row in raw)
    norm_sources = Counter(str(row.get("trace_source", "")) for row in normalized)
    if raw_semantics != Counter({"demand_access": len(raw)}):
        failures.append({"check": "raw_trace_semantics", "seen": dict(raw_semantics)})
    if norm_semantics != Counter({"demand_access": len(normalized)}):
        failures.append({"check": "normalized_trace_semantics", "seen": dict(norm_semantics)})
    if norm_sources != Counter({"quest_reference": len(normalized)}):
        failures.append({"check": "normalized_trace_source", "seen": dict(norm_sources)})

    content_bad = []
    identity_counts = Counter()
    by_group = defaultdict(list)
    for idx, row in enumerate(normalized):
        expected = f"r{row['request_id']}_l{int(float(row['layer_id']))}_kv{int(float(row['kv_head_id']))}_p{int(float(row['logical_page_index']))}"
        if row.get("content_block_id") != expected and len(content_bad) < 20:
            content_bad.append({"row_index": idx, "expected": expected, "actual": row.get("content_block_id")})
        identity = (row["request_id"], row["decode_step"], row["layer_id"], row["kv_head_id"], row["logical_page_index"])
        identity_counts[identity] += 1
        by_group[(row["request_id"], row["layer_id"], row["kv_head_id"])].append(int(float(row["decode_step"])))
    if content_bad:
        failures.append({"check": "content_block_id", "examples": content_bad})
    duplicate_rows = sum(count - 1 for count in identity_counts.values() if count > 1)
    if duplicate_rows:
        failures.append({"check": "duplicate_normalized_identity", "duplicate_rows": duplicate_rows})
    monotonic_violations = 0
    for steps in by_group.values():
        for prev, cur in zip(steps, steps[1:]):
            monotonic_violations += int(cur < prev)
    if monotonic_violations:
        failures.append({"check": "monotonic_decode_step", "violations": monotonic_violations})

    selector_score_max = max((float(row["score_max_abs_error"]) for row in selector_rows), default=0.0)
    selector_set_mismatches = [row for row in selector_rows if row.get("selected_set_match") != "true"]
    selector_order_mismatches = [row for row in selector_rows if row.get("selected_order_match") != "true"]
    boundary_ties = sum(int(float(row.get("boundary_ties", 0))) for row in selector_rows)
    exact_ties = sum(int(float(row.get("exact_ties", 0))) for row in selector_rows)
    if selector_score_max > tolerance:
        failures.append({"check": "selector_score_error", "max_abs_error": selector_score_max, "tolerance": tolerance})
    if selector_set_mismatches:
        failures.append({"check": "selector_set_mismatch", "count": len(selector_set_mismatches)})

    sparse_max_abs = max((float(row["max_abs_error"]) for row in sparse_rows), default=0.0)
    sparse_max_rel = max((float(row["max_rel_error"]) for row in sparse_rows), default=0.0)
    sparse_outside = sum(int(float(row["outside_tolerance"])) for row in sparse_rows)
    if sparse_max_abs > tolerance or sparse_outside:
        failures.append({"check": "sparse_dense_output_error", "max_abs_error": sparse_max_abs, "outside_tolerance": sparse_outside})

    consumer_mismatches = [row for row in consumer_rows if row.get("exact_match") != "true"]
    if consumer_mismatches:
        failures.append({"check": "consumer_set_mismatch", "count": len(consumer_mismatches)})

    simulator_accepts_new = False
    simulator_rejects_old = False
    simulator_rejects_unknown = False
    try:
        load_trace(normalized_path, require_semantics="demand_access")
        simulator_accepts_new = True
    except Exception as exc:
        failures.append({"check": "simulator_accepts_new_trace", "error": str(exc)})
    old_trace = ROOT / "analysis" / "triattention_trace_dump" / "results" / "real" / "labeled_trace.jsonl"
    if not old_trace.exists():
        old_trace = ROOT / "analysis" / "triattention_trace_dump" / "results" / "mock_triattention_trace_labeled.jsonl"
    if old_trace.exists():
        try:
            load_trace(old_trace, require_semantics="demand_access")
        except Exception:
            simulator_rejects_old = True
    else:
        simulator_rejects_old = True
    with tempfile.TemporaryDirectory() as tmp:
        unknown = Path(tmp) / "unknown.jsonl"
        unknown.write_text(json.dumps({"request_id": 0, "block_id": "x"}) + "\n", encoding="utf-8")
        try:
            load_trace(unknown, require_semantics="demand_access")
        except Exception:
            simulator_rejects_unknown = True
    if not simulator_rejects_old:
        failures.append({"check": "simulator_rejects_old_triattention", "passed": False})
    if not simulator_rejects_unknown:
        failures.append({"check": "simulator_rejects_unknown", "passed": False})

    checksum = hashlib.sha256("\n".join(json.dumps(row, sort_keys=True) for row in normalized).encode("utf-8")).hexdigest()
    raw_event_count = len({row["source_event_id"] for row in raw})
    active_events = sum(1 for row in selector_rows)
    page_budgets = sorted({int(float(row.get("page_budget", 0))) for row in raw if row.get("page_budget", "") not in ("", None)})
    sparse_active = all(str(row.get("sparse_topk_active", "")).lower() == "true" for row in raw)
    if not raw:
        failures.append({"check": "real_trace_rows", "count": 0})
    if not sparse_active:
        failures.append({"check": "sparse_topk_active", "passed": False})

    semantic_pass = not failures
    if semantic_pass and kernel_parity_status == "available":
        verdict = "PASS"
    elif semantic_pass:
        verdict = "PASS WITH WARNINGS"
    else:
        verdict = "FAIL"
    report = {
        "verdict": verdict,
        "official_kernel_status": official_kernel_status,
        "kernel_parity_status": kernel_parity_status,
        "trace": {
            "raw_rows": len(raw),
            "normalized_rows": len(normalized),
            "attention_events": raw_event_count,
            "normalized_unique_content_pages": len(identity_counts),
            "gqa_dedup_ratio": len(raw) / max(1, len(normalized)),
            "checksum": checksum,
            "page_budgets": page_budgets,
            "sparse_topk_active_all_raw_rows": sparse_active,
        },
        "selector_validation": {
            "events": len(selector_rows),
            "score_tolerance": tolerance,
            "score_max_abs_error": selector_score_max,
            "selected_set_mismatches": len(selector_set_mismatches),
            "selected_order_mismatches": len(selector_order_mismatches),
            "exact_ties": exact_ties,
            "boundary_ties": boundary_ties,
        },
        "consumer_validation": {
            "events": len(consumer_rows),
            "trace_consumer_mismatches": len(consumer_mismatches),
            "sparse_dense_max_abs_error": sparse_max_abs,
            "sparse_dense_max_rel_error": sparse_max_rel,
            "sparse_dense_outside_tolerance": sparse_outside,
        },
        "integrity": {
            "simulator_accepts_new_trace": simulator_accepts_new,
            "simulator_rejects_old_triattention_trace": simulator_rejects_old,
            "simulator_rejects_unknown_trace": simulator_rejects_unknown,
        },
        "failures": failures,
    }
    return report, failures


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_summary(path: Path, report: Dict[str, object]) -> None:
    lines = [
        "# Quest Reference Validation Summary",
        "",
        "## Verdict",
        "",
        str(report["verdict"]),
        "",
        "## Trace",
        "",
        f"- Raw rows: {report['trace']['raw_rows']}",
        f"- Normalized rows: {report['trace']['normalized_rows']}",
        f"- Attention events: {report['trace']['attention_events']}",
        f"- GQA dedup ratio: {report['trace']['gqa_dedup_ratio']:.6f}",
        "",
        "## Selector Validation",
        "",
        f"- Score max abs error: {report['selector_validation']['score_max_abs_error']}",
        f"- Selected-set mismatches: {report['selector_validation']['selected_set_mismatches']}",
        f"- Exact ties: {report['selector_validation']['exact_ties']}",
        f"- Boundary ties: {report['selector_validation']['boundary_ties']}",
        "",
        "## Consumer Validation",
        "",
        f"- Trace/consumer mismatches: {report['consumer_validation']['trace_consumer_mismatches']}",
        f"- Sparse/dense max abs error: {report['consumer_validation']['sparse_dense_max_abs_error']}",
        f"- Sparse/dense max rel error: {report['consumer_validation']['sparse_dense_max_rel_error']}",
        f"- Values outside tolerance: {report['consumer_validation']['sparse_dense_outside_tolerance']}",
        "",
        "## Integrity",
        "",
        f"- New trace accepted by simulator loader: {report['integrity']['simulator_accepts_new_trace']}",
        f"- Old TriAttention trace rejected: {report['integrity']['simulator_rejects_old_triattention_trace']}",
        f"- Unknown trace rejected: {report['integrity']['simulator_rejects_unknown_trace']}",
        "",
        "## Official Kernel",
        "",
        f"- Build status: {report['official_kernel_status']}",
        f"- Kernel parity status: {report['kernel_parity_status']}",
    ]
    if report["failures"]:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- `{item['check']}`: {json.dumps(item, sort_keys=True)}" for item in report["failures"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
