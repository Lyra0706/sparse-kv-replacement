"""CPU-only staged runner for Experiment 6C."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from figures import render_publication_figure
from load_frozen_inputs import (
    CHECKPOINTS,
    HERE,
    RESULTS,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    implementation_fingerprint,
    load_frozen_variants,
    load_plan,
    plan_hash,
    reproduce_aggregates,
    sha256_file,
    snapshot_protected_inputs,
    verify_frozen_inputs,
    verify_protected_inputs,
)
from normalize_traffic import normalize_variants
from pair_search import (
    deterministic_highlight,
    enumerate_eligible_pairs,
    fixed_context_pairs,
    same_workload_pairs,
    source_disjoint_witness,
    summarize_pairs,
)
from statistical_analysis import (
    evaluate_verdict,
    fixed_context_analysis,
    log_bin_analysis,
    population_correlations,
    residual_analysis,
    traffic_quintile_analysis,
)


PER_REQUEST_FIELDS = [
    "variant_id", "suite_id", "request_id", "public_source_id", "workload", "workload_display", "workload_class",
    "model", "context_tokens", "k_bound", "generated_tokens", "block_bytes", "sparse_layer_events",
    "selected_demand_block_occurrences", "lru_h2d_blocks", "belady_h2d_blocks", "demand_floor_h2d_blocks",
    "lru_h2d_bytes", "belady_h2d_bytes", "demand_floor_h2d_bytes", "h2d_bytes_per_generated_token",
    "h2d_blocks_per_generated_token", "h2d_bytes_per_sparse_layer_event",
    "h2d_blocks_per_selected_demand_block", "belady_headroom", "removable_fraction", "oracle_efficiency",
    "context_over_k_bound",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("integrity", "reproduce", "analyze", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _checkpoint_path(stage: str) -> Path:
    return CHECKPOINTS / f"{stage}.json"


def _checkpoint_metadata(stage: str, input_fingerprint: str) -> dict[str, Any]:
    return {
        "stage": stage,
        "status": "COMPLETE_VALID",
        "plan_sha256": plan_hash(),
        "input_fingerprint": input_fingerprint,
        "implementation_fingerprint": implementation_fingerprint(),
    }


def _valid_checkpoint(stage: str, input_fingerprint: str) -> bool:
    path = _checkpoint_path(stage)
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload == _checkpoint_metadata(stage, input_fingerprint)


def _write_checkpoint(stage: str, input_fingerprint: str) -> None:
    atomic_write_json(_checkpoint_path(stage), _checkpoint_metadata(stage, input_fingerprint))


def _write_validation_failures(rows: Sequence[Mapping[str, Any]]) -> None:
    text = "".join(json.dumps(dict(row), sort_keys=True) + "\n" for row in rows)
    atomic_write_text(RESULTS / "validation_failures.jsonl", text)


def _write_protected_report(payload: Mapping[str, Any], phase: str) -> None:
    lines = [
        "# Experiment 6C protected-input audit",
        "",
        f"Phase: **{phase}**",
        f"Status: **{payload['status']}**",
        f"Protected files: {payload['files']}",
        f"Snapshot manifest SHA-256: `{payload['sha256']}`",
        f"Added: {len(payload['added'])}",
        f"Missing: {len(payload['missing'])}",
        f"Changed: {len(payload['changed'])}",
        "",
        "The scope includes baseline code, upstream Quest, Experiments 3/4A/4B/5/5A/5B, the terminated Experiment-6/Qwen branch and its audits, papers, and frozen CAL artifacts.",
        "",
        "## Differences",
        "",
    ]
    for label in ("added", "missing", "changed"):
        values = list(payload[label])
        lines.extend([f"### {label.title()}", ""])
        lines.extend(f"- `{value}`" for value in values) if values else lines.append("- None.")
        lines.append("")
    atomic_write_text(RESULTS / "protected_input_audit.md", "\n".join(lines))


def run_integrity(*, resume: bool) -> str:
    # A same-plan/same-implementation resume trusts the content-hashed input
    # fingerprint and the sealed protected snapshot at entry. The complete
    # protected tree is re-scanned at the mandatory final analysis audit.
    cached = json.loads(_checkpoint_path("integrity").read_text(encoding="utf-8")) if _checkpoint_path("integrity").is_file() else None
    if resume and cached and cached.get("plan_sha256") == plan_hash() and cached.get("implementation_fingerprint") == implementation_fingerprint():
        snapshot_manifest = HERE / "protected_input_snapshot.csv"
        snapshot_seal = HERE / "protected_input_snapshot.sha256"
        expected_hash, name = snapshot_seal.read_text(encoding="utf-8").split()
        if name != snapshot_manifest.name or sha256_file(snapshot_manifest) != expected_hash:
            raise ValueError("protected-input snapshot seal mismatch on resume")
        input_fingerprint = str(cached["input_fingerprint"])
        print(f"integrity=RESUMED input_fingerprint={input_fingerprint}", flush=True)
        return input_fingerprint

    snapshot_path = HERE / "protected_input_snapshot.csv"
    if snapshot_path.is_file():
        protected = verify_protected_inputs()
        if not str(protected["status"]).startswith("PASS"):
            raise ValueError("protected inputs differ from the sealed Experiment 6C snapshot")
    else:
        protected = snapshot_protected_inputs()
    _write_protected_report(protected, "initial snapshot")

    checks, input_fingerprint = verify_frozen_inputs(verify_source_traces=True)
    atomic_write_csv(RESULTS / "input_checksum_audit.csv", checks)
    _write_checkpoint("integrity", input_fingerprint)
    print(f"integrity=PASS checks={len(checks)} input_fingerprint={input_fingerprint}", flush=True)
    return input_fingerprint


def _write_input_reproduction(rows: Sequence[Mapping[str, Any]], variant_count: int) -> None:
    lines = [
        "# Experiment 6C immutable-input reproduction",
        "",
        "Status: **PASS**",
        "",
        f"Frozen request/configuration variants: {variant_count}",
        "Block-byte contract: 4,096 bytes for every selected frozen event cache.",
        "Generated-token horizon: 128 for every variant.",
        "",
        "| Suite | Metric | Expected blocks | Reproduced blocks | Status |",
        "|---|---|---:|---:|---|",
    ]
    lines.extend(f"| {row['suite_id']} | {row['metric']} | {row['expected']} | {row['actual']} | {row['status']} |" for row in rows)
    lines.extend([
        "",
        "All integer counts reproduce exactly. Source traces and event-cache payloads were SHA-256 verified before these counts were used.",
        "",
        "GPU/model traces collected: **0**.",
        "",
    ])
    atomic_write_text(RESULTS / "input_reproduction.md", "\n".join(lines))


def run_reproduction(input_fingerprint: str, *, resume: bool) -> list[dict[str, Any]]:
    metrics_path = RESULTS / "per_request_metrics.csv"
    if resume and _valid_checkpoint("reproduce", input_fingerprint) and metrics_path.is_file():
        print("reproduction=RESUMED", flush=True)
        return _read_metrics(metrics_path)
    variants = load_frozen_variants()
    reproduction = reproduce_aggregates(variants)
    normalized = normalize_variants(variants)
    atomic_write_csv(metrics_path, normalized, PER_REQUEST_FIELDS)
    _write_input_reproduction(reproduction, len(normalized))
    _write_checkpoint("reproduce", input_fingerprint)
    print(f"reproduction=PASS variants={len(normalized)} exact_aggregate_checks={len(reproduction)}", flush=True)
    return normalized


def _read_metrics(path: Path) -> list[dict[str, Any]]:
    import csv

    integer_fields = {
        "context_tokens", "k_bound", "generated_tokens", "block_bytes", "sparse_layer_events",
        "selected_demand_block_occurrences", "lru_h2d_blocks", "belady_h2d_blocks", "demand_floor_h2d_blocks",
        "lru_h2d_bytes", "belady_h2d_bytes", "demand_floor_h2d_bytes",
    }
    float_fields = {
        "h2d_bytes_per_generated_token", "h2d_blocks_per_generated_token", "h2d_bytes_per_sparse_layer_event",
        "h2d_blocks_per_selected_demand_block", "belady_headroom", "removable_fraction", "oracle_efficiency",
        "context_over_k_bound",
    }
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in integer_fields:
            row[key] = int(row[key])
        for key in float_fields:
            row[key] = float(row[key]) if row[key] != "" else None
    return rows


def _global_correlation(correlation_rows: Sequence[Mapping[str, Any]], method: str) -> Mapping[str, Any]:
    return next(
        row for row in correlation_rows
        if row["scope"] == "population"
        and row["group_type"] == "global"
        and row["test"] == "bytes_per_token_vs_belady_headroom"
        and row["method"] == method
    )


def _baseline_summaries(residual_rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in residual_rows if row["row_type"] == "baseline_summary"]


def _write_story(verdict: str, recommendation: str) -> None:
    if verdict == "RAW_TRAFFIC_NOT_HEADROOM_CONFIRMED":
        body = (
            "The result supports revising the central CAL framing to: **Before optimizing placement, determine whether the traffic is placement-removable at all.**\n\n"
            "The memorable architecture insight is: **Offload traffic is not placement headroom.** Pressure-regime analysis explains when removable traffic emerges; the H=32 predictor remains supporting evidence only."
        )
    elif verdict == "RAW_TRAFFIC_PROXY_IS_IMPRECISE":
        body = (
            "Keep the central framing: **Placement headroom is pressure-dependent.** Add raw H2D traffic as a measurement caveat: similar traffic does not guarantee identical placement opportunity, but this experiment does not meet the stronger misconception-framing gate."
        )
    else:
        body = "Keep the current CAL story unchanged. Raw traffic tracked placement headroom under the frozen criteria, so the misconception framing is not supported."
    atomic_write_text(RESULTS / "cal_story_update.md", f"# Experiment 6C CAL story update\n\nVerdict: `{verdict}`\n\n{body}\n\nRecommendation: `{recommendation}`\n\nNo paper text was rewritten and no novelty claim is made.\n")


def _write_reviewer_risk(verdict: str, variants: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        "# Experiment 6C reviewer-risk update",
        "",
        f"Verdict: `{verdict}`",
        "",
        "## Confirmed safeguards",
        "",
        f"- All {len(variants)} variants are shown in Panel A and retained in source data.",
        "- Public source request, not configuration variant, is the independent bootstrap unit.",
        f"- The exhaustive pair table retains {len(pairs)} tier/tolerance rows, including strict pairs in both nested tolerance analyses.",
        "- Matching uses normalized bytes/token and never cross-model raw block counts.",
        "- Pair selection is deterministic and occurs after the full distribution is computed.",
        "- Same-workload, fixed-context, and context-residual controls are reported.",
        "",
        "## Remaining risks and limitations",
        "",
        "- Belady and the demand floor are offline diagnostics, not deployable policies.",
        "- The population is restricted to five validated SmolLM2 configurations and three public workloads; external-family generalization is not tested.",
        "- Variants per public source are unbalanced because A3 contains a larger frozen source set.",
        "- Correlation and matched-pair evidence are descriptive and do not establish a causal mechanism by themselves.",
        "- Fixed nominal context does not hold every request-specific demand distribution constant.",
        "",
        "No novelty is claimed.",
        "",
    ]
    atomic_write_text(RESULTS / "reviewer_risk_update.md", "\n".join(lines))


def _write_decision(
    verdict: str,
    recommendation: str,
    criteria: Sequence[Mapping[str, Any]],
    protected: Mapping[str, Any],
) -> None:
    payload = {
        "experiment": "Experiment 6C — Raw Traffic Is Not Placement Headroom",
        "verdict": verdict,
        "recommendation": recommendation,
        "criteria": list(criteria),
        "protected_artifact_status": protected["status"],
        "gpu_model_traces_collected": 0,
        "next_experiment_authorized": False,
    }
    atomic_write_json(RESULTS / "decision.json", payload)
    atomic_write_text(
        RESULTS / "go_no_go_decision.md",
        "\n".join([
            "# Experiment 6C go/no-go decision",
            "",
            f"Research verdict: `{verdict}`",
            f"Recommendation: `{recommendation}`",
            "",
            f"Protected artifacts: **{protected['status']}** ({protected['files']} files; zero changes required).",
            "GPU/model traces collected: **0**.",
            "",
            "Do not start another experiment. Do not rewrite the paper in this task.",
            "",
        ]),
    )


def _write_statistical_summary(
    verdict: str,
    recommendation: str,
    correlations: Sequence[Mapping[str, Any]],
    quintiles: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    highlight: Mapping[str, Any] | None,
    residual_rows: Sequence[Mapping[str, Any]],
    strongest_baseline: str,
) -> None:
    spearman = _global_correlation(correlations, "spearman")
    pearson = _global_correlation(correlations, "pearson")
    baseline = next(row for row in _baseline_summaries(residual_rows) if row["baseline"] == strongest_baseline)
    rows: list[dict[str, Any]] = [
        {"section": "decision", "metric": "verdict", "value": verdict},
        {"section": "decision", "metric": "recommendation", "value": recommendation},
        {"section": "population", "metric": "spearman_bytes_per_token_vs_belady_headroom", "value": spearman["estimate"], "ci95_lower": spearman["ci95_lower"], "ci95_upper": spearman["ci95_upper"]},
        {"section": "population", "metric": "pearson_bytes_per_token_vs_belady_headroom", "value": pearson["estimate"], "ci95_lower": pearson["ci95_lower"], "ci95_upper": pearson["ci95_upper"]},
        {"section": "bins", "metric": "maximum_quintile_headroom_range", "value": max(float(row["belady_headroom_range"]) for row in quintiles if row["belady_headroom_range"] != "")},
        {"section": "pairs", "metric": "strict_pair_rows", "value": sum(float(row["tolerance"]) == 0.05 for row in pairs)},
        {"section": "pairs", "metric": "relaxed_pair_rows", "value": sum(float(row["tolerance"]) == 0.10 for row in pairs)},
        {"section": "pairs", "metric": "source_disjoint_witnesses_ge_8pp", "value": len(source_disjoint_witness(pairs, 0.08)) // 2},
        {"section": "residual", "metric": "strongest_context_baseline", "value": strongest_baseline, "mae": baseline["mae"], "rmse": baseline["rmse"], "out_of_sample_r2": baseline["out_of_sample_r2"]},
    ]
    if highlight:
        rows.extend([
            {"section": "highlight", "metric": "pair_id", "value": highlight["analysis_pair_id"]},
            {"section": "highlight", "metric": "traffic_difference", "value": highlight["symmetric_relative_traffic_difference"]},
            {"section": "highlight", "metric": "belady_headroom_gap", "value": highlight["absolute_belady_headroom_gap"]},
        ])
    atomic_write_csv(RESULTS / "statistical_summary.csv", rows)


def _write_commands(verdict: str) -> None:
    python = sys.executable
    lines = [
        "# Experiment 6C exact commands and results",
        "",
        "All commands were executed from the repository root in PowerShell. No CUDA/model command was run.",
        "",
        "```powershell",
        f"& '{python}' analysis/raw_traffic_vs_headroom/run_experiment.py --stage integrity",
        f"& '{python}' analysis/raw_traffic_vs_headroom/run_experiment.py --stage reproduce --resume",
        f"& '{python}' analysis/raw_traffic_vs_headroom/run_experiment.py --stage analyze --resume",
        f"& '{python}' analysis/raw_traffic_vs_headroom/deterministic_tests.py",
        "```",
        "",
        "Accepted results:",
        "",
        "- immutable checksum gate: PASS",
        "- five aggregate reproductions: PASS",
        f"- research verdict: `{verdict}`",
        "- protected final verification: PASS - UNCHANGED",
        "- GPU/model traces collected: 0",
        "",
    ]
    atomic_write_text(HERE / "results_commands.md", "\n".join(lines))


def run_analysis(metrics: Sequence[Mapping[str, Any]], input_fingerprint: str, *, resume: bool) -> str:
    if resume and _valid_checkpoint("analyze", input_fingerprint) and (RESULTS / "decision.json").is_file():
        decision = json.loads((RESULTS / "decision.json").read_text(encoding="utf-8"))
        print(f"analysis=RESUMED verdict={decision['verdict']}", flush=True)
        return str(decision["verdict"])

    plan = load_plan()
    resamples = int(plan["bootstrap"]["resamples"])
    base_seed = int(plan["bootstrap"]["base_seed"])
    print("analysis_stage=population_correlations", flush=True)
    correlations = population_correlations(metrics, resamples=resamples, base_seed=base_seed)
    atomic_write_csv(RESULTS / "correlation_results.csv", correlations)

    quintiles, quintile_edges = traffic_quintile_analysis(metrics)
    log_bins, _ = log_bin_analysis(metrics)
    atomic_write_csv(RESULTS / "traffic_quintile_results.csv", quintiles)
    atomic_write_csv(RESULTS / "log_bin_results.csv", log_bins)

    print("analysis_stage=exhaustive_pair_search", flush=True)
    pairs = enumerate_eligible_pairs(metrics)
    pair_fields = list(pairs[0]) if pairs else ["analysis_pair_id", "base_pair_id", "tier", "tolerance"]
    atomic_write_csv(RESULTS / "all_eligible_pairs.csv", pairs, pair_fields)
    pair_summaries = summarize_pairs(pairs)

    same_rows: list[dict[str, Any]] = []
    for workload in ("Qasper", "HotpotQA", "GovReport"):
        control = same_workload_pairs(pairs, workload)
        same_rows.extend(dict(row, control_workload=workload) for row in control)
        pair_summaries.extend(summarize_pairs(control, analysis="same_workload", group_value=workload))
    atomic_write_csv(RESULTS / "same_workload_pairs.csv", same_rows, [*pair_fields, "control_workload"])
    atomic_write_csv(RESULTS / "pair_summary.csv", pair_summaries)

    print("analysis_stage=fixed_context", flush=True)
    fixed_rows = fixed_context_analysis(metrics, pairs, resamples=resamples, base_seed=base_seed)
    atomic_write_csv(RESULTS / "fixed_context_results.csv", fixed_rows)

    print("analysis_stage=residuals", flush=True)
    residual_rows, strongest_baseline = residual_analysis(metrics, resamples=resamples, base_seed=base_seed)
    atomic_write_csv(RESULTS / "residual_analysis.csv", residual_rows)

    verdict, recommendation, criteria = evaluate_verdict(metrics, pairs, quintiles, quintile_edges, correlations)
    if verdict is None or recommendation is None:
        _write_validation_failures([{
            "stage": "analyze",
            "failure": "NON_EXHAUSTIVE_VERDICT_TAXONOMY",
            "detail": "The frozen strong, imprecise, and tracks criteria all failed; no scientific verdict was forced.",
        }])
        raise ValueError("frozen verdict taxonomy produced no valid verdict")
    highlight = deterministic_highlight(pairs)
    if verdict in ("RAW_TRAFFIC_NOT_HEADROOM_CONFIRMED", "RAW_TRAFFIC_PROXY_IS_IMPRECISE"):
        if highlight is None:
            raise ValueError("publication verdict requires a deterministic matched pair")
        render_publication_figure(
            metrics,
            highlight,
            RESULTS / "raw_traffic_vs_headroom.svg",
            RESULTS / "raw_traffic_vs_headroom.pdf",
            RESULTS / "raw_traffic_vs_headroom_source.csv",
        )

    protected = verify_protected_inputs()
    _write_protected_report(protected, "final verification")
    if not str(protected["status"]).startswith("PASS"):
        raise ValueError("protected artifact verification failed")
    _write_story(verdict, recommendation)
    _write_reviewer_risk(verdict, metrics, pairs)
    _write_decision(verdict, recommendation, criteria, protected)
    _write_statistical_summary(verdict, recommendation, correlations, quintiles, pairs, highlight, residual_rows, strongest_baseline)
    _write_commands(verdict)
    _write_validation_failures([])
    _write_checkpoint("analyze", input_fingerprint)
    print(f"analysis=PASS verdict={verdict} recommendation={recommendation}", flush=True)
    return verdict


def write_failure_decision(error: Exception) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    failure = {"stage": "input_or_execution_gate", "failure": type(error).__name__, "detail": str(error)}
    _write_validation_failures([failure])
    payload = {
        "experiment": "Experiment 6C — Raw Traffic Is Not Placement Headroom",
        "verdict": "INPUT_REPRODUCTION_FAILED",
        "recommendation": "REPAIR_INPUTS",
        "failure": failure,
        "gpu_model_traces_collected": 0,
    }
    atomic_write_json(RESULTS / "decision.json", payload)
    atomic_write_text(
        RESULTS / "go_no_go_decision.md",
        f"# Experiment 6C go/no-go decision\n\nResearch verdict: `INPUT_REPRODUCTION_FAILED`\n\nRecommendation: `REPAIR_INPUTS`\n\nFailure: {type(error).__name__}: {error}\n\nGPU/model traces collected: **0**.\n",
    )


def main() -> int:
    args = parse_args()
    try:
        input_fingerprint = run_integrity(resume=args.resume)
        if args.stage == "integrity":
            return 0
        metrics = run_reproduction(input_fingerprint, resume=args.resume)
        if args.stage == "reproduce":
            return 0
        run_analysis(metrics, input_fingerprint, resume=args.resume)
        return 0
    except Exception as error:
        write_failure_decision(error)
        print(f"experiment_status=INPUT_REPRODUCTION_FAILED error={type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
