"""Write the final, non-manuscript Experiment-7 reports from exact result tables."""

from __future__ import annotations

import json
from collections import Counter

from common import RATIOS, RESULTS, SUITES, atomic_json, atomic_text, read_csv


PUBLIC = {
    "A1": "SmolLM2-135M, 1K/128",
    "A2": "SmolLM2-135M, 2K/128",
    "A3": "SmolLM2-135M, 4K/128",
    "B1": "SmolLM2-360M-Instruct, 2K/128",
    "B2": "SmolLM2-360M-Instruct, 4K/128",
}


def _f(value: object, digits: int = 4) -> str:
    if str(value) == "undefined":
        return "undefined"
    return f"{float(value):.{digits}f}"


def manuscript_plan() -> None:
    text = """# Manuscript terminology and scope change plan

This is a change plan only. Experiment 7 did not edit, compile, or rewrite the CAL manuscript.

## Operational scope

Recommended text:

> Throughout the paper, placement headroom refers to H2D-byte reduction achievable through finite-HBM residency/replacement at fixed capacity and under a fixed exact selected-page demand stream. It excludes changing sparse selection, compression, total HBM capacity, pre-demand prefetch, and link scheduling.

## Metric names

- Replace universal `compulsory traffic/floor` with **demand-only first-fetch floor**.
- Replace `fully removable fraction` with **excess-over-floor fraction** or **LRU refetch envelope**.
- Replace shortened `Belady headroom` on first use with **matched-capacity Belady replacement headroom**.
- Define Belady closure of the excess-over-floor gap, eta_B, only when the denominator is positive.

## Prefetch boundary

Add:

> A first-fetch-dominated stream may still benefit from prefetch or overlap that moves or hides bytes; this work measures byte-elimination opportunity, not latency-hiding opportunity.

## Classical cache distinction

Add:

> The compulsory/replacement distinction is classical. The system-specific question is quantitative: in exact sparse-KV demand, how much H2D traffic lies above a demand-only first-fetch floor, how does that split change with residency capacity, and does raw offload volume identify matched-capacity replacement opportunity?

## Public labels and statistical qualifiers

- Use explicit model/context labels such as `SmolLM2-135M, 2K/128`; remove execution-log shorthand including `frozen population`, `corrected ladder`, `accepted contexts`, `A3`, `Tier 1`, `relaxed contract`, `strong threshold`, and `preregistered`.
- Say `frozen before result inspection` or `fixed before evaluating headroom`, because this was not publicly preregistered.
- Qualify 3.0877 pp as five-fold source-grouped CV and 3.13 pp as grouped leave-one-source-out.
- Identify Figure 1 as traffic-weighted; show request-macro estimates and source-bootstrap uncertainty nearby.
- Treat 327/629 pair counts as descriptive because pair rows reuse source IDs. Use the traffic-only source-disjoint matching as a sensitivity analysis.
- Rename predictor `pressure` to **causal prefix refetch ratio**. Move LOW/MEDIUM/HIGH and Macro-F1 out of the main paper absent an architecture-derived use case.

## Claim boundary

Retain the central observation that offload traffic is not placement headroom, with the corrected operational scope. Add the same-trace capacity result: holding exact demand fixed, finite residency capacity changes matched-capacity replacement opportunity. Do not generalize beyond the evaluated models, contexts, workloads, exact demand traces, or byte-elimination metric, and do not imply a serving-runtime or latency result.
"""
    atomic_text(RESULTS / "manuscript_change_plan.md", text)


def evidence_recommendation() -> None:
    text = """# CAL evidence recommendation

Paper-evidence verdict: **REWRITE_WITH_CONTROLLED_CAPACITY_EVIDENCE**

The final capacity verdict is `CONTROLLED_CAPACITY_EFFECT_CONFIRMED`: all five suites exceed the frozen 3-percentage-point range criterion, paired source-bootstrap intervals exclude zero in both model sizes, all three workloads contribute, no single request drives the result, and exhaustive-oracle parity passes.

Recommended evidence order:

1. Traffic decomposition using the validated demand-only first-fetch floor.
2. Same-trace capacity control, which varies only finite request-layer capacity.
3. The complete raw-traffic/headroom mismatch distributions, with source-disjoint matching as the dependence-robust sensitivity analysis.
4. Paired-source context evidence, explicitly noting that longer prompts may contain additional source tokens.
5. A short continuous causal-prefix-refetch diagnostic; omit categorical LOW/MEDIUM/HIGH and Macro-F1 from the main evidence unless an architecture-derived decision use case is documented.
6. Limitations: evaluated families/workloads only, exact sparse selection held fixed, bytes rather than latency, no prefetch/overlap/runtime evaluation, and no independence claim for enumerated pair rows.

The central offload-traffic-versus-headroom observation survives. What changes is its scope and terminology, plus a new controlled capacity evidence object. This recommendation does not claim novelty and does not authorize a new experiment or paper rewrite.
"""
    atomic_text(RESULTS / "cal_evidence_recommendation.md", text)


def final_report() -> None:
    reproduction = json.loads((RESULTS / "input_reproduction.json").read_text(encoding="utf-8"))
    contract = json.loads((RESULTS / "contract_audit.json").read_text(encoding="utf-8"))
    capacity_verdict = json.loads((RESULTS / "capacity_control_verdict.json").read_text(encoding="utf-8"))
    oracle_text = (RESULTS / "belady_exactness_audit.md").read_text(encoding="utf-8")
    tests = json.loads((RESULTS / "deterministic_test_results.json").read_text(encoding="utf-8"))
    if "Status: **PASS**" not in oracle_text or tests["status"] != "PASS":
        raise RuntimeError("final report requires passing exactness and deterministic tests")

    suite_rows = read_csv(RESULTS / "per_suite_capacity_sweep.csv")
    contrast_rows = [row for row in read_csv(RESULTS / "capacity_effect_statistics.csv") if row["scope"] == "suite"]
    shape_counts = Counter(row["curve_shape"] for row in read_csv(RESULTS / "capacity_curve_shapes.csv"))
    context_rows = [
        row for row in read_csv(RESULTS / "paired_context_statistics.csv")
        if row["scope"] == "all" and row["metric"] == "delta_belady_headroom"
    ]
    weighted_rows = read_csv(RESULTS / "weighted_vs_macro.csv")
    pair_rows = read_csv(RESULTS / "pair_gap_summary.csv")
    match_rows = [row for row in read_csv(RESULTS / "source_disjoint_matching_summary.csv") if row["workload_stratum"] == "all"]
    origin_rows = read_csv(RESULTS / "transfer_origin_accounting.csv")
    floor_prefill = sum(int(row["h2d_blocks"]) for row in origin_rows if row["policy"] == "demand_only_first_fetch_floor" and row["origin"] == "PREFILL_ORIGIN")

    lines = [
        "# Experiment 7 final report",
        "",
        "## 1. Contract verdict",
        "",
        f"**{contract['verdict']}**",
        "",
        "## 2. Capacity-control verdict",
        "",
        f"**{capacity_verdict['verdict']}** (final after exhaustive-oracle parity).",
        "",
        "## 3. Paper-evidence verdict",
        "",
        "**REWRITE_WITH_CONTROLLED_CAPACITY_EVIDENCE**",
        "",
        "## 4. Immutable-input reproduction",
        "",
        "All 84 event payloads and block maps passed their nested-manifest SHA-256 checks. The complete protected inventory has 386 passing rows and manifest SHA-256 `a2a1db79ae48229868eef26131cfa85700579206d4689952054594d7e6b3eb7f`.",
        "",
        "| Model/context | LRU | Belady | Floor |",
        "|---|---:|---:|---:|",
    ]
    for row in reproduction["checks"]:
        actual = row["actual"]
        lines.append(f"| {PUBLIC[row['suite_id']]} | {actual['lru']:,} | {actual['belady']:,} | {actual['demand_only_first_fetch_floor']:,} |")
    lines += [
        "",
        "## 5. Actual page lifecycle",
        "",
        "Every request-layer cache starts decode with an empty HBM resident set. Prefill-origin pages are host-only; decode-origin pages are not yet born. A decode page is created GPU-locally, host write-through costs zero H2D, and the write leaves it HBM-resident and protected for that event. Partial updates have the same zero-H2D behavior. Finite policies may later evict the host-backed page; a subsequent selected demand then fetches it. The infinite-retention floor never evicts pages made resident by initial state, GPU birth/update, or legal demand fetch. All 307,200 immutable events satisfy `writes subset-of demand` and `births subset-of demand`.",
        "",
        "## 6. Floor correctness",
        "",
        f"Across the five suites, the floor contains {floor_prefill:,} PREFILL_ORIGIN H2D blocks, 0 DECODE_ORIGIN blocks, 0 initially-resident-page transfers, and 0 UNKNOWN-origin transfers. Generated births directly charged as H2D: 0. The earlier Uniform2K headline counts do not change.",
        "",
        "## 7. Corrected terminology",
        "",
        "`C(B)` is the demand-only first-fetch floor from matched initial residency, with no future prefetch and infinite retention. `E(B)=(M_LRU(B)-C(B))/M_LRU(B)` is the excess-over-floor fraction, not universally removable traffic. `H_B(B)=(M_LRU(B)-M_Belady(B))/M_LRU(B)` is matched-capacity Belady replacement headroom. `eta_B(B)=(M_LRU-M_Belady)/(M_LRU-C)` is Belady closure of the excess-over-floor gap when defined.",
        "",
        "## 8. Metric/protocol audit",
        "",
        "3.0877333439730514 pp is the context/K-bound ridge model under balanced five-fold source-grouped CV with nested alpha selection. 3.133118341159908 pp is unregularized context/K-bound OLS under 30-fold grouped leave-one-public-source-out cross-fitting. Both are valid, distinct protocols. Current Figure 1 is a traffic-weighted ratio of sums, not a request-macro mean. The existing isotonic and two-feature ridge diagnostics use grouped outer folds; ridge alpha selection is nested. Predictor bootstrap seed was 55002; no predictor was retrained. The 327/629 pair counts are descriptive and non-independent because source IDs recur.",
        "",
        "## 9. Capacity sweep",
        "",
        "Exact demand/write/birth traces are fixed within request; only finite capacity changes. Floor C is capacity-independent.",
        "",
        "| Model/context | B/K_bound | LRU | Belady | C | E(B) | H_B(B) | eta_B(B) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in suite_rows:
        lines.append(f"| {PUBLIC[row['suite_id']]} | {_f(row['capacity_ratio'], 1)} | {int(row['lru_h2d_blocks']):,} | {int(row['belady_h2d_blocks']):,} | {int(row['floor_h2d_blocks']):,} | {_f(row['excess_over_floor_fraction_weighted'])} | {_f(row['belady_headroom_weighted'])} | {_f(row['belady_gap_closure_weighted'])} |")
    lines += [
        "",
        "## 10. Controlled capacity effects",
        "",
        "All five traffic-weighted suite ranges exceed 33.6 pp (range 33.68-41.15 pp). All 84 unsmoothed request curves are monotonically decreasing in this observed sweep; the verdict does not require or generalize that shape. The table below gives all suite-level paired changes (later capacity minus earlier capacity); every nonzero contrast shown has a source-bootstrap interval excluding zero except B1 3K-to-4K, whose upper endpoint is zero.",
        "",
        "| Model/context | Contrast | Mean delta H_B | Median | IQR | Positive | 95% source-bootstrap CI |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in contrast_rows:
        lines.append(f"| {PUBLIC[row['suite_id']]} | {_f(row['capacity_ratio_before'],1)} to {_f(row['capacity_ratio_after'],1)} | {_f(row['mean_paired_change'])} | {_f(row['median_paired_change'])} | {_f(row['iqr'])} | {_f(row['proportion_positive'],2)} | [{_f(row['source_bootstrap_ci_low'])}, {_f(row['source_bootstrap_ci_high'])}] |")
    lines += [
        "",
        "Curve-shape frequencies: " + "; ".join(f"{name}: {count}" for name, count in sorted(shape_counts.items())) + ".",
        "",
        "## 11. Paired-context analysis",
        "",
        "Source identity is fixed, but prompt tokens are not; longer variants may include additional source material. The preferred interpretation remains association, not isolated context causation.",
        "",
        "| Context pair | B/K_bound | Sources | Mean delta H_B | Median | 95% CI | Positive |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in context_rows:
        label = f"{PUBLIC[row['shorter_suite']]} -> {PUBLIC[row['longer_suite']]}"
        lines.append(f"| {label} | {_f(row['capacity_ratio'],1)} | {row['paired_sources']} | {_f(row['mean'])} | {_f(row['median'])} | [{_f(row['paired_source_bootstrap_ci_low'])}, {_f(row['paired_source_bootstrap_ci_high'])}] | {_f(row['proportion_positive'],2)} |")
    lines += [
        "",
        "## 12. Figure-1 aggregation and uncertainty",
        "",
        "All 25 suite/capacity cells have traffic-weighted and request-macro estimates with 10,000-resample source-bootstrap intervals. Uniform2K values are:",
        "",
        "| Model/context | Weighted H_B [95% CI] | Macro H_B [95% CI] | Weighted-macro |",
        "|---|---:|---:|---:|",
    ]
    for row in weighted_rows:
        if float(row["capacity_ratio"]) == 2.0:
            lines.append(f"| {PUBLIC[row['suite_id']]} | {_f(row['headroom_weighted'])} [{_f(row['headroom_weighted_ci_low'])}, {_f(row['headroom_weighted_ci_high'])}] | {_f(row['headroom_macro'])} [{_f(row['headroom_macro_ci_low'])}, {_f(row['headroom_macro_ci_high'])}] | {_f(row['headroom_weighted_minus_macro'])} |")
    lines += [
        "",
        "## 13. Matched-pair distribution",
        "",
        "Complete absolute H_B-gap distributions are reported below. These pair rows are descriptive, not independent observations.",
        "",
        "| Population | n | Median | IQR | p90 | p95 | Max | >=3pp | >=5pp | >=8pp | >=10pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pair_rows:
        lines.append(f"| {row['distribution']} | {row['count']} | {_f(row['median'])} | {_f(row['iqr'])} | {_f(row['p90'])} | {_f(row['p95'])} | {_f(row['maximum'])} | {_f(row['fraction_ge_3pp'],3)} | {_f(row['fraction_ge_5pp'],3)} | {_f(row['fraction_ge_8pp'],3)} | {_f(row['fraction_ge_10pp'],3)} |")
    lines += [
        "",
        "## 14. Source-disjoint matching",
        "",
        "Traffic-only exact matching passed 86 exhaustive small-graph comparisons. The function reads source IDs and integer raw traffic only; headroom is joined after the pair list is frozen. Each source appears at most once within suite/threshold.",
        "",
        "| Model/context | Threshold | Pairs | Median traffic diff | Median H_B gap | IQR | Max | >=5pp | >=8pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in match_rows:
        lines.append(f"| {PUBLIC[row['suite_id']]} | {100*float(row['tolerance']):.0f}% | {row['matched_pair_count']} | {_f(row['median_traffic_difference'])} | {_f(row['headroom_gap_median'])} | {_f(row['headroom_gap_iqr'])} | {_f(row['headroom_gap_maximum'])} | {_f(row['fraction_gap_ge_5pp'],3)} | {_f(row['fraction_gap_ge_8pp'],3)} |")
    lines += [
        "",
        "## 15. Belady exactness",
        "",
        "PASS: 8 named lifecycle traces and 200 deterministic randomized legal traces match exhaustive dynamic programming. The immutable population audit covers 307,200 events with zero write-not-demand and birth-not-demand violations. Exactness is scoped to that audited contract; earliest-next-demand retention is not asserted for a different model allowing zero-cost future writes without same-event demand.",
        "",
        "## 16. Paper consequences",
        "",
        "The central observation that offload traffic is not placement headroom survives, as do the exact Uniform2K LRU/Belady/floor counts. The first-fetch and excess metrics must be renamed and operational scope tightened. Figure 1 should add source-bootstrap uncertainty and distinguish traffic-weighted from macro aggregation. The primary evidence should add the same-trace capacity-control figure; the mismatch claim should use full pair distributions rather than a deterministic pair. The predictor section should retain only concise continuous diagnostics. No serving-runtime, latency, prefetch, compression, or selector-changing claim is supported.",
        "",
        "## 17. Files created or modified",
        "",
        "All new code, checkpoints, tables, reports, and figures are confined to `analysis/final_contract_capacity_audit/`. No protected baseline file was modified; the final protected audit still passes all 386 rows. The two requested figures were created as SVG and PDF and visually verified after Poppler rendering.",
        "",
        "## 18. Commands executed",
        "",
        "See `results_commands.md` for exact commands and results. Resumable scientific commands use `--resume`; no controlled interruption was issued.",
        "",
        "## 19. Confirmation",
        "",
        "- GPU/model traces collected: 0",
        "- Qwen resumed: no",
        "- New predictor trained: no",
        "- Paper rewritten: no",
        "- Another experiment started: no",
        "",
    ]
    atomic_text(RESULTS / "final_report.md", "\n".join(lines))
    atomic_json(RESULTS / "final_verdicts.json", {
        "contract_verdict": contract["verdict"],
        "capacity_control_verdict": capacity_verdict["verdict"],
        "paper_evidence_verdict": "REWRITE_WITH_CONTROLLED_CAPACITY_EVIDENCE",
        "oracle_status": "PASS",
        "deterministic_tests": tests,
    })


def run() -> None:
    manuscript_plan()
    evidence_recommendation()
    final_report()
    print("PASS final reports")


if __name__ == "__main__":
    run()
