"""Audit manuscript metric and predictor protocol provenance without retraining."""

from __future__ import annotations

import json

from common import RESULTS, ROOT, atomic_csv, atomic_text, read_csv, sha256_file


def _continuous_summary(predictor: str, horizon: int) -> dict[str, str]:
    rows = read_csv(ROOT / "analysis/refetch_pressure_regime/results/continuous_prediction.csv")
    matches = [
        row for row in rows
        if row["predictor"] == predictor and int(row["prefix_horizon"]) == horizon
        and row["record_type"] == "summary" and row["evaluation"] == "balanced_grouped_cv"
    ]
    if len(matches) != 1:
        raise ValueError(f"ambiguous predictor summary {predictor}/{horizon}")
    return matches[0]


def run() -> list[dict[str, object]]:
    residual_path = ROOT / "analysis/raw_traffic_vs_headroom/results/residual_analysis.csv"
    residual = [
        row for row in read_csv(residual_path)
        if row["row_type"] == "baseline_summary" and row["baseline"] == "context_over_k_bound"
    ][0]
    context32 = _continuous_summary("context_over_k", 32)
    pressure = {horizon: _continuous_summary("pressure_primary", horizon) for horizon in (8, 16, 32, 64)}
    rows: list[dict[str, object]] = [
        {
            "metric_id": "context_k_mae_grouped_5fold", "manuscript_value": 3.0877,
            "exact_value": float(context32["mae_percentage_points"]),
            "source_artifact": "analysis/refetch_pressure_regime/results/continuous_prediction.csv",
            "source_sha256": sha256_file(ROOT / "analysis/refetch_pressure_regime/results/continuous_prediction.csv"),
            "protocol": "balanced five-fold grouped cross-validation",
            "fold_definition": "pool_id kept intact; suffix-based folds 0..4 within dataset",
            "model": "ridge-linear context_tokens/K_bound; alpha chosen by inner grouped folds",
            "target": "Uniform2K matched-capacity Belady headroom at 128 decode steps",
            "statistical_unit": "30 public pool_id groups carrying 84 variants",
            "units": "percentage points", "validity": "VALID_DISTINCT_PROTOCOL",
        },
        {
            "metric_id": "context_k_mae_grouped_loso", "manuscript_value": 3.13,
            "exact_value": 100 * float(residual["mae"]),
            "source_artifact": "analysis/raw_traffic_vs_headroom/results/residual_analysis.csv",
            "source_sha256": sha256_file(residual_path),
            "protocol": "grouped leave-one-public-source-out cross-fitting",
            "fold_definition": "30 folds; all variants of one public_source_id held out together",
            "model": "unregularized standardized OLS with context_tokens/K_bound",
            "target": "Uniform2K matched-capacity Belady headroom at 128 decode steps",
            "statistical_unit": "public source group; predictions evaluated across 84 variants",
            "units": "percentage points", "validity": "VALID_DISTINCT_PROTOCOL",
        },
        {
            "metric_id": "figure1_uniform2k_headroom", "manuscript_value": "five suite bars",
            "exact_value": "see aggregation_semantics.csv",
            "source_artifact": "analysis/raw_traffic_vs_headroom/paper_cal_v2/build_figures.py",
            "source_sha256": sha256_file(ROOT / "analysis/raw_traffic_vs_headroom/paper_cal_v2/build_figures.py"),
            "protocol": "ratio of suite-summed LRU minus Belady traffic to suite-summed LRU traffic",
            "fold_definition": "not predictive", "model": "none", "target": "H_B at Uniform2K",
            "statistical_unit": "traffic-weighted suite aggregate", "units": "fraction",
            "validity": "VALID_BUT_LABEL_WEIGHTED_ESTIMAND",
        },
        {
            "metric_id": "raw_traffic_headroom_spearman", "manuscript_value": 0.5590693483383792,
            "exact_value": 0.5590693483383792,
            "source_artifact": "analysis/raw_traffic_vs_headroom/results/statistical_summary.csv",
            "source_sha256": sha256_file(ROOT / "analysis/raw_traffic_vs_headroom/results/statistical_summary.csv"),
            "protocol": "descriptive 84-variant Spearman with 30-source grouped bootstrap CI",
            "fold_definition": "no model fit", "model": "none", "target": "Uniform2K H_B",
            "statistical_unit": "84 descriptive points; uncertainty grouped by 30 public sources",
            "units": "correlation", "validity": "VALID_ASSOCIATION_ONLY",
        },
        {
            "metric_id": "pair_counts_5pct_10pct", "manuscript_value": "327 / 629",
            "exact_value": "327 / 629",
            "source_artifact": "analysis/raw_traffic_vs_headroom/results/statistical_summary.csv",
            "source_sha256": sha256_file(ROOT / "analysis/raw_traffic_vs_headroom/results/statistical_summary.csv"),
            "protocol": "all eligible traffic-matched pair enumeration",
            "fold_definition": "not applicable", "model": "none", "target": "absolute H_B gap",
            "statistical_unit": "descriptive pair rows sharing source IDs; not independent",
            "units": "pair count", "validity": "DESCRIPTIVE_NOT_INFERENTIAL",
        },
    ]
    for horizon, row in pressure.items():
        rows.append({
            "metric_id": f"causal_prefix_refetch_ratio_spearman_H{horizon}",
            "manuscript_value": float(row["spearman"]), "exact_value": float(row["spearman"]),
            "source_artifact": "analysis/refetch_pressure_regime/results/continuous_prediction.csv",
            "source_sha256": sha256_file(ROOT / "analysis/refetch_pressure_regime/results/continuous_prediction.csv"),
            "protocol": "balanced five-fold source-grouped CV; increasing isotonic map fitted on each training fold",
            "fold_definition": "pool_id suffix folds 0..4; no group leakage",
            "model": "one-dimensional increasing isotonic regression",
            "target": "Uniform2K full-horizon H_B", "statistical_unit": "30 source groups / 84 variants",
            "units": "Spearman correlation", "validity": "CONTINUOUS_SUPPORTING_DIAGNOSTIC",
        })
    atomic_csv(RESULTS / "metric_provenance.csv", rows)

    protocol = f"""# Metric and protocol consistency

The values **3.0877** and **3.13** are both valid and are not the same protocol.

- `3.0877333439730514` percentage points is the pooled context/K-bound ridge model under balanced five-fold source-grouped cross-validation. Ridge alpha is selected inside each outer training fold with inner grouped folds.
- `3.133118341159908` percentage points is the context/K-bound unregularized OLS baseline under 30-fold leave-one-public-source-out cross-fitting. Its out-of-sample R² is `{float(residual['out_of_sample_r2']):.12f}`.

The manuscript must label the first “five-fold grouped CV” and the second “grouped leave-one-source-out”; using either without the protocol qualifier would make them appear inconsistent.

Current Figure 1 uses a **traffic-weighted suite aggregate** (a ratio of sums), not a request-macro mean. Both estimands and their source-bootstrap intervals are reported in `aggregation_semantics.csv`, `headroom_aggregate_ci.csv`, and `weighted_vs_macro.csv`.

The 327 and 629 eligible-pair counts are descriptive. Pair rows share public source IDs and must not be treated as independent observations. The new one-to-one source-disjoint matching is the dependence-robust sensitivity analysis.
"""
    atomic_text(RESULTS / "protocol_consistency.md", protocol)

    provenance = """# Predictor method provenance

No predictor was retrained or extended in Experiment 7.

The primary continuous diagnostic is the **causal prefix refetch ratio**, previously named `pressure`: `(prefix LRU H2D - prefix demand-only first-fetch H2D) / prefix LRU H2D`. It is computed at H=8/16/32/64 without future events, Belady state, full-trace K-peak, or labels. Its continuous map is increasing one-dimensional isotonic regression fitted independently in each outer training fold by pool-adjacent violators. The five outer folds keep every variant of each `pool_id` together.

The two-feature diagnostic uses causal prefix refetch ratio plus prefix unique demand divided by total Uniform2K capacity. It is standardized from training data and fit by ridge regression. Alpha is chosen from `{0, 0.01, 0.1, 1, 10, 100}` using inner grouped folds on the outer training partition; validation is therefore nested. Ties select the smaller alpha. The optional full causal linear diagnostic uses the same nested procedure.

The prior predictor bootstrap used 10,000 pool-ID-group resamples and base seed 55002. The Experiment-7 capacity analysis instead uses its separately frozen seed 77007.

Exact causal-prefix-refetch-ratio Spearman values are:

""" + "\n".join(f"- H={h}: {float(pressure[h]['spearman']):.10f}" for h in (8, 16, 32, 64)) + "\n"
    atomic_text(RESULTS / "predictor_method_provenance.md", provenance)

    recommendation = """# Predictor section recommendation

Keep the predictor section short and continuous. Rename `pressure` to **causal prefix refetch ratio** when referring to the measured feature; reserve working-set/capacity pressure for the hypothesized underlying driver.

Retain the H=8/16/32/64 source-grouped Spearman trajectory, grouped-CV MAE, leave-suite/model degradation, and exact fitting protocol as supporting diagnostics. Remove LOW/MEDIUM/HIGH classification and Macro-F1 from the main paper unless a concrete architecture-derived action and decision cost are documented. The present evidence does not justify a runtime classifier, switching rule, allocator, or prefetch decision.
"""
    atomic_text(RESULTS / "predictor_section_recommendation.md", recommendation)
    return rows


if __name__ == "__main__":
    output = run()
    print(json.dumps({"metric_rows": len(output)}, sort_keys=True))
