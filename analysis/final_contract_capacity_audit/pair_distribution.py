"""Complete Experiment-6C matched-pair gap distributions."""

from __future__ import annotations

import json
from collections import Counter
from typing import Callable, Mapping, Sequence

from common import RESULTS, ROOT, atomic_csv, atomic_text, percentile, read_csv, sha256_file


SOURCE = ROOT / "analysis/raw_traffic_vs_headroom/results/all_eligible_pairs.csv"


def run() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    source_rows = read_csv(SOURCE)
    expected = {0.05: 327, 0.1: 629}
    observed = Counter(float(row["tolerance"]) for row in source_rows)
    if any(observed[tolerance] != count for tolerance, count in expected.items()):
        raise ValueError(f"Experiment-6C pair population mismatch: {observed}")

    definitions: list[tuple[str, Callable[[Mapping[str, str]], bool]]] = [
        ("tier_1_le_5pct", lambda row: float(row["tolerance"]) == 0.05 and int(row["tier"]) == 1),
        ("tier_1_le_10pct", lambda row: float(row["tolerance"]) == 0.1 and int(row["tier"]) == 1),
        ("same_workload_le_5pct", lambda row: float(row["tolerance"]) == 0.05 and row["workload_a"] == row["workload_b"]),
        ("same_workload_le_10pct", lambda row: float(row["tolerance"]) == 0.1 and row["workload_a"] == row["workload_b"]),
        ("all_eligible_le_5pct", lambda row: float(row["tolerance"]) == 0.05),
        ("all_eligible_le_10pct", lambda row: float(row["tolerance"]) == 0.1),
        ("fixed_context_le_5pct", lambda row: float(row["tolerance"]) == 0.05 and row["suite_a"] == row["suite_b"]),
        ("fixed_context_le_10pct", lambda row: float(row["tolerance"]) == 0.1 and row["suite_a"] == row["suite_b"]),
    ]
    distribution: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    for name, predicate in definitions:
        members = [row for row in source_rows if predicate(row)]
        gaps = [float(row["absolute_belady_headroom_gap"]) for row in members]
        for row in members:
            distribution.append({
                "distribution": name, "analysis_pair_id": row["analysis_pair_id"], "tier": row["tier"],
                "tolerance": row["tolerance"], "source_id_a": row["source_id_a"], "source_id_b": row["source_id_b"],
                "suite_a": row["suite_a"], "suite_b": row["suite_b"],
                "workload_a": row["workload_a"], "workload_b": row["workload_b"],
                "symmetric_relative_traffic_difference": row["symmetric_relative_traffic_difference"],
                "absolute_belady_headroom_gap": row["absolute_belady_headroom_gap"],
                "pair_rows_independent": False,
            })
        summary.append({
            "distribution": name, "count": len(gaps), "unique_source_ids": len({row["source_id_a"] for row in members} | {row["source_id_b"] for row in members}),
            "median": percentile(gaps, 0.5), "q1": percentile(gaps, 0.25), "q3": percentile(gaps, 0.75),
            "iqr": percentile(gaps, 0.75) - percentile(gaps, 0.25), "p90": percentile(gaps, 0.9),
            "p95": percentile(gaps, 0.95), "maximum": max(gaps) if gaps else float("nan"),
            "fraction_ge_3pp": sum(gap >= 0.03 for gap in gaps) / len(gaps) if gaps else float("nan"),
            "fraction_ge_5pp": sum(gap >= 0.05 for gap in gaps) / len(gaps) if gaps else float("nan"),
            "fraction_ge_8pp": sum(gap >= 0.08 for gap in gaps) / len(gaps) if gaps else float("nan"),
            "fraction_ge_10pp": sum(gap >= 0.10 for gap in gaps) / len(gaps) if gaps else float("nan"),
            "source_population_sha256": sha256_file(SOURCE), "counts_are_descriptive": True,
        })
    atomic_csv(RESULTS / "pair_gap_distribution.csv", distribution)
    atomic_csv(RESULTS / "pair_gap_summary.csv", summary)
    lines = [
        "# Matched-pair gap distributions",
        "",
        "The immutable Experiment-6C population was reused because lifecycle validation changed no Uniform2K input metric. It contains 327 rows at the 5% traffic threshold and 629 rows at 10%. Pair rows are descriptive and not independent because source IDs recur.",
        "",
        "| Distribution | n | Median | IQR | p90 | p95 | Max | >=3pp | >=5pp | >=8pp | >=10pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['distribution']} | {row['count']} | {float(row['median']):.4f} | {float(row['iqr']):.4f} | {float(row['p90']):.4f} | {float(row['p95']):.4f} | {float(row['maximum']):.4f} | {float(row['fraction_ge_3pp']):.3f} | {float(row['fraction_ge_5pp']):.3f} | {float(row['fraction_ge_8pp']):.3f} | {float(row['fraction_ge_10pp']):.3f} |"
        )
    atomic_text(RESULTS / "pair_gap_summary.md", "\n".join(lines) + "\n")
    return distribution, summary


if __name__ == "__main__":
    distribution, summary = run()
    print(json.dumps({"distribution_rows": len(distribution), "summary_rows": len(summary)}, sort_keys=True))
