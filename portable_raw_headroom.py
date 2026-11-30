"""Limited Level-1 re-analysis of accepted raw-traffic metrics (not the sealed input gate)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
BRANCH = HERE / "analysis" / "raw_traffic_vs_headroom"
sys.path.insert(0, str(BRANCH))

from pair_search import enumerate_eligible_pairs  # noqa: E402
from run_experiment import _read_metrics  # noqa: E402
from statistical_analysis import correlation_value, traffic_quintile_analysis  # noqa: E402


def main() -> None:
    metrics_path = BRANCH / "results" / "per_request_metrics.csv"
    if not metrics_path.is_file():
        raise SystemExit(f"missing Level-1 accepted metrics: {metrics_path}")
    metrics = _read_metrics(metrics_path)
    correlation = correlation_value(
        [row["h2d_bytes_per_generated_token"] for row in metrics],
        [row["belady_headroom"] for row in metrics], "spearman",
    )
    quintiles, _ = traffic_quintile_analysis(metrics)
    pairs = enumerate_eligible_pairs(metrics)
    print(json.dumps({
        "scope": "accepted_metrics_reanalysis_only",
        "sealed_protected_input_gate": "NOT_RUN",
        "variant_count": len(metrics),
        "eligible_pair_count": len(pairs),
        "quintile_row_count": len(quintiles),
        "global_spearman_raw_traffic_vs_belady_headroom": correlation,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
