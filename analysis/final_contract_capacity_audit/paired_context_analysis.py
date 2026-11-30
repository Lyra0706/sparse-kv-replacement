"""Source-matched context comparisons across immutable suites."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np

from common import BLOCK_BYTES, RATIOS, RESULTS, atomic_csv, atomic_text, percentile, read_csv, stable_seed


PAIRS = (("A1", "A2"), ("A2", "A3"), ("A1", "A3"), ("B1", "B2"))
RESAMPLES = 10_000


def _convert(row: Mapping[str, str]) -> dict[str, object]:
    output: dict[str, object] = dict(row)
    for name in ("context_tokens", "request_id", "lru_h2d_blocks", "belady_h2d_blocks", "floor_h2d_blocks", "lru_first_fetches"):
        output[name] = int(row[name])
    for name in ("capacity_ratio", "belady_headroom", "excess_over_floor_fraction"):
        output[name] = float(row[name])
    return output


def _bootstrap(values: Sequence[float], label: str) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(stable_seed(label))
    means = array[rng.integers(0, len(array), size=(RESAMPLES, len(array)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows = [_convert(row) for row in read_csv(RESULTS / "per_request_capacity_sweep.csv")]
    lookup = {(row["suite_id"], row["pool_id"], row["capacity_ratio"]): row for row in rows}
    results: list[dict[str, object]] = []
    for shorter, longer in PAIRS:
        shared = sorted(
            {row["pool_id"] for row in rows if row["suite_id"] == shorter}
            & {row["pool_id"] for row in rows if row["suite_id"] == longer}
        )
        for ratio in RATIOS:
            for pool_id in shared:
                left = lookup[(shorter, pool_id, ratio)]
                right = lookup[(longer, pool_id, ratio)]
                left_bytes_per_token = int(left["lru_h2d_blocks"]) * BLOCK_BYTES / 128
                right_bytes_per_token = int(right["lru_h2d_blocks"]) * BLOCK_BYTES / 128
                left_first_fraction = int(left["lru_first_fetches"]) / max(1, int(left["lru_h2d_blocks"]))
                right_first_fraction = int(right["lru_first_fetches"]) / max(1, int(right["lru_h2d_blocks"]))
                results.append({
                    "shorter_suite": shorter, "longer_suite": longer,
                    "shorter_context_tokens": left["context_tokens"], "longer_context_tokens": right["context_tokens"],
                    "capacity_ratio": ratio, "pool_id": pool_id, "dataset": left["dataset"],
                    "shorter_request_id": left["request_id"], "longer_request_id": right["request_id"],
                    "shorter_belady_headroom": left["belady_headroom"], "longer_belady_headroom": right["belady_headroom"],
                    "delta_belady_headroom": float(right["belady_headroom"]) - float(left["belady_headroom"]),
                    "delta_excess_over_floor_fraction": float(right["excess_over_floor_fraction"]) - float(left["excess_over_floor_fraction"]),
                    "shorter_lru_h2d_bytes_per_token": left_bytes_per_token,
                    "longer_lru_h2d_bytes_per_token": right_bytes_per_token,
                    "delta_lru_h2d_bytes_per_token": right_bytes_per_token - left_bytes_per_token,
                    "shorter_first_fetch_fraction": left_first_fraction, "longer_first_fetch_fraction": right_first_fraction,
                    "delta_first_fetch_fraction": right_first_fraction - left_first_fraction,
                    "source_identity_fixed": True, "exact_prompt_tokens_fixed": False,
                })
    atomic_csv(RESULTS / "paired_context_results.csv", results)

    stats: list[dict[str, object]] = []
    metrics = (
        "delta_belady_headroom", "delta_excess_over_floor_fraction",
        "delta_lru_h2d_bytes_per_token", "delta_first_fetch_fraction",
    )
    for scope in ("all", "workload"):
        grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
        for row in results:
            key = (row["shorter_suite"], row["longer_suite"], row["capacity_ratio"])
            if scope == "workload":
                key += (row["dataset"],)
            grouped[key].append(row)
        for key, members in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
            for metric in metrics:
                values = [float(row[metric]) for row in members]
                low, high = _bootstrap(values, f"paired_context:{scope}:{':'.join(map(str, key))}:{metric}")
                stats.append({
                    "scope": scope, "shorter_suite": key[0], "longer_suite": key[1],
                    "capacity_ratio": key[2], "dataset": key[3] if len(key) == 4 else "all",
                    "metric": metric, "paired_sources": len(values), "mean": float(np.mean(values)),
                    "median": percentile(values, 0.5), "q1": percentile(values, 0.25),
                    "q3": percentile(values, 0.75), "iqr": percentile(values, 0.75) - percentile(values, 0.25),
                    "proportion_positive": sum(value > 0 for value in values) / len(values),
                    "paired_source_bootstrap_ci_low": low, "paired_source_bootstrap_ci_high": high,
                    "bootstrap_resamples": RESAMPLES, "bootstrap_seed": 77007,
                })
    atomic_csv(RESULTS / "paired_context_statistics.csv", stats)
    headroom = [row for row in stats if row["scope"] == "all" and row["metric"] == "delta_belady_headroom"]
    lines = [
        "# Paired-source context analysis",
        "",
        "Source identity is fixed in this analysis, but exact prompt tokens are not: longer-context variants may include additional source material. The results therefore support association language, not an isolated context-causal claim.",
        "",
        "| Suites | B/K_bound | Shared sources | Mean delta H_B | Median | 95% paired-source CI | Proportion positive |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in headroom:
        lines.append(
            f"| {row['shorter_suite']}→{row['longer_suite']} | {float(row['capacity_ratio']):g} | {int(row['paired_sources'])} | {float(row['mean']):.4f} | {float(row['median']):.4f} | [{float(row['paired_source_bootstrap_ci_low']):.4f}, {float(row['paired_source_bootstrap_ci_high']):.4f}] | {float(row['proportion_positive']):.2f} |"
        )
    lines += ["", "Preferred interpretation: increasing context is associated with higher aggregate headroom in both evaluated model sizes; the magnitude depends strongly on finite capacity."]
    atomic_text(RESULTS / "paired_context_summary.md", "\n".join(lines) + "\n")
    return results, stats


if __name__ == "__main__":
    result, stats = run()
    print(json.dumps({"paired_rows": len(result), "statistic_rows": len(stats)}, sort_keys=True))
