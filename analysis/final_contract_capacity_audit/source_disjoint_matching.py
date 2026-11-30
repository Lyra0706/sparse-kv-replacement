"""Outcome-blind exact one-to-one source matching by raw traffic only."""

from __future__ import annotations

import itertools
import json
import random
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import networkx as nx

from common import RESULTS, SUITES, atomic_csv, atomic_json, atomic_text, percentile, read_csv


THRESHOLDS = (Fraction(1, 20), Fraction(1, 10))


def relative_difference(left: int, right: int) -> Fraction:
    return Fraction(2 * abs(left - right), left + right) if left + right else Fraction(0, 1)


def _canonical(edge: tuple[str, str]) -> tuple[str, str]:
    return tuple(sorted(edge))  # type: ignore[return-value]


def _optimum(nodes: Sequence[str], costs: Mapping[tuple[str, str], Fraction], excluded: set[tuple[str, str]] | None = None) -> tuple[int, Fraction, tuple[tuple[str, str], ...]]:
    excluded = excluded or set()
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes))
    for edge, cost in sorted(costs.items()):
        if edge not in excluded and edge[0] in graph and edge[1] in graph:
            graph.add_edge(*edge, weight=cost)
    matching = tuple(sorted(_canonical(tuple(edge)) for edge in nx.min_weight_matching(graph, weight="weight")))
    return len(matching), sum((costs[edge] for edge in matching), Fraction(0, 1)), matching


def exact_lex_matching(traffic_by_source: Mapping[str, int], threshold: Fraction) -> tuple[tuple[str, str], ...]:
    """Max-cardinality, exact-min-cost, then lexical matching.

    Only source IDs and raw traffic enter this function. Outcome/headroom fields are
    intentionally absent from its interface.
    """
    nodes = sorted(traffic_by_source)
    costs = {
        (left, right): relative_difference(traffic_by_source[left], traffic_by_source[right])
        for left, right in itertools.combinations(nodes, 2)
        if relative_difference(traffic_by_source[left], traffic_by_source[right]) <= threshold
    }
    target_cardinality, target_cost, _ = _optimum(nodes, costs)
    selected: list[tuple[str, str]] = []
    excluded: set[tuple[str, str]] = set()
    occupied: set[str] = set()
    for edge in sorted(costs):
        if edge in excluded or edge[0] in occupied or edge[1] in occupied:
            continue
        remaining_nodes = [node for node in nodes if node not in occupied and node not in edge]
        remaining_costs = {
            candidate: cost for candidate, cost in costs.items()
            if candidate not in excluded and candidate[0] in remaining_nodes and candidate[1] in remaining_nodes
        }
        cardinality, cost, _ = _optimum(remaining_nodes, remaining_costs)
        selected_cost = sum((costs[item] for item in selected), Fraction(0, 1))
        if len(selected) + 1 + cardinality == target_cardinality and selected_cost + costs[edge] + cost == target_cost:
            selected.append(edge)
            occupied.update(edge)
        else:
            excluded.add(edge)
    result = tuple(sorted(selected))
    if len(result) != target_cardinality or sum((costs[edge] for edge in result), Fraction(0, 1)) != target_cost:
        raise AssertionError("lexical matching construction lost exact optimum")
    return result


def _all_matchings(nodes: tuple[str, ...], costs: Mapping[tuple[str, str], Fraction]) -> Iterable[tuple[tuple[str, str], ...]]:
    if not nodes:
        yield tuple()
        return
    first = nodes[0]
    for rest in _all_matchings(nodes[1:], costs):
        yield rest
    for index, other in enumerate(nodes[1:], start=1):
        edge = _canonical((first, other))
        if edge not in costs:
            continue
        remaining = nodes[1:index] + nodes[index + 1 :]
        for rest in _all_matchings(remaining, costs):
            yield tuple(sorted((edge,) + rest))


def exhaustive_matching(traffic: Mapping[str, int], threshold: Fraction) -> tuple[tuple[str, str], ...]:
    nodes = tuple(sorted(traffic))
    costs = {
        (left, right): relative_difference(traffic[left], traffic[right])
        for left, right in itertools.combinations(nodes, 2)
        if relative_difference(traffic[left], traffic[right]) <= threshold
    }
    candidates = set(_all_matchings(nodes, costs))
    return min(candidates, key=lambda matching: (-len(matching), sum((costs[edge] for edge in matching), Fraction(0, 1)), matching))


def validate_exact_matching() -> int:
    rng = random.Random(77007)
    cases = [
        {"a": 100, "b": 101, "c": 102, "d": 103},
        {"a": 100, "b": 100, "c": 100, "d": 100, "e": 100, "f": 100},
        {"a": 100, "b": 104, "c": 109, "d": 115, "e": 117},
    ]
    for _ in range(40):
        cases.append({chr(97 + index): rng.randint(80, 140) for index in range(rng.randint(2, 8))})
    checked = 0
    for traffic in cases:
        for threshold in THRESHOLDS:
            scalable = exact_lex_matching(traffic, threshold)
            exhaustive = exhaustive_matching(traffic, threshold)
            if scalable != exhaustive:
                raise AssertionError(f"matching parity failure: {traffic} {threshold} {scalable} {exhaustive}")
            checked += 1
    return checked


def run() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    validation_cases = validate_exact_matching()
    rows = [row for row in read_csv(RESULTS / "per_request_capacity_sweep.csv") if float(row["capacity_ratio"]) == 2.0]
    frozen: list[dict[str, object]] = []
    for suite in SUITES:
        members = [row for row in rows if row["suite_id"] == suite]
        # The frozen population uses 128 generated tokens; integer division
        # reproduces its recorded bytes-per-token inputs for exact matching.
        traffic_only = {row["pool_id"]: int(row["lru_h2d_bytes"]) // 128 for row in members}
        for threshold in THRESHOLDS:
            for left, right in exact_lex_matching(traffic_only, threshold):
                frozen.append({
                    "suite_id": suite, "tolerance": float(threshold), "source_id_a": left, "source_id_b": right,
                    "traffic_a": traffic_only[left], "traffic_b": traffic_only[right],
                    "traffic_difference_numerator": relative_difference(traffic_only[left], traffic_only[right]).numerator,
                    "traffic_difference_denominator": relative_difference(traffic_only[left], traffic_only[right]).denominator,
                })
    atomic_json(RESULTS / "source_disjoint_matching_pairs_frozen.json", {
        "outcome_fields_read": False, "networkx_version": nx.__version__,
        "exhaustive_validation_cases": validation_cases, "pairs": frozen,
    })

    # Only after the traffic-only pair list is frozen are headroom values joined.
    by_key = {(row["suite_id"], row["pool_id"]): row for row in rows}
    output: list[dict[str, object]] = []
    for pair in frozen:
        left = by_key[(pair["suite_id"], pair["source_id_a"])]
        right = by_key[(pair["suite_id"], pair["source_id_b"])]
        gap = abs(float(left["belady_headroom"]) - float(right["belady_headroom"]))
        traffic_gap = Fraction(int(pair["traffic_difference_numerator"]), int(pair["traffic_difference_denominator"]))
        output.append({
            **pair, "symmetric_relative_traffic_difference": float(traffic_gap),
            "dataset_a": left["dataset"], "dataset_b": right["dataset"],
            "workload_stratum": left["dataset"] if left["dataset"] == right["dataset"] else "mixed_workload",
            "belady_headroom_a": left["belady_headroom"], "belady_headroom_b": right["belady_headroom"],
            "absolute_belady_headroom_gap": gap, "matching_read_headroom": False,
        })
    atomic_csv(RESULTS / "source_disjoint_matching.csv", output)

    summary: list[dict[str, object]] = []
    for suite in SUITES:
        for threshold in THRESHOLDS:
            suite_rows = [row for row in output if row["suite_id"] == suite and float(row["tolerance"]) == float(threshold)]
            strata = ["all"] + sorted({str(row["workload_stratum"]) for row in suite_rows})
            for stratum in strata:
                members = suite_rows if stratum == "all" else [row for row in suite_rows if row["workload_stratum"] == stratum]
                gaps = [float(row["absolute_belady_headroom_gap"]) for row in members]
                traffic = [float(row["symmetric_relative_traffic_difference"]) for row in members]
                summary.append({
                    "suite_id": suite, "tolerance": float(threshold), "workload_stratum": stratum,
                    "matched_pair_count": len(members), "unique_sources": len({row["source_id_a"] for row in members} | {row["source_id_b"] for row in members}),
                    "total_traffic_difference": sum(traffic), "median_traffic_difference": percentile(traffic, 0.5),
                    "headroom_gap_median": percentile(gaps, 0.5), "headroom_gap_q1": percentile(gaps, 0.25),
                    "headroom_gap_q3": percentile(gaps, 0.75), "headroom_gap_iqr": percentile(gaps, 0.75) - percentile(gaps, 0.25),
                    "headroom_gap_maximum": max(gaps) if gaps else float("nan"),
                    "fraction_gap_ge_5pp": sum(value >= 0.05 for value in gaps) / len(gaps) if gaps else float("nan"),
                    "fraction_gap_ge_8pp": sum(value >= 0.08 for value in gaps) / len(gaps) if gaps else float("nan"),
                })
    atomic_csv(RESULTS / "source_disjoint_matching_summary.csv", summary)
    lines = [
        "# Outcome-blind one-to-one source matching",
        "",
        f"Exact matching used locally available NetworkX {nx.__version__}. It passed {validation_cases} comparisons against exhaustive enumeration on graphs with at most eight nodes. The matching function accepts only source IDs and integer raw traffic; its frozen pair artifact records `outcome_fields_read: false`. Headroom was joined afterward.",
        "",
        "The objective is maximum pair count, minimum exact rational total symmetric traffic difference, then the lexicographically smallest sorted edge list. Each source appears at most once per suite and tolerance.",
        "",
        "| Suite | Traffic threshold | Pairs | Median traffic diff | Median H_B gap | IQR | Max | >=5pp | >=8pp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if row["workload_stratum"] != "all":
            continue
        lines.append(
            f"| {row['suite_id']} | {100*float(row['tolerance']):.0f}% | {row['matched_pair_count']} | {float(row['median_traffic_difference']):.4f} | {float(row['headroom_gap_median']):.4f} | {float(row['headroom_gap_iqr']):.4f} | {float(row['headroom_gap_maximum']):.4f} | {float(row['fraction_gap_ge_5pp']):.3f} | {float(row['fraction_gap_ge_8pp']):.3f} |"
        )
    lines += ["", "Per-workload and mixed-workload strata are reported in `source_disjoint_matching_summary.csv`."]
    atomic_text(RESULTS / "source_disjoint_matching_summary.md", "\n".join(lines) + "\n")
    return output, summary


if __name__ == "__main__":
    pairs, summary = run()
    print(json.dumps({"matched_pairs": len(pairs), "summary_rows": len(summary)}, sort_keys=True))
