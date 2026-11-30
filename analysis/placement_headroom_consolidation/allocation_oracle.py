"""Exact offline cross-domain multiple-choice capacity allocation."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


INF = np.int64(2**61)
USES_FUTURE_INFORMATION = True
OFFLINE_ONLY = True


@dataclass(frozen=True)
class Choice:
    capacity: int
    traffic: int
    label: str


@dataclass(frozen=True)
class Entity:
    entity_id: str
    request_id: str
    workload: str
    choices: tuple[Choice, ...]


def prune_dominated_choices(choices: Sequence[Choice]) -> tuple[Choice, ...]:
    by_capacity: dict[int, Choice] = {}
    for choice in sorted(choices, key=lambda item: (item.capacity, item.traffic, item.label)):
        current = by_capacity.get(choice.capacity)
        if current is None or (choice.traffic, choice.label) < (current.traffic, current.label):
            by_capacity[choice.capacity] = choice
    kept: list[Choice] = []
    best = 2**63 - 1
    for choice in (by_capacity[key] for key in sorted(by_capacity)):
        if choice.traffic < best:
            kept.append(choice)
            best = choice.traffic
    if not kept:
        raise ValueError("entity has no choices")
    return tuple(kept)


class ExactMultipleChoiceDP:
    def __init__(self, entities: Sequence[Entity], max_budget: int):
        if not entities:
            raise ValueError("exact allocation requires entities")
        self.entities = tuple(Entity(x.entity_id, x.request_id, x.workload, prune_dominated_choices(x.choices)) for x in entities)
        self.max_budget = int(max_budget)
        self.choice_layers: list[np.ndarray] = []
        dp = np.full(self.max_budget + 1, INF, dtype=np.int64)
        dp[0] = 0
        for entity in self.entities:
            updated = np.full_like(dp, INF)
            picked = np.full(self.max_budget + 1, -1, dtype=np.int16)
            for choice_index, choice in enumerate(entity.choices):
                capacity = int(choice.capacity)
                if capacity > self.max_budget:
                    continue
                source = dp[: self.max_budget - capacity + 1]
                destination = updated[capacity:]
                candidate = source + np.int64(choice.traffic)
                improve = (source < INF) & (candidate < destination)
                destination[improve] = candidate[improve]
                picked[capacity:][improve] = choice_index
            if not np.any(updated < INF):
                raise ValueError(f"budget cannot fit {entity.entity_id}")
            self.choice_layers.append(picked)
            dp = updated
        self.dp = dp

    def solve_budget(self, budget: int) -> tuple[int, int, dict[str, Choice]]:
        values = self.dp[: min(int(budget), self.max_budget) + 1]
        traffic = int(values.min())
        if traffic >= int(INF):
            raise ValueError("no feasible allocation")
        memory = int(np.flatnonzero(values == traffic)[0])
        return memory, traffic, self.backtrack(memory)

    def solve_traffic_limit(self, traffic_limit: int) -> tuple[int, int, dict[str, Choice]]:
        feasible = np.flatnonzero(self.dp <= int(traffic_limit))
        if not len(feasible):
            raise ValueError("no allocation satisfies traffic limit")
        memory = int(feasible[0])
        return memory, int(self.dp[memory]), self.backtrack(memory)

    def backtrack(self, memory: int) -> dict[str, Choice]:
        selected: dict[str, Choice] = {}
        cursor = int(memory)
        for index in range(len(self.entities) - 1, -1, -1):
            entity = self.entities[index]
            picked = int(self.choice_layers[index][cursor])
            if picked < 0:
                raise AssertionError(f"missing backpointer for {entity.entity_id}")
            choice = entity.choices[picked]
            selected[entity.entity_id] = choice
            cursor -= choice.capacity
        if cursor != 0:
            raise AssertionError("allocation backtrack did not reach zero")
        return dict(sorted(selected.items()))


def exhaustive_multiple_choice(entities: Sequence[Entity], budget: int) -> tuple[int, int, dict[str, Choice]]:
    best = None
    for combination in itertools.product(*(entity.choices for entity in entities)):
        memory = sum(choice.capacity for choice in combination)
        if memory > budget:
            continue
        traffic = sum(choice.traffic for choice in combination)
        labels = tuple(choice.label for choice in combination)
        candidate = (traffic, memory, labels, {entity.entity_id: choice for entity, choice in zip(entities, combination)})
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    if best is None:
        raise ValueError("no exhaustive allocation")
    return int(best[1]), int(best[0]), best[3]


def allocation_contributions(entities: Sequence[Entity], selected: Mapping[str, Choice]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for entity in entities:
        choice = selected[entity.entity_id]
        for key in ("suite", f"workload:{entity.workload}", f"request:{entity.request_id}"):
            row = result.setdefault(key, {"slots": 0, "h2d_blocks": 0, "domains": 0})
            row["slots"] += choice.capacity
            row["h2d_blocks"] += choice.traffic
            row["domains"] += 1
    return result
