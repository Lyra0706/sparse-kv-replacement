# Experiment 7 — Placement-Contract Correctness and Same-Trace Capacity Control

Status: **frozen before result inspection** on 2026-09-04 (America/New_York). This is not a formal public preregistration.

## Scope and immutable inputs

This CPU-only audit uses the 84 held-out SmolLM2 request variants and their existing Quest-reference event caches. No GPU/model trace is collected, Qwen remains terminated, no predictor is retrained, and no paper is rewritten. The protected inventory contains 386 rows and is sealed by SHA-256 `a2a1db79ae48229868eef26131cfa85700579206d4689952054594d7e6b3eb7f`. It includes full SHA-256 validation of every selected `events.jsonl` and `block_id_map.json` against the pre-existing nested event-cache manifests. Large protected directory trees also receive metadata-based path/size/mtime fingerprints.

The exact Uniform2K block-count triples to reproduce are A1 `(43294, 43161, 43161)`, A2 `(60618, 56855, 56753)`, A3 `(165315, 139832, 137758)`, B1 `(95176, 92128, 92078)`, and B2 `(67196, 61368, 61241)` for LRU, Belady, and the demand-only first-fetch floor.

## Frozen lifecycle contract

The audited replay domain is an independent request-layer cache. Finite policies and the floor begin decode with an empty HBM resident set; therefore every prefill-origin page is initially `HOST_ONLY`. A page first introduced by `new_page_birth` is `DECODE_ORIGIN`; an earlier page never introduced by birth is `PREFILL_ORIGIN`; conflicting metadata is `UNKNOWN`.

A same-event generated birth is GPU-local and directly costs zero H2D. The event is classified atomically from event-start residency; demanded nonresident host-backed pages are charged, same-event births are excluded, demand state is installed, generated KV birth/update and represented host write-through occur, generated writes are installed and protected, then an unprotected page may be evicted to finite capacity. Partial-page updates cost no direct H2D. A finite policy may later evict a decode-born page; a later selected demand then incurs H2D. Infinite retention never evicts any initially resident, GPU-born, or legally demand-fetched page.

The floor is named `demand_only_first_fetch_floor`. It begins from the matched empty initial state, performs no future prefetch, charges a host-only page once at its first absent legal demand, charges no same-event birth, and retains every resident page forever. It is capacity-independent under this explicit initial contract.

## Frozen capacity and metrics

The complete demand/write/birth stream is fixed within each request. Capacity alone varies over `B/K_bound = 1, 1.5, 2, 3, 4`. Exact integer capacities are 72, 108, 144, 216, and 288 for Model A and 120, 180, 240, 360, and 480 for Model B. The mapping uses only the configuration-derived bound, never observed future `K_peak`.

- `E(B) = (M_LRU(B)-C(B))/M_LRU(B)` is the excess-over-floor fraction.
- `H_B(B) = (M_LRU(B)-M_Belady(B))/M_LRU(B)` is matched-capacity Belady replacement headroom.
- `eta_B(B) = (M_LRU(B)-M_Belady(B))/(M_LRU(B)-C(B))` is Belady closure of the excess-over-floor gap when defined.

Traffic-weighted estimates use ratios of summed traffic. Request-macro estimates average request-level ratios. Public source/request is the inferential unit and variants sharing `pool_id` remain grouped.

## Frozen inference and matching

All bootstrap procedures use 10,000 resamples and base seed 77007. Paired capacity contrasts are 1→1.5, 1.5→2, 2→3, 3→4, 1→2, and 2→4. Curves are classified directly from unsmoothed exact traffic-derived values.

Paired-context joins use `pool_id` for A1/A2, A2/A3, A1/A3, and B1/B2. This holds source identity fixed, not exact prompt tokens.

Outcome-blind one-to-one matching operates within each suite. Edges use only exact symmetric relative raw-traffic difference at 5% or 10%. The objective is maximum cardinality, then minimum exact total traffic difference, then deterministic lexical tie-breaking. Headroom is read only after the pair list is frozen. The solver must first pass exhaustive enumeration on small graphs.

All verdict thresholds and precedence are encoded verbatim in `experiment_plan.json`. The plan and its hash are immutable after sealing.
