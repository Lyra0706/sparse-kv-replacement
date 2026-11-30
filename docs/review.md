# Research and code review

## Research contribution

The artifact distinguishes the first-fetch floor, the residual above the floor
under a matched-capacity future-aware policy, and LRU-specific headroom. The
same selected stream is replayed over five capacities. The reference selector
is checked against a scalar oracle and a masked-dense consumer. Source-group
bootstrap and source-disjoint matching address dependence between samples.

The recorded results concern two small same-family checkpoints, three
LongBench categories, short contexts and one reference selector. A single
Llama trace provides limited cross-family sensitivity. Neither a deployable
replacement mechanism nor a serving speedup is established. Possible research
directions include longer contexts, multiple tenants, different initial
residency, and measuring system-level overlap and latency.

## Findings

1. **Full replay not verified in this export.** `verify_evidence.py` verifies
   hashes and aggregate arithmetic. Historical capacity stages rely on prior
   domain curves and contract checkpoints. Run all 84 inputs in an isolated
   environment, compare every output row and document the exact environment
   before claiming end-to-end reproduction.
2. **Historical integrity gate is not portable.**
   `analysis/final_contract_capacity_audit/audit_protected_inputs.py` hashes
   names, sizes and modification times of historical directory trees. Its
   snapshot does not match the present research tree. Use a separately
   versioned content manifest and preserve the historical seal as provenance.
3. **Trace regeneration requires additional work.** The collector uses the
   original public-pool data, model revisions, tokenization, suite manifests
   and a model adapter. Text data and weights are absent, and the adapter's
   provenance is unresolved. Supply and validate a data acquisition and token
   construction workflow on a clean machine.
4. **Llama replay is partially packaged.** Two accepted packed traces and
   result tables are present. Remote orchestration and historical plans have
   additional dependencies. The traces have not been replayed in this export.
5. **Results need careful interpretation.** Local births incur zero direct
   H2D, infinite retention and finite policies have different capacities, and
   aggregate ratios weight by traffic. Selector checks do not establish
   optimized Quest kernel parity.
6. **Publishing rights and data are unresolved.** Review adapter provenance,
   author rights, data and model terms, secret scans, trace distribution and
   transitive dependencies before release.

## Layout and data choices

The `analysis/` hierarchy preserves historical relative imports. It is less
discoverable than the implementation/benchmark layouts of research systems such
as [OmniServe](https://github.com/mit-han-lab/omniserve) and
[AWQ](https://github.com/mit-han-lab/llm-awq), but avoids a semantic rewrite of
the scientific code. A future refactor should introduce explicit entry points,
platform-specific pinned environments and data-root arguments, with output
equivalence checked against the retained tables.

Request-level and suite-level CSVs, splits, source-disjoint matches, event maps
and validation reports provide evidence for claims or inputs to replay. Some
historical reports and derived tables remain for traceability; remove redundant
copies after supported workflows and the artifact manifest are fixed. Full
datasets, weights, manuscript sources and rendered figures are excluded.
