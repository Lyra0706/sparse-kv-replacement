"""Inherited trace/lifecycle validation, isolated from accepted CAL artifacts."""
from __future__ import annotations
import importlib.util
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from resume_prerequisites import HERE, ROOT, RESUME, sha, write_json

QUEST = ROOT / "analysis/quest_reference_trace"
FINAL = ROOT / "analysis/final_contract_capacity_audit"
PRIOR = ROOT / "analysis/promotion_regret_characterization"
for path in [PRIOR, QUEST, FINAL]:
    sys.path.insert(0, str(path))
from model_adapter import packed_events_to_raw_rows
from normalize_trace import normalize_rows
from event_builder import build_events, validate_rows, RequestMetadata
from common import Event, RequestTrace
from page_lifecycle import replay_request
from belady_exactness import exhaustive_belady_h2d
from reference_selector import query_to_kv_head, normalize_query_pages_to_kv_heads


def verify_frozen():
    for line in (HERE / "experiment_plan_resume_addendum.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert sha(HERE / name) == expected, "Frozen resume plan changed"
    return json.loads((HERE / "experiment_plan_resume_addendum.json").read_text())


def small_contract_checks():
    tmp = RESUME / "tmp"
    tmp.mkdir(exist_ok=True)
    tempfile.tempdir = str(tmp)
    spec = importlib.util.spec_from_file_location("external_quest_contract_tests", QUEST / "deterministic_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = ["test_vectorized_selector_matches_scalar_oracle", "test_gqa_page_union_normalization",
             "test_non_contiguous_page_gather", "test_partial_final_page", "test_page_boundary_token_insertion",
             "test_sparse_output_matches_masked_dense", "test_normalized_replay_determinism"]
    passed = []
    for name in names:
        getattr(module, name)()
        passed.append(name)
    assert [query_to_kv_head(q,32,8) for q in range(32)] == [q//4 for q in range(32)]
    pages = [[q*7+i for i in range(7)] + [999] for q in range(32)]
    union = normalize_query_pages_to_kv_heads(pages,num_query_heads=32,num_kv_heads=8)
    assert all(set(union[k]) == set().union(*(set(pages[q]) for q in range(4*k,4*k+4))) for k in range(8))
    assert sum(map(len,union.values())) <= 256
    passed.append("actual_config_GQA_union_and_legal_bound")
    tiny = [Event(0,0,2,frozenset([0,1]),frozenset([1]),frozenset([1])),
            Event(1,1,2,frozenset([1,2]),frozenset([1]),frozenset()),
            Event(2,2,2,frozenset([0,1]),frozenset([1]),frozenset())]
    trace = RequestTrace("synthetic_contract","tiny","tiny","synthetic","synthetic",{2:tuple(tiny)},("p0","p1","p2"),"synthetic","synthetic")
    lru = replay_request(trace,"event_atomic_lru",2)
    belady = replay_request(trace,"matched_capacity_event_atomic_belady",2)
    floor = replay_request(trace,"demand_only_first_fetch_floor",None)
    assert belady.h2d_blocks == exhaustive_belady_h2d(tiny,2)
    assert floor.h2d_blocks == 2 and floor.generated_birth_h2d == 0
    assert floor.h2d_blocks <= belady.h2d_blocks <= lru.h2d_blocks
    assert all(r.h2d_bytes == r.h2d_blocks*4096 for r in [lru,belady,floor])
    passed.append("exact_legal_tiny_LRU_Belady_floor_lifecycle_contract")
    result = {"status":"PASS","tests":passed,"actual_model_semantic_gate":False}
    write_json(RESUME / "results/small_contract_checks.json",result)
    return result


def validate_packed(packed, source, context, decode_steps, complete_required=True):
    frozen = verify_frozen()
    architecture = frozen["architecture"]
    seen = set()
    for event in packed:
        step, layer = int(event["decode_step"]), int(event["layer_id"])
        assert (step,layer) not in seen
        seen.add((step,layer))
        assert 0 <= step < decode_steps and 2 <= layer < architecture["layers"]
        seq_len = context+step+1
        assert event["seq_len"] == seq_len
        assert event["num_query_heads"] == 32 and event["num_kv_heads"] == 8
        assert event["kv_head_for_query_head"] == [q//4 for q in range(32)]
        assert event["page_size_tokens"] == 16 and event["page_budget"] == 8
        assert event["kv_dtype"] == "bfloat16" and event["head_dim"] == 64
        assert event["model_id"] == frozen["model_id"]
        assert event["per_kv_head_page_bytes"] == frozen["per_kv_head_page_bytes"]
        newest = (seq_len-1)//16
        for q, pages in enumerate(event["query_head_selected_pages"]):
            assert len(pages) == 8 and len(set(pages)) == 8 and pages[-1] == newest
            assert all(0 <= page <= newest for page in pages)
            assert set(pages) == set(event["consumer_pages_by_query_head"][q])
        expected = normalize_query_pages_to_kv_heads(event["consumer_pages_by_query_head"],num_query_heads=32,num_kv_heads=8)
        assert {int(k):v for k,v in event["kv_head_union_pages"].items()} == expected
        assert sum(map(len,expected.values())) <= frozen["k_bound"]
    if complete_required:
        assert seen == {(step,layer) for step in range(decode_steps) for layer in range(2,16)}, "incomplete trace"
    raw = packed_events_to_raw_rows(packed)
    normalized, summary = normalize_rows(raw)
    validate_rows(normalized)
    metadata = RequestMetadata(request_id=str(packed[0]["request_id"]),workload_class=source["workload_class"],
        sample_id=source["pool_id"],input_tokens=context,decode_steps=decode_steps,model_id=frozen["model_id"],model_revision=frozen["model_revision"])
    built = build_events(normalized,{metadata.request_id:metadata})
    blocks = sorted({block for event in built for block in event.block_refs})
    index = {name:i for i,name in enumerate(blocks)}
    by_layer = defaultdict(list)
    event_rows = []
    for event in built:
        demand,writes,births = set(event.demand_blocks),set(event.write_blocks),set(event.new_page_birth_blocks)
        assert births.issubset(writes) and writes.issubset(demand)
        assert len(writes) == 8
        expected_birth = (context+event.decode_step)%16 == 0
        assert bool(births) == expected_birth
        assert len(event.partial_page_update_blocks) == (0 if expected_birth else 8)
        for name,ref in event.block_refs.items():
            assert 0 <= ref.kv_head_id < 8 and 0 <= ref.logical_page_index <= (context+event.decode_step)//16
            if ref.logical_page_index >= context//16:
                # Any decode-origin page must have reached its legal birth step.
                assert ref.logical_page_index*16-context <= event.decode_step
        compact = Event(len(by_layer[event.layer_id]),event.decode_step,event.layer_id,
                        frozenset(index[b] for b in demand),frozenset(index[b] for b in writes),frozenset(index[b] for b in births))
        by_layer[event.layer_id].append(compact)
        event_rows.append({"decode_step":event.decode_step,"layer_id":event.layer_id,"demand_blocks":len(demand),
                           "births":len(births),"partial_updates":len(event.partial_page_update_blocks),"schema_lifecycle_status":"PASS"})
    # Rebuild serialized input deterministically; no GPU recollection is needed.
    serialized = json.dumps(normalized,sort_keys=True,separators=(",",":"))
    normalized2,_ = normalize_rows(packed_events_to_raw_rows(packed))
    assert serialized == json.dumps(normalized2,sort_keys=True,separators=(",",":"))
    trace = RequestTrace("external",metadata.request_id,source["pool_id"],source["workload"],source["workload_class"],
                        {k:tuple(v) for k,v in by_layer.items()},tuple(blocks),"pending_file_checksum","stable_block_map")
    return normalized,event_rows,trace
