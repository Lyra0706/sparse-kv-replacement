"""Accepted X1 only: unchanged lifecycle replay at the three frozen capacities."""
from __future__ import annotations
import csv
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from resume_prerequisites import HERE, RESUME, sha, write_json, log
from validate_external_traces import verify_frozen, validate_packed, replay_request
from prepare_resume import write_csv

REQUEST_FIELDS=["source_id","pool_id","workload","context_tokens","decode_steps","B_over_K_bound","capacity","C","M_LRU","M_Belady","E","H_B","eta","H2D_bytes","bytes_per_generated_token","evictions","first_fetches","demand_refetches","Belady_H2D_bytes","Belady_bytes_per_generated_token","Belady_evictions","Belady_first_fetches","Belady_demand_refetches","C_H2D_bytes","C_bytes_per_generated_token"]


def read_csv(path):
    if not path.exists(): return []
    with path.open(encoding="utf-8",newline="") as handle: return list(csv.DictReader(handle))


def aggregate(rows):
    grouped=defaultdict(list)
    for row in rows: grouped[(row["context_tokens"],row["B_over_K_bound"])].append(row)
    context_rows=[]
    for (context,ratio),group in sorted(grouped.items()):
        c=sum(r["C"] for r in group)
        lru=sum(r["M_LRU"] for r in group)
        belady=sum(r["M_Belady"] for r in group)
        context_rows.append({"context_tokens":context,"B_over_K_bound":ratio,"capacity":group[0]["capacity"],"source_groups":len(group),
            "C":c,"M_LRU":lru,"M_Belady":belady,"E":(lru-c)/lru,"H_B":(lru-belady)/lru,
            "eta":(lru-belady)/(lru-c) if lru>c else "undefined",
            "H_B_request_mean":statistics.mean(r["H_B"] for r in group),"H_B_request_median":statistics.median(r["H_B"] for r in group),
            "H2D_bytes":sum(r["H2D_bytes"] for r in group),"bytes_per_generated_token":sum(r["H2D_bytes"] for r in group)/sum(r["decode_steps"] for r in group),
            "evictions":sum(r["evictions"] for r in group),"first_fetches":sum(r["first_fetches"] for r in group),"demand_refetches":sum(r["demand_refetches"] for r in group)})
    fields=["context_tokens","B_over_K_bound","capacity","source_groups","C","M_LRU","M_Belady","E","H_B","eta","H_B_request_mean","H_B_request_median","H2D_bytes","bytes_per_generated_token","evictions","first_fetches","demand_refetches"]
    write_csv(HERE/"results/per_context_results.csv",context_rows,fields)
    paired=[]
    by_key={(r["source_id"],r["context_tokens"],r["B_over_K_bound"]):r for r in rows}
    for row in rows:
        for larger in [8192,16384]:
            if larger<=row["context_tokens"]: continue
            other=by_key.get((row["source_id"],larger,row["B_over_K_bound"]))
            if other:
                paired.append({"source_id":row["source_id"],"pool_id":row["pool_id"],"B_over_K_bound":row["B_over_K_bound"],
                    "lower_context":row["context_tokens"],"higher_context":larger,"H_B_lower":row["H_B"],"H_B_higher":other["H_B"],
                    "delta_H_B":other["H_B"]-row["H_B"],"delta_E":other["E"]-row["E"],"delta_LRU_bytes_per_token":other["bytes_per_generated_token"]-row["bytes_per_generated_token"]})
    write_csv(HERE/"results/paired_context_results.csv",paired,["source_id","pool_id","B_over_K_bound","lower_context","higher_context","H_B_lower","H_B_higher","delta_H_B","delta_E","delta_LRU_bytes_per_token"])
    capacity=[]
    for row in rows:
        for larger in [2,4]:
            if larger<=row["B_over_K_bound"]: continue
            other=by_key.get((row["source_id"],row["context_tokens"],larger))
            if other:
                capacity.append({"source_id":row["source_id"],"pool_id":row["pool_id"],"context_tokens":row["context_tokens"],
                    "lower_B_over_K_bound":row["B_over_K_bound"],"higher_B_over_K_bound":larger,
                    "H_B_lower":row["H_B"],"H_B_higher":other["H_B"],"delta_H_B":other["H_B"]-row["H_B"],"delta_E":other["E"]-row["E"],
                    "same_trace":True})
    write_csv(HERE/"results/capacity_sensitivity.csv",capacity,["source_id","pool_id","context_tokens","lower_B_over_K_bound","higher_B_over_K_bound","H_B_lower","H_B_higher","delta_H_B","delta_E","same_trace"])
    return context_rows,paired,capacity


def main():
    frozen=verify_frozen()
    x0=json.loads((HERE/"results/x0_semantic_gate.json").read_text())
    assert x0["semantic_verdict"]=="X0_SEMANTIC_GATE_PASS"
    sources=json.loads((RESUME/"frozen_source_inputs.json").read_text())["requests"]
    accepted=read_csv(HERE/"results/accepted_trace_manifest.csv")
    rows=[]
    for manifest in accepted:
        assert manifest["status"]=="COMPLETE_VALID"
        assert manifest["plan_sha256"]==sha(HERE/"experiment_plan_resume_addendum.json")
        packed_path=HERE/manifest["packed_trace_path"]
        assert sha(packed_path)==manifest["packed_trace_sha256"]
        out=packed_path.parent
        assert sha(out/"normalized_trace.jsonl")==manifest["normalized_trace_sha256"]
        context=int(manifest["context_tokens"])
        cache=out/"replay_completion.json"
        if cache.exists():
            prior=json.loads(cache.read_text())
            assert prior["trace_sha256"]==manifest["packed_trace_sha256"] and prior["implementation_sha256"]==sha(Path(__file__))
            assert prior["capacities"]==frozen["capacities"]
            rows.extend(prior["rows"])
            print(f"CPU resume skip {manifest['pool_id']}/{context}",flush=True)
            continue
        packed=[json.loads(line) for line in packed_path.read_text().splitlines() if line.strip()]
        _,_,trace=validate_packed(packed,sources[manifest["pool_id"]],context,128)
        floor=replay_request(trace,"demand_only_first_fetch_floor",None)
        assert floor.generated_birth_h2d==0 and floor.origin_h2d["UNKNOWN"]==0
        request_rows=[]
        policy_rows=[floor.row()]
        for ratio,capacity in zip([1,2,4],frozen["capacities"]):
            lru=replay_request(trace,"event_atomic_lru",capacity)
            belady=replay_request(trace,"matched_capacity_event_atomic_belady",capacity)
            assert floor.h2d_blocks<=belady.h2d_blocks<=lru.h2d_blocks
            assert all(r.generated_birth_h2d==0 and r.origin_h2d["UNKNOWN"]==0 and r.h2d_bytes==r.h2d_blocks*4096 for r in [lru,belady])
            policy_rows.extend([lru.row(),belady.row()])
            c,m,b=floor.h2d_blocks,lru.h2d_blocks,belady.h2d_blocks
            request_rows.append({"source_id":manifest["source_id"],"pool_id":manifest["pool_id"],"workload":manifest["workload"],
                "context_tokens":context,"decode_steps":128,"B_over_K_bound":ratio,"capacity":capacity,
                "C":c,"M_LRU":m,"M_Belady":b,"E":(m-c)/m,"H_B":(m-b)/m,"eta":(m-b)/(m-c) if m>c else "undefined",
                "H2D_bytes":lru.h2d_bytes,"bytes_per_generated_token":lru.h2d_bytes/128,"evictions":lru.evictions,
                "first_fetches":lru.first_fetches,"demand_refetches":lru.demand_refetches,
                "Belady_H2D_bytes":belady.h2d_bytes,"Belady_bytes_per_generated_token":belady.h2d_bytes/128,"Belady_evictions":belady.evictions,
                "Belady_first_fetches":belady.first_fetches,"Belady_demand_refetches":belady.demand_refetches,
                "C_H2D_bytes":floor.h2d_bytes,"C_bytes_per_generated_token":floor.h2d_bytes/128})
        write_json(out/"replay_policy_records.json",policy_rows)
        write_json(cache,{"status":"PASS","trace_sha256":manifest["packed_trace_sha256"],"implementation_sha256":sha(Path(__file__)),
            "capacities":frozen["capacities"],"rows":request_rows})
        rows.extend(request_rows)
        write_csv(HERE/"results/per_request_results.csv",rows,REQUEST_FIELDS)
        aggregate(rows)
        log("CPU_replay_checkpoint",{"pool_id":manifest["pool_id"],"context":context,"capacities":frozen["capacities"],"rows":request_rows})
        print(f"CPU replay accepted {manifest['pool_id']}/{context} at 256/512/1024 PASS",flush=True)
    write_csv(HERE/"results/per_request_results.csv",rows,REQUEST_FIELDS)
    aggregate(rows)
    write_json(RESUME/"resume_state.json",{"checkpoint":"CPU_REPLAY_COMPLETE","accepted_X1_traces":len(accepted),"rows":len(rows),"x0_pass":True,"headroom_inspected":bool(rows)})


if __name__=="__main__":
    log("command",{"argv":sys.argv,"python":sys.executable})
    main()
