"""Frozen X1 collector, authorized only after completed local X0 acceptance."""
from __future__ import annotations
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from resume_prerequisites import HERE, RESUME, MODEL_ID, REVISION, sha, write_json, log
from validate_external_traces import verify_frozen, validate_packed
from x0_semantic_gate import ConsumerAuditor, SemanticFailure, NullWriter, jsonl
from prepare_resume import write_csv
import model_adapter as adapter
from reference_sparse_attention import reference_sparse_attention as canonical_consumer
from collect_discovery_traces import default_validation_event_keys


class X1Auditor(ConsumerAuditor):
    def consumer(self,q,k,v,pages,**kwargs):
        result=canonical_consumer(q,k,v,pages,**kwargs)
        expected=self.expected[self.current_layer]
        tensors=[q,k,v,result.output]
        sampled=bool(kwargs.get("compute_masked_dense",True))
        if sampled: tensors.append(result.masked_dense_output)
        checks={"cache_positions":expected["cache_positions"],"rope":expected["rope"],
            "QKV_cache_write":torch.equal(q,expected["q"]) and torch.equal(k[:,-1],expected["k"]) and torch.equal(v[:,-1],expected["v"]),
            "cache_length":k.shape[1]==self.context+self.state.current_decode_step+1,
            "no_NaN_Inf":all(bool(torch.isfinite(t).all()) for t in tensors),"KV_gathers":True}
        if self.current_layer in self.tails:
            pk,pv=self.tails[self.current_layer]
            checks["prior_cache_token_preserved"]=torch.equal(pk,k[:,-2]) and torch.equal(pv,v[:,-2])
        for qh,actual in enumerate(result.consumer_token_indices_by_query_head):
            expected_ids=sorted({i for page in pages[qh] for i in range(page*16,min(k.shape[1],(page+1)*16))})
            indices=torch.tensor(actual,device=k.device,dtype=torch.long)
            checks["KV_gathers"] &= actual==expected_ids and torch.equal(k[qh//4].index_select(0,indices),k[qh//4,actual]) and torch.equal(v[qh//4].index_select(0,indices),v[qh//4,actual])
        self.tails[self.current_layer]=(k[:,-1].clone(),v[:,-1].clone())
        observation={"step":self.state.current_decode_step,"layer":self.current_layer,"sampled_semantics":sampled,
            "checks":checks,"rope_max_abs_error":expected["rope_max_abs_error"]}
        if sampled:
            observation.update(sparse_dense_max_abs_error=result.max_abs_error,outside_tolerance=result.outside_tolerance)
        self.observations.append(observation)
        for check,passed in checks.items():
            if not passed: self.failures.append({"check":check,"step":self.state.current_decode_step,"layer":self.current_layer})
        return result

    def post(self,module,args,kwargs,output):
        if self.state.current_decode_step<0: return
        hidden=output[0] if isinstance(output,tuple) else output
        if not bool(torch.isfinite(hidden).all()):
            self.failures.append({"check":"no_NaN_Inf","step":self.state.current_decode_step,"layer":module.layer_idx})
        if int(module.layer_idx)<2:
            if self.failures: raise SemanticFailure("Frozen position/finite condition violated")
            return
        event=self.state.event_stats[-1]
        checks={"trace_consumer":event.trace_consumer_exact_match}
        sampled=self.state.should_validate_event(event.layer_id)
        if sampled:
            checks.update(selector_vs_scalar_score=event.selector_score_max_abs_error<=0.005,
                selected_page_sets=event.selector_selected_set_match,selected_page_order=event.selector_selected_order_match,
                sparse_masked_dense=event.sparse_dense_max_abs_error<=0.005 and event.sparse_dense_outside_tolerance==0)
            print(f"X1 spot step={event.decode_step} layer={event.layer_id} score_error={event.selector_score_max_abs_error:.8g} sparse_dense_error={event.sparse_dense_max_abs_error:.8g} outside={event.sparse_dense_outside_tolerance}",flush=True)
        for check,passed in checks.items():
            if not passed:
                self.failures.append({"check":check,"step":event.decode_step,"layer":event.layer_id,
                    "sparse_dense_max_abs_error":event.sparse_dense_max_abs_error,"outside_tolerance":event.sparse_dense_outside_tolerance})
        if self.failures: raise SemanticFailure("Frozen X1 validation condition violated")


def schedule(frozen):
    sources=frozen["x1_sources"]
    # Frozen source order, paired 4K/8K first, then genuine 16K anchors.
    return [(source["pool_id"],context) for source in sources for context in [4096,8192]]+[(source["pool_id"],16384) for source in sources if source["supports_16K"]]


def refresh_manifests():
    rows=[]
    resources=[]
    x0=HERE/"results/x0_semantic_gate.json"
    if x0.exists(): resources.append(json.loads(x0.read_text())["resource"])
    for path in sorted((RESUME/"x1_traces").glob("*/completion.json")):
        entry=json.loads(path.read_text())
        resources.append(entry["resource"])
        if entry["status"]=="COMPLETE_VALID": rows.append(entry["manifest"])
    fields=["source_id","pool_id","workload","context_tokens","decode_steps","status","model_id","model_revision","tokenizer_revision","plan_sha256","implementation_sha256","input_ids_sha256","packed_trace_path","packed_trace_sha256","normalized_trace_sha256","semantic_spot_events","total_sparse_events"]
    write_csv(HERE/"results/accepted_trace_manifest.csv",rows,fields)
    resource_fields=list(dict.fromkeys(key for row in resources for key in row))
    write_csv(HERE/"results/local_resource_report.csv",resources,resource_fields)
    return rows


def collect_one(pool_id,context):
    frozen=verify_frozen()
    x0=json.loads((HERE/"results/x0_semantic_gate.json").read_text())
    assert x0["semantic_verdict"]=="X0_SEMANTIC_GATE_PASS" and x0["trace_accepted"]
    assert (pool_id,context) in schedule(frozen)
    inputs=json.loads((RESUME/"frozen_source_inputs.json").read_text())
    source=inputs["requests"][pool_id]
    prompt=source["inputs"][str(context)]
    assert len(prompt["input_ids"])==context
    out=RESUME/"x1_traces"/f"{pool_id}_{context}"
    completion=out/"completion.json"
    if completion.exists():
        previous=json.loads(completion.read_text())
        if previous["status"]=="COMPLETE_VALID":
            row=previous["manifest"]
            assert sha(out/"packed_trace.jsonl")==row["packed_trace_sha256"]
            assert sha(out/"normalized_trace.jsonl")==row["normalized_trace_sha256"]
            assert row["plan_sha256"]==sha(HERE/"experiment_plan_resume_addendum.json")
            assert row["implementation_sha256"]==sha(Path(__file__))
        print(f"X1 checkpoint {pool_id}/{context}: {previous['status']}; no recollection",flush=True)
        refresh_manifests()
        return previous
    out.mkdir(parents=True,exist_ok=True)
    if (out/"attempt_contract.json").exists():
        raise RuntimeError("Interrupted trace requires explicit same-contract resume review; no implicit replacement")
    keys=default_validation_event_keys(128,2,16)
    write_json(out/"attempt_contract.json",{"pool_id":pool_id,"context":context,"decode_steps":128,"dtype":"bfloat16",
        "backend":"inherited eager","logits_to_keep":1,"spot_event_keys":keys,"tolerance":0.005,
        "failure_rule":"stop first validation violation; reject incomplete trace","plan_sha256":sha(HERE/"experiment_plan_resume_addendum.json"),
        "implementation_sha256":sha(Path(__file__)),"X0_pass":True})
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False
    free,total=torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    state=adapter.QuestReferenceState(adapter.QuestReferenceConfig(page_size=16,page_budget=8,skip_layers=2,
        model_id=MODEL_ID,tolerance=0.005,collection_mode="fast",trace_format="packed",profile_enabled=True,
        validation_sample_event_keys=keys),NullWriter())
    state.current_request_id=f"{pool_id}_{context}"
    state.current_prompt_hash=prompt["input_ids_sha256"][:16]
    auditor=X1Auditor(state,context)
    generated=[]
    completed=0
    status="COMPLETE_INVALID"
    error=None
    try:
        model=AutoModelForCausalLM.from_pretrained(RESUME/"model_cache",local_files_only=True,trust_remote_code=False,
            dtype=torch.bfloat16,attn_implementation="eager").to("cuda").eval()
        assert adapter.install_quest_reference_attention(model,state)==16
        adapter.reference_sparse_attention=auditor.consumer
        for layer in model.model.layers:
            layer.self_attn.register_forward_pre_hook(auditor.pre,with_kwargs=True)
            layer.self_attn.register_forward_hook(auditor.post,with_kwargs=True)
        with torch.inference_mode():
            state.current_decode_step=-1
            output=model(input_ids=torch.tensor([prompt["input_ids"]],device="cuda"),use_cache=True,logits_to_keep=1)
            assert bool(torch.isfinite(output.logits).all())
            past=output.past_key_values
            assert all(past.get_seq_length(layer)==context for layer in range(16))
            token=output.logits[:,-1].argmax(-1,keepdim=True)
            print(f"X1 prefill PASS {pool_id}/{context}",flush=True)
            for step in range(128):
                generated.append(int(token.item()))
                state.current_decode_step=step
                output=model(input_ids=token,past_key_values=past,use_cache=True,logits_to_keep=1)
                assert bool(torch.isfinite(output.logits).all())
                past=output.past_key_values
                token=output.logits[:,-1].argmax(-1,keepdim=True)
                completed+=1
                if completed%16==0: print(f"X1 decode {pool_id}/{context}: {completed}/128",flush=True)
        assert completed==128 and not auditor.failures
        assert {f"{r['step']}:{r['layer']}" for r in auditor.observations if r["sampled_semantics"]}==set(keys)
        normalized,event_rows,trace=validate_packed(state.packed_events,source,context,128)
        jsonl(out/"normalized_trace.jsonl",normalized)
        write_csv(out/"event_trace_summary.csv",event_rows,list(event_rows[0]))
        status="COMPLETE_VALID"
    except torch.cuda.OutOfMemoryError:
        status="LOCAL_CUDA_OOM"
        error={"type":"CUDA_OUT_OF_MEMORY","semantic_failure":False}
    except Exception as exc:
        error={"type":type(exc).__name__,"message":str(exc)[:700],"semantic_failure":True}
    torch.cuda.synchronize()
    resource={"stage":"X1","source_id":source["source_id"],"pool_id":pool_id,"model_id":MODEL_ID,"context_tokens":context,
        "decode_steps":128,"completed_decode_steps":completed,"dtype":"bfloat16","status":status,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
        "free_vram_start":free,"total_vram":total,"wall_seconds":time.perf_counter()-start}
    adapter.reference_sparse_attention=canonical_consumer
    jsonl(out/"packed_trace.jsonl",state.packed_events)
    write_json(out/"generation.json",{"consumed_tokens":generated,"complete_steps":completed,"input_ids_sha256":prompt["input_ids_sha256"],"revision":REVISION})
    write_json(out/"supplemental_checks.json",auditor.observations)
    # Numeric values from unsampled EventStats are placeholders, never pass evidence.
    write_json(out/"semantic_spot_stats.json",[asdict(r) for r in state.event_stats if f"{r.decode_step}:{r.layer_id}" in keys])
    write_json(out/"validation_failures.json",auditor.failures)
    manifest={"source_id":source["source_id"],"pool_id":pool_id,"workload":source["workload"],"context_tokens":context,"decode_steps":128,
        "status":status,"model_id":MODEL_ID,"model_revision":REVISION,"tokenizer_revision":REVISION,
        "plan_sha256":sha(HERE/"experiment_plan_resume_addendum.json"),"implementation_sha256":sha(Path(__file__)),
        "input_ids_sha256":prompt["input_ids_sha256"],"packed_trace_path":(out/"packed_trace.jsonl").relative_to(HERE).as_posix(),
        "packed_trace_sha256":sha(out/"packed_trace.jsonl"),"normalized_trace_sha256":sha(out/"normalized_trace.jsonl") if status=="COMPLETE_VALID" else "",
        "semantic_spot_events":len(keys),"total_sparse_events":len(state.event_stats)}
    result={"status":status,"manifest":manifest,"resource":resource,"error":error,"failures":auditor.failures}
    write_json(completion,result)
    refresh_manifests()
    write_json(RESUME/"resume_state.json",{"checkpoint":"X1_TRACE_CHECKPOINT","pool_id":pool_id,"context":context,"status":status,"x0_pass":True,"revision":REVISION})
    log("X1_completed",result)
    print(json.dumps(result),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pool-id",required=True)
    parser.add_argument("--context",type=int,required=True)
    args=parser.parse_args()
    log("command",{"argv":sys.argv,"python":sys.executable})
    collect_one(args.pool_id,args.context)
