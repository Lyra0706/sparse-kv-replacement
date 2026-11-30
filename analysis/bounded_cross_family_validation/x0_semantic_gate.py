"""Strict local X0 using unchanged canonical BF16 selector and sparse consumer."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from resume_prerequisites import HERE, ROOT, RESUME, RESULTS, MODEL_ID, REVISION, sha, write_json, note, log
from validate_external_traces import verify_frozen, small_contract_checks, validate_packed, replay_request
import model_adapter as adapter
from reference_sparse_attention import reference_sparse_attention as canonical_consumer
from prepare_resume import write_csv


class SemanticFailure(Exception):
    pass


class NullWriter:
    def write(self,*args): pass
    def close(self): pass


def jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as handle:
        for row in rows: handle.write(json.dumps(row,sort_keys=True)+"\n")


class ConsumerAuditor:
    def __init__(self,state,context):
        self.state,self.context = state,context
        self.expected = {}
        self.tails = {}
        self.current_layer = None
        self.observations = []
        self.failures = []

    def pre(self,module,args,kwargs):
        hidden = kwargs.get("hidden_states",args[0] if args else None)
        if hidden.shape[1] != 1: return
        layer = int(module.layer_idx)
        self.current_layer = layer
        position = self.context+self.state.current_decode_step
        ids = kwargs.get("position_ids")
        cache = kwargs.get("past_key_values")
        valid_position = ids is not None and ids.tolist() == [[position]] and cache.get_seq_length(layer) == position
        if layer < 2:
            if not valid_position: self.failures.append({"check":"cache_positions","layer":layer,"step":self.state.current_decode_step})
            return
        shape = (*hidden.shape[:-1],-1,module.head_dim)
        q = module.q_proj(hidden).view(shape).transpose(1,2)
        k = module.k_proj(hidden).view(shape).transpose(1,2)
        v = module.v_proj(hidden).view(shape).transpose(1,2)
        cos,sin = kwargs["position_embeddings"]
        def rotate(x):
            first,second = x.chunk(2,dim=-1)
            return torch.cat((-second,first),dim=-1)
        expected_q = (q*cos.unsqueeze(1)+rotate(q)*sin.unsqueeze(1))[0,:,0,:]
        expected_k = (k*cos.unsqueeze(1)+rotate(k)*sin.unsqueeze(1))[0,:,0,:]
        # Independent llama3 scaled-frequency construction from the pinned config.
        freq = 1.0/(500000.0**(torch.arange(0,64,2,device=hidden.device,dtype=torch.float32)/64))
        wave = 2*math.pi/freq
        smooth = (8192/wave-1)/3
        middle = (1-smooth)*freq/32+smooth*freq
        freq = torch.where(wave>8192,freq/32,torch.where(wave<2048,freq,middle))
        angle = position*torch.cat((freq,freq))
        cos_error = float((cos[0,0].float()-angle.cos().to(cos.dtype).float()).abs().max())
        sin_error = float((sin[0,0].float()-angle.sin().to(sin.dtype).float()).abs().max())
        self.expected[layer] = {"q":expected_q,"k":expected_k,"v":v[0,:,0,:],
            "cache_positions":bool(valid_position),"rope":max(cos_error,sin_error)<=0.005,
            "rope_max_abs_error":max(cos_error,sin_error)}

    def consumer(self,q,k,v,pages,**kwargs):
        result = canonical_consumer(q,k,v,pages,**kwargs)
        layer = self.current_layer
        expected = self.expected[layer]
        checks = {"cache_positions":expected["cache_positions"],"rope":expected["rope"],
                  "QKV_cache_write":torch.equal(q,expected["q"]) and torch.equal(k[:,-1],expected["k"]) and torch.equal(v[:,-1],expected["v"]),
                  "cache_length":k.shape[1] == self.context+self.state.current_decode_step+1,
                  "no_NaN_Inf":all(bool(torch.isfinite(t).all()) for t in [q,k,v,result.output,result.masked_dense_output]),
                  "KV_gathers":True}
        if layer in self.tails:
            pk,pv = self.tails[layer]
            checks["prior_cache_token_preserved"] = torch.equal(pk,k[:,-2]) and torch.equal(pv,v[:,-2])
        for qh,actual_tokens in enumerate(result.consumer_token_indices_by_query_head):
            kvh = qh//4
            expected_tokens = sorted({i for page in pages[qh] for i in range(page*16,min(k.shape[1],(page+1)*16))})
            ids = torch.tensor(actual_tokens,device=k.device,dtype=torch.long)
            checks["KV_gathers"] &= actual_tokens == expected_tokens and torch.equal(k[kvh].index_select(0,ids),k[kvh,actual_tokens]) and torch.equal(v[kvh].index_select(0,ids),v[kvh,actual_tokens])
        self.tails[layer] = (k[:,-1].clone(),v[:,-1].clone())
        observation = {"step":self.state.current_decode_step,"layer":layer,"checks":checks,
                       "rope_max_abs_error":expected["rope_max_abs_error"],
                       "sparse_dense_max_abs_error":result.max_abs_error,"outside_tolerance":result.outside_tolerance}
        if result.outside_tolerance:
            difference = (result.output.float()-result.masked_dense_output.float()).abs()
            bad = (difference>0.005).nonzero()[:8].tolist()
            observation["mismatch_examples"] = [{"query_head":h,"dimension":d,"sparse":float(result.output[h,d]),
                "masked_dense":float(result.masked_dense_output[h,d]),"abs_error":float(difference[h,d])} for h,d in bad]
        self.observations.append(observation)
        for check,passed in checks.items():
            if not passed: self.failures.append({"check":check,"step":self.state.current_decode_step,"layer":layer})
        return result

    def post(self,module,args,kwargs,output):
        if self.state.current_decode_step < 0 or int(module.layer_idx)<2: return
        event = self.state.event_stats[-1]
        checks = {"selector_vs_scalar_score":event.selector_score_max_abs_error<=0.005,
                  "selected_page_sets":event.selector_selected_set_match,
                  "selected_page_order":event.selector_selected_order_match,
                  "trace_consumer":event.trace_consumer_exact_match,
                  "sparse_masked_dense":event.sparse_dense_max_abs_error<=0.005 and event.sparse_dense_outside_tolerance==0}
        for check,passed in checks.items():
            if not passed:
                self.failures.append({"check":check,"step":event.decode_step,"layer":event.layer_id,
                    "max_abs_error":event.sparse_dense_max_abs_error if check=="sparse_masked_dense" else event.selector_score_max_abs_error,
                    "outside_tolerance":event.sparse_dense_outside_tolerance if check=="sparse_masked_dense" else None})
        print(f"X0 event step={event.decode_step} layer={event.layer_id} score_error={event.selector_score_max_abs_error:.8g} sparse_dense_error={event.sparse_dense_max_abs_error:.8g} outside={event.sparse_dense_outside_tolerance}",flush=True)
        # One violated frozen acceptance condition is sufficient to fail X0.
        if self.failures: raise SemanticFailure("Frozen semantic gate violated")


def main():
    frozen = verify_frozen()
    source_data = json.loads((RESUME/"frozen_source_inputs.json").read_text())
    source = source_data["requests"][source_data["x0_pool_id"]]
    ids = source["inputs"]["4096"]["input_ids"]
    assert len(ids)==4096 and frozen["immutable_scientific_fields"]["x0_decode_steps"]==32
    output_dir = RESUME/"x0_attempt_01"
    if (output_dir/"completion.json").exists():
        print("X0_ALREADY_COMPLETED; no rerun",flush=True)
        return
    output_dir.mkdir(exist_ok=True)
    small = small_contract_checks()
    write_json(output_dir/"implementation_before_run.json",[{"file":p.name,"sha256":sha(p)} for p in [Path(__file__),HERE/"validate_external_traces.py"]])
    write_json(output_dir/"collector_contract.json",{"prefill_backend":"inherited eager","logits_to_keep":1,
        "logits_note":"Only unused prompt logits are omitted; KV and final-token logits unchanged",
        "X0_collection_mode":"strict","validation":"every sparse event","failure_rule":"stop at first frozen semantic violation; incomplete traces rejected",
        "context":4096,"decode_steps":32,"dtype":"bfloat16","revision":REVISION,
        "plan_addendum_sha256":sha(HERE/"experiment_plan_resume_addendum.json")})
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32=False
    start = time.perf_counter()
    free,total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    state = adapter.QuestReferenceState(adapter.QuestReferenceConfig(page_size=16,page_budget=8,skip_layers=2,
        model_id=MODEL_ID,tolerance=0.005,collection_mode="strict",trace_format="packed",profile_enabled=True),NullWriter())
    state.current_request_id=source["pool_id"]
    state.current_prompt_hash=source["inputs"]["4096"]["input_ids_sha256"][:16]
    auditor = ConsumerAuditor(state,4096)
    generated=[]
    steps_completed=0
    prefill_pass=False
    exception=None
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
            output=model(input_ids=torch.tensor([ids],device="cuda"),use_cache=True,logits_to_keep=1)
            assert bool(torch.isfinite(output.logits).all())
            past=output.past_key_values
            assert all(past.get_seq_length(layer)==4096 for layer in range(16))
            prefill_pass=True
            next_token=output.logits[:,-1].argmax(-1,keepdim=True)
            print("X0 dense prefill PASS; beginning strict 32-step cached decode",flush=True)
            for step in range(32):
                generated.append(int(next_token.item()))
                state.current_decode_step=step
                output=model(input_ids=next_token,past_key_values=past,use_cache=True,logits_to_keep=1)
                assert bool(torch.isfinite(output.logits).all())
                past=output.past_key_values
                next_token=output.logits[:,-1].argmax(-1,keepdim=True)
                steps_completed+=1
    except Exception as exc:
        exception={"type":type(exc).__name__,"reason":"Frozen semantic violation" if isinstance(exc,SemanticFailure) else "Local implementation/model execution exception"}
        if not isinstance(exc,SemanticFailure): auditor.failures.append({"check":"model_execution","exception_type":type(exc).__name__,"message":str(exc)[:700]})
    resource={"stage":"X0","model_id":MODEL_ID,"context_tokens":4096,"decode_steps":32,"completed_decode_steps":steps_completed,
        "dtype":"bfloat16","peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
        "free_vram_start":free,"total_vram":total,"wall_seconds":time.perf_counter()-start}
    adapter.reference_sparse_attention=canonical_consumer
    jsonl(output_dir/"packed_trace.jsonl",state.packed_events)
    write_json(output_dir/"generation.json",{"input_ids_sha256":source["inputs"]["4096"]["input_ids_sha256"],"generated_tokens_consumed":generated,
        "complete_steps":steps_completed,"model_revision":REVISION,"tokenizer_revision":REVISION,"source_id":source["source_id"]})
    write_json(output_dir/"attention_event_stats.json",[asdict(event) for event in state.event_stats])
    write_json(output_dir/"supplemental_checks.json",auditor.observations)
    structural_pass=False
    event_rows=[]
    trace=None
    if state.packed_events:
        try:
            normalized,event_rows,trace=validate_packed(state.packed_events,source,4096,32,complete_required=steps_completed==32)
            jsonl(output_dir/"normalized_trace.jsonl",normalized)
            structural_pass=True
        except Exception as exc:
            auditor.failures.append({"check":"normalized_schema_lifecycle","exception_type":type(exc).__name__,"message":str(exc)[:500]})
    pass_gate=not auditor.failures and steps_completed==32 and structural_pass
    cpu_replay_pass=False
    if pass_gate:
        # Only accepted X0 trace is replayed. No X1 population result here.
        floor=replay_request(trace,"demand_only_first_fetch_floor",None)
        lru=replay_request(trace,"event_atomic_lru",256)
        belady=replay_request(trace,"matched_capacity_event_atomic_belady",256)
        cpu_replay_pass=floor.h2d_blocks<=belady.h2d_blocks<=lru.h2d_blocks and floor.generated_birth_h2d==0
        if not cpu_replay_pass: auditor.failures.append({"check":"CPU_replay_contract"})
        pass_gate=pass_gate and cpu_replay_pass
    verdict="X0_SEMANTIC_GATE_PASS" if pass_gate else "X0_SEMANTIC_GATE_FAIL_STOP"
    names=["model_forward","tokenizer_context_handling","vectorized_selector_vs_scalar","exact_selected_page_sets",
        "selected_page_ordering","trace_vs_sparse_consumer","GQA_KV_head_union","cache_positions","RoPE","KV_gathers",
        "generated_page_births","partial_page_updates","lifecycle_write_ordering","sparse_vs_identically_masked_dense",
        "no_NaN_Inf","normalized_trace_schema","deterministic_replay_inputs","CPU_replay","exact_small_contract_checks"]
    aliases={"vectorized_selector_vs_scalar":"selector_vs_scalar_score","exact_selected_page_sets":"selected_page_sets",
        "selected_page_ordering":"selected_page_order","trace_vs_sparse_consumer":"trace_consumer","RoPE":"rope",
        "sparse_vs_identically_masked_dense":"sparse_masked_dense","no_NaN_Inf":"no_NaN_Inf"}
    failed_checks={r["check"] for r in auditor.failures}
    checks=[]
    for name in names:
        status="PASS" if pass_gate else "OBSERVED_PASS_PARTIAL"
        if aliases.get(name,name) in failed_checks: status="FAIL"
        if name=="tokenizer_context_handling": status="PASS_FROZEN_INPUT"
        if name=="exact_small_contract_checks": status=small["status"]
        if name=="CPU_replay": status="PASS" if cpu_replay_pass else "NOT_RUN_INVALID_TRACE"
        if name=="model_forward" and not pass_gate: status="PREFILL_PASS_DECODE_INCOMPLETE" if prefill_pass else "FAIL"
        if name=="partial_page_updates" and not any(r["partial_updates"] for r in event_rows): status="NOT_OBSERVED_ON_REAL_TRACE_SMALL_CONTRACT_PASS"
        if name in ["normalized_trace_schema","GQA_KV_head_union","lifecycle_write_ordering","generated_page_births","deterministic_replay_inputs"] and not structural_pass: status="NOT_RUN"
        checks.append({"check":name,"status":status,"coverage_sparse_events":len(state.event_stats)})
    report={"semantic_verdict":verdict,"external_validation_verdict":"PENDING_X1" if pass_gate else "SEMANTIC_OR_NUMERICAL_BLOCKER_NO_RUNPOD",
        "checks":checks,"source":source["pool_id"],"source_id":source["source_id"],"actual_context_tokens":4096,
        "planned_decode_steps":32,"completed_decode_steps":steps_completed,"sparse_events_checked":len(state.event_stats),"expected_sparse_events":448,
        "max_sparse_masked_dense_abs_error":max((r.sparse_dense_max_abs_error for r in state.event_stats),default=None),
        "outside_tolerance_count":sum(r.sparse_dense_outside_tolerance for r in state.event_stats),"frozen_tolerance":0.005,
        "trace_accepted":pass_gate,"prefill_pass":prefill_pass,"repairs_used":0,"failure_details":auditor.failures,
        "exception":exception,"resource":resource,"trace_sha256":sha(output_dir/"packed_trace.jsonl"),"checksum_determinism_scope":"deterministic reconstruction of fixed trace inputs; not a second GPU generation",
        "small_contract_checks":small}
    write_json(HERE/"results/x0_semantic_gate.json",report)
    note(HERE/"results/x0_semantic_gate.md","# X0 resume semantic gate\n\n"+verdict+"\n\nFrozen BF16 absolute tolerance: 0.005; zero exceedances allowed.\n\n"+
        "| Check | Status |\n|---|---|\n"+"\n".join(f"| {r['check']} | {r['status']} |" for r in checks)+"\n\n"+json.dumps({k:report[k] for k in ["planned_decode_steps","completed_decode_steps","sparse_events_checked","max_sparse_masked_dense_abs_error","outside_tolerance_count","failure_details","resource"]},indent=2)+"\n\nPartial observations are not full-run passes. Any failed frozen acceptance condition stops X0 and rejects its trace. Prior access-blocked records remain in resume/prior_access_records; results/final_report.md is unchanged.")
    write_csv(HERE/"results/x0_event_trace_summary.csv",event_rows,["decode_step","layer_id","demand_blocks","births","partial_updates","schema_lifecycle_status"])
    write_csv(HERE/"results/local_resource_report.csv",[resource],list(resource))
    jsonl(HERE/"results/x0_validation_failures.jsonl",auditor.failures)
    write_json(output_dir/"completion.json",report)
    write_json(RESUME/"resume_state.json",{"checkpoint":verdict,"model_id":MODEL_ID,"revision":REVISION,"x0_executed":True,
        "x0_pass":pass_gate,"headroom_inspected":False,"trace_accepted":pass_gate,"repairs_used":0})
    log("X0_completed",report)
    print(json.dumps({k:report[k] for k in ["semantic_verdict","external_validation_verdict","sparse_events_checked","completed_decode_steps","max_sparse_masked_dense_abs_error","failure_details","resource"]}),flush=True)


if __name__=="__main__":
    log("command",{"argv":sys.argv,"python":sys.executable})
    main()
