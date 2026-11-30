"""Sequential local execution of the frozen X1 schedule, with explicit stop gates."""
from __future__ import annotations
import json
import subprocess
import sys
from resume_prerequisites import HERE, RESUME, sha, write_json, note, log
from validate_external_traces import verify_frozen
from collect_external_traces import schedule


def main():
    frozen=verify_frozen()
    x0=json.loads((HERE/"results/x0_semantic_gate.json").read_text())
    assert x0["semantic_verdict"]=="X0_SEMANTIC_GATE_PASS" and x0["trace_accepted"]
    implementation=[{"file":name,"sha256":sha(HERE/name)} for name in ["collect_external_traces.py","replay_external_traces.py","execute_x1.py","validate_external_traces.py","x0_semantic_gate.py"]]
    seal=RESUME/"x1_implementation_seal.json"
    if seal.exists(): assert json.loads(seal.read_text())==implementation
    else: write_json(seal,implementation)
    for pool_id,context in schedule(frozen):
        command=[sys.executable,"-B",str(HERE/"collect_external_traces.py"),"--pool-id",pool_id,"--context",str(context)]
        log("command",{"argv":command,"driver":"execute_x1"})
        result=subprocess.run(command)
        if result.returncode:
            write_json(RESUME/"x1_driver_stop.json",{"status":"LOCAL_IMPLEMENTATION_EXECUTION_BLOCKER","returncode":result.returncode,"pool_id":pool_id,"context":context})
            raise RuntimeError("X1 subprocess did not produce a completed checkpoint")
        completion=json.loads((RESUME/"x1_traces"/f"{pool_id}_{context}"/"completion.json").read_text())
        replay=[sys.executable,"-B",str(HERE/"replay_external_traces.py")]
        log("command",{"argv":replay,"driver":"execute_x1"})
        assert subprocess.run(replay).returncode==0
        if completion["status"]!="COMPLETE_VALID":
            stop={"status":completion["status"],"pool_id":pool_id,"context":context,"all_remaining_X1_jobs":"NOT_RUN_AFTER_STOP"}
            write_json(RESUME/"x1_driver_stop.json",stop)
            if completion["status"]=="LOCAL_CUDA_OOM":
                accepted=[]
                for path in (RESUME/"x1_traces").glob("*/completion.json"):
                    item=json.loads(path.read_text())
                    if item["status"]=="COMPLETE_VALID": accepted.append(item["manifest"])
                assert any(r["context_tokens"]==4096 for r in accepted),"No accepted local4K; Runpod not yet justified"
                remaining=[(p,n) for p,n in schedule(frozen) if not any(r["pool_id"]==p and r["context_tokens"]==n for r in accepted)]
                prompt=f"""# Execution-only continuation of the frozen bounded Llama X1 experiment

Local X0 passed all448 strict sparse events at BF16 absolute0.005 with zero exceedances. At least one local4K/128 X1 trace is accepted. Local stop: CUDA OOM at {pool_id}/{context}; no unresolved semantic mismatch. This document authorizes no automatic cloud provisioning.

Use only meta-llama/Llama-3.2-1B at {frozen['model_revision']}, identical tokenizer, BF16, pages16, budget8/query head, full layers0/1 and canonical Quest-reference remaining layers. Preserve original plan/addendum/input/implementation seals and accepted checkpoints. Selected sources and exact prompts are in resume/frozen_source_inputs.json. Transfer artifacts without the HF credential store or any token. Authenticate securely if required.

Use a compatible runtime matching the recorded software versions. Do not guess/upgrade scientific dependencies, change eager prefill, dtype, sparse arithmetic, tolerance or trace validation. A24GiB RTX4090 may still OOM for a larger frozen context; record and stop instead of changing the attention backend or input.

Completed local traces must not be recollected. Remaining exact source/context pairs: {json.dumps(remaining)}. Each has128 cached closed-loop steps and20 predefined semantic spots plus all-event structural/finite/gather/cache/RoPE checks. Reuse collector and accepted-only replay scripts. Failed local OOM checkpoint remains provenance; execute the same uncompleted job in a separate cloud-attempt output directory inside this branch, preserving accepted checkpoint hashes. Record every command, model/input/implementation checksum, per-run GPU resource usage and checkpoint.

CPU replay only accepted complete traces at capacities256/512/1024 using unchanged event-atomic LRU, matched-capacity Belady and demand-only first-fetch floor; use inherited lifecycle ordering and no same-event birth H2D. Report C/LRU/Belady/E/H_B and existing traffic metrics. No baseline rerun, additional capacities, policy, predictor, model family, source shopping, manuscript edit or retrospective tuning. Stop on any semantic mismatch. Re-run protected CAL integrity before/after. Produce the bounded report and preserve unrun/resource-blocked cells as N/A, not zero.
"""
                note(HERE/"results/runpod_execution_prompt.md",prompt)
            print(json.dumps(stop),flush=True)
            return
    write_json(RESUME/"x1_driver_stop.json",{"status":"ALL_FROZEN_X1_JOBS_COMPLETE","jobs":14})
    print("ALL_FROZEN_X1_JOBS_COMPLETE",flush=True)


if __name__=="__main__":
    log("command",{"argv":sys.argv,"python":sys.executable})
    main()
