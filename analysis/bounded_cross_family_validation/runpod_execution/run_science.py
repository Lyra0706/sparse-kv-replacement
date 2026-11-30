"""Output-only Runpod orchestration of unchanged frozen X0 and X1 modules."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from remote_runtime import BRANCH, ROOT, BASE, OUT, CHECK, save, state, route, sha

class OutputPaths:
    def __init__(self,base,mapping): self.base,self.mapping=base,mapping
    def __truediv__(self,name):
        name=str(name)
        for prefix,target in self.mapping.items():
            if name==prefix: return target
            if name.startswith(prefix+'/'): return target/name[len(prefix)+1:]
        return self.base/name
    def __fspath__(self): return str(self.base)

def atomic_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial')
    with temp.open('w',encoding='utf8',newline='\n') as f:
        for row in rows: f.write(json.dumps(row,sort_keys=True)+'\n')
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)

def csv_write(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.partial')
    with temp.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
        writer.writeheader(); writer.writerows(rows); f.flush(); os.fsync(f.fileno())
    temp.replace(path)

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def log(kind,value):
    with (BASE/'logs/scientific_commands.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'kind':kind,**value},sort_keys=True)+'\n')
        f.flush(); os.fsync(f.fileno())

def finalize(marker,pending,directory):
    files=[p for p in directory.rglob('*') if p.is_file() and p.name not in ['completion.json','completion_checksums.json']]
    files+=list((OUT/'results').glob('*'))
    # Never self-reference aggregate manifests that are refreshed by later units.
    files=[p for p in files if p.name not in ['accepted_trace_manifest.csv','local_resource_report.csv']]
    checks={'files':[{'path':p.relative_to(BASE).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(set(files))],
            'completion_payload_sha256':hashlib.sha256(json.dumps(pending,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    save(directory/'completion_checksums.json',checks)
    save(marker,pending)

def verified(directory):
    marker=directory/'completion.json'
    if not marker.exists(): return None
    value=json.loads(marker.read_text())
    checks=json.loads((directory/'completion_checksums.json').read_text())
    assert hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()==checks['completion_payload_sha256']
    assert all((BASE/r['path']).stat().st_size==r['bytes'] and sha(BASE/r['path'])==r['sha256'] for r in checks['files'])
    return value

def checkpoint_auditor(original,attempt,environment):
    class CheckpointAuditor(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.rolling=hashlib.sha256(); self.completed_events=0
        def post(self,module,args,kwargs,output):
            result=super().post(module,args,kwargs,output)
            step=self.state.current_decode_step; layer=int(module.layer_idx)
            if step>=0 and layer>=2:
                assert not self.failures
                event=self.state.packed_events[-1]
                self.rolling.update((json.dumps(event,sort_keys=True)+'\n').encode())
                self.completed_events+=1
                save(CHECK/(attempt+'_operational.json'),{'attempt_id':attempt,'last_fully_completed_event':self.completed_events-1,
                    'completed_event_count':self.completed_events,'step':step,'layer':layer,'rolling_checksum':self.rolling.hexdigest(),
                    'environment_fingerprint':environment,'utc':datetime.now(timezone.utc).isoformat(),
                    'acceptance':'operational prefix only; requires complete finalized trace and validation'})
            return result
    return CheckpointAuditor

def x0():
    route()
    assert json.loads((OUT/'synthetic_environment_validation.json').read_text())['status']=='PASS'
    assert json.loads((OUT/'runpod_frozen_contract_verification.json').read_text())['status']=='PASS'
    directory=BRANCH/'resume/x0_attempt_03_runpod'
    previous=verified(directory)
    if previous:
        state('X0_PASS' if previous['trace_accepted'] else 'X0_FAIL',rerun_skipped=True)
        return previous
    assert not (directory/'collector_contract.json').exists(),'Uncompleted remote attempt requires recovery audit; cannot overwrite or stitch'
    module=load_module('runpod_original_x0',BRANCH/'x0_semantic_gate.py')
    pending={}
    module.RESUME=OutputPaths(BRANCH/'resume',{'x0_attempt_01':directory,'resume_state.json':CHECK/'scientific_state.json'})
    module.ConsumerAuditor=checkpoint_auditor(module.ConsumerAuditor,'X0_ATTEMPT03_RUNPOD',json.loads((OUT/'remote_environment.json').read_text())['fingerprint'])
    def write(path,value):
        if path==directory/'completion.json': pending['value']=value
        else: save(path,value)
    module.write_json=write; module.jsonl=atomic_jsonl; module.write_csv=csv_write; module.log=log
    module.note=lambda path,value:path.write_text(value.rstrip()+'\n',encoding='utf8')
    state('X0_RUNNING',event_start=0,expected_events=448,local_prefix_reused=False)
    log('command',{'argv':[sys.executable,'-B',str(Path(__file__)),'x0'],'scientific_module_sha256':sha(BRANCH/'x0_semantic_gate.py')})
    module.main()
    report=pending['value']
    finalize(directory/'completion.json',report,directory)
    # Deployment-facing copies retain all original checks and recorded failures.
    save(OUT/'results/x0_runpod_semantic_gate.json',report)
    (OUT/'results/x0_runpod_semantic_gate.md').write_bytes((OUT/'results/x0_semantic_gate.md').read_bytes())
    atomic_jsonl(OUT/'results/x0_runpod_validation_failures.jsonl',report['failure_details'])
    if report['trace_accepted']:
        assert report['sparse_events_checked']==448 and report['completed_decode_steps']==32 and report['outside_tolerance_count']==0
        operational=json.loads((CHECK/'X0_ATTEMPT03_RUNPOD_operational.json').read_text())
        assert operational['completed_event_count']==448 and operational['rolling_checksum']==report['trace_sha256']
        save(OUT/'x0_accepted_manifest.json',{'attempt':'X0_ATTEMPT03_RUNPOD','stage':'X0','packed_trace_sha256':report['trace_sha256'],'accepted':True,'events':448})
        state('X0_PASS',accepted_events=448)
    else:
        state('X0_FAIL',semantic_verdict='X0_SEMANTIC_GATE_FAIL_STOP',stop_reason='SEMANTIC_OR_NUMERICAL_BLOCKER_NO_FURTHER_GPU')
    return report

def x1(pool,context):
    route()
    x0report=verified(BRANCH/'resume/x0_attempt_03_runpod')
    assert x0report and x0report['trace_accepted']
    module=load_module('runpod_original_x1',BRANCH/'collect_external_traces.py')
    directory=BRANCH/'resume/x1_traces'/f'{pool}_{context}'
    previous=verified(directory) if directory.exists() else None
    if previous: return previous
    assert not (directory/'attempt_contract.json').exists(),'Uncompleted remote X1 unit requires recovery audit'
    pending={}
    module.X1Auditor=checkpoint_auditor(module.X1Auditor,f'X1_{pool}_{context}',json.loads((OUT/'remote_environment.json').read_text())['fingerprint'])
    def write(path,value):
        if path==directory/'completion.json': pending['value']=value
        else: save(path,value)
    module.write_json=write; module.jsonl=atomic_jsonl; module.write_csv=csv_write; module.log=log
    state(f'X1_{context//1024}K_RUNNING',pool_id=pool,context=context)
    log('command',{'argv':[sys.executable,'-B',str(Path(__file__)),'x1',pool,str(context)],'scientific_module_sha256':sha(BRANCH/'collect_external_traces.py')})
    result=module.collect_one(pool,context)
    assert result==pending['value']
    finalize(directory/'completion.json',result,directory)
    module.refresh_manifests()
    state(f'X1_{context//1024}K_COMPLETE',pool_id=pool,status=result['status'])
    return result

if __name__=='__main__':
    if sys.argv[1]=='x0': x0()
    elif sys.argv[1]=='x1': x1(sys.argv[2],int(sys.argv[3]))
