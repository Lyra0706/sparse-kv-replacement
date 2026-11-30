"""Post-POD_STOPPED output routing around unchanged frozen CPU replay."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BRANCH = HERE.parent
ROOT = BRANCH.parents[1]
TREE = BRANCH / 'runpod_return/verified'
RESULTS = BRANCH / 'results'
CPU = BRANCH / 'runpod_cpu'
sys.path.insert(0, str(BRANCH))
from receive_results import sha, read, completion
from validate_external_traces import validate_packed, replay_request, verify_frozen

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w', encoding='utf8', newline='\n') as f:
        f.write(json.dumps(value, sort_keys=True, indent=2) + '\n'); f.flush(); os.fsync(f.fileno())
    temporary.replace(path)

def csv_write(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    temporary.replace(path)

def checkpoint(path, value):
    save(path, value)
    path.with_suffix(path.suffix + '.sha256').write_text(sha(path) + '\n', encoding='utf8')

def cached(path, identity):
    if not path.exists(): return None
    assert sha(path) == path.with_suffix(path.suffix + '.sha256').read_text().strip()
    value = read(path)
    assert value['status'] == 'COMPLETE_VERIFIED' and value['identity'] == identity
    return value

def state(name, **extra):
    save(HERE / 'local_state.json', {'checkpoint': name, 'utc': datetime.now(timezone.utc).isoformat(),
         'pod_stop_confirmation': 'POD_STOPPED', 'confirmation_client_date': '2026-10-06',
         'confirmation_source': 'human user message; pod termination not independently queried',
         'model_inference_rerun': False, **extra})

def rows(path):
    return list(csv.DictReader(path.open(encoding='utf8', newline='')))

def verify_inputs():
    receipt = read(BRANCH / 'runpod_return/local_transfer_verification.json')
    assert receipt['status'] == 'TRANSFER_VERIFIED' and receipt['completion_checksums_verified']
    archive = BRANCH / 'runpod_return/runpod_return_bundle.tar.gz'
    assert sha(archive) == receipt['archive_sha256']
    manifest = BRANCH / 'runpod_return/runpod_return_manifest.csv'
    ready = read(BRANCH / 'runpod_return/return_bundle_ready.json')
    assert sha(manifest) == ready['manifest_sha256']
    returned = rows(manifest)
    assert len(returned) == receipt['member_count']
    assert len([p for p in TREE.rglob('*') if p.is_file()]) == len(returned)
    for row in returned:
        path = TREE / row['path']
        assert path.stat().st_size == int(row['bytes']) and sha(path) == row['sha256'], row['path']
    scientific = read(HERE / 'scientific_dependency_manifest.json')
    for entry in scientific:
        assert sha(ROOT / entry['path']) == entry['sha256'], entry['path']
    for name in ['experiment_plan.sha256', 'experiment_plan_resume_addendum.sha256',
                 'runpod_environment_substitution_addendum.sha256']:
        for line in (BRANCH / name).read_text().splitlines():
            digest, relative = line.split(maxsplit=1)
            assert sha(BRANCH / relative) == digest
    frozen = verify_frozen()
    gate = completion(TREE, TREE / 'outputs/x0_attempt_03_runpod')
    assert gate['semantic_verdict'] == 'X0_SEMANTIC_GATE_PASS' and gate['trace_accepted']
    assert gate['sparse_events_checked'] == 448 and gate['completed_decode_steps'] == 32
    save(CPU / 'input_integrity_verification.json', {'status': 'PASS', 'return_files_verified': len(returned),
         'scientific_dependencies_verified': len(scientific), 'archive_sha256': sha(archive),
         'return_manifest_sha256': sha(manifest), 'source_inputs_sha256': sha(BRANCH / 'resume/frozen_source_inputs.json'),
         'pod_stop_confirmation': 'POD_STOPPED', 'capacity_replay_started_before_confirmation': False})
    return frozen, gate

def preserve_old_outputs():
    old = HERE / 'pre_cpu_outputs'
    marker = old / 'manifest.json'
    if marker.exists(): return read(marker)
    old.mkdir(parents=True, exist_ok=True)
    names = ['accepted_trace_manifest.csv', 'local_resource_report.csv', 'per_request_results.csv',
             'per_context_results.csv', 'paired_context_results.csv', 'capacity_sensitivity.csv',
             'external_validation_summary.md', 'final_report.md']
    records = []
    for name in names:
        path = RESULTS / name
        if path.exists():
            shutil.copy2(path, old / name)
            records.append({'file': name, 'sha256': sha(path), 'bytes': path.stat().st_size})
    save(marker, {'files': records, 'purpose': 'Preserve preceding access-blocked/placeholder reports before Runpod finalization'})
    return read(marker)

def replay(manifest, frozen, summary_module):
    assert manifest['stage'] == 'X1' and manifest['status'] == 'COMPLETE_VALID'
    pool, context = manifest['pool_id'], int(manifest['context_tokens'])
    directory = TREE / 'outputs/x1_traces' / f'{pool}_{context}'
    result = completion(TREE, directory)
    assert result['status'] == 'COMPLETE_VALID' and result['resource']['completed_decode_steps'] == 128
    assert result['manifest']['total_sparse_events'] == 1792
    assert sha(directory / 'packed_trace.jsonl') == manifest['packed_trace_sha256']
    assert sha(directory / 'normalized_trace.jsonl') == manifest['normalized_trace_sha256']
    assert manifest['plan_sha256'] == sha(BRANCH / 'experiment_plan_resume_addendum.json')
    assert manifest['implementation_sha256'] == sha(BRANCH / 'collect_external_traces.py')
    identity = {'packed_trace_sha256': manifest['packed_trace_sha256'],
                'normalized_trace_sha256': manifest['normalized_trace_sha256'],
                'plan_sha256': manifest['plan_sha256'], 'source_inputs_sha256': sha(BRANCH / 'resume/frozen_source_inputs.json'),
                'canonical_replay_sha256': sha(ROOT / 'analysis/final_contract_capacity_audit/page_lifecycle.py'),
                'validator_sha256': sha(BRANCH / 'validate_external_traces.py'),
                'aggregator_sha256': sha(BRANCH / 'replay_external_traces.py'), 'runner_sha256': sha(Path(__file__))}
    out = CPU / 'traces' / f'{pool}_{context}'
    floor_path = out / 'replay_floor.json'
    paths = [out / f'replay_capacity_{r}.json' for r in [1, 2, 4]]
    prior_floor = cached(floor_path, identity)
    prior_caps = [cached(p, identity) for p in paths]
    if prior_floor and all(prior_caps):
        print(f'{pool}/{context}: verified floor and three capacity checkpoints reused', flush=True)
        return [p['metrics'] for p in prior_caps]
    packed = [json.loads(line) for line in (directory / 'packed_trace.jsonl').open(encoding='utf8') if line.strip()]
    source = read(BRANCH / 'resume/frozen_source_inputs.json')['requests'][pool]
    normalized, event_rows, trace = validate_packed(packed, source, context, 128)
    assert len(event_rows) == 1792
    # Verify that local deterministic reconstruction matches the returned final normalized file.
    h = hashlib.sha256()
    for row in normalized: h.update((json.dumps(row, sort_keys=True) + '\n').encode())
    assert h.hexdigest() == manifest['normalized_trace_sha256']
    del normalized, packed
    save(out / 'structural_validation.json', {'status': 'PASS', 'events': len(event_rows),
         'normalized_trace_sha256': h.hexdigest(), 'deterministic_reconstruction_matches_returned_trace': True})
    if prior_floor: floor = prior_floor['policy_record']
    else:
        value = replay_request(trace, 'demand_only_first_fetch_floor', None)
        assert value.generated_birth_h2d == 0 and value.origin_h2d['UNKNOWN'] == 0
        floor = value.row()
        checkpoint(floor_path, {'status': 'COMPLETE_VERIFIED', 'identity': identity, 'policy_record': floor})
        state('LOCAL_CPU_REPLAY', completed_unit=f'{pool}/{context}/floor')
        print(f'{pool}/{context}: floor checkpoint committed, C={floor["h2d_blocks"]}', flush=True)
    c = floor['h2d_blocks']
    request_rows = []
    assert frozen['capacities'] == [256, 512, 1024] and frozen['k_bound'] == 256
    for ratio, capacity, path, previous in zip([1, 2, 4], frozen['capacities'], paths, prior_caps):
        if previous:
            request_rows.append(previous['metrics']); continue
        lru = replay_request(trace, 'event_atomic_lru', capacity)
        belady = replay_request(trace, 'matched_capacity_event_atomic_belady', capacity)
        assert c <= belady.h2d_blocks <= lru.h2d_blocks
        assert all(r.generated_birth_h2d == 0 and r.origin_h2d['UNKNOWN'] == 0
                   and r.h2d_bytes == r.h2d_blocks * 4096 for r in [lru, belady])
        m, b = lru.h2d_blocks, belady.h2d_blocks
        metrics = {'source_id': manifest['source_id'], 'pool_id': pool, 'workload': manifest['workload'],
            'context_tokens': context, 'decode_steps': 128, 'B_over_K_bound': ratio, 'capacity': capacity,
            'C': c, 'M_LRU': m, 'M_Belady': b, 'E': (m-c)/m, 'H_B': (m-b)/m,
            'eta': (m-b)/(m-c) if m>c else 'undefined', 'H2D_bytes': lru.h2d_bytes,
            'bytes_per_generated_token': lru.h2d_bytes/128, 'evictions': lru.evictions,
            'first_fetches': lru.first_fetches, 'demand_refetches': lru.demand_refetches,
            'Belady_H2D_bytes': belady.h2d_bytes, 'Belady_bytes_per_generated_token': belady.h2d_bytes/128,
            'Belady_evictions': belady.evictions, 'Belady_first_fetches': belady.first_fetches,
            'Belady_demand_refetches': belady.demand_refetches, 'C_H2D_bytes': floor['h2d_bytes'],
            'C_bytes_per_generated_token': floor['h2d_bytes']/128}
        checkpoint(path, {'status': 'COMPLETE_VERIFIED', 'identity': identity, 'capacity': capacity,
                         'ratio': ratio, 'metrics': metrics, 'LRU_policy_record': lru.row(), 'Belady_policy_record': belady.row()})
        state('LOCAL_CPU_REPLAY', completed_unit=f'{pool}/{context}/B_over_K={ratio}')
        request_rows.append(metrics)
        print(f'{pool}/{context}: B/K={ratio} checkpoint committed; C={c}, LRU={m}, Belady={b}', flush=True)
    return request_rows

def main():
    state('LOCAL_CPU_REPLAY', accepted_x1_expected=1)
    frozen, gate = verify_inputs()
    old = preserve_old_outputs()
    for name in ['x0_runpod_semantic_gate.json', 'x0_runpod_semantic_gate.md', 'x0_runpod_validation_failures.jsonl',
                 'local_resource_report.csv']:
        shutil.copy2(TREE / 'outputs/results' / name, RESULTS / name)
    native = rows(TREE / 'outputs/results/accepted_trace_manifest.csv')
    population = [r for r in native if r['stage'] == 'X1']
    assert len(population) == 1 and population[0]['pool_id'] == 'qasper_12' and population[0]['context_tokens'] == '4096'
    local_manifest = []
    for row in native:
        item = dict(row)
        item['remote_packed_trace_path'] = item['packed_trace_path']
        tail = item['packed_trace_path'].removeprefix('resume/')
        item['packed_trace_path'] = 'runpod_return/verified/outputs/' + tail
        assert sha(BRANCH / item['packed_trace_path']) == item['packed_trace_sha256']
        local_manifest.append(item)
    csv_write(RESULTS / 'accepted_trace_manifest.csv', local_manifest, list(local_manifest[0]))
    spec = importlib.util.spec_from_file_location('unchanged_runpod_cpu_aggregator', BRANCH / 'replay_external_traces.py')
    aggregator = importlib.util.module_from_spec(spec); spec.loader.exec_module(aggregator)
    aggregator.write_csv = csv_write
    metrics = []
    for entry in population: metrics.extend(replay(entry, frozen, aggregator))
    csv_write(RESULTS / 'per_request_results.csv', metrics, aggregator.REQUEST_FIELDS)
    context, paired, contrasts = aggregator.aggregate(metrics)
    assert len(metrics) == 3 and len(context) == 3 and len(paired) == 0 and len(contrasts) == 3
    for entry in old['files']:
        if entry['file'] == 'final_report.md': assert sha(RESULTS / entry['file']) == entry['sha256']
    tables = ['per_request_results.csv', 'per_context_results.csv', 'paired_context_results.csv', 'capacity_sensitivity.csv']
    checkpoint(CPU / 'aggregate_completion.json', {'status': 'COMPLETE_VERIFIED', 'accepted_x1_traces': len(population),
               'capacity_rows': len(metrics), 'paired_context_rows': len(paired), 'same_trace_capacity_contrasts': len(contrasts),
               'files': [{'file': name, 'sha256': sha(RESULTS / name)} for name in tables],
               'model_inference_rerun': False, 'pod_stop_confirmation': 'POD_STOPPED', 'metrics': metrics})
    state('LOCAL_CPU_REPLAY_COMPLETE', accepted_x1_traces=1, capacity_rows=3, paired_context_sources=0,
          semantic_verdict=gate['semantic_verdict'], external_validation_verdict='EXTERNAL_SENSITIVITY_MIXED_NARROW_SCOPE',
          ending_cal_audit='PENDING', final_reports='PENDING')
    print(json.dumps({'status': 'LOCAL_CPU_REPLAY_COMPLETE', 'rows': metrics, 'paired_context_sources': 0}), flush=True)

if __name__ == '__main__': main()
