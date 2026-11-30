"""Verify the selected recorded event payloads and published aggregate tables."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'analysis/final_contract_capacity_audit'
SCALE = ROOT / 'analysis/layer_profile_scaleup'

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    manifest = AUDIT / 'protected_input_manifest.csv'
    expected_manifest = (AUDIT / 'protected_input_manifest.sha256').read_text(encoding='utf-8').split()[0]
    if sha256(manifest) != expected_manifest:
        raise ValueError('historical protected input manifest checksum mismatch')
    split = read_csv(SCALE / 'results/split_manifest.csv')
    accepted = {row['pool_id'] for row in split if row['partition'] == 'test' and row['primary_frozen_test'] == '1'}
    expected = {row['path']: row['expected_sha256'] for row in read_csv(manifest)
                if row['integrity_method'] == 'sha256_against_nested_manifest'}
    checked = 0
    requests = 0
    for suite in ('A1', 'A2', 'A3', 'B1', 'B2'):
        rollup = read_csv(SCALE / 'event_caches' / suite / 'event_cache_rollup.csv')
        for row in rollup:
            if row['pool_id'] not in accepted:
                continue
            outer = SCALE / 'event_caches' / suite / f"request_{int(row['request_id']):03d}"
            manifest = json.loads((outer / 'event_cache_manifest.json').read_text(encoding='utf-8'))
            artifact = manifest['request_artifacts'][0]
            inner = outer / artifact['artifact_dir']
            for name, key in (('events.jsonl', 'event_checksum'), ('block_id_map.json', 'block_map_checksum')):
                path = inner / name
                relative = path.relative_to(ROOT).as_posix()
                digest = sha256(path)
                if digest != artifact[key] or digest != expected.get(relative):
                    raise ValueError(f'checksum mismatch: {relative}')
                checked += 1
            requests += 1
    if (requests, checked) != (84, 168):
        raise ValueError(f'unexpected selection: {requests} requests and {checked} payloads')
    per = read_csv(AUDIT / 'results/per_request_capacity_sweep.csv')
    suites = read_csv(AUDIT / 'results/per_suite_capacity_sweep.csv')
    if len(per) != 420 or len(suites) != 25:
        raise ValueError('unexpected capacity table dimensions')
    for row in suites:
        group = [item for item in per if item['suite_id'] == row['suite_id'] and item['capacity_ratio'] == row['capacity_ratio']]
        for field in ('lru_h2d_blocks', 'belady_h2d_blocks', 'floor_h2d_blocks'):
            if sum(int(item[field]) for item in group) != int(row[field]):
                raise ValueError(f'aggregate mismatch: {row["suite_id"]} {row["capacity_ratio"]} {field}')
            if int(row[field]) * 4096 != int(row[field.replace('blocks', 'bytes')]):
                raise ValueError(f'byte conversion mismatch: {field}')
    print(f'PASS: {requests} requests, {checked} event/map hashes, 25 capacity aggregates')

if __name__ == '__main__':
    main()
