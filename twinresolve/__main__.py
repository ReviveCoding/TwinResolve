"""Reproduce the main results from a clean checkout."""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / 'experiments'
EVIDENCE = ROOT / 'evidence'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_study(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_definitions(rows, key, definitions, columns):
    by_id = {item['id']: item for item in definitions}
    if len(definitions) != len(by_id) or len(rows) != len(by_id) or {row[key] for row in rows} != by_id.keys():
        raise ValueError(f'{key} identifiers do not match the registry')
    for row in rows:
        definition = by_id[row[key]]
        for column in columns:
            if row[column] != (definition.get(column) or ''):
                raise ValueError(f'{row[key]}: {column} differs from the registry')
        if 'linear_weights' in row:
            weights = json.loads(row['linear_weights']) if row['linear_weights'] else None
            if weights != definition.get('linear_weights'):
                raise ValueError(f'{row[key]}: interaction weights differ from the registry')


def registry():
    folder = EVIDENCE / 'registry'
    registered = json.loads((folder / 'original_registry.json').read_text(encoding='utf-8'))
    conditions = read_csv(folder / 'conditions.csv')
    contrasts = read_csv(folder / 'named_contrasts.csv')
    check_definitions(conditions, 'cell_id', registered['cells'], ('family', 'condition', 'arm'))
    check_definitions(contrasts, 'id', registered['named_contrasts'],
                      ('condition', 'inference_family', 'endpoint', 'orientation', 'reference', 'candidate'))
    counts = Counter(r['status'] for r in conditions)
    if counts != {'matched_execution': 123, 'limited_execution': 328, 'no_eligible_data': 33,
                  'requires_prospective_site': 2, 'archive_reference_only': 1}:
        raise ValueError(f'Unexpected execution statuses: {dict(counts)}')
    for row in conditions:
        score = row['score'].strip()
        executed = row['status'] in ('matched_execution', 'limited_execution')
        if bool(score) != executed or (score and not np.isfinite(float(score))):
            raise ValueError(f"Invalid score for {row['cell_id']} ({row['status']})")
    missing = {row['id'] for row in contrasts if not row['gain'].strip()}
    if len(contrasts) != 46 or missing != {'release.normal.ASAQC.FULL', 'release.stress.ASAQC.FULL'}:
        raise ValueError(f'Unexpected full-fleet contrast coverage: {sorted(missing)}')
    for row in contrasts:
        if row['id'] not in missing and not np.isfinite(float(row['gain'])):
            raise ValueError(f"Non-finite gain for {row['id']}")
    measured = len(contrasts) - len(missing)
    print(f'Registry: {len(conditions)} conditions, {len(contrasts)} prespecified contrasts, {measured} numerical effects.')


def field():
    from .field import refit
    results = refit(EVIDENCE / 'field' / 'command_events.npz')
    rows = read_csv(next((EVIDENCE / 'registered_tables').glob('09_*.csv')))
    sites = {'Caltech chronological': 'caltech', 'Office 1 external': 'office_01', 'JPL transfer': 'jpl'}
    predictors = {'physical': 'physics', 'tree': 'direct', 'treeRes': 'residual'}
    remaining = {(site, predictor) for site in sites for predictor in predictors}
    for row in rows:
        if row['Predictor'] in predictors:
            key = (row['Field data'], row['Predictor'])
            if key not in remaining:
                raise ValueError(f'Duplicate or unknown field comparison: {key}')
            remaining.remove(key)
            site = sites[row['Field data']]
            score = results[site][predictors[row['Predictor']]]
            np.testing.assert_allclose(score, float(row['Session-averaged MAE (A)']), atol=0.0005, rtol=0)
    if remaining:
        raise ValueError(f'Missing field comparisons: {sorted(remaining)}')
    print('Field refit (session-weighted MAE, amperes):', json.dumps(results, sort_keys=True))


def dispatch():
    load_study(STUDIES / 'metered/twin_dispatch_revision/verify.py').verify()


def geometry():
    path = STUDIES / 'geometry'
    result = load_study(path / 'verify_design.py').geometry()
    expected = json.loads((path / 'verification.json').read_text())['exhaustive_geometry']
    if result != expected:
        raise ValueError('Directional marginal values differ from the release')
    print(f"Geometry: {result['networks']:,} networks and {result['vehicle_cases']:,} vehicle cases verified.")


def oracles():
    import pandas as pd
    module = load_study(STUDIES / 'registered/twin_exec487/src/oracles.py')
    rows = module.experiment('singleLimit') + module.experiment('phaseInteger')
    actual = pd.DataFrame(rows, columns=module.COLUMNS)
    reference = pd.read_csv(EVIDENCE / 'reference/oracle_instances.csv')
    pd.testing.assert_frame_equal(actual, reference, check_exact=False, atol=1e-7, rtol=0)
    print(f'Optimization: all {len(rows)} objective rows agree on 120 finite-scenario instances.')


CHECKS = {f.__name__: f for f in (registry, field, dispatch, geometry, oracles)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['verify', *CHECKS])
    args = parser.parse_args()
    for run in CHECKS.values() if args.task == 'verify' else [CHECKS[args.task]]:
        run()


if __name__ == '__main__':
    main()
