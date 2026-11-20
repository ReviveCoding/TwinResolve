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


def registry():
    folder = EVIDENCE / 'registry'
    registered = json.loads((folder / 'original_registry.json').read_text(encoding='utf-8'))
    conditions = read_csv(folder / 'conditions.csv')
    contrasts = read_csv(folder / 'named_contrasts.csv')
    for rows, key, definitions in [(conditions, 'cell_id', 'cells'), (contrasts, 'id', 'named_contrasts')]:
        actual = [r[key] for r in rows]
        expected = [r['id'] for r in registered[definitions]]
        if len(set(actual)) != len(actual) or sorted(actual) != sorted(expected):
            raise ValueError(f'{definitions} do not match the registry')
    measured = sum(bool(r['gain'].strip()) for r in contrasts)
    counts = Counter(r['status'] for r in conditions)
    if (len(conditions), len(contrasts), measured, counts['matched_execution'], counts['limited_execution']) != (487, 46, 44, 123, 328):
        raise ValueError(f'Unexpected evidence coverage: {dict(counts)}, {measured} numerical contrasts')
    print(f'Registry: {len(conditions)} conditions, {len(contrasts)} prespecified contrasts, {measured} numerical effects.')


def field():
    from .field import refit
    results = refit(EVIDENCE / 'field' / 'command_events.npz')
    rows = read_csv(next((EVIDENCE / 'registered_tables').glob('09_*.csv')))
    sites = {'Caltech': 'caltech', 'Office': 'office_01', 'JPL': 'jpl'}
    predictors = {'physical': 'physics', 'tree': 'direct', 'treeRes': 'residual'}
    checked = 0
    for row in rows:
        if row['Predictor'] in predictors:
            site = sites[row['Field data'].split()[0]]
            score = results[site][predictors[row['Predictor']]]
            np.testing.assert_allclose(score, float(row['Session-averaged MAE (A)']), atol=0.0005, rtol=0)
            checked += 1
    if checked != 9:
        raise ValueError(f'Expected 9 field comparisons, found {checked}')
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
