"""Recompute held-out outcomes and paired panel bootstrap intervals from archived actions."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = ('unmet', 'cost', 'service', 'tail')


def scores(out, reference, meta):
    groups = []
    for panel in np.unique(meta[:, 0]):
        keep = meta[:, 0] == panel
        cases = meta[keep, 1]
        loss = np.maximum(0, reference[keep, 4:] - out[keep, 4:])
        tails = []
        for case in np.unique(cases):
            values = loss[cases == case].ravel()
            count = int(np.ceil(len(values) * 0.1))
            tails.append(np.partition(values, len(values) - count)[-count:].mean())
        groups.append([*out[keep, :3].mean(axis=0), np.mean(tails)])
    return np.array(groups)


def verify(root=ROOT):
    with (root / 'pairwise.csv').open() as stream:
        table = {}
        for row in csv.DictReader(stream):
            key = (row['split'], row['candidate'], row['reference'], row['metric'])
            if key in table:
                raise ValueError(f'Duplicate paired comparison: {key}')
            table[key] = row
    settings = json.loads((root / 'meter/locked.json').read_text())
    for split, days in [('confirmation', 1536), ('stress', 1280)]:
        with np.load(root / 'meter' / f'new_{split}.npz', allow_pickle=False) as archive:
            outcomes, names, meta = archive['outcomes'], list(archive['names']), archive['meta']
        expected_days = np.indices((days // 32, 8, 4)).reshape(3, -1).T
        if len(meta) != days or not np.array_equal(np.unique(meta[:, :3], axis=0), expected_days):
            raise ValueError(f'Invalid held-out days in {split}')
        if len(set(names)) != len(names) or outcomes.shape != (days, len(names), 12):
            raise ValueError(f'Invalid dispatch outcome dimensions or policy names in {split}')
        if not np.isfinite(outcomes).all() or np.any(outcomes[:, :, 3]):
            raise ValueError(f'Invalid or infeasible dispatch in {split}')
        reference = outcomes[:, names.index('v2_4h')]
        mixture = outcomes[:, names.index('mix')]
        with np.load(root / f'old_{split}.npz', allow_pickle=False) as archive:
            np.testing.assert_allclose(mixture, archive['base'], atol=1e-5, rtol=1e-6)
            previous = archive['old']
        if previous.shape != mixture.shape or not np.isfinite(previous).all() or np.any(previous[:, 3]):
            raise ValueError(f'Invalid or infeasible previous-policy dispatch in {split}')
        # All three policies use the same paired comparison panels and resampling seed.
        baseline = scores(mixture, reference, meta)
        panels = len(baseline)
        rng = np.random.default_rng(326015)
        weights = rng.multinomial(panels, np.full(panels, 1 / panels), 10000) / panels
        for name, policy in [('previous', previous), ('meter', outcomes[:, names.index(settings['policy'])]),
                             ('meter_budget_only', outcomes[:, names.index(settings['energy_at_budget'])])]:
            candidate = scores(policy, reference, meta)
            delta = candidate - baseline
            values = np.vstack([baseline.mean(0), candidate.mean(0), delta.mean(0),
                                np.quantile(weights @ delta, [.025, .975], axis=0)]).T
            for i, metric in enumerate(METRICS):
                row = table[split, name, 'mix', metric]
                expected = [float(row[k]) for k in ['baseline', 'result', 'delta', 'lo', 'hi']]
                np.testing.assert_allclose(expected, values[i], atol=1e-7)
        print(f'{split}: {days} charging days, {panels} panels, 12 comparisons verified.')


if __name__ == '__main__':
    verify()
