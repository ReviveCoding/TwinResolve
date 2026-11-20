"""Factorial action availability and exact four-player Shapley contributions on new panels."""
import math
import multiprocessing as mp
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

import expanded_repair as e
from common import interval

COMPONENTS = 'DREL'
NEEDS = {'joint': '', 'joint_base': '', 'zero': '', 'H': 'DR', 'P': 'EL', 'D_L': 'DL', 'R_E': 'RE'}
NAMESPACE = 83410671


def allowed(mask):
    enabled = {ch for bit, ch in enumerate(COMPONENTS) if mask & (1 << bit)}
    result = []
    for i, action in enumerate(e.names):
        family = action.split('@')[0]
        if set(NEEDS.get(family, family)) <= enabled:
            result.append(i)
    return result


def fit_policy():
    data = np.load(e.work / 'expanded_train.npz')
    x, y = data['x'], data['y']
    delta = y[:, :, 0, None, :2] - y[..., :2]
    models = []
    for seed in e.SEEDS:
        selected = np.random.default_rng(seed).choice(len(x), len(x), replace=True)
        model = ExtraTreesRegressor(n_estimators=56, min_samples_leaf=18, max_features=.85, random_state=seed, n_jobs=1)
        model.fit(x[selected].reshape(-1, x.shape[-1]), delta[selected].reshape(-1, 2 * len(e.names)))
        models.append(model)
    return models


def get_panels(pool, split, count):
    path = e.work / f'menu_{split}.npz'
    if not path.is_file():
        data = sorted(pool.imap_unordered(e.one, [(split, group, NAMESPACE) for group in range(count)]))
        np.savez_compressed(path, x=np.stack([d[1] for d in data]), y=np.stack([d[2] for d in data]))
    return np.load(path)


def main():
    models = fit_policy()
    required = ['test', 'stress']
    ready = all((e.work / f'menu_{split}.npz').is_file() for split in required)
    pool_context = nullcontext(None) if ready else mp.get_context('fork').Pool(2, initializer=e.bank.init, initargs=(str(e.sample),))
    menu_rows, effects, panel_rows = [], [], []
    assert allowed(0) == e.masks['joint_strength'] and allowed(15) == e.masks['all']
    with pool_context as pool:
        for split, size in [('test', 96), ('stress', 24)]:
            data = get_panels(pool, split, size)
            scores = e.pred(models, data)
            outcomes = [e.evaluate(scores, data, allowed(mask), 0)[0] for mask in range(16)]
            for mask, val in enumerate(outcomes):
                label = ''.join(c for i, c in enumerate(COMPONENTS) if mask & (1 << i)) or 'base'
                menu_rows.append((split, mask, label, len(allowed(mask)), val[:, 0].mean(), *interval(outcomes[0][:, 0] - val[:, 0]), *interval(val[:, 1] - outcomes[0][:, 1]), val[:, 4].max()))
                for g, metrics in enumerate(val):
                    panel_rows.append((split, mask, g, *metrics))
            before = len(effects)
            all_phi = []
            for i, name in enumerate(COMPONENTS):
                bit = 1 << i
                phi = np.zeros(size)
                for mask in range(16):
                    if mask & bit:
                        continue
                    k = mask.bit_count()
                    weight = math.factorial(k) * math.factorial(3 - k) / 24
                    phi += weight * (outcomes[mask][:, 0] - outcomes[mask | bit][:, 0])
                single = outcomes[0][:, 0] - outcomes[bit][:, 0]
                last = outcomes[15 ^ bit][:, 0] - outcomes[15][:, 0]
                all_phi.append(phi)
                effects.append([split, name, *interval(phi), *interval(single), *interval(last), ttest_1samp(phi, 0).pvalue, None])
            np.testing.assert_allclose(sum(all_phi), outcomes[0][:, 0] - outcomes[15][:, 0], atol=1e-10)
            family = effects[before:]
            order = np.argsort([z[-2] for z in family]); previous = 0.0
            for rank, index in enumerate(order):
                previous = min(1.0, max(previous, (4 - rank) * family[index][-2])); family[index][-1] = previous
    pd.DataFrame(menu_rows, columns='split mask components menu_size unmet gain lo hi cost_add cost_lo cost_hi violations'.split()).to_csv(e.out / 'component_menus.csv', index=False)
    pd.DataFrame(effects, columns='split component shapley lo hi solo solo_lo solo_hi last last_lo last_hi p holm_p'.split()).to_csv(e.out / 'component_attribution.csv', index=False)
    pd.DataFrame(panel_rows, columns='split mask panel unmet cost met peak violations solves'.split()).to_csv(e.out / 'component_panels.csv.gz', index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
