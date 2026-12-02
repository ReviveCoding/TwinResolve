"""Refit the registered physics and boosted current predictors on the frozen event split."""
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


def session_weights(sessions):
    """Each session has equal total weight even when it contains more commands."""
    _, inverse, counts = np.unique(sessions, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse]
    return (weights / weights.mean()).astype(np.float32)


def directional_physics(static, observed, train, weights):
    old, new, previous = static[:, 0], static[:, 1], static[:, 3]
    rising = new > old
    target = np.where(rising & (old - previous > np.maximum(1.5, 0.1 * old)),
                      previous, previous + new - old)
    target = np.clip(target, 0, new)
    grid = np.linspace(0, 1, 101)[:, None, None]
    prior = np.empty_like(observed)
    for direction in (False, True):
        mask = rising == direction
        fitting = mask[train]
        rows = train[fitting]
        change = target[rows] - previous[rows]
        start = previous[rows, None]
        actual = observed[rows]
        fit_weights = weights[fitting]
        # Evaluate a few coefficients at a time to bound the grid-by-event workspace.
        error_blocks = []
        for offset in range(0, len(grid), 8):
            paths = start + grid[offset:offset + 8] * change[:, None]
            error_blocks.append(np.average(abs(paths - actual), axis=1, weights=fit_weights))
        errors = np.concatenate(error_blocks, axis=0)
        coefficients = grid.ravel()[errors.argmin(axis=0)]
        prior[mask] = previous[mask, None] + (target[mask] - previous[mask])[:, None] * coefficients
    return prior


def refit(events_path: Path):
    with np.load(events_path, allow_pickle=False) as archive:
        static, observed, wall, exposure = (archive[key].astype(np.float32)
                                           for key in ('static', 'y', 'seq', 'exposure'))
        sites, roles, sessions = (archive[key] for key in ('site', 'role', 'session'))
    train = np.flatnonzero(roles == 'train')
    weights = session_weights(sessions[train])
    prior = directional_physics(static, observed, train, weights)
    features = np.column_stack([static, prior])
    center = features[train].mean(axis=0)
    scale = np.maximum(0.1, features[train].std(axis=0))
    features = np.clip((features - center) / scale, -8, 8)
    wall = np.concatenate([wall, np.ones((*wall.shape[:2], 1), dtype=np.float32)], axis=2)
    units = np.array([32, 32, 8, 1], dtype=np.float32)
    flat = np.column_stack([features, (wall / units).reshape(len(wall), -1),
                            (exposure / units).reshape(len(wall), -1)])
    fitting = flat[train]
    predictions = {'physics': prior}
    with threadpool_limits(limits=1):
        for label, anchor in [('direct', np.zeros_like(prior)), ('residual', prior)]:
            forecast = []
            for horizon in range(observed.shape[1]):
                model = HistGradientBoostingRegressor(
                    max_iter=75, max_leaf_nodes=7, min_samples_leaf=12, learning_rate=0.055,
                    l2_regularization=3, random_state=41, early_stopping=False)
                model.fit(fitting, observed[train, horizon] - anchor[train, horizon], sample_weight=weights)
                forecast.append(model.predict(flat) + anchor[:, horizon])
            predictions[label] = np.clip(np.column_stack(forecast), 0, 80)

    result = {}
    for site in ('caltech', 'office_01', 'jpl'):
        mask = (sites == site) & np.isin(roles, ['test', 'external'])
        scoring = session_weights(sessions[mask])
        result[site] = {'sessions': len(np.unique(sessions[mask])), 'events': int(mask.sum())}
        for label, prediction in predictions.items():
            event_error = np.abs(prediction[mask] - observed[mask]).mean(axis=1)
            result[site][label] = float(np.average(event_error, weights=scoring))
    return result
