"""Exact finite-scenario schedules. Scenarios are observed after the first dispatch."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ['id', 'instance', 'n_ev', 'horizon', 'objective', 'online_opt', 'full_opt', 'relaxation']


def solve(D, leave, phase, fc, pc, price, prob, integer, share=False, first=None):
    """Solve a fleet instance, optionally tying or fixing first actions across futures."""
    scenarios, vehicles = D.shape
    slots = len(price)
    ids = np.arange(scenarios * vehicles * slots).reshape(scenarios, vehicles, slots)
    weights = np.linspace(1, 1.27, vehicles)
    cost = prob[:, None, None] * (price[None, None, :] - weights[None, :, None])
    upper = ((np.arange(slots) < leave[:, :, None]) * 2).astype(float)
    lower = np.zeros_like(upper)
    if first is not None:
        lower[:, :, 0] = upper[:, :, 0] = first

    # Store nonzeros directly. A dense row for each vehicle, slot and scenario
    # would allocate the full constraints-by-variables array before conversion.
    offsets, columns, values = [0], [], []
    row_lower, row_upper = [], []
    def add_row(indices, coefficients, minimum, maximum):
        indices = np.asarray(indices).ravel()
        columns.extend(indices)
        values.extend(np.broadcast_to(coefficients, indices.shape))
        offsets.append(len(columns))
        row_lower.append(minimum)
        row_upper.append(maximum)

    phases = [(p, np.flatnonzero(phase == p)) for p in np.unique(phase)]
    for scenario in range(scenarios):
        for vehicle in range(vehicles):
            add_row(ids[scenario, vehicle], 1, 0, D[scenario, vehicle])
        for slot in range(slots):
            add_row(ids[scenario, :, slot], 1, 0, fc)
            for p, members in phases:
                add_row(ids[scenario, members, slot], 1, 0, pc[p])
        if share and scenario:
            for vehicle in range(vehicles):
                add_row([ids[scenario, vehicle, 0], ids[0, vehicle, 0]], [1, -1], 0, 0)

    matrix = csr_matrix((values, columns, offsets), shape=(len(row_lower), ids.size))
    result = milp(cost.ravel(), integrality=int(integer), bounds=Bounds(lower.ravel(), upper.ravel()),
                  constraints=LinearConstraint(matrix, row_lower, row_upper), options={'mip_rel_gap': 0})
    if not result.success:
        return np.inf, None
    objective = result.fun + (prob[:, None] * D * weights).sum()
    return float(objective), result.x.reshape(ids.shape)[0, :, 0]


def experiment(env):
    if env not in ('singleLimit', 'phaseInteger'):
        raise ValueError(f'Unknown environment {env!r}')
    rows = []
    for instance in range(60):
        rng = np.random.default_rng([861115, int(env == 'phaseInteger'), instance])
        vehicles, horizon = 2 + instance % 3, 3 + instance % 6
        shape = (3, vehicles)
        demand = rng.integers(2, 2 * horizon, shape) + rng.choice([0, .35], shape)
        departure = rng.integers(2, horizon + 1, shape)
        phases = np.zeros(vehicles, int) if env == 'singleLimit' else np.arange(vehicles) % 2
        feeder = int(rng.integers(2, 5))
        limits = np.array([feeder]) if env == 'singleLimit' else np.array([2, 2])
        price = rng.choice([.09, .18, .36], horizon)
        probabilities = np.array([.25, .5, .25])
        def evaluate(integer, share=False, first=None):
            return solve(demand, departure, phases, feeder, limits, price, probabilities, integer, share, first)[0]

        online, full, relaxed = evaluate(True, True), evaluate(True), evaluate(False)
        mean_demand = probabilities @ demand
        mean_departure = np.maximum(1, np.rint(probabilities @ departure)).astype(int)
        _, base = solve(mean_demand[None], mean_departure[None], phases, feeder, limits, price, np.ones(1), True)
        base = base.round().astype(int)
        planned = evaluate(True, True, base)
        local = planned
        for donor, recipient in itertools.permutations(range(vehicles), 2):
            if base[donor] and base[recipient] < 2 and phases[donor] == phases[recipient]:
                action = base.copy()
                action[donor] -= 1
                action[recipient] += 1
                local = min(local, evaluate(True, True, action))
        if np.any(np.diff([relaxed, full, online, local, planned]) < -1e-6):
            raise ValueError(f'Inconsistent objective bounds for {env} instance {instance}')
        for arm, score in [('onlineExact', online), ('fullInfo', full), ('relax', relaxed), ('M', planned), ('T', local)]:
            rows.append([f'O.{env}.{arm}', instance, vehicles, horizon, score, online, full, relaxed])
    return rows


if __name__ == '__main__':
    frame = pd.DataFrame(experiment('singleLimit') + experiment('phaseInteger'), columns=COLUMNS)
    destination = ROOT / 'results' / 'oracle_instances.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    print(frame.groupby('id').objective.mean())
