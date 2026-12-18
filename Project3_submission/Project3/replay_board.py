"""Replay all 171 board searches from the saved profiles. Needs no Jetson, only g++.

Build the CPU runner first:  make host
Then:                        python3 replay_board.py
"""
import csv
import itertools
from experiment import (Board, DEFAULT, K, MODELS, NAMES, PROPS, ROOT, Services, metrics, perturbed, select)


def read(name):
    with (ROOT/'board_results'/name).open(newline='') as f:
        return list(csv.DictReader(f))


def setting(row):
    return K(*(int(row[x]) for x in K._fields))


def main():
    rows = read('board.csv')
    svc = Services()
    try:
        valid = {m: metrics(svc, m, 'valid') for m in MODELS}
        test = {m: metrics(svc, m, 'test') for m in MODELS}
    finally:
        svc.close()
    same_hash = sum(r['prediction_hash'] == test[r['model']][2] for r in rows)

    board = object.__new__(Board)   # cost model only; no device is opened
    board.profiles = {(r['model'], int(r['batch']), setting(r)): {p: float(r[p]) for p in PROPS}
                      for r in read('profiles.csv')}
    nominal = [K(t, g, u, s, c, 1024, 64) for t, g, u, s, c in itertools.product(
        (128, 256), (8, 16), (1, 4), (0, 1), (0, 1))]
    nominal += [DEFAULT._replace(regs=r, pad=p, stage=s) for r, p, s in
                itertools.product((48, 64, 80), (768, 1280), (0, 1))]
    winner, same_plan = {}, 0
    for r in rows:   # each nominal row precedes its perturbed rows
        case, sc, floor = (r['base_batch'], r['floor']), r['scenario'], float(r['floor'])
        configs = nominal if sc == 'nominal' else [perturbed(winner[case], sc)]
        (m, mask, pipe, k), cost, _ = select(board.scores(int(r['batch']), configs, sc), floor, valid)
        if sc == 'nominal':
            winner[case] = k
        same_plan += ((m, NAMES[mask], pipe, k) == (r['model'], r['map'], int(r['pipeline']), setting(r))
                      and abs(cost-float(r['cost_us'])) < 1e-6)
    print(f'Same plan and cost as the board run: {same_plan} / {len(rows)}')
    print(f'Same predicted test labels on this CPU: {same_hash} / {len(rows)}')


if __name__ == '__main__':
    main()
