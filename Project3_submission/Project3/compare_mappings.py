"""Time the four Table VII mappings end to end on the same Jetson."""
import csv
import math
import random
import statistics
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiment import DEFAULT, K, NAMES, ROOT, Services

WIDTHS = (64, 128, 256)
BATCHES = (1, 4, 8, 12, 24)
ROUNDS = 7
REQUESTS = 128


def prediction(profile, mask):
    first = float(profile['gpu1' if mask & 1 else 'cpu1'])
    second = float(profile['gpu2' if mask & 2 else 'cpu2'])
    cuts = ((), ('input', 'down'), ('up', 'output'), ('input', 'output'))
    return first + second + sum(float(profile[edge]) for edge in cuts[mask])


def read_plans():
    plans = {}
    with (ROOT / 'board_results' / 'profiles.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            model, batch = row['model'], int(row['batch'])
            if model not in {f'h{h}' for h in WIDTHS} or batch not in BATCHES:
                continue
            k = K(*(int(row[name]) for name in K._fields))
            if (k.pad != 1024 or k.regs != 64 or k.threads not in (128, 256)
                    or k.grid not in (8, 16) or k.cache not in (0, 1)
                    or k.unroll not in (1, 4) or k.stage not in (0, 1)):
                continue
            for mask in range(4):
                if mask == 0 and k != DEFAULT:
                    continue
                key = model, batch, mask
                entry = prediction(row, mask), k
                if key not in plans or entry < plans[key]:
                    plans[key] = entry
    if len(plans) != len(WIDTHS) * len(BATCHES) * 4:
        raise ValueError('The original Table VII profiles are incomplete.')
    return plans


def main():
    plans = read_plans()
    subprocess.run(['make', 'jetson_64'], cwd=ROOT, check=True)
    svc = Services()
    rng = random.Random(566)
    fields = ['model','batch','mapping','round','order','requests','input_offset',
              'predicted_us','p50_us','p95_us', *K._fields]
    try:
        if 'integrated=1' not in svc.call('h64','test','device'):
            raise RuntimeError('Run on the project Jetson.')
        with NamedTemporaryFile(mode='w', suffix='.csv', prefix='mappings_',
                                dir=ROOT/'board_results', newline='', delete=False) as f:
            print('Round data:', f.name, flush=True)
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            cells = [(f'h{h}', b) for h in WIDTHS for b in BATCHES]
            rng.shuffle(cells)
            matches = 0
            for model, batch in cells:
                times = [[] for mask in range(4)]
                for rd in range(ROUNDS):
                    order = list(range(4))
                    rng.shuffle(order)
                    for idx, mask in enumerate(order):
                        pred, k = plans[model, batch, mask]
                        offset = rd * 1000
                        reply = svc.call(model,'test','time',batch,mask,k,0,REQUESTS,offset)
                        med, tail = map(float, reply.split())
                        if not (0 < med <= tail and math.isfinite(tail)):
                            raise ValueError('Invalid timing from Jetson: ' + reply)
                        times[mask].append(tail)
                        writer.writerow(dict(model=model,batch=batch,mapping=NAMES[mask],
                                             round=rd+1,order=idx+1,requests=REQUESTS,
                                             input_offset=offset,predicted_us=pred,
                                             p50_us=med,p95_us=tail,**k._asdict()))
                    f.flush()
                measured = [statistics.median(x) for x in times]
                best = min(range(4), key=lambda i: measured[i])
                expected = min(range(4), key=lambda i: plans[model,batch,i][0])
                matches += best == expected
                print(model, 'B =', batch, 'predicted', NAMES[expected],
                      'measured', NAMES[best], 'p95 (us)', round(measured[best],1), flush=True)
            print('Predicted/measured winner agreement:', matches, '/', len(cells))
            print('Completed CSV:', Path(f.name).resolve())
    finally:
        svc.close()


if __name__ == '__main__':
    main()
