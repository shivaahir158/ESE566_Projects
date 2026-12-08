#!/usr/bin/env python3
"""Turn fnn logs into tables.

RESULT lines have the form  RESULT key=value ... | key=value ...
(configuration before the bar, measurements after). Lines with the same
configuration are grouped; numeric measurements are reported as the median,
with min/max for times.

EPOCH lines (one per training epoch) can be written to a CSV for learning curves.

Usage:
  python3 summarize.py LOG [LOG ...] [--md out.md] [--csv out.csv] [--epochs epochs.csv]
"""
import argparse
import csv
import os
import statistics
from collections import OrderedDict


def kv(text):
    out = OrderedDict()
    for tok in text.split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            out[k] = v
    return out


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--md')
    ap.add_argument('--csv')
    ap.add_argument('--epochs')
    a = ap.parse_args()

    groups = OrderedDict()
    epochs = []
    for path in a.logs:
        if os.path.basename(path) == 'console.log':      # copy of the other logs
            continue
        run = os.path.splitext(os.path.basename(path))[0]
        current = None
        with open(path, errors='replace') as fp:
            for line in fp:
                if line.startswith('EPOCH '):
                    row = OrderedDict(run=run)
                    row.update(kv(line[6:]))
                    epochs.append(row)
                elif line.startswith('RESULT ') and '|' in line:
                    left, right = line[7:].split('|', 1)
                    cfg = tuple(kv(left).items())
                    groups.setdefault(cfg, []).append(kv(right))

    rows = []
    config_keys = set()
    for cfg, runs in groups.items():
        config_keys.update(k for k, _ in cfg)
        row = OrderedDict(cfg)
        if len(runs) > 1:
            row['repeats'] = len(runs)
        keys = []
        for r in runs:
            keys += [k for k in r if k not in keys]
        for k in keys:
            vals = [num(r.get(k)) for r in runs]
            vals = [v for v in vals if v is not None]
            if not vals:
                row[k] = runs[0].get(k, '')
                continue
            med = statistics.median(vals)
            row[k] = ('%.4g' % med) if abs(med) < 1e5 else ('%.0f' % med)
            if len(vals) > 1 and k.endswith('_ms'):
                row[k + '_min'] = '%.4g' % min(vals)
                row[k + '_max'] = '%.4g' % max(vals)
        rows.append(row)

    by_exp = OrderedDict()
    for r in rows:
        by_exp.setdefault(r.get('exp', '?'), []).append(r)
    md = []
    for exp, rs in by_exp.items():
        cols = []
        for r in rs:
            cols += [k for k in r if k != 'exp' and k not in cols]
        # Configuration columns identical in every row go to a "Common" line.
        varying = [c for c in cols if c not in config_keys or len({r.get(c, '') for r in rs}) > 1 or
                   c in ('hidden', 'batch')]
        shared = [c for c in cols if c not in varying]
        md.append('### ' + exp)
        if shared:
            md.append('')
            md.append('Common: ' + ', '.join('%s=%s' % (c, rs[0].get(c, '')) for c in shared))
        md.append('')
        md.append('| ' + ' | '.join(varying) + ' |')
        md.append('|' + '---|' * len(varying))
        for r in rs:
            md.append('| ' + ' | '.join(str(r.get(c, '')) for c in varying) + ' |')
        md.append('')
    text = '\n'.join(md)
    print(text)
    if a.md:
        open(a.md, 'w').write(text + '\n')
    if a.csv and rows:
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols]
        with open(a.csv, 'w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    if a.epochs and epochs:
        cols = []
        for r in epochs:
            cols += [k for k in r if k not in cols]
        with open(a.epochs, 'w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=cols)
            w.writeheader()
            w.writerows(epochs)


if __name__ == '__main__':
    main()
