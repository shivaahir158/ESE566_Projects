#!/usr/bin/env python3
"""Collect RESULT lines from overlap/hybrid/sfu/latency/matmul_ilp/matmul_half logs.

Each RESULT line has the form
    RESULT key=value ... | key=value ...
Keys before '|' identify the configuration; keys after it are measurements.
Rows with the same configuration are combined: numeric measurements are reported
as the median (and min/max for 'ms'); error columns use the first finite value,
because the programs only compute errors on the first measured run.

Usage: python3 summarize_extra.py LOG [LOG ...] [--csv out.csv] [--md out.md]
"""
import argparse
import csv
from collections import OrderedDict
import math
import statistics


def parse(paths):
    groups = OrderedDict()
    for path in paths:
        with open(path, errors='replace') as fp:
            for line in fp:
                if not line.startswith('RESULT ') or '|' not in line:
                    continue
                left, right = line[len('RESULT '):].split('|', 1)
                config = tuple(tuple(kv.split('=', 1)) for kv in left.split() if '=' in kv)
                meas = dict(kv.split('=', 1) for kv in right.split() if '=' in kv)
                groups.setdefault(config, []).append(meas)
    return groups


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def combine(config, runs):
    row = OrderedDict(config)
    row['runs'] = len(runs)
    keys = []
    for r in runs:
        for k in r:
            if k != 'run' and k not in keys:
                keys.append(k)
    for k in keys:
        vals = [num(r.get(k)) for r in runs]
        vals = [v for v in vals if v is not None]
        if 'err' in k or k == 'mismatches':
            finite = [v for v in vals if v >= 0 and not math.isnan(v)]
            nan = any(math.isnan(v) for v in vals)
            if k == 'mismatches':
                row[k] = int(max(vals)) if vals else ''
            else:
                row[k] = 'nan' if nan else ('{:.3e}'.format(finite[0]) if finite else '')
        elif vals:
            med = statistics.median(vals)
            row[k] = '{:.4f}'.format(med)
            if k == 'ms' and len(vals) > 1:
                row['ms_min'] = '{:.4f}'.format(min(vals))
                row['ms_max'] = '{:.4f}'.format(max(vals))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--csv')
    ap.add_argument('--md')
    args = ap.parse_args()
    groups = parse(args.logs)
    rows = [combine(c, r) for c, r in groups.items()]
    if not rows:
        raise SystemExit('No RESULT lines found.')

    # One markdown table per experiment name, columns in first-seen order.
    by_exp = OrderedDict()
    for r in rows:
        by_exp.setdefault(r.get('exp', '?'), []).append(r)
    md = []
    for exp, rs in by_exp.items():
        cols = []
        for r in rs:
            for k in r:
                if k != 'exp' and k not in cols:
                    cols.append(k)
        md.append('### ' + exp + '\n')
        md.append('| ' + ' | '.join(cols) + ' |')
        md.append('|' + '---|' * len(cols))
        for r in rs:
            md.append('| ' + ' | '.join(str(r.get(c, '')) for c in cols) + ' |')
        md.append('')
    text = '\n'.join(md)
    print(text)
    if args.md:
        with open(args.md, 'w') as fp:
            fp.write(text)
    if args.csv:
        allcols = []
        for r in rows:
            for k in r:
                if k not in allcols:
                    allcols.append(k)
        with open(args.csv, 'w', newline='') as fp:
            w = csv.DictWriter(fp, fieldnames=allcols)
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
