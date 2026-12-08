#!/usr/bin/env python3
"""Execution time vs accuracy for the existing programs: float32, float64, fast math.

For each operation this script builds three executables from the SAME source
(make OP, OP_double, OP_fast), gives all three the SAME input values, runs them,
and compares each result with a NumPy float64 reference computed from that input.

Inputs are generated once in float64, rounded to float32, and that float32 matrix is
written in both precisions. The float64 build therefore sees exactly the values the
float32 build sees; the error difference comes only from the arithmetic.

Inverse and eigenvalues are also run on symmetric matrices with a prescribed
condition number kappa (A = Q diag(d) Q^T, d log-spaced from 1 to 1/kappa).
Theory predicts float32 inverse error growing roughly like kappa * 6e-8.

Usage (on the Jetson, in nano_matrix_project):
    python3 precision_study.py --output "$RUN_DIR/precision"
Outputs: precision.csv (one row per run), summary.md (median time + errors), logs.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np

SRC = Path(__file__).resolve().parent
VARIANTS = [('float32', ''), ('float64', '_double'), ('fast32', '_fast')]
PATTERN = re.compile(r'run=(\d+) solve_wall_ms=([\d.eE+-]+)')


def build(target, arch, repeats, log_dir):
    cmd = ['make', '-B', target, 'ARCH=' + arch, 'REPEATS=' + str(repeats)]
    print(' '.join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    (log_dir / (target + '_build.log')).write_text(r.stdout)
    if r.returncode != 0:
        raise SystemExit('Build failed: ' + target)


def conditioned_symmetric(n, kappa, rng):
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    d = np.logspace(0, -np.log10(kappa), n)
    rng.shuffle(d)
    a = (q * d) @ q.T
    return (a + a.T) / 2


def make_inputs(op, n, kind, seed):
    """Return dict suffix -> float32-representable float64 array."""
    rng = np.random.default_rng(seed)
    if op in ('add', 'matmul'):
        a = rng.random((n, n)) - 0.5
        b = rng.random((n, n)) - 0.5
        return {'_A.bin': a, '_B.bin': b}
    if op == 'trace':
        return {'_A.bin': rng.random((n, n)) - 0.5}
    # inverse / eigen
    if kind == 'diagdom':
        a = rng.random((n, n)) - 0.5
        a = (a + a.T) / 2
        a[np.diag_indices(n)] = np.abs(a).sum(axis=1) + 1.0
    else:
        a = conditioned_symmetric(n, float(kind[len('kappa'):]), rng)
    return {'_A.bin': a}


def reference(op, inp):
    a = inp['_A.bin']
    if op == 'add':
        return a + inp['_B.bin']
    if op == 'matmul':
        return a @ inp['_B.bin']
    if op == 'trace':
        return np.array([np.trace(a)])
    if op == 'inverse':
        return np.linalg.inv(a)
    if op == 'eigen':
        return np.linalg.eigvalsh(a)
    raise ValueError(op)


def errors(op, inp, ref, result):
    out = {}
    if op == 'eigen':
        result = np.sort(result)
        out['max_abs_err'] = float(np.max(np.abs(result - ref)))
        out['rel_err'] = out['max_abs_err'] / float(np.max(np.abs(ref)))
        # Small eigenvalues lose relative accuracy first (absolute error ~ eps * max|lambda|).
        k = int(np.argmin(np.abs(ref)))
        out['smallest_eig_rel_err'] = float(abs(result[k] - ref[k]) / abs(ref[k]))
        return out
    diff = result - ref
    out['max_abs_err'] = float(np.max(np.abs(diff)))
    out['rel_err'] = float(np.linalg.norm(diff) / np.linalg.norm(ref))
    if op == 'inverse':
        n = ref.shape[0]
        out['residual_max'] = float(np.max(np.abs(inp['_A.bin'] @ result - np.eye(n))))
    return out


def run_case(op, n, kind, variant, suffix, inp, ref, case_dir, timeout):
    dtype = np.float64 if variant == 'float64' else np.float32
    in_prefix = case_dir / 'in_{}'.format(dtype.__name__)
    for s, arr in inp.items():
        path = Path(str(in_prefix) + s)
        if not path.exists():
            arr.astype(dtype).tofile(path)
    out_prefix = case_dir / ('out_' + variant)
    cmd = [str(SRC / (op + suffix)), str(n), str(out_prefix), str(in_prefix)]
    print(' '.join(cmd), flush=True)
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=timeout)
        text, status = r.stdout, ('OK' if r.returncode == 0 else 'ERROR({})'.format(r.returncode))
    except subprocess.TimeoutExpired:
        text, status = '', 'TIMEOUT'
    except OSError as error:
        text, status = str(error), 'LAUNCH_ERROR'
    (case_dir / ('log_' + variant + '.txt')).write_text(text)
    times = [float(m.group(2)) for m in PATTERN.finditer(text)]
    err = {}
    if status == 'OK':
        count = n if op == 'eigen' else 1 if op == 'trace' else n * n
        res = np.fromfile(str(out_prefix) + '_result.bin', dtype=dtype, count=count)
        res = res.astype(np.float64)
        if op not in ('eigen', 'trace'):
            res = res.reshape(n, n)
        err = errors(op, inp, ref, res)
        # Remove the large binary outputs after measuring.
        for p in case_dir.glob('out_' + variant + '_*.bin'):
            p.unlink()
    else:
        last = text.strip().splitlines()[-1:] if text.strip() else ['']
        err['note'] = last[0][:120]
    return status, times, err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', required=True)
    ap.add_argument('--arch', default='sm_87')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--timeout', type=float, default=900)
    ap.add_argument('--ops', nargs='+', default=['add', 'trace', 'matmul', 'inverse', 'eigen'])
    ap.add_argument('--add-sizes', nargs='+', type=int, default=[4096])
    ap.add_argument('--trace-sizes', nargs='+', type=int, default=[4096])
    ap.add_argument('--matmul-sizes', nargs='+', type=int, default=[1024, 2048])
    ap.add_argument('--inverse-sizes', nargs='+', type=int, default=[128, 256])
    ap.add_argument('--eigen-sizes', nargs='+', type=int, default=[64, 128])
    ap.add_argument('--kappas', nargs='+', default=['1e2', '1e4', '1e6'],
                    help='condition numbers for inverse/eigen inputs')
    args = ap.parse_args()

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    sizes = {'add': args.add_sizes, 'trace': args.trace_sizes, 'matmul': args.matmul_sizes,
             'inverse': args.inverse_sizes, 'eigen': args.eigen_sizes}

    for op in args.ops:
        for _, suffix in VARIANTS:
            build(op + suffix, args.arch, args.repeats, out)

    rows = []
    csv_path = out / 'precision.csv'
    fields = ['operation', 'n', 'input', 'variant', 'status', 'median_ms', 'min_ms', 'max_ms',
              'runs', 'max_abs_err', 'rel_err', 'residual_max', 'smallest_eig_rel_err', 'note']
    with csv_path.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for op in args.ops:
            kinds = ['random'] if op in ('add', 'matmul', 'trace') else \
                ['diagdom'] + ['kappa' + k for k in args.kappas]
            for n in sizes[op]:
                for kind in kinds:
                    case_dir = out / '{}_n{}_{}'.format(op, n, kind)
                    case_dir.mkdir()
                    inp = make_inputs(op, n, kind, seed=n)
                    # Round once to float32 so both precisions see identical values.
                    inp = {k: v.astype(np.float32).astype(np.float64) for k, v in inp.items()}
                    if op == 'eigen':
                        a = inp['_A.bin']
                        inp['_A.bin'] = np.triu(a) + np.triu(a, 1).T   # exact symmetry
                    ref = reference(op, inp)
                    kappa = float(np.linalg.cond(inp['_A.bin'])) if op in ('inverse', 'eigen') else None
                    for variant, suffix in VARIANTS:
                        status, times, err = run_case(op, n, kind, variant, suffix, inp, ref,
                                                      case_dir, args.timeout)
                        row = {'operation': op, 'n': n,
                               'input': kind if kappa is None else '{} (cond={:.2e})'.format(kind, kappa),
                               'variant': variant, 'status': status, 'runs': len(times)}
                        if times:
                            row.update(median_ms=statistics.median(times), min_ms=min(times),
                                       max_ms=max(times))
                        row.update(err)
                        w.writerow(row)
                        fp.flush()
                        rows.append(row)
                        print(status, err, flush=True)
                    # Inputs are no longer needed.
                    for p in case_dir.glob('in_*.bin'):
                        p.unlink()

    def fmt(v, f):
        return f.format(v) if isinstance(v, float) else (str(v) if v not in (None, '') else '')

    lines = ['| Operation | N | Input | Variant | Status | Median ms | Max abs err | Rel err | '
             'Residual max | Smallest-eig rel err | Note |',
             '|---|---:|---|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            r['operation'], r['n'], r['input'], r['variant'], r['status'],
            fmt(r.get('median_ms'), '{:.3f}'), fmt(r.get('max_abs_err'), '{:.2e}'),
            fmt(r.get('rel_err'), '{:.2e}'), fmt(r.get('residual_max'), '{:.2e}'),
            fmt(r.get('smallest_eig_rel_err'), '{:.2e}'), r.get('note', '')))
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=1))
    print('\n'.join(lines))
    print('Saved', csv_path)


if __name__ == '__main__':
    sys.exit(main())
