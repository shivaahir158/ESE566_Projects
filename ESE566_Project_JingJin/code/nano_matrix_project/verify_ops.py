#!/usr/bin/env python3
"""Independent NumPy float64 reference. Requires generated PREFIX files.
Full checking is the default; --samples only samples matmul/inverse residuals.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np


def load(prefix, suffix, dtype, count):
    path = Path(str(prefix) + suffix)
    if path.stat().st_size != count * np.dtype(dtype).itemsize:
        raise ValueError('Incorrect file size: ' + str(path))
    value = np.memmap(path, dtype=dtype, mode='r', shape=(count,))
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite data: ' + str(path))
    return value


def check(prefix, atol=None, rtol=None, samples=0):
    meta = json.loads(Path(str(prefix) + '_meta.json').read_text())
    n, dtype, op = meta['n'], meta['dtype'], meta['operation']
    if dtype not in ('float32', 'float64') or n < 1:
        raise ValueError('Invalid metadata')
    atol = (1e-4 if dtype == 'float32' else 1e-10) if atol is None else atol
    rtol = (1e-4 if dtype == 'float32' else 1e-10) if rtol is None else rtol
    a = load(prefix, '_A.bin', dtype, n*n).reshape(n, n)
    count = n if op == 'eigen' else 1 if op == 'trace' else n*n
    result = load(prefix, '_result.bin', dtype, count).astype(np.float64)
    b = load(prefix, '_B.bin', dtype, n*n).reshape(n, n) if op in ('add', 'matmul') else None
    scope = 'FULL'
    if samples and op in ('matmul', 'inverse'):
        scope = 'SAMPLED (not a full-matrix verification)'
        rng = np.random.RandomState(123)
        rows = rng.randint(n, size=samples)
        cols = rng.randint(n, size=samples)
        # Also explicitly test diagonal residuals for inversion.
        if op == 'inverse':
            rows = np.concatenate([rows, np.arange(min(n, samples))])
            cols = np.concatenate([cols, np.arange(min(n, samples))])
        matrix = result.reshape(n, n)
        if op == 'matmul':
            expected = np.array([np.dot(a[i,:].astype('float64'), b[:,j].astype('float64')) for i,j in zip(rows,cols)])
            actual = matrix[rows, cols]
        else:
            actual = np.array([np.dot(a[i,:].astype('float64'), matrix[:,j]) for i,j in zip(rows,cols)])
            expected = (rows == cols).astype('float64')
    elif op == 'add':
        actual = result.reshape(n, n)
        expected = a.astype('float64') + b.astype('float64')
    elif op == 'transpose':
        actual = result.reshape(n, n)
        expected = a.T.astype('float64')
        atol = rtol = 0.0
    elif op == 'trace':
        actual = result
        expected = np.array([np.trace(a.astype('float64'))])
    elif op == 'matmul':
        actual = result.reshape(n, n)
        expected = a.astype('float64') @ b.astype('float64')
    elif op == 'inverse':
        matrix = result.reshape(n,n)
        # Check both A X = I and X A = I; no explicit NumPy inverse required.
        ad = a.astype('float64')
        actual = np.stack([ad @ matrix, matrix @ ad])
        expected = np.broadcast_to(np.eye(n), actual.shape)
    elif op == 'eigen':
        if not np.array_equal(a, a.T):
            raise ValueError('Eigenvalue input is not symmetric')
        actual = np.sort(result)
        expected = np.linalg.eigvalsh(a.astype('float64'))
    else:
        raise ValueError('Unknown operation')
    error = np.abs(actual-expected)
    good = np.isfinite(actual) & (error <= atol + rtol*np.abs(expected))
    ok = bool(good.all())
    print('{} {}: {} | max_abs={:.9g}, mismatches={}/{}, atol={}, rtol={}'.format(
        op,scope,'PASS' if ok else 'FAIL',error.max(),np.count_nonzero(~good),good.size,atol,rtol))
    if op == 'inverse':
        print('Checked inverse identity residuals, not equality to a sequential float inverse.')
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix')
    parser.add_argument('--atol', type=float)
    parser.add_argument('--rtol', type=float)
    parser.add_argument('--samples', type=int, default=0)
    args = parser.parse_args()
    if args.samples < 0 or any(x is not None and (not np.isfinite(x) or x < 0) for x in (args.atol,args.rtol)):
        parser.error('Tolerances and sample count must be finite/nonnegative')
    try:
        return 0 if check(args.prefix, args.atol, args.rtol, args.samples) else 1
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        print('ERROR:', error, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
