#!/usr/bin/env python3
"""Run all six compiled programs on the CUDA machine and check their results."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from verify_ops import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin-dir', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--double', action='store_true', help='Use the *_double programs.')
    parser.add_argument('--baselines', action='store_true', help='Also test the *_naive programs.')
    args = parser.parse_args()
    bin_dir = Path(args.bin_dir).resolve()
    suffix = '_double' if args.double else ''

    with tempfile.TemporaryDirectory(prefix='matrix_smoke_') as tmp:
        for operation in ['add', 'transpose', 'trace', 'matmul', 'inverse', 'eigen']:
            executable = str(bin_dir / (operation + suffix))
            for n in [1, 7, 33]:
                prefix = str(Path(tmp) / (operation + str(n)))
                subprocess.run([executable, str(n), prefix], check=True)
                if not check(prefix):
                    raise SystemExit(1)

        if args.baselines:
            for operation in ['transpose', 'matmul']:
                prefix = str(Path(tmp) / 'naive')
                executable = str(bin_dir / (operation + '_naive'))
                subprocess.run([executable, '35', prefix], check=True)
                if not check(prefix):
                    raise SystemExit(1)

        dtype = np.float64 if args.double else np.float32
        input_prefix = str(Path(tmp) / 'custom')
        output_prefix = str(Path(tmp) / 'checked')

        # Row swapping, and symmetric input with negative eigenvalues.
        for operation, matrix in [
            ('inverse', [[0, 2, 1], [1, 3, 0], [2, 0, 4]]),
            ('eigen', [[2, 1, 0], [1, -1, 2], [0, 2, 3]])
        ]:
            np.array(matrix, dtype=dtype).tofile(input_prefix + '_A.bin')
            executable = str(bin_dir / (operation + suffix))
            subprocess.run([executable, '3', output_prefix, input_prefix], check=True)
            if not check(output_prefix):
                raise SystemExit(1)

        for operation, matrix in [
            ('inverse', [[1, 1], [1, 1]]),
            ('eigen', [[1, 2], [0, 1]])
        ]:
            np.array(matrix, dtype=dtype).tofile(input_prefix + '_A.bin')
            executable = str(bin_dir / (operation + suffix))
            run = subprocess.run([executable, '2', '-', input_prefix])
            if run.returncode == 0:
                raise SystemExit('Expected input rejection: ' + operation)

    print('All CUDA smoke checks passed.')


if __name__ == '__main__':
    main()
