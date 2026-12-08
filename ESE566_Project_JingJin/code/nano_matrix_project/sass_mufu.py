#!/usr/bin/env python3
"""Count Special Function Unit (MUFU.*) and FP64 instructions per kernel in the SASS.

This is static evidence of which kernels USE the SFUs; it is not a timing measurement.
Requires cuobjdump (part of the CUDA toolkit) and the kernels' executables.

Note: integer division/modulo by a runtime value (e.g. i / N, i % N) is compiled to a
MUFU.RCP-based sequence, so MUFU can appear in kernels without any math function.

Usage: python3 sass_mufu.py ./sfu ./eigen ./eigen_fast ...
"""
import collections
import re
import shutil
import subprocess
import sys


def demangle(names):
    if not shutil.which('c++filt'):
        return {n: n for n in names}
    out = subprocess.run(['c++filt'], input='\n'.join(names), stdout=subprocess.PIPE,
                         universal_newlines=True).stdout.splitlines()
    return dict(zip(names, out))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for exe in sys.argv[1:]:
        sass = subprocess.run(['cuobjdump', '-sass', exe], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, universal_newlines=True).stdout
        counts = collections.OrderedDict()
        func = None
        for line in sass.splitlines():
            m = re.search(r'Function : (\S+)', line)
            if m:
                func = m.group(1)
                counts[func] = collections.Counter()
                continue
            if func is None:
                continue
            m = re.search(r'\b(MUFU\.[A-Z0-9]+)', line)
            if m:
                counts[func][m.group(1)] += 1
            if re.search(r'\b(DFMA|DADD|DMUL)\b', line):
                counts[func]['FP64 (DFMA/DADD/DMUL)'] += 1
            if re.search(r'\bHMMA\b', line):
                counts[func]['HMMA (tensor core)'] += 1
            # 'HFMA2.MMA Rx, -RZ, RZ, 0, 0' is the compiler's register-zeroing idiom.
            if re.search(r'\bHFMA2\b', line) and '-RZ, RZ' not in line:
                counts[func]['HFMA2'] += 1
        names = demangle(list(counts))
        print('## ' + exe)
        print('| Kernel | Instruction counts in SASS |')
        print('|---|---|')
        for f, c in counts.items():
            text = ', '.join('{} x{}'.format(k, v) for k, v in sorted(c.items())) or 'none'
            print('| `{}` | {} |'.format(names[f], text))
        print()


if __name__ == '__main__':
    main()
