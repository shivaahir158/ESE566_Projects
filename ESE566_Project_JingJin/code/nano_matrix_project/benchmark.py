#!/usr/bin/env python3
"""Build each configuration, run it, and keep every measured repetition.

Run on the CUDA machine. Compilation is not timed. Verify results separately.
"""
import argparse
import csv
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--op', required=True,
                        choices=['matmul', 'transpose', 'trace', 'add', 'inverse', 'eigen'])
    parser.add_argument('--sizes', nargs='+', type=int, default=[64, 128, 256, 512])
    parser.add_argument('--tiles', nargs='+', type=int, default=[8, 16, 32])
    parser.add_argument('--threads', nargs='+', type=int, default=[64, 128, 256])
    parser.add_argument('--blocks', nargs='+', type=int, default=[0])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--variant', choices=['default', 'double', 'fast', 'unroll', 'interleaved', 'warp'],
                        default='default')
    parser.add_argument('--include-naive', action='store_true')
    parser.add_argument('--arch', default='sm_87')
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--output', default='bench_results')
    args = parser.parse_args()

    if min(args.sizes + args.tiles + args.threads + [args.repeats]) < 1:
        parser.error('Sizes, tiles, threads and repeats must be positive.')
    if min(args.blocks) < 0 or args.timeout <= 0:
        parser.error('Blocks must be nonnegative; timeout must be positive.')
    if args.variant == 'unroll' and args.op != 'matmul':
        parser.error('The unroll variant is only for matmul.')
    if args.variant in ('interleaved', 'warp') and args.op != 'trace':
        parser.error('The interleaved/warp variants are only for trace.')

    twod = args.op in ('matmul', 'transpose')
    if args.include_naive and (not twod or args.variant != 'default'):
        parser.error('--include-naive requires default matmul or transpose.')

    source_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'timings.csv'
    if csv_path.exists():
        parser.error('Choose a fresh --output directory; timings.csv already exists.')

    variants = [args.variant, 'naive'] if args.include_naive else [args.variant]
    if twod:
        configurations = [(tile, 256, 0) for tile in args.tiles]
    else:
        configurations = [(16, threads, blocks)
                          for threads in args.threads for blocks in args.blocks]

    pattern = (r'run=(\d+) solve_wall_ms=([\d.eE+-]+) '
               r'device_timeline_ms=([\d.eE+-]+) '
               r'solve_with_output_ms=([\d.eE+-]+)')

    with csv_path.open('w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['operation', 'n', 'tile', 'threads', 'blocks_setting',
                         'variant', 'run', 'solve_wall_ms', 'device_timeline_ms',
                         'solve_with_output_ms', 'status', 'log'])

        for tile, threads, blocks in configurations:
            for variant in variants:
                target = args.op if variant == 'default' else args.op + '_' + variant
                label = '{}_tile{}_threads{}_blocks{}'.format(target, tile, threads, blocks)
                build_cmd = ['make', '-B', target, 'ARCH=' + args.arch,
                             'TILE=' + str(tile), 'THREADS=' + str(threads),
                             'BLOCKS=' + str(blocks), 'REPEATS=' + str(args.repeats)]
                print(' '.join(build_cmd), flush=True)
                build = subprocess.run(build_cmd, cwd=source_dir, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, universal_newlines=True)
                (output_dir / (label + '_build.log')).write_text(build.stdout)
                if build.returncode != 0:
                    raise SystemExit('Build failed; see ' + label + '_build.log')

                for n in args.sizes:
                    command = [str(source_dir / target), str(n)]
                    log_name = label + '_n' + str(n) + '.log'
                    print(' '.join(command), flush=True)
                    try:
                        run = subprocess.run(command, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT,
                                             universal_newlines=True, timeout=args.timeout)
                        text = run.stdout
                        status = 'OK' if run.returncode == 0 else 'ERROR({})'.format(run.returncode)
                    except subprocess.TimeoutExpired as error:
                        text = error.stdout or ''
                        if isinstance(text, bytes):
                            text = text.decode(errors='replace')
                        status = 'TIMEOUT'
                    except OSError as error:
                        text = str(error)
                        status = 'LAUNCH_ERROR'

                    (output_dir / log_name).write_text(text)
                    rows = re.findall(pattern, text)
                    if status == 'OK' and len(rows) != args.repeats:
                        status = 'INCOMPLETE_OUTPUT'
                    config = [args.op, n, tile if twod else '',
                              tile * tile if twod else threads,
                              '' if twod else blocks, variant]
                    for repetition, wall, device, with_output in rows:
                        writer.writerow(config + [repetition, wall, device, with_output,
                                                  status, log_name])
                    if not rows:
                        writer.writerow(config + ['', '', '', '', status, log_name])
                    fp.flush()
                    print(status, flush=True)

    print('Saved', csv_path)


if __name__ == '__main__':
    main()
