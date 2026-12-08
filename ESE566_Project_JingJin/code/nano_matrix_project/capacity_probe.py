#!/usr/bin/env python3
"""Try ONE matrix size. Record completion separately from correctness.

An estimated-memory refusal is NOT a measured hardware limit. The estimate
includes current host/device arrays, not all runtime or OS overhead.
Use --no-memory-check to attempt the run regardless of that estimate.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def available_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable is unavailable; cannot assess memory budget.')


def estimate_bytes(op, n, threads, blocks):
    # Float32, current six implementations; dominant arrays plus small buffers.
    if op in ('add', 'matmul'):
        return 24 * n * n
    if op == 'transpose':
        return 16 * n * n
    if op == 'inverse':
        return 16 * n * n + 4 * n + 12
    if op == 'eigen':
        return 16 * n * n + 12 * n
    grid = blocks or min(65535, (n + threads - 1) // threads)
    return 8 * n * n + 8 * grid + 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--op', required=True,
                        choices=['add', 'transpose', 'trace', 'matmul', 'inverse', 'eigen'])
    parser.add_argument('--size', type=int, required=True)
    parser.add_argument('--tile', type=int, default=16)
    parser.add_argument('--threads', type=int, default=256)
    parser.add_argument('--blocks', type=int, default=0)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--arch', default='sm_87')
    parser.add_argument('--timeout', type=float, default=900,
                        help='Seconds for the WHOLE process, including warm-up.')
    parser.add_argument('--reserve-mib', type=int, default=768,
                        help='Leave this much of current MemAvailable for overhead.')
    parser.add_argument('--no-memory-check', action='store_true',
                        help='Bypass estimated-memory gating; attempt actual allocation.')
    parser.add_argument('--dry-run', action='store_true', help='Estimate only; no build or launch.')
    parser.add_argument('--output', required=True, help='Root for uniquely named trial folders.')
    args = parser.parse_args()
    if not 1 <= args.size <= 46340:
        parser.error('Size must be between 1 and the current program limit of 46340.')
    if args.tile not in (8, 16, 32) or args.threads not in (64, 128, 256, 512, 1024):
        parser.error('Use tile 8/16/32 and threads 64/128/256/512/1024.')
    if (args.blocks < 0 or args.repeats < 1 or args.reserve_mib < 0 or
            not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('Invalid blocks, repeats, reserve, or timeout.')

    source = Path(__file__).resolve().parent
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = Path(args.output).resolve() / (args.op + '_n' + str(args.size) + '_' + stamp)
    folder.mkdir(parents=True, exist_ok=False)
    expected = estimate_bytes(args.op, args.size, args.threads, args.blocks)
    record = dict(vars(args), timestamp_utc=stamp, estimated_buffer_bytes=expected,
                  verification='NOT_PERFORMED', status='NOT_STARTED')

    def save():
        (folder / 'trial.json').write_text(json.dumps(record, indent=2) + '\n')
        with (folder / 'trial.csv').open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(record))
            writer.writeheader()
            writer.writerow(record)
        print('Status:', record['status'])
        print('Saved:', folder)

    build = ['make', '-B', args.op, 'ARCH=' + args.arch,
             'TILE=' + str(args.tile), 'THREADS=' + str(args.threads),
             'BLOCKS=' + str(args.blocks), 'REPEATS=' + str(args.repeats)]
    record['build_command'] = build
    record['extra_flags'] = os.environ.get('EXTRA_FLAGS', '')
    if not args.dry_run:
        try:
            with (folder / 'build.log').open('w') as log:
                result = subprocess.run(build, cwd=source, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                record['status'] = 'BUILD_ERROR'
                save()
                return 1
        except OSError as error:
            record.update(status='BUILD_ERROR', error=str(error))
            save()
            return 1
    try:
        available = available_memory()
    except (OSError, RuntimeError) as error:
        if not args.no_memory_check:
            record.update(status='MEMORY_QUERY_ERROR', error=str(error))
            save()
            return 1
        available = None
        record['memory_query_error'] = str(error)
    budget = (max(0, available - args.reserve_mib * 1024**2)
              if available is not None else None)
    record.update(available_before_bytes=available, estimated_budget_bytes=budget)
    print('Estimated buffers: {:.3f} GiB'.format(expected / 1024**3))
    if args.no_memory_check:
        print('Memory-budget gate disabled; allocation will be attempted unless --dry-run is set.')
    elif budget is not None:
        print('Current budget: {:.3f} GiB'.format(budget / 1024**3))
    if not args.no_memory_check and expected > budget:
        record['status'] = 'NOT_ATTEMPTED_MEMORY_BUDGET'
        save()
        return 2
    if args.dry_run:
        record['status'] = 'ESTIMATE_ONLY'
        save()
        return 0

    monitor = None
    stats_log = None
    if shutil.which('tegrastats'):
        stats_log = (folder / 'tegrastats.log').open('w')
        try:
            monitor = subprocess.Popen(['tegrastats', '--interval', '1000'],
                                       stdout=stats_log, stderr=subprocess.STDOUT)
        except OSError:
            stats_log.close()
            stats_log = None
    command = [str(source / args.op), str(args.size)]
    record['run_command'] = command
    start = time.monotonic()
    try:
        with (folder / 'run.log').open('w') as log:
            result = subprocess.run(command, cwd=source, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=args.timeout)
        record['exit_code'] = result.returncode
        record['status'] = 'COMPLETED_UNVERIFIED' if result.returncode == 0 else 'PROGRAM_ERROR'
    except subprocess.TimeoutExpired:
        record['status'] = 'TIMEOUT'
    except OSError as error:
        record.update(status='LAUNCH_ERROR', error=str(error))
    except KeyboardInterrupt:
        record['status'] = 'INTERRUPTED'
    finally:
        record['whole_process_seconds'] = time.monotonic() - start
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        if stats_log is not None:
            stats_log.close()
    output = (folder / 'run.log').read_text() if (folder / 'run.log').exists() else ''
    pattern = r'run=(\d+) solve_wall_ms=([\d.eE+-]+) device_timeline_ms=([\d.eE+-]+) solve_with_output_ms=([\d.eE+-]+)'
    rows = re.findall(pattern, output)
    if record['status'] == 'COMPLETED_UNVERIFIED' and len(rows) != args.repeats:
        record['status'] = 'INCOMPLETE_OUTPUT'
    with (folder / 'timings.csv').open('w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['run', 'solve_wall_ms', 'device_timeline_ms', 'solve_with_output_ms'])
        writer.writerows(rows)
    save()
    return 0 if record['status'] == 'COMPLETED_UNVERIFIED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
