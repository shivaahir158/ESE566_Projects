#!/usr/bin/env python3
"""Build once; grow sizes geometrically, then narrow an observed boundary.

Memory mode probes the float32 buffer footprint without doing the operation.
Full mode runs one solve without a warm-up. Neither mode verifies correctness.
No estimated-memory gate is applied. Timeouts/signals are not proof of OOM.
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
from capacity_probe import estimate_bytes


def memory_snapshot():
    result = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
                result[key] = int(value.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    try:
        for line in Path('/proc/vmstat').read_text().splitlines():
            key, value = line.split()
            if key in ('pswpin', 'pswpout'):
                result[key] = int(value)
    except (OSError, ValueError):
        pass
    return result


def classify(mode, returncode, output, timed_out=False):
    if timed_out:
        return 'TIMEOUT'
    if returncode < 0:
        return 'SIGNAL_' + str(-returncode)  # SIGKILL alone does not establish OOM.
    if mode == 'memory':
        if returncode == 0 and 'probe_status=MEMORY_OK' in output:
            return 'MEMORY_OK'
        if returncode == 3 and ('probe_status=HOST_ALLOCATION_FAILED' in output or
                                'probe_status=CUDA_ALLOCATION_FAILED' in output):
            return 'MEMORY_ERROR'
    else:
        if returncode == 0 and re.search(r'^run=1 solve_wall_ms=', output, re.M):
            return 'COMPLETED_UNVERIFIED'
        if returncode != 0 and ('Host allocation failed.' in output or
                                re.search(r'CUDA error at line \d+: out of memory', output)):
            return 'MEMORY_ERROR'
    return 'PROGRAM_ERROR'


def search_boundary(probe, start, ceiling, step, growth, mode):
    """Return observed bounds; stop on ambiguous errors instead of calling them OOM."""
    good_status = 'MEMORY_OK' if mode == 'memory' else 'COMPLETED_UNVERIFIED'
    bad_statuses = {'MEMORY_ERROR'}
    if mode == 'full':
        bad_statuses.add('TIMEOUT')
    low, high, high_status = 0, None, None
    n = start
    while True:
        status = probe(n)
        if status == good_status:
            low = n
            break
        if status not in bad_statuses:
            return dict(state='INCONCLUSIVE', largest_successful_n=low or None,
                        stopped_at_n=n, stopped_status=status)
        high, high_status = n, status
        if n == 1:
            return dict(state='NO_SUCCESS', largest_successful_n=None,
                        next_nonpassing_n=n, next_nonpassing_status=status)
        n = max(1, (n // 2 // step) * step)

    while high is None and low < ceiling:
        n = min(ceiling, max(low + step, math.ceil(low * growth / step) * step))
        status = probe(n)
        if status == good_status:
            low = n
        elif status in bad_statuses:
            high, high_status = n, status
        else:
            return dict(state='INCONCLUSIVE', largest_successful_n=low,
                        stopped_at_n=n, stopped_status=status)

    while high is not None and high - low > step:
        n = ((low + high) // 2 // step) * step
        if n <= low:
            n = low + step
        status = probe(n)
        if status == good_status:
            low = n
        elif status in bad_statuses:
            high, high_status = n, status
        else:
            return dict(state='INCONCLUSIVE', largest_successful_n=low,
                        stopped_at_n=n, stopped_status=status,
                        next_nonpassing_n=high, next_nonpassing_status=high_status)
    return dict(state='OBSERVED_BRACKET' if high is not None else 'CEILING_REACHED_LOWER_BOUND_ONLY',
                largest_successful_n=low, next_nonpassing_n=high,
                next_nonpassing_status=high_status, resolution=step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--op', required=True, choices=['matmul','add','transpose','trace','inverse','eigen'])
    parser.add_argument('--mode', choices=['memory', 'full'], default='memory')
    parser.add_argument('--start', type=int, help='First candidate; it will be tested, not assumed successful.')
    parser.add_argument('--max-size', type=int, required=True, help='Search ceiling; reaching it only gives a lower bound.')
    parser.add_argument('--step', type=int, default=256, help='Desired width of the final bracket.')
    parser.add_argument('--growth', type=float, default=1.25)
    parser.add_argument('--timeout', type=float, help='Per-process budget; defaults: memory 45s, full 120s.')
    parser.add_argument('--confirm', action='store_true', help='After a conclusive memory search, try one complete solve.')
    parser.add_argument('--confirm-timeout', type=float, default=120)
    parser.add_argument('--tile', type=int, default=16)
    parser.add_argument('--threads', type=int, default=256)
    parser.add_argument('--blocks', type=int, default=0)
    parser.add_argument('--arch', default='sm_87')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.timeout is None:
        args.timeout = 45 if args.mode == 'memory' else 120
    if (not 1 <= args.max_size <= 46340 or args.step < 1 or args.blocks < 0 or
        args.tile not in (8,16,32) or args.threads not in (64,128,256,512,1024) or
        not math.isfinite(args.growth) or args.growth <= 1 or
        any(not math.isfinite(x) or x <= 0 for x in (args.timeout,args.confirm_timeout))):
        parser.error('Invalid size, configuration, growth, or timeout.')
    if args.start is not None and not 1 <= args.start <= args.max_size:
        parser.error('--start must be between 1 and --max-size.')
    if args.confirm and args.mode != 'memory':
        parser.error('--confirm is only needed with --mode memory.')
    extra = os.environ.get('EXTRA_FLAGS', '')
    if any(x in extra for x in ('USE_DOUBLE', 'REPEATS', 'WARMUPS')):
        parser.error('Remove precision/repetition overrides from EXTRA_FLAGS; this search models float32.')

    source = Path(__file__).resolve().parent
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = Path(args.output).resolve() / ('search_' + args.op + '_' + args.mode + '_' + stamp)
    folder.mkdir(parents=True, exist_ok=False)
    before = memory_snapshot()
    # Estimate only selects a starting point. It never refuses a requested run.
    if args.start is None:
        if args.mode == 'full':
            args.start = min(args.max_size, 256 if args.op in ('inverse','eigen') else 4096)
        else:
            coefficient = 24 if args.op in ('add','matmul') else 8 if args.op == 'trace' else 16
            candidate = math.isqrt(int(before.get('MemAvailable', 2 * 1024**3) * 0.8) // coefficient)
            args.start = max(1, min(args.max_size, candidate // args.step * args.step))
    metadata = dict(vars(args), started_utc=stamp, initial_memory=before,
                    extra_flags=extra, verification='NOT_PERFORMED', estimated_memory_gate=False)
    snapshots = folder / 'source_snapshot'
    snapshots.mkdir()
    for name in ('Makefile','memory_probe.cu',args.op+'.cu','find_max.py','capacity_probe.py'):
        shutil.copy2(source/name, snapshots/name)
    targets = ['memory_probe'] if args.mode == 'memory' else [args.op + '_capacity']
    if args.confirm:
        targets.append(args.op + '_capacity')
    build = ['make','-B'] + targets + ['ARCH='+args.arch, 'TILE='+str(args.tile),
             'THREADS='+str(args.threads), 'BLOCKS='+str(args.blocks), 'REPEATS=1']
    metadata['build_command'] = build
    (folder/'search_config.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print('Results:', folder, flush=True)
    print('Compiling once:', ' '.join(build), flush=True)
    try:
        with (folder/'build.log').open('w') as log:
            built = subprocess.run(build, cwd=source, stdout=log, stderr=subprocess.STDOUT)
        if built.returncode != 0:
            print('Build failed; inspect build.log.')
            return 1
    except OSError as error:
        print('Build failed:', error)
        return 1

    rows = []
    stats = None
    stats_log = None
    if shutil.which('tegrastats'):
        stats_log = (folder/'tegrastats.log').open('w')
        try:
            stats = subprocess.Popen(['tegrastats','--interval','1000'],stdout=stats_log,stderr=subprocess.STDOUT)
        except OSError:
            stats_log.close()
            stats_log = None

    def probe(n, mode=None, timeout=None):
        mode = mode or args.mode
        timeout = timeout or args.timeout
        name = mode + '_n' + str(n)
        command = ([str(source/'memory_probe'),args.op,str(n)] if mode == 'memory'
                   else [str(source/(args.op+'_capacity')),str(n)])
        print('Trying {} N={} ({:.2f} GiB estimated buffers), timeout={}s'.format(
            mode,n,estimate_bytes(args.op,n,args.threads,args.blocks)/1024**3,timeout),flush=True)
        initial = memory_snapshot()
        min_available = initial.get('MemAvailable')
        max_swap_used = initial.get('SwapTotal',0)-initial.get('SwapFree',0)
        started = time.monotonic()
        timed_out = False
        process = None
        returncode = 0
        interrupted = False
        with (folder/(name+'.log')).open('w') as log:
            try:
                process = subprocess.Popen(command,cwd=source,stdout=log,stderr=subprocess.STDOUT)
                while process.poll() is None:
                    snap = memory_snapshot()
                    if 'MemAvailable' in snap:
                        min_available = min(min_available if min_available is not None else snap['MemAvailable'],snap['MemAvailable'])
                    max_swap_used = max(max_swap_used,snap.get('SwapTotal',0)-snap.get('SwapFree',0))
                    if time.monotonic()-started >= timeout:
                        timed_out = True
                        process.kill()
                        break
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
                returncode = process.wait()
            except KeyboardInterrupt:
                interrupted = True
                if process is not None:
                    process.kill()
                    returncode = process.wait()
            except OSError as error:
                log.write(str(error)+'\n')
                returncode = 127
        final = memory_snapshot()
        output = (folder/(name+'.log')).read_text(errors='replace')
        status = 'INTERRUPTED' if interrupted else classify(mode,returncode,output,timed_out)
        timings = re.search(r'run=1 solve_wall_ms=([\d.eE+-]+) device_timeline_ms=([\d.eE+-]+) solve_with_output_ms=([\d.eE+-]+)',output)
        row = dict(mode=mode,n=n,status=status,exit_code=returncode,timeout_s=timeout,
                   whole_process_s=round(time.monotonic()-started,3),
                   estimated_buffer_bytes=estimate_bytes(args.op,n,args.threads,args.blocks),
                   min_observed_available_bytes=min_available,max_observed_system_swap_used_bytes=max_swap_used,
                   system_swapin_pages_delta=final.get('pswpin',0)-initial.get('pswpin',0),
                   system_swapout_pages_delta=final.get('pswpout',0)-initial.get('pswpout',0),
                   solve_wall_ms=timings[1] if timings else '',
                   device_timeline_ms=timings[2] if timings else '',
                   solve_with_output_ms=timings[3] if timings else '',log=name+'.log')
        rows.append(row)
        with (folder/'search.csv').open('w',newline='') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(row));writer.writeheader();writer.writerows(rows)
        print('  {} in {:.1f}s; system swap-in/out pages: {}/{}'.format(
            status,row['whole_process_s'],row['system_swapin_pages_delta'],row['system_swapout_pages_delta']),flush=True)
        return status

    try:
        summary = search_boundary(probe,args.start,args.max_size,args.step,args.growth,args.mode)
        summary.update(mode=args.mode,verification='NOT_PERFORMED',
                       interpretation='Observed bracket under these conditions; memory mode is not a full-solve maximum.')
        if args.confirm and summary['state'] in ('OBSERVED_BRACKET','CEILING_REACHED_LOWER_BOUND_ONLY'):
            n=summary['largest_successful_n']
            summary['full_confirmation_n']=n
            summary['full_confirmation_status']=probe(n,'full',args.confirm_timeout)
        (folder/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        if stats is not None:
            stats.terminate()
            try: stats.wait(timeout=3)
            except subprocess.TimeoutExpired:
                stats.kill();stats.wait()
        if stats_log is not None:
            stats_log.close()
    print('Saved:',folder,flush=True)
    return 0 if summary['state'] in ('OBSERVED_BRACKET','CEILING_REACHED_LOWER_BOUND_ONLY') and summary.get('full_confirmation_status','COMPLETED_UNVERIFIED')=='COMPLETED_UNVERIFIED' else 1


if __name__=='__main__':
    raise SystemExit(main())
