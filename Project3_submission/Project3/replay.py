"""Partition and kernel searches using timings recorded on the Project 2 Orin."""
import csv
from collections import defaultdict
from statistics import median
from experiment import ROOT, MODELS, FLOORS, save, anneal, select


def read(name):
    with (ROOT/'results'/name).open() as f:return list(csv.DictReader(f))


def analyze(out):
    qs={r['model']:(float(r['val_acc']),float(r['val_precision'])) for r in read('host.csv')}
    data=defaultdict(dict)
    for r in read('project2_rounds.csv'):
        model='long' if r['model']=='native_continued' else r['model']
        if model in MODELS:data[(model,r['variant'])][int(r['round'])]=1000*float(r['p95_ms'])
    folds=[]
    for i in range(5):
        costs={state:median(v for j,v in timings.items() if j!=i) for state,timings in data.items()}
        for floor in FLOORS:
            state,est,opt=select(costs,floor,qs)
            m,k=state
            folds.append(dict(held_out=i,floor=floor,model=m,kernel=k,fit_us=est,
                              predicted_min_us=opt,held_p95_us=data[state][i],gemm_p95_us=data[m,'gemm'][i]))
    save(out/'replay.csv',folds)
    groups=defaultdict(lambda:defaultdict(list))
    for r in read('project2_gemm.csv'):
        groups[int(r['n'])][r['variant'],int(r['grid_limit'])].append(r)
    sweep=[]
    for n,configs in sorted(groups.items()):
        def ms(rows):return median(float(x['ms']) for x in rows)
        ordered={k:sorted(rs,key=lambda x:int(x['run'])) for k,rs in configs.items()}
        costs={k:ms(rs[:3]) for k,rs in ordered.items()}
        k=min((anneal(costs,seed) for seed in (566,567,568)),key=costs.get)
        rows=ordered[k]; assert len(rows)==5
        sweep.append(dict(n=n,variant=k[0],grid_limit=k[1],threads=rows[0]['threads_per_block'],
                          registers=rows[0]['regs_per_thread'],shared=rows[0]['shared_bytes_per_block'],
                          grid_blocks=rows[0]['grid_blocks'],fit_ms=costs[k],exact_ms=min(costs.values()),
                          held_ms=ms(rows[3:]),p2_ms=ms(ordered['project1',0][3:]),
                          naive_ms=ms(ordered['naive',0][3:])))
    save(out/'matrix_search.csv',sweep)


if __name__=='__main__': analyze(ROOT/'results')
