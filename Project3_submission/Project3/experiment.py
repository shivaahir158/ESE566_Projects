"""Run from the project folder, or invoke it by absolute path."""
import argparse
import csv
import itertools
import math
import random
import statistics
import shutil
import subprocess
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ('h64', 'h128', 'h256', 'long')
WIDTH = dict(zip(MODELS, (64, 128, 256, 256)))
BATCHES = (1, 8, 24)
FLOORS = (.85, .87, .875)
NAMES = ('CC', 'GC', 'CG', 'GG', 'P2')
K = namedtuple('K', 'threads grid unroll stage cache pad regs')
DEFAULT = K(128, 8, 1, 0, 0, 1024, 64)
PROPS = 'cpu1 cpu2 gpu1 gpu2 input up down output input_sync up_sync down_sync output_sync regs1 occ1 spill1 regs2 occ2 spill2'.split()
SCENARIOS = ('nominal',) + tuple(k+d for k in ('threads','grid','regs','pad','bytes','sync','joint') for d in ('-','+')) + ('L2-','L2+','batch-','batch+')
# L2- and L2+ set a cache-pressure workload, not the physical L2 capacity.


def save(path, rows):
    if not rows:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def anneal(cost, seed=566, steps=1100):
    """Keep best visited mapping; occasionally propose a global jump."""
    states = list(cost)
    if not states:
        raise ValueError('no eligible checkpoint')
    rng = random.Random(seed)
    current = best = rng.choice(states)
    vals = sorted(cost.values())
    hot = max(0.01, vals[len(vals)*3//4] - vals[len(vals)//4])
    def coordinates(st):
        return st[:-1]+tuple(st[-1]) if isinstance(st[-1],K) else st
    axes = {}
    for state in states:
        coord=coordinates(state)
        for i in range(len(coord)):
            axes.setdefault((i, coord[:i]+coord[i+1:]), []).append(state)
    for step in range(steps):
        t = hot * 0.002 ** (step/max(1, steps-1))
        coord=coordinates(current)
        i = rng.randrange(len(coord))
        group = axes[i, coord[:i]+coord[i+1:]]
        nxt = rng.choice(states if rng.random()<.15 else group)
        delta = cost[nxt] - cost[current]
        if delta <= 0 or rng.random() < math.exp(-delta/t):
            current = nxt
        if cost[current] < cost[best]:
            best = current
    return best


class Services:
    def __init__(self):
        self.children = {}

    def call(self, model, split, kind, b=1, mask=0, k=DEFAULT, pipe=0, reps=1, offset=0, host=False):
        binary = 'host' if host else 'jetson_'+str(k.regs)
        key = binary, model, split
        if key not in self.children:
            # Limit CUDA contexts and allocation pressure on the shared-memory SoC.
            if len(self.children) >= 2:
                old=self.children.pop(next(iter(self.children)))
                old.stdin.close()
                if old.wait():raise RuntimeError('measurement process failed')
            if not host and not (ROOT/binary).is_file():
                subprocess.run(['make',binary],cwd=ROOT,check=True)
            self.children[key] = subprocess.Popen([str(ROOT/binary), str(ROOT/'models'/(model+'.ckpt')),
                str(ROOT/'data'/(split+'.bin'))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        child = self.children[key]
        args = (kind,b,mask,k.threads,k.grid,k.unroll,k.stage,k.cache,k.pad,pipe,reps,offset)
        child.stdin.write(' '.join(map(str,args))+'\n');child.stdin.flush()
        line = child.stdout.readline()
        if not line:raise RuntimeError(f'{binary} failed for {args}: exit {child.poll()}')
        return line.strip()

    def close(self):
        for p in self.children.values():
            p.stdin.close()
            if p.wait():raise RuntimeError('measurement process failed')
        self.children.clear()


def metrics(svc, model, split, host=True, b=8, mask=0, k=DEFAULT, pipe=0):
    a,p,h=svc.call(model,split,'verify',b,mask,k,pipe,host=host).split()
    return float(a),float(p),h


def select(cost, floors, quality):
    eligible = {state:v for state,v in cost.items() if min(quality[state[0]][:2])>=floors}
    if not eligible:return None
    picks = [anneal(eligible, seed) for seed in (566,567,568)]
    best = min(picks,key=eligible.get)
    return best,eligible[best],min(eligible.values())


def local(out, svc):
    subprocess.run(['make','host'],cwd=ROOT,check=True)
    quals = {}
    rows = []
    for name in MODELS:
        val=metrics(svc,name,'valid'); test=metrics(svc,name,'test');quals[name]=val
        for b in BATCHES:
            rounds=[list(map(float,svc.call(name,'test','time',b,reps=160,offset=1000*r,host=True).split())) for r in range(5)]
            rows.append(dict(model=name,batch=b,val_acc=val[0],val_precision=val[1],test_acc=test[0],test_precision=test[1],
                             p50_us=statistics.median(x[0] for x in rounds),p95_us=statistics.median(x[1] for x in rounds)))
    save(out/'host.csv',rows)
    with (ROOT/'results/project2.csv').open() as f:
        old={r['configuration']:1000*float(r['median']) for r in csv.DictReader(f) if r['experiment']=='latency'}
    cost={(name,kernel):old[('native_continued' if name=='long' else name)+'/'+kernel] for name in MODELS for kernel in ('gemm','warp')}
    archive=[]
    for floor in FLOORS:
        (name,kernel),us,exact=select(cost,floor,quals)
        archive.append(dict(floor=floor,model=name,kernel=kernel,archived_p95_us=us,exact_us=exact))
    save(out/'archived_search.csv',archive)


def perturbed(k, scenario):
    f=.75 if scenario.endswith('-') else 1.25
    vals=k._asdict()
    for field,unit in [('threads',32),('grid',1),('regs',1),('pad',1)]:
        if scenario[:-1] in (field,'joint'):
            vals[field]=max(unit,round(vals[field]*f/unit)*unit)
    if scenario.startswith('L2'):vals['cache']+=2 if f<1 else 4
    return K(**vals)


class Board:
    def __init__(self,svc,out):
        self.s=svc;self.out=out;self.profiles={};self.quality={};self.rows=[];self.measurements=[]
        self.test_results={}
        self.nominal=list(K(t,g,u,stage,cache,1024,64) for t,g,u,stage,cache in itertools.product(
            (128,256),(8,16),(1,4),(0,1),(0,1)))
        # Additional measured settings explore register budgets and shared reservations.
        self.nominal+= [DEFAULT._replace(regs=r,pad=p,stage=s) for r,p,s in
                       itertools.product((48,64,80),(768,1280),(0,1))]
        for m in MODELS:self.quality[m]=metrics(svc,m,'valid',host=False)

    def prof(self,m,b,k):
        key=m,b,k
        if key not in self.profiles:
            xs=list(map(float,self.s.call(m,'valid','profile',b,k=k,reps=13).split()))
            if len(xs)!=len(PROPS):raise ValueError('incomplete resource profile')
            self.profiles[key]=dict(zip(PROPS,xs))
        return self.profiles[key]

    def components(self,m,b,k,mask,sc):
        p=self.prof(m,b,k)
        f=.75 if sc.endswith('-') else 1.25
        bytes_f=f if sc[:-1] in ('bytes','joint') else 1
        sync_f=f if sc[:-1] in ('sync','joint') else 1
        # One-byte and full-size transfers use the exact pointer types and directions.
        def crossing(edge):
            fixed=min(p[edge],p[edge+'_sync'])
            return fixed*sync_f + (p[edge]-fixed)*bytes_f
        first=p['gpu1' if mask&1 else 'cpu1']
        second=p['gpu2' if mask&2 else 'cpu2']
        if mask&1:first+=crossing('input')
        if mask==1:first+=crossing('down')
        if mask==2:second+=crossing('up')
        if mask&2:second+=crossing('output')
        return first,second

    def scores(self,b,configs,sc):
        cost={}
        for k in configs:
            for m in MODELS:
                for mask in range(4):
                    # CC is independent of GPU settings. Use one reference CPU profile.
                    kk=DEFAULT._replace(cache=k.cache if sc.startswith("L2") else 0) if mask==0 else k
                    state=(m,mask,0,kk)
                    if state in cost:continue
                    a,d=self.components(m,b,kk,mask,sc)
                    cost[state]=a+d
                    if b>1 and mask in (1,2):
                        a1,d1=self.components(m,(b+1)//2,kk,mask,sc)
                        a2,d2=self.components(m,b//2,kk,mask,sc)
                        cost[(m,mask,1,kk)]=a1+max(d1,a2)+d2
        return cost

    def timed(self,m,b,mask,k,pipe,offset):
        return map(float,self.s.call(m,'test','time',b,mask,k,pipe,128,offset).split())

    def run_case(self,b,floor,configs,sc,quality_cache,base_b=None):
        scores=self.scores(b,configs,sc)
        hit=select(scores,floor,self.quality)
        while hit:
            (m,mask,pipe,k),est,exact=hit
            key=(m,b,mask,k,pipe)
            if key not in quality_cache:quality_cache[key]=metrics(self.s,m,'valid',False,b,mask,k,pipe)
            if min(quality_cache[key][:2])>=floor:break
            del scores[(m,mask,pipe,k)]
            hit=select(scores,floor,self.quality)
        if not hit:raise RuntimeError('validation floor infeasible: '+str(floor))
        if key not in self.test_results:self.test_results[key]=metrics(self.s,m,'test',False,b,mask,k,pipe)
        acc,prec,h=self.test_results[key]
        # Equal images and measurement window for all three paths; random order within round.
        jobs=[('selected',mask,k,pipe),('cpu',0,k,0),('gemm',4,k._replace(regs=0),0),('warp',5,k._replace(regs=0),0)]
        rng=random.Random(566+b)
        vals={name:[] for name,*_ in jobs}
        for r in range(3):
            rng.shuffle(jobs)
            for tag,ma,kk,pp in jobs:
                # Apply cache-pressure workload to all four members of the comparison.
                if sc.startswith('L2') and tag=='warp':kk=kk._replace(cache=k.cache)
                med,p95=self.timed(m,b,ma,kk,pp,r*1000)
                vals[tag].append(p95)
                self.measurements.append(dict(scenario=sc,base_batch=base_b or b,batch=b,floor=floor,model=m,round=r,arm=tag,p50_us=med,p95_us=p95))
        ref=quality_cache[key]
        self.rows.append(dict(scenario=sc,base_batch=base_b or b,batch=b,floor=floor,model=m,map=NAMES[mask],pipeline=pipe,**k._asdict(),
                              val_acc=ref[0],val_precision=ref[1],test_acc=acc,test_precision=prec,prediction_hash=h,
                              cost_us=est,exact_us=exact,**{tag+'_us':statistics.median(v) for tag,v in vals.items()}))
        save(self.out/'board.csv',self.rows);save(self.out/'rounds.csv',self.measurements)
        return k

    def run(self):
        device=self.s.call('h64','valid','device')
        if 'integrated=1' not in device:raise RuntimeError('Use the Jetson integrated GPU for the board report.')
        (self.out/'device.txt').write_text(device+'\n')
        info=[]
        for argv in (['uname','-a'],['nvpmodel','-q'],['nvcc','--version']):
            if shutil.which(argv[0]):
                proc=subprocess.run(argv,capture_output=True,text=True)
                info.append('$ '+' '.join(argv)+'\n'+proc.stdout+proc.stderr)
        (self.out/'environment.txt').write_text('\n'.join(info))
        verified={}
        for b in BATCHES:
            # Keep the same CUDA context for the full microbenchmark set of one model.
            for reg in sorted({k.regs for k in self.nominal}):
                for model in MODELS:
                    for config in self.nominal:
                        if config.regs==reg:
                            for count in sorted({b,(b+1)//2}):self.prof(model,count,config)
            for floor in FLOORS:
                k=self.run_case(b,floor,self.nominal,'nominal',verified)
                print('Completed nominal',b,floor,k,flush=True)
                # Around the nominal winner, vary controls and reoptimize checkpoint,
                # placement and overlap. Hardware capacity is read from the device.
                for sc in SCENARIOS[1:]:
                    count=max(1,round(b*(.75 if sc=="batch-" else 1.25))) if sc.startswith("batch") else b
                    self.run_case(count,floor,[perturbed(k,sc)],sc,verified,b)
                save(self.out/'profiles.csv',[dict(model=m,batch=n,**kk._asdict(),
                    input_bytes=n*784,hidden_bytes=n*WIDTH[m]*4,logits_bytes=n*40,
                    blocks1=n*min(kk.grid,math.ceil(WIDTH[m]/(kk.threads/32))),
                    blocks2=n*min(kk.grid,math.ceil(10/(kk.threads/32))),
                    shared1=kk.pad+kk.stage*784*4,shared2=kk.pad+kk.stage*WIDTH[m]*4,**v)
                                             for (m,n,kk),v in self.profiles.items()])
                print('Completed sensitivity',b,floor,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('host','smoke','board'))
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=(args.out or ROOT/('results' if args.mode=='host' else 'board_results')).resolve()
    out.mkdir(exist_ok=True,parents=True)
    svc=Services()
    try:
        if args.mode=='host':local(out,svc)
        elif args.mode=='smoke':
            subprocess.run(['make','jetson_64','jetson_0','-j2'],cwd=ROOT,check=True)
            print(svc.call('h64','valid','device'),flush=True)
            for b in (1,8):
                for mask in (0,1,2,3,4,5):
                    k=DEFAULT._replace(regs=0) if mask>3 else DEFAULT
                    for pipe in ((0,1) if b>1 and mask in (1,2) else (0,)):
                        err,changes=svc.call('h64','valid','check',b,mask,k,pipe).split()
                        print('PASS',b,mask,pipe,'max logit error',err,'changed labels',changes,flush=True)
        else:
            subprocess.run(['make','-j2'],cwd=ROOT,check=True)
            Board(svc,out).run()
            import report
            report.write(out/'Project3.pdf',out)
            report.archive(out/'Project3_submission.zip',out/'Project3.pdf',out)
            print('Final report and submission ZIP:',out,flush=True)
    finally:svc.close()


if __name__=='__main__':main()
