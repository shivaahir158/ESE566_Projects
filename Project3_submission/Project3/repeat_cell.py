"""Repeat only the nominal B=8, 87.5% cell on the Jetson."""
import random
import subprocess
from experiment import ROOT, K, DEFAULT, Services, save
from report import read, write, archive

def main():
    out=ROOT/'board_results'
    chosen=next(r for r in read(out/'board.csv') if r['scenario']=='nominal' and r['batch']=='8' and r['floor']=='0.875')
    k=K(*(int(chosen[name]) for name in K._fields))
    mask=('CC','GC','CG','GG').index(chosen['map']);model=chosen['model']
    subprocess.run(['make','-j2','jetson_0','jetson_'+str(k.regs)],cwd=ROOT,check=True)
    svc=Services();rows=[]
    try:
        device=svc.call(model,'valid','device')
        if 'integrated=1' not in device:raise RuntimeError('Use the Jetson integrated GPU')
        rng=random.Random(1566)
        for i in range(7):
            jobs=[('selected',mask,k,int(chosen['pipeline'])),('cpu',0,k,0),('gemm',4,k._replace(regs=0),0),('warp',5,k._replace(regs=0),0)]
            rng.shuffle(jobs)
            for name,ma,kk,pipe in jobs:
                med,hi=svc.call(model,'test','time',8,ma,kk,pipe,128,1000*i).split()
                rows.append(dict(round=i,arm=name,model=model,batch=8,floor=.875,p50_us=med,p95_us=hi))
            print('Completed repeat round',i+1,flush=True)
    finally:svc.close()
    save(out/'gemm_repeat.csv',rows)
    write(out/'Project3.pdf',out);archive(out/'Project3_submission.zip',out/'Project3.pdf',out)
    print('Updated report and ZIP:',out)

if __name__=='__main__':main()
