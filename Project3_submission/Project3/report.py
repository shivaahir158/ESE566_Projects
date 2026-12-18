"""Write the report with Python's standard library so it also runs on the board."""
import csv
import math
import statistics
import textwrap
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent


class Paper:
    def __init__(self):
        self.pages=[]
    def text(self,x,y,s,size=11,font='R'):
        esc=str(s).replace('\\','\\\\').replace('(','\\(').replace(')','\\)')
        self.pages[-1].append(f'BT /{font} {size} Tf {x} {y} Td ({esc}) Tj ET')
    def rule(self,x,y,w):
        self.pages[-1].append(f'0.5 w {x} {y} m {x+w} {y} l S')
    def page(self,title):
        self.pages.append([]);self.y=744
        self.text(302,29,str(len(self.pages)),10);self.text(52,self.y,title,17,'B');self.y-=28
    def sub(self,s):
        self.text(52,self.y,s,12,'B');self.y-=18
    def para(self,s):
        for line in textwrap.wrap(s,95,break_long_words=False,break_on_hyphens=False):
            self.text(52,self.y,line);self.y-=14
        self.y-=6
    def table(self,xs,head,rows):
        self.rule(52,self.y+10,506)
        for x,h in zip(xs,head):self.text(x,self.y-3,h,10,'B')
        self.y-=9;self.rule(52,self.y,506);self.y-=13
        for row in rows:
            for x,v in zip(xs,row):self.text(x,self.y,v,10)
            self.y-=15
        self.rule(52,self.y+9,506);self.y-=7
    def graph(self):
        y=self.y-22
        for x,w,t in [(52,66,'Host pixels'),(148,123,'Normalize / dense / ReLU'),
                      (302,101,'Dense / bias'),(440,115,'Host argmax')]:
            self.pages[-1].append(f'{x} {y} {w} 25 re S');self.text(x+6,y+9,t,10)
        for x,end in [(118,148),(271,302),(403,440)]:
            self.rule(x,y+12,end-x)
            self.pages[-1].append(f'{end-5} {y+15} m {end} {y+12} l {end-5} {y+9} l S')
        self.y=y-19
    def write(self,path):
        objs=[]
        def obj(s):
            objs.append(s.encode('latin1'));return len(objs)
        obj('<< /Type /Catalog /Pages 2 0 R >>');obj('')
        obj('<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>')
        obj('<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold >>')
        ids=[]
        for pg in self.pages:
            st='\n'.join(pg)
            content=obj(f'<< /Length {len(st.encode("latin1"))} >>\nstream\n'+st+'\nendstream')
            ids.append(obj('<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /R 3 0 R /B 4 0 R >> >> /Contents '+str(content)+' 0 R >>'))
        objs[1]=('<< /Type /Pages /Count '+str(len(ids))+' /Kids ['+' '.join(f'{i} 0 R' for i in ids)+'] >>').encode()
        data=bytearray(b'%PDF-1.4\n');offsets=[0]
        for i,body in enumerate(objs,1):
            offsets.append(len(data));data+=f'{i} 0 obj\n'.encode()+body+b'\nendobj\n'
        pos=len(data);data+=f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode()
        for n in offsets[1:]:data+=f'{n:010d} 00000 n \n'.encode()
        data+=f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{pos}\n%%EOF\n'.encode()
        path.write_bytes(data)


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def graph(p, r):
    """Draw the forward graph with node measurements and tensor sizes on its arrows."""
    y=p.y-56
    nodes=[(52,61,['Pixels','Host input']),
           (167,112,['Dense 1 + ReLU',f"CPU {float(r['cpu1']):.1f} us",f"GPU {float(r['gpu1']):.1f} us"]),
           (343,100,['Dense 2 + bias',f"CPU {float(r['cpu2']):.1f} us",f"GPU {float(r['gpu2']):.1f} us"]),
           (495,63,['Argmax','Host output'])]
    for x,w,lines in nodes:
        p.pages[-1].append(f'{x} {y} {w} 49 re S')
        for i,line in enumerate(lines):p.text(x+5,y+34-13*i,line,10,'B' if i==0 else 'R')
    for left,right,size in [(113,167,'6,272 B'),(279,343,'8,192 B'),(443,495,'320 B')]:
        mid=y+24;p.rule(left,mid,right-left)
        p.pages[-1].append(f'{right-5} {mid+3} m {right} {mid} l {right-5} {mid-3} l S')
        p.text(left+7,mid+6,size,9)
    p.y=y-18


def considerations(p, items):
    p.rule(52,p.y+6,506)
    for label,body in items:
        p.y-=8;p.text(52,p.y,label,10,'B')
        for line in textwrap.wrap(body,78,break_long_words=False):
            p.text(167,p.y,line,10);p.y-=12
        p.y-=3;p.rule(52,p.y+3,506)
    p.y-=11


def fixed_rows(profiles):
    fixed=dict(threads='128',grid='8',unroll='1',stage='0',cache='0',pad='1024',regs='64')
    by={(p['model'],int(p['batch'])):p for p in profiles if all(p[k]==v for k,v in fixed.items())}
    out=[]
    for b in (1,8,24):
        for h in (64,128,256):
            p=by[f'h{h}',b]
            c1,c2,g1,g2,I,U,D,O=(float(p[k]) for k in ['cpu1','cpu2','gpu1','gpu2','input','up','down','output'])
            costs={'CC':c1+c2,'GC':I+g1+D+c2,'CG':c1+U+g2+O,'GG':I+g1+g2+O}
            out.append((b,h,*(f'{v:.1f}' for v in costs.values()),min(costs,key=costs.get)))
    return by,out


def write(path,board=None):
    board=board or ROOT/'board_results';hist=ROOT/'results'
    data=read(board/'board.csv');runs=read(board/'rounds.csv');profiles=read(board/'profiles.csv')
    nominal=[r for r in data if r['scenario']=='nominal']
    if len(nominal)!=9 or len(data)!=171:raise ValueError('Expected all nine nominal and 162 perturbed cases.')
    nom={(int(r['base_batch']),float(r['floor'])):r for r in nominal}
    by,fixed=fixed_rows(profiles)
    def error(row):return 100*(float(row['selected_us'])/float(row['cost_us'])-1)
    def rnd(b,floor,arm):
        return [float(r['p95_us']) for r in runs if r['scenario']=='nominal' and int(r['batch'])==b
                and float(r['floor'])==floor and r['arm']==arm]
    paper=Paper()
    p=paper;p.page('Project 3');p.sub('Introduction')
    p.para('The Fashion-MNIST network from Project 2 has two very different layers. Each hidden unit reads 784 pixels, but the output layer produces only ten scores. I used simulated annealing to choose where to run each layer on the Jetson Orin Nano. I compared the selected schedule with the CPU and both Project 2 CUDA kernels at three batch sizes. The study covers inference with fixed trained weights.')
    p.sub('Activity 1. Process graph')
    graph(p,by['h256',8])
    p.para('Figure 1. One batch of eight images, with 256 hidden units. Each box gives its isolated CPU and GPU median where placement is selectable. Each arrow gives the tensor size in bytes. For the GC mapping, pixels cross to the GPU and hidden activations cross back to the CPU; logits stay on the host. Model loading is outside the timing window.')
    p.sub('Activity 2. Node weights, edge weights and the Jetson')
    p.para('W1N is CPU execution time. W2N is CPU time minus GPU time at the chosen launch setting, so a GPU node costs W1N - W2N. In Figure 1 the first layer saves 311.8 us on the GPU before transfers. The second costs about 4.4 us more on the GPU. I used medians from 13 warm measurements, including GPU launch and completion.')
    p.para('W1E counts bytes and W2E counts handoffs across the CPU/GPU boundary. For each direction and buffer type, a one-byte copy estimates fixed handoff time. The full-size copy measures total time; the fixed component is capped at that total. An aligned 32-byte-sector count estimates traffic before caching. The Orin CPU and integrated GPU share DRAM, so PCIe bandwidth would be the wrong basis for pricing these explicit copies [2].')
    p.para('The board ran in MAXN_SUPER mode with eight SMs and 2 MiB of L2. I varied threads per block, grid cap, compiler register cap, shared-memory reservation and cache preference. I recorded actual blocks, registers per thread, resident blocks per SM, transfer sizes and synchronization points. Figure 1 uses 128 threads per block and 64 and 24 blocks in the two grids. Staging an input row adds one block barrier. Separate host and device buffers require a handoff at each cut.')
    p.page('Activity 3. Cost of a partition')
    p.para('Eles et al. [1] score cut communication, interaction relative to useful work and suitability for hardware. I express these terms in microseconds: byte-dependent copy cost prices cut volume, fixed handoffs and the split schedule price interaction, and W2N measures GPU suitability. This adapts the three objectives to measured latency. The original paper uses weighted normalized scores.')
    p.para('For a serial schedule I sum the two node times and the measured costs of the cut edges. For a mixed schedule split into two chunks, the estimate is A1 + max(D1,A2) + D2, where A and D include each stage and its transfers. Host argmax is common to all placements at a fixed batch size and is included in the final timings.')
    considerations(p,[
        ('Warp divergence','Each warp computes one output neuron. The output bound is uniform within a warp; the last partial group of inputs can mask lanes. The GPU node time includes this cost. Branch efficiency was not counted separately.'),
        ('CPU/GPU parallelism','For GC and CG at B > 1, the search can overlap work on two chunks. The max term prices the overlap. The serial and split schedules were both eligible.'),
        ('Special function units','The classifier returns the index of the largest logit. Computing softmax would preserve that index, so the timed forward path calls no exponential and has no SFU tuning parameter.'),
        ('Latency hiding','Block size, grid cap and register usage limit resident warps. At the Figure 1 setting, four resident blocks of 128 threads give at most 16 resident warps per SM. Actual stalls were not profiled.'),
        ('Shared memory traffic','With staging enabled, a block loads its activation row once for its output warps. This trades repeated global reads for shared memory and one barrier. Both choices have measured node times.'),
        ('Loop unrolling','The search compares unroll factors 1 and 4 for the inner dot product. Each variant is profiled separately at the selected width and batch size.'),
        ('Time and precision','Only checkpoints meeting both validation accuracy and macro precision floors are eligible. Among them, the search minimizes modeled latency. Test metrics are reported after selection.')])
    p.sub('Activity 4. Simulated annealing')
    p.para('The state specifies a checkpoint, placement of each layer, launch settings and whether to split the batch. I used three seeds and 1,100 proposals per seed with geometric cooling and a 15% chance of a global proposal. The best visited state matched exhaustive scoring to reported precision in all 171 cases. No selected schedule used the split. Enumeration is practical for this two-layer graph. The agreement checks the optimizer; it does not establish an advantage over enumeration.')
    p.page('Activity 5. Comparison on the same Jetson')
    p.para('All four paths used the same checkpoint and images in each case. I timed the interval from host pixels to host labels, shuffled execution order within each round and took the median of three round-level p95 values (128 requests per round, after 12 warm-ups). Times below are microseconds per batch. Error = 100 x (measured selected time / modeled time - 1).')
    p.table([52,81,127,178,213,275,344,411,475,523],['B','Floor %','Model','Map','CPU','P2 GEMM','P2 warp','Pred.','Sel.','Err. %'],
        [(r['batch'],f"{100*float(r['floor']):g}",r['model'],r['map'],*(f"{float(r[k]):.1f}" for k in ('cpu_us','gemm_us','warp_us','cost_us','selected_us')),f'{error(r):+.1f}') for r in nominal])
    groups={}
    for row in nominal:
        active=(row['threads'],row['grid'],row['unroll'],row['stage'],row['cache'],row['pad'],row['regs']) if row['map']!='CC' else ('-',)*7
        groups.setdefault((row['batch'],row['map'],*active),[]).append(f"{float(row['floor'])*100:g}")
    p.table([52,76,165,203,252,303,350,408,470,528],['B','Floors (%)','Map','Threads','Cap','Unroll','Stage','Cache*','Pad, B','Regs'],
        [(b,', '.join(fs),m,*a) for (b,m,*a),fs in groups.items()])
    p.para('* Cache 0 requests L1 and 1 requests shared memory. Stage 1 loads an input row cooperatively. Cap is the grid-x limit and regs is the compiler cap. CPU-only schedules launch no CUDA kernels.')
    p.sub('Where the model missed')
    gpu=[error(r) for r in nominal if r['map']!='CC'];worst=max(data,key=error)
    misses=sum(float(r['selected_us'])>min(float(r[k+'_us']) for k in ('cpu','gemm','warp')) for r in data)
    p.para(f'For the six nominal schedules using the GPU, measured p95 was {abs(max(gpu)):.1f}% to {abs(min(gpu)):.1f}% below the prediction. Isolated primitive times each include a completion fence; an end-to-end schedule can queue successive operations. Fences are one plausible source of overprediction. The predictor also sums medians, while the measured target is p95. Across all 171 cases median error was {statistics.median(map(error,data)):+.1f}%.')
    p.para(f"The largest positive error was {error(worst):+.1f}% (B={worst['batch']}, {100*float(worst['floor']):g}% floor, {worst['scenario']}): {float(worst['cost_us']):.1f} us predicted and {float(worst['selected_us']):.1f} us measured. The selected schedule was slower than the fastest measured CPU, P2 GEMM or P2 warp baseline in {misses} of 171 comparisons. Some cases timed the same CPU mapping twice, so small differences include run-to-run variation.")
    p.para('At B=1, the long model took 46.3 and 47.2 us on the selected CPU path at the two higher floors. The P2 warp baseline took 40.3 and 38.2 us. That exact single-image kernel was a comparison arm outside the SA candidate set. Optimizing the available states could not select it.')
    p.sub('The B=8 GEMM outlier')
    repeated=rnd(8,.875,'gemm'); control=rnd(8,.87,'gemm')
    p.para(f"The 87.5% cell uses the same long checkpoint as the 87% cell. Its three round p95 values were {', '.join(f'{v:.1f}' for v in repeated)} us, compared with {', '.join(f'{v:.1f}' for v in control)} us at 87%. I retained the {statistics.median(repeated):,.1f} us median. Three rounds do not establish why both later measurements were high.")
    if (board/'gemm_repeat.csv').exists():
        fresh=read(board/'gemm_repeat.csv');v=[float(r['p95_us']) for r in fresh if r['arm']=='gemm']
        if len(v)==7:p.para(f'A separate seven-round repeat gave P2 GEMM a median p95 of {statistics.median(v):.1f} us (range {min(v):.1f} to {max(v):.1f}). The table retains the original run.')
    p.page('Activity 6. Fixed matrix sizes')
    p.para('I held the checkpoint width and launch settings fixed before comparing placements. The first multiplication is (B x 784)(784 x H); the second is (B x H)(H x 10). Each entry below is a serial cost calculated from the Jetson primitive profiles, in microseconds per batch. The table isolates matrix size from the choice of checkpoint and settings made by SA.')
    p.table([52,102,160,232,305,379,468],['B','H','CC','GC','CG','GG','Lowest cost'],fixed)
    p.para('C and G denote CPU and GPU for layers 1 and 2, respectively. I used 128 threads, a grid-x cap of 8, unroll 1, L1 preference, no shared staging, a 1,024-byte reservation and a register cap of 64. CC adds the two CPU times. GC includes pixel upload and hidden download. CG includes hidden upload and logit download. GG transfers only the pixels and logits.')
    p.para('At B=1, CC has the lowest cost at every width. At B=8, GC wins all three widths: the larger first multiplication can cover the input transfer, while the short ten-output layer still favors the CPU. At B=24 the crossover to GG occurs between H=64 and 128. The H=128 margin is only 1.7 us, so a new board timing would be needed to resolve that close prediction.')
    p.sub('Square matrix benchmark from Project 2')
    mat=read(hist/'matrix_search.csv')
    p.table([52,115,232,323,432],['N','Selected kernel','Held out (ms)','P2 GEMM (ms)','Naive (ms)'],
        [(r['n'],r['variant'],*(f"{float(r[k]):.3f}" for k in ('held_ms','p2_ms','naive_ms'))) for r in mat])
    p.para('Selection used the first three launches per configuration; the last two supplied the held-out times. Register blocking won at five sizes. At N=128 the double-buffered variant won on this record, though two held-out measurements provide little evidence about repeatability. These are kernel times for square matrices, separate from end-to-end rectangular FNN latency.')
    p.para('The earlier Project 2 single-image archive also provides a GPU-only reference. Across five archived rounds, the warp kernel had a median p95 of 46.0 us for h64 and 52.1 us for the long checkpoint. The comparisons in Activity 5 use newly timed baselines on the same board.')
    p.page('Activity 7. Accuracy requirements')
    p.para('Both validation accuracy and macro precision had to clear the floor. For comparability the table fixes B=8. Reusing the long checkpoint at the two higher floors gives the same predictions; timing differences between those two rows reflect separate measurements.')
    p.table([52,113,168,244,327,404,488],['Floor %','Model','Val. acc. %','Val. prec. %','Test acc. %','Test prec. %','p95 (us)'],
        [(f'{100*f:g}',r['model'],*(f"{100*float(r[k]):.2f}" for k in ('val_acc','val_precision','test_acc','test_precision')),f"{float(r['selected_us']):.1f}") for f in (.85,.87,.875) for r in [nom[8,f]]])
    p.para('Moving from 85% to 87% raised test accuracy by 1.45 percentage points. The long model cleared 87.5% on validation but reached 87.13% accuracy and 87.08% macro precision on the 10,000 test images.')
    p.sub('Activity 8. Architecture sensitivity from -25% to +25%')
    p.para('For each batch and floor I perturbed the nominal settings and reselected the checkpoint, placement and split. Each ratio below is the median perturbed/nominal selected p95 over nine matched cases. Change counts refer to checkpoint, placement or split. All four arms were retimed in each condition.')
    rs=[]
    for field in ('threads','grid','regs','pad','bytes','sync','joint','L2','batch'):
        row=[field]
        for sign in ('-','+'):
            group=[r for r in data if r['scenario']==field+sign];rat=[];ch=0
            for r in group:
                orig=nom[int(r['base_batch']),float(r['floor'])]
                rat.append(float(r['selected_us'])/float(orig['selected_us']))
                ch+=any(r[k]!=orig[k] for k in ('model','map','pipeline'))
            row.extend([f'{statistics.median(rat):.3f}',f'{ch}/9'])
        rs.append(row)
    p.table([52,155,255,358,464],['Control','-25% ratio','Changes','+25% ratio','Changes'],rs)
    p.para('Threads and grid limits were rounded to legal values. Regs and pad change the register cap and shared-memory reservation. Bytes and sync perturb modeled copy costs; batch changes actual payload. L2 varies the cache-pressure footprint around the reported capacity. The +25% L2 condition had the largest median latency increase (10.4%).')
    p.sub('Conclusion')
    p.para('For eight images at the 87% validation floor, moving the first layer to the GPU and keeping the ten-output layer on the CPU cut p95 from 464.4 to 68.1 us. At 24 images, putting both layers on the GPU cut it from 1,113.9 to 120.9 us. For a single image with the long model I would use the measured P2 warp kernel. The fixed-size comparison explains why one placement is unlikely to suit all three workloads.')
    p.para('[1] Eles, Peng, Kuchcinski and Doboli. Design Automation for Embedded Systems 2, 5-32 (1997). DOI 10.1023/A:1008857008151. [2] NVIDIA, CUDA for Tegra, Memory Architecture (CUDA 12.8).')
    p.write(path)
def archive(path,report,board=None):
    files=['Makefile','runner.cu','experiment.py','report.py','replay.py','repeat_cell.py','README.txt','data/LICENSE']
    files+=['data/'+n+'.bin' for n in ('valid','test')]
    for sub,pattern in [('p2','*.cuh'),('models','*.ckpt'),('results','*.csv')]:
        files.extend(str(f.relative_to(ROOT)) for f in sorted((ROOT/sub).glob(pattern)))
    with ZipFile(path,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name in files:z.write(ROOT/name,'Project3/'+name)
        z.write(report,'Project3/Project3.pdf')
        if board:
            for f in sorted(board.iterdir()):
                if f.suffix in ('.csv','.txt'):z.write(f,'Project3/board_results/'+f.name)
    with ZipFile(path) as z:
        if z.testzip():raise IOError('archive CRC check failed')


if __name__=='__main__':
    board=ROOT/'board_results'
    write(ROOT/'Project3.pdf',board if (board/'board.csv').is_file() else None)
