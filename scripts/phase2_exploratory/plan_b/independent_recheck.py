"""Read-only cross-check of selected results. Run with python -B independent_recheck.py.
Uses only numpy and the event records, no analysis/review module imports.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT/'data/phase2/production'
EXP = ROOT/'outputs/phase2_exploratory/plan_b'
BOTH, PAIRS, GATE = 'G100_gate_pairs','S4','G100_gate'
ARMS = ('S0', GATE, PAIRS, BOTH)
D = json.loads((EXP/'plan_b_numbers.json').read_text(encoding='utf8'))
MAN = ROOT/'outputs/phase2/phase2_provenance_SHA256SUMS.txt'
assert sha256(MAN.read_bytes()).hexdigest().startswith('181e8a696c864d19')
hashes = {s[66:]:s[:64] for s in MAN.read_text().splitlines() if len(s)>66 and s[0]!='#'}
C = np.r_[2,5,10,30,100,np.inf,np.geomspace(.02,100,120).round(4)]
H = np.arange(5,9)
GRIDS = {'24': np.arange(6), '480': np.arange(6,126)}
CONTROLS = ARMS + ('S0_gate','S3b','S3b_gate','P50_gate','S5_center')

def frozen(f):
    assert sha256(f.read_bytes()).hexdigest()==hashes[f.relative_to(ROOT).as_posix()], f
    return f

def loadtruth(sample, w):
    name = f'{sample}/g{w:03}/truth.npz'
    with np.load(frozen(RAW/name)) as old, np.load(EXP/'production'/name) as new:
        for k in ['keys','n_layers','n_layers_unused','abs_d0','delay_first_hit_ns']:
            np.testing.assert_allclose(old[k],new[k],rtol=1e-9,atol=1e-9)
        m = old['n_layers']>=5
        return tuple(old[k][m] for k in ['keys','abs_d0','delay_first_hit_ns','n_layers'])

def candidates(c,w,sample='test',overlay='single'):
    if overlay!='single':
        path = EXP/f'overlay_closure/g{w:03}/{overlay}/{c}.npz'
    else:
        name=f'{sample}/g{w:03}/{c}.npz'
        path=EXP/'production'/name if c==BOTH else frozen(RAW/name)
    with np.load(path) as r:
        h,q,fit,p,m=[r['full-LRT/'+k] for k in ('nh','chi2ndf','fit','pur','maj')]
        meta=json.loads(str(r['meta']))
    keep=np.isfinite(fit[:,0])
    assert np.all((m>=0)|(p<.5))
    return h[keep],q[keep].astype(float),np.abs(fit[keep,1]),p[keep],m[keep],meta

def sample(n):
    return np.random.default_rng([20261218,0xB007]).integers(n,size=(1000,n))

def interval(x):
    return np.nanpercentile(x,[2.5,97.5]).round(3).tolist()

def selected_counts(tr,row,local=False,purity=.5):
    """Each candidate votes in a 2-D hit-count / chi-square histogram.
    For each true key apply an OR over all its qualifying candidate tracks."""
    keys,td,_,_=tr
    h,q,d,p,m,_=row
    if local:
        keys=keys[(td>=30)&(td<300)]
    good=p>=purity
    inbin=((d>30)&(d<300)) if local else (d>3)
    sig=good & np.isin(m,keys)
    if local:
        sig &= inbin
    out=np.zeros((len(H),len(C),3),dtype=int)
    for pid in np.unique(m[sig]):
        ids=sig & (m==pid)
        out[:,:,0] += np.any((h[ids,None,None]>=H[:,None]) & (q[ids,None,None]<C),axis=0)
    for g,js in GRIDS.items():
        for field,mask in ((1,inbin & ~good),(2,inbin)):
            bins=np.searchsorted(C[js],q[mask],side='right')
            code=(h[mask].clip(5,8).astype(int)-5)*(len(js)+1)+bins
            assert (h[mask]>=5).all()
            hist=np.bincount(code,minlength=4*(len(js)+1)).reshape(4,-1)[:,:-1]
            out[:,js,field]=hist[::-1].cumsum(0)[::-1].cumsum(1)
    return out

def optimum(values):
    f,b,n=values.T
    valid=(n>0)&(20*b<=n)
    assert np.any(valid)
    return np.argmax(np.where(valid,f,-1))

def folded(A,first):
    out=np.zeros((len(first),3),int)
    for train in (first,~first):
        j=optimum(A[train].sum(0))
        out[~train]=A[~train,j]
    return out

def show(v,den):
    f,b,n=v.sum(0)
    return f'{f}/{den.sum()}={100*f/den.sum():.2f}% fake {b}/{n}={100*b/n:.2f}%'

def main():
    T=[loadtruth('test',w) for w in range(400,500)]
    N=np.array([len(t[0]) for t in T])
    L=np.array([((t[1]>=30)&(t[1]<300)).sum() for t in T])
    B=sample(100)
    splits={'parity':np.arange(100)%2==0,'contiguous':np.arange(100)<50}
    z,ov={},{}
    data=D['tracks']
    checked=0
    for c in CONTROLS:
        rows=[candidates(c,w) for w in range(400,500)]
        for local,threshold in ((False,.5),(False,.75),(True,.5)):
            den=L if local else N
            mat=np.stack([selected_counts(t,r,local,threshold) for t,r in zip(T,rows)])
            if c in ARMS+('S0_gate',) and threshold==.5:
                ov[c,local]=mat[:30,:,:6].reshape(30,24,3)
            ref=data['local'][c] if local else data['global'][c][f'{threshold:.2f}']
            domain='local' if local else 'global'
            for grid,jj in GRIDS.items():
                A=mat[:,:,jj,:].reshape(100,int(grid),3)
                k=optimum(A.sum(0))
                at=A[:,k]
                r=ref[grid]
                assert [*at.sum(0),den.sum()]==[r[y] for y in ('found','fake','candidates','den')], (c,domain,grid)
                assert [H[k//len(jj)],C[jj[k%len(jj)]]]==[r['point'][0],float(r['point'][1])]
                checked+=1
                z[c,local,threshold,grid]=at[:,0]
                if threshold!=.5 or c not in ARMS+('S5_center',): continue
                print(domain,grid,c,tuple(r['point']),show(at,den),flush=True)
                for s,mask in splits.items():
                    fold=folded(A,mask)
                    z[c,local,threshold,grid,s]=fold[:,0]
                    if local:
                        print(' ',s,show(fold,den),'fake by fold (%)',
                              [round(float(100*fold[m,1].sum()/fold[m,2].sum()),2) for m in (mask,~mask)])
                    else:
                        rec=r['heldout'][s]['pooled']
                        assert fold.sum(0).tolist()==[rec[y] for y in ('found','fake','candidates')]
            if threshold==.5:
                assert mat[:,2,0,0].sum()==ref['WP2']['found']
        if c in ARMS:
            # Do the two strategies match the same true tracks?
            matched=[]
            for t,row in zip(T,rows):
                keys,td,_,layers=t
                h,q,d,p,m,_=row
                a,b=data['local'][c]['24']['point']
                ok=(p>=.5)&(h>=a)&(q<b)&(d>30)&(d<300)
                matched.extend(np.isin(keys,m[ok]))
            z[c,'ids']=np.array(matched)
    print('Frontier selections checked (cut, found, denominator, fake, candidates):',checked)
    td=np.concatenate([t[1] for t in T])
    nl=np.concatenate([t[3] for t in T])
    for lo,hi in [(30,100),(100,300)]:
        sel=(td>=lo)&(td<hi)
        print('d0',lo,hi,'N',sel.sum(),'at least 8 truth layers',sum(sel&(nl>=8)),
              'local 24 (no, gate, pair, both):',[int(z[c,'ids'][sel].sum()) for c in ARMS])
    print('local 24 pairs vs both XOR',np.count_nonzero(z[PAIRS,'ids']!=z[BOTH,'ids']))
    for grid in GRIDS:
        for thr in (.5,.75):
            a,b,p=[z[c,False,thr,grid].sum() for c in ('S0','S0_gate','S3b')]
            print('hybrid ratio',grid,thr,round((b-a)/(p-a),6))
        for loc,den in ((False,N),(True,L)):
            for c in (PAIRS,BOTH):
                for sp in ((),('parity',),('contiguous',)):
                    take=lambda x:z[(x,loc,.5,grid)+sp]
                    net=take(c)-take(GATE)
                    print('local' if loc else 'global',grid,c,'- gate',sp or 'fixed',
                          round(100*net.sum()/den.sum(),3),'pp',interval(100*net[B].sum(1)/den[B].sum(1)) if not sp else '')
    return T[:30],ov

def slow():
    records=[]
    for w in range(100):
        keys,_,near,_=loadtruth('slow',w)
        base=ROOT/f'data/phase2/slow_llp_hp_pu0_n100/compact/block_{w//50}/hits'
        cols={}
        for field in ['off','pid','t','tx','ty','tz']:
            cols[field]=np.load(frozen(base/(field+'.npy')),mmap_mode='r')
        a,b=cols['off'][w%50:w%50+2]
        pid,t,x,y,z=[cols[k][a:b] for k in ('pid','t','tx','ty','tz')]
        rad=np.linalg.norm(np.stack((x,y,z)).astype(float),axis=0)
        early=[]
        for key,v in zip(keys,near):
            ix=np.where((pid==key)&(t<25))[0]
            times=t[ix].astype(float)
            dt=times-rad[ix]/299.792458
            assert abs(dt[rad[ix].argmin()]-v)<1.e-6
            early.append(dt[times.argmin()])
        hits=[]
        for c in ARMS:
            h,q,d,p,m,_=candidates(c,w,'slow')
            hits.append(np.isin(keys,m[(h>=7)&(q<2)&(p>=.5)]))
        records.append(np.column_stack((np.full(len(keys),w),near,early,*hits)))
    A=np.vstack(records)
    edges=[.25,.5,1,2]
    changed=np.sum(np.digitize(A[:,1],edges)!=np.digitize(A[:,2],edges))
    print('Slow N, changed order bins',len(A),changed)
    assert changed==11 and len(A)==873
    B=sample(100)
    for i,order in enumerate(['nearest','earliest'],1):
        for lo,hi in ((1,2),(1,np.inf),(2,np.inf)):
            v=A[(A[:,i]>=lo)&(A[:,i]<hi)]
            wins=v[:,0].astype(int)
            n=np.bincount(wins,minlength=100)
            found=v[:,3:].sum(0).astype(int)
            net=np.bincount(wins,weights=v[:,5]-v[:,3],minlength=100)
            with np.errstate(divide='ignore',invalid='ignore'):
                ci=interval(100*net[B].sum(1)/n[B].sum(1))
            print('WP2',order,lo,hi,'N',len(v),'windows',sum(n>0),'no, gate, pairs, both',
                  found.tolist(),'pair - none pp',round(100*net.sum()/len(v),3),ci)
            if hi==2:
                print('  largest two windows, net gains',np.sort(net)[-2:].tolist())
            assert [len(v),sum(n>0),*found]=={
                ('nearest',1,2):[83,19,13,13,35,33],('earliest',1,2):[88,17,12,12,37,32],
                ('nearest',1,np.inf):[110,20,17,13,46,33],('earliest',1,np.inf):[108,18,16,12,45,32],
                ('nearest',2,np.inf):[27,6,4,0,11,0],('earliest',2,np.inf):[20,4,4,0,8,0]
            }[order,lo,hi]

def crosscheck(T,ov):
    for c in ARMS+('S0_gate',):
        for local in (False,True):
            if local and c not in ARMS: continue
            dom='local' if local else 'global'
            den=np.array([sum((t[1]>=30)&(t[1]<300)) if local else len(t[0]) for t in T])
            first={}
            for mode in ('single','multi','own'):
                if mode=='single':
                    A=ov[c,local]
                else:
                    A=np.stack([selected_counts(t,candidates(c,g,overlay=mode),local)[:,:6]
                                for g,t in enumerate(T,400)]).reshape(30,24,3)
                if not (A.sum(0)[:,1]*20<=A.sum(0)[:,2]).any(): continue
                j=optimum(A.sum(0))
                ref=D['overlay']['measurements'][mode]['tracks'][c][dom]
                assert A[:,j].sum(0).tolist()==[ref[y] for y in ('found','fake','candidates')]
                first[mode]=A[:,j,0]
            if 'multi' in first and 'single' in first:
                net=first['multi']-first['single']
                ix=sample(6)
                ci=interval(100*net.reshape(6,5).sum(1)[ix].sum(1)/den.reshape(6,5).sum(1)[ix].sum(1))
                print('Overlay',dom,c,'single, multi, own', {k:int(v.sum()) for k,v in first.items()},
                      'of',den.sum(),'shift pp',round(100*net.sum()/den.sum(),3),'block of five',ci)

def seed_windows():
    manifest=ROOT/'outputs/phase1/SHA256SUMS_events_600.txt'
    lookup={s.split()[1]:s.split()[0] for s in manifest.read_text().splitlines() if s.startswith(tuple('0123456789abcdef'))}
    rows=[]
    for g in range(500):
        name=f'sig_{g:03}.npz'
        path=ROOT/'data/phase1/events'/name
        assert sha256(path.read_bytes()).hexdigest()==lookup[name]
        with np.load(path) as z:
            d,pt,zz,prow,wb,wa=[z[k] for k in ('d_abs_d0','d_pt','d_z0','seed_prow','seed_maskB','seed_maskA')]
            select=((d>=30)&(d<=300)&(pt>1)&(abs(zz)<=500))[prow]
            # Full LRT uses bit 4*i+1 for the i-th scenario in each layout.
            take=lambda words,i:int(np.count_nonzero(words[select,0] & (1<<(4*i+1))))
            r=[int(z['n_hits']),int(z['n_oot']),int(select.sum()),take(wa,0),take(wa,4),take(wb,0),0]
            if g%5==0:
                with np.load(ROOT/'data/phase1/controls'/name) as ctl:
                    assert np.array_equal(z['seed_hits'],ctl['seed_hits'])
                    assert take(ctl['seed_maskCB'],0)==r[5]
                    r[6]=take(ctl['seed_maskCB'],7)
            rows.append(r)
    rows=np.array(rows)
    for label,windows in [('all',rows),('control',rows[::5]),('test',rows[400:])]:
        s=windows.sum(0)
        print('Seeds',label,len(windows),'mean hits',s[0]/len(windows),'donor %',round(100*s[1]/s[0],4),
              'N',s[2],'no, hybrid, 30ps truth',s[3:6].tolist(),'eff %',(100*s[3:6]/s[2]).round(3).tolist())
        if label=='control':
            print('No timing truth reference',s[6],s[2],round(100*s[6]/s[2],4))

def logs():
    read=lambda p:json.loads(p.read_text(encoding='utf8'))
    rows=[read(EXP/f'seed_geometry/g{g:03}.json') for g in range(0,500,5)]
    add=lambda k:np.sum([r[k] for r in rows],axis=0)
    for k in ('transverse_only','lrt'):
        print('Seed acceptance',k,(add(k)/add('prompt')).round(4))
    for th in (1,16):
        cpu={}
        for c in (GATE,PAIRS,BOTH):
            rows=[]
            for g in range(400,410):
                if c==PAIRS:
                    v=read(EXP.parent/f'b2_cpu_seconds/t{th}/g{g}_S4.json')
                    assert v['same_as_production']
                else:
                    v=read(EXP/f'cpu_timing/t{th}/g{g}_{c}_run1.json')
                    assert v['sys_share']<=.1 and v['same_as_reference']
                assert (v['g'],v['threads'],v['control'])==(g,th,c)
                rows.append(v)
            cpu[c]=np.array([r['total']['sys']+r['total']['user'] for r in rows])
            print('CPU',th,c,cpu[c].mean().round(4),'dates',sorted(set(r['end'][:10] for r in rows)))
        B=sample(10)
        for c in (PAIRS,BOTH):
            print('gate /',c,th,round(cpu[GATE].sum()/cpu[c].sum(),4),
                  interval(cpu[GATE][B].sum(1)/cpu[c][B].sum(1)))

if __name__=='__main__':
    seed_windows()
    logs()
    slow()
    crosscheck(*main())
    print('Selected checks passed.')
