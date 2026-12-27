"""Post-hoc audit. Read production NPZs, no fitting or seeding. Output to stdout.

d3/d30/d100 fields: true particles in the bin, found, found with reco |d0|>3,
found with reco |d0| in the same bin, selected reco in bin, fakes in bin,
selected reco in bin with reco pt>1, fakes in bin with reco pt>1.
late/vlate: true particles, found, found with reco |d0|>3. Ratios are fractions.
Resampling is paired over the same 100 windows, following the manuscript.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PATHS = ROOT / 'outputs/phase2/phase2_provenance_SHA256SUMS.txt'
assert sha256(PATHS.read_bytes()).hexdigest().startswith('181e8a696c864d19')
SHA = {s[66:].strip(): s[:64] for s in PATHS.read_text().splitlines() if not s.startswith('#') and len(s)>66}
def check(path):
    assert SHA[path.relative_to(ROOT).as_posix()] == sha256(path.read_bytes()).hexdigest(), path
    return path

MET = ROOT/'outputs/phase2/phase2_metrics.json'
assert sha256(MET.read_bytes()).hexdigest().startswith('1c727ef5db1f6fd6')
MET = json.loads(MET.read_text(encoding='utf8'))['results']
PRE = json.loads(check(ROOT/'configs/prereg_phase2_v1.json').read_text(encoding='utf8'))
for path in PRE['frozen_code_sha256']:
    check(ROOT/path)
FIX = np.array([2,5,10,30,100,np.inf])
FINE = np.round(np.geomspace(.02,100,120),4)
CUTS = np.union1d(FIX,FINE)
H = (5,6,7,8)
GRIDS = {name: np.where(np.tile(np.isin(CUTS,q),4))[0] for name,q in [('24',FIX),('480',FINE)]}
PICKS = [(h,float(c)) for h in H for c in CUTS]
WP = PICKS.index((7,2.))
rng = np.random.default_rng([20261218,0xB007])
BT = np.array([np.bincount(r,minlength=100) for r in rng.integers(0,100,(1000,100))],float)
def ci(x):
    return np.round(np.nanpercentile(x,[2.5,97.5]),5).tolist()

def best(found, fake, n):
    # Highest pooled signal count, first grid point in a tie.
    return np.where((n>0) & (20*fake<=n), found, -1).argmax(axis=-1)

def window(path):
    with np.load(check(path)) as z:
        return [z['full-LRT/'+k] for k in ('nh','chi2ndf','fit','pur','maj')]

def counts(tr,r,thr,local=False):
    nh,chi,fit,pur,maj = r
    ok = np.isfinite(fit[:,0])
    d = np.abs(fit[:,1])
    good = (pur>=thr) & (maj>=0)
    keys = tr['keys']
    if local:
        keys = keys[(tr['abs_d0']>=30)&(tr['abs_d0']<300)]
        ok &= (d>30)&(d<300)
    match = ok & good & np.isin(maj,keys)
    out = []
    for h in H:
        sel = ok & (nh>=h)
        m = match & sel
        mins = np.full(len(keys),np.inf)
        np.minimum.at(mins,np.searchsorted(keys,maj[m]),chi[m])
        def below(x):
            return np.searchsorted(np.sort(x),CUTS,side='left')
        dd = sel & (d>3)
        out.append(np.stack([below(mins),below(chi[dd & ~good]),below(chi[dd])],axis=0))
    return np.concatenate(out,axis=1)

def diagnostics(tr,r,pt):
    nh,chi,fit,pur,maj = r
    d = np.abs(fit[:,1])
    good = (pur>=.50) & (maj>=0)
    sel = np.isfinite(fit[:,0]) & (nh>=pt[0]) & (chi<pt[1])
    keys = tr['keys']
    found = np.isin(keys,maj[sel & good])
    displaced = np.isin(keys,maj[sel & good & (d>3)])
    out = dict(found=int(found.sum()))
    for key,lo,hi in [('d3',3,np.inf),('d30',30,300),('d100',100,300)]:
        fid = (tr['abs_d0']>=lo) & (tr['abs_d0']<hi)
        reco = sel & (d>lo) & (d<hi)
        both = np.isin(keys,maj[reco & good])
        out[key] = np.array([fid.sum(),np.sum(fid & found),np.sum(fid & displaced),np.sum(fid & both),
                             reco.sum(),(reco & ~good).sum(),(reco & (fit[:,0]>1)).sum(),(reco & (fit[:,0]>1) & ~good).sum()])
    for key,lo,hi in [('late',1,2),('vlate',2,np.inf)]:
        fid = (tr['delay_first_hit_ns']>=lo) & (tr['delay_first_hit_ns']<hi)
        out[key] = np.array([fid.sum(),(fid & found).sum(),(fid & displaced).sum()])
    return out

def main(s,controls):
    print('\nSET',s)
    base = ROOT/'data/phase2/production'/s
    wins = [base/x for x in MET[s]['windows']]
    tr = []
    for w in wins:
        with np.load(check(w/'truth.npz')) as t:
            tr.append({k:t[k][t['n_layers']>=5] for k in ('keys','abs_d0','delay_first_hit_ns','n_layers')})
    den = np.array([len(t['keys']) for t in tr])
    print('n',den.sum(),'windows',len(den),'nonempty',(den>0).sum())
    vals,diag,regional = {},{},{}
    for a in controls:
        print('\n',a,flush=True)
        rows = [window(w/(a+'.npz')) for w in wins]
        if s=='test':
            zones = np.concatenate([t['abs_d0'] for t in tr])
            local_n = np.sum((zones>=30)&(zones<300))
            # Joint cut on fitted and true |d0| for efficiency. All candidates
            # in this fitted range enter the local fake constraint.
            bins = np.stack([counts(t,r,.50,local=True) for t,r in zip(tr,rows)])
            local_den = np.array([np.sum((t['abs_d0']>=30)&(t['abs_d0']<300)) for t in tr])
            loc = bins.sum(axis=0)
            for grid,ids in GRIDS.items():
                f,b,n=loc[:,ids]
                if not np.any((n>0)&(20*b<=n)):
                    print('local 30-300',grid,'no feasible point')
                    continue
                j=best(f,b,n)
                regional[a,grid]=bins[:,0,ids[j]]
                print('local 30-300',grid,PICKS[ids[j]],'found',f[j],'of',local_n,'eff',round(f[j]/local_n,5),
                      'fake',b[j],'of',n[j],round(b[j]/n[j],5))
        for thr in (.50,.75):
            arr = np.stack([counts(t,r,thr) for t,r in zip(tr,rows)]).astype(float)
            for grid,ids in GRIDS.items():
                f,b,n = arr[:,:,ids].transpose(1,0,2)
                j = best(f.sum(axis=0),b.sum(axis=0),n.sum(axis=0))
                point = PICKS[ids[j]]
                v = f[:,j].sum()/den.sum()
                dfake = b[:,j].sum()/n[:,j].sum()
                if grid=='24':
                    stored = MET[s]['controls'][a]['full-LRT']['frontier']
                    eligible = [x['pur%d'%int(100*thr)]['full'] for x in stored if x['pur%d'%int(100*thr)]['full']['displaced_fake'][0]<=.05]
                    assert max(x['found'] for x in eligible) == f[:,j].sum()
                if thr==.5:
                    # Match the manuscript's even/odd diagnostic, then repeat
                    # using two contiguous blocks to limit shared donor events.
                    for how,h1 in [('parity',np.arange(100)%2==0),('block',np.arange(100)<50)]:
                        folds=[]
                        for mask in (h1,~h1):
                            k=best(f[mask].sum(0),b[mask].sum(0),n[mask].sum(0))
                            assert n[mask,k].sum()>0 and b[mask,k].sum()*20<=n[mask,k].sum()
                            folds.append([f[~mask,k].sum(),den[~mask].sum(),b[~mask,k].sum(),n[~mask,k].sum()])
                        A,B,C,D=np.sum(folds,axis=0)
                        print('held-out',how,grid,'eff',round(A/B,5),'fake',round(C/D,5),
                              'fold fakes',[round(float(v[2]/v[3]),5) for v in folds])
                # Re-select in each resample for a stability diagnostic, not coverage-correct intervals.
                fb,bb,nb = (BT@x for x in (f,b,n))
                js = best(fb,bb,nb)
                assert np.all(nb[np.arange(len(BT)),js]>0)
                assert np.all(bb[np.arange(len(BT)),js]*20<=nb[np.arange(len(BT)),js])
                boot_n = fb[np.arange(len(BT)),js]
                vals[thr,grid,a] = (f[:,j],boot_n)
                print(thr,grid,point,'found',int(f[:,j].sum()),'eff',round(v,5),'fake',round(dfake,5),
                      ci(bb[:,j]/nb[:,j]),'Pr_boot(fake>5%)',round((bb[:,j]*20>nb[:,j]).mean(),3),
                      'reselect',ci(boot_n/(BT@den)),'modal points',[(PICKS[ids[q]],k) for q,k in Counter(js).most_common(2)])
                if thr==.50:
                    diag[grid,a] = [diagnostics(t,r,point) for t,r in zip(tr,rows)]
            wp = arr[:,0,WP]
            vals[thr,'WP2',a] = (wp,BT@wp)
        diag['WP2',a] = [diagnostics(t,r,PICKS[WP]) for t,r in zip(tr,rows)]
        for grid in ['24','480','WP2']:
            print(grid, ' '.join(k+str(np.sum([x[k] for x in diag[grid,a]],axis=0).tolist()) for k in
                                    (['d3','d30','d100'] if s=='test' else ['late','vlate'])))
        del rows
    if s=='test':
        for grid in GRIDS:
            for a,b in [('S4','G100_gate'),('S4','S0'),('S3b','S0_gate'),('S0_gate','S0')]:
                net=regional[a,grid]-regional[b,grid]
                print('local paired',grid,a,'minus',b,net.sum(),local_den.sum(),'fixed',ci((BT@net)/(BT@local_den)))
        for a in ['S0','S0_gate','S3b','S4','S3b_t5x','S3b_t5x_flag','S5','S5_jit50','S5_jit50_recal','S5_tail500','S5_tail500_flag']:
            run=MET[s]['controls'][a]
            wp=run['full-LRT']['points']['WP2']['pur50']['full']
            vals_r=[x['pur50']['residual'] for x in run['residual-LRT']['frontier']]
            opt=max((x for x in vals_r if x['displaced_fake'][0]<=.05), key=lambda x:x['found'])
            print('WP2 full and best residual',a,wp['found'],wp['den'],opt['found'],opt['den'])
    for thr in (.5,.75):
        for grid in ('24','480','WP2'):
            def diff(a,b):
                x,y = vals[thr,grid,a]
                u,v = vals[thr,grid,b]
                print(s,thr,grid,a,'minus',b,round((x-u).sum()/den.sum(),5),'fixed',ci((BT@(x-u))/(BT@den)),'reselected',ci((y-v)/(BT@den)))
            diff('S4','G100_gate')
            diff('S4','S0')
            if s=='test':
                diff('S3b','S0_gate')
                diff('S3b_gate','S0_gate')
                diff('S3b_gate','P50_gate')
                z,g,p = [vals[thr,grid,k] for k in ('S0','S0_gate','S3b')]
                u,v = g[0]-z[0],p[0]-z[0]
                print('gate share',thr,grid,round(u.sum()/v.sum(),5),'fixed',ci((BT@u)/(BT@v)),
                      'reselected',ci((g[1]-z[1])/(p[1]-z[1])))
    for grid in ('24','480','WP2'):
        for key in (['d30','d100'] if s=='test' else ['late','vlate']):
            for a,b in ([('S0_gate','S0'),('S3b','S0_gate'),('S4','G100_gate'),('S4','S0')] if s=='test' else [('S4','S0'),('S4','G100_gate')]):
                aa,bb = (np.stack([x[key] for x in diag[grid,k]]) for k in [a,b])
                n = aa[:,0]
                u = aa[:,1]-bb[:,1]
                with np.errstate(divide='ignore',invalid='ignore'):
                    print(grid,key,a,'minus',b,u.sum(),n.sum(),ci((BT@u)/(BT@n)), 'net+/- windows', (u>0).sum(),(u<0).sum(),
                          'largest 3',sorted(u.tolist(),reverse=True)[:3])
if __name__=='__main__':
    main('test',['S0','S0_gate','S3b','P50_gate','S3b_gate','G100_gate','S4','S5_center','S0_true_along'])
    main('slow',['S0','G100_gate','S4'])
