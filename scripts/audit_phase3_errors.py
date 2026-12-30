"""Exploratory read-only audit. Run from repo root with python scripts/audit_phase3_errors.py."""
import csv, hashlib, json
from pathlib import Path
from statistics import mean
root = Path(__file__).resolve().parents[1] / 'results'

def load(folder):
    folder = root / folder
    receipt, = folder.glob('complete-*-receipt.json')
    files = {}
    for name, meta in json.loads(receipt.read_text())['artifacts'].items():
        path = folder/name
        data = path.read_bytes()
        if len(data)!=meta['bytes'] or hashlib.sha256(data).hexdigest()!=meta['sha256']:
            raise ValueError(name)
        files[name[42:]] = path
    print(folder.name, len(files), 'receipt entries verified')
    return files

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows=list(csv.DictReader(f))
    out={}
    for r in rows:
        y,p=float(r['reference_count']),float(r['original_count'])
        e=abs(p-y)>=max(5,0.2*y)
        assert e==(r['is_large_error']=='True') and r['filename'] not in out
        out[r['filename']]=dict(r,y=y,p=p,e=e,a=abs(p-y))
    return out

def audit(k, rows, old):
    x=list(rows.values())
    n=len(x)//10
    def top(key):
        return sorted(x,key=lambda r:(-float(r[key]),r['filename']))[:n]
    z=top('zip_occ_entropy')
    if k!='AGAR':
        assert set(r['filename'] for r in z)=={r['filename'] for r in x if r['referred_10pct_zip_occ_entropy']=='True'}
    err=lambda a: sum(r['e'] for r in a)
    print(k,len(x), 'errors',err(x),'MAE',round(mean(r['a'] for r in x),3),'slots',n)
    for key in ['zip_occ_entropy','tta_std','image_exposure','diffuse_fraction','tta_cv']:
        s=top('score_'+key)
        print(key,err(s),'dense hits',err([r for r in s if r['y']>=100]),'unique vs entropy',err([r for r in s if r not in z]),'abs error share %',round(100*sum(r['a'] for r in s)/sum(r['a'] for r in x),1))
    # Equal-weight fractional ranks, midranks for ties, no label tuning.
    for r in x:
        r['rank_sum']=0
    for key in ['zip_occ_entropy','tta_std']:
        ordered=sorted(x,key=lambda r:float(r[key]))
        i=0
        while i<len(x):
            j=i+1
            while j<len(x) and float(ordered[j][key])==float(ordered[i][key]):
                j+=1
            for r in ordered[i:j]:
                r['rank_sum']+=(i+j-1)/2
            i=j
    fused=top('rank_sum')
    print('rank average',err(fused),'dense',err([r for r in fused if r['y']>=100]))
    for key in ['y','p']:
        for lo,hi in [(0,21),(21,100),(100,float('inf'))]:
            a=[r for r in x if lo<=r[key]<hi]
            b=[r for r in z if lo<=r[key]<hi]
            print(key,lo,len(a),err(a),len(b),err(b),'mean bias',round(mean(r['p']-r['y'] for r in a),2) if a else None)
    if k!='AGAR':
        # Re-rank both rules within each paired cluster resample.
        import random
        from collections import defaultdict
        groups=defaultdict(list)
        for r in x:
            groups[r['group_id']].append(r)
        g=list(groups.values())
        rng=random.Random(20261227)
        order=[[i for i in sorted(range(len(x)),key=lambda i:(-float(x[i][key]),x[i]['filename']))] for key in ['zip_occ_entropy','tta_std']]
        index={r['filename']:i for i,r in enumerate(x)}
        ids=[[index[r['filename']] for r in group] for group in g]
        def hits(idx,w,budget):
            correct=0
            for i in idx:
                if w[i]:
                    take=min(w[i],budget)
                    correct+=take*x[i]['e']
                    budget-=take
                    if not budget:
                        break
            return correct
        diff=[]
        for _ in range(2000):
            w=[0]*len(x)
            for group in rng.choices(ids,k=len(ids)):
                for i in group:
                    w[i]+=1
            size=sum(w)
            a,b=[hits(idx,w,size//10) for idx in order]
            diff.append(100*(b-a)/(size-size//10))
        diff.sort()
        print('entropy minus std accepted rate pp, point and percentile interval',round(100*(err(top('tta_std'))-err(z))/(len(x)-n),3),round(diff[49],3),round(diff[1949],3))
    if old:
        assert rows.keys()==old.keys() and all(old[j]['y']==r['y'] for j,r in rows.items())
        pairs=[(old[j],r) for j,r in rows.items()]
        print('lower, fixed, new, new undercounts',sum(i['p']>j['p'] for i,j in pairs),sum(i['e'] and not j['e'] for i,j in pairs),sum(not i['e'] and j['e'] for i,j in pairs),sum(not i['e'] and j['e'] and j['p']<j['y'] for i,j in pairs))
        print('phase2 TTA-CV missed, phase3 entropy missed',sum(r['e'] and r.get('referred_10pct_tta_cv')=='False' for r in old.values()) if k!='AGAR' else '-',err(x)-err(z))
if __name__=='__main__':
    a,b=map(load,['external-eval-v0.2.0','external-eval-v0.3.0'])
    c,d=map(load,['agar-calibration-v2','agar-calibration-v3'])
    for k in ['adbc','du','petite_yeast','rodrigues']:
        f=k+'.csv'
        audit(k,read(b[f]),read(a[f]) if f in a else None)
    audit('AGAR',read(d['calibration.csv']),read(c['calibration.csv']))


