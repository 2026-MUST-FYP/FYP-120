"""Freeze a larger grouped TACK training partition, independent of model outcomes."""
from pathlib import Path
import sys,json,re,random,hashlib
from collections import Counter,defaultdict
from datetime import datetime
import numpy as np
from PIL import Image
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.experiment_identity import atomic_json
from scripts.evaluate_external import file_sha256
OUT=ROOT/'data/tack_regrouped_20261205'

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    existing=OUT/'manifest.json'
    if existing.exists():
        saved=json.loads(existing.read_text(encoding='utf-8'))
        for x in saved['files']:
            if file_sha256(ROOT/x['path'])!=x['sha256']:raise ValueError('Frozen regrouped file changed')
        return saved
    old=json.loads((ROOT/'reports/iteration_v2/data.json').read_text(encoding='utf-8'))
    rows=[dict(r) for r in old['rows'] if not r['excluded']]
    ids={t:sorted({int(re.search(r'Camera\d+_(\d+)',r['name']).group(1)) for r in rows if r['tunnel']==t}) for t in ['TA','TB','TC']}
    lookup={t:{f:f'{t}_sequence_{i//8:03}' for i,f in enumerate(v)} for t,v in ids.items()}
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    def union(a,b):parent[find(b)]=find(a)
    bypixel={};bygroup=defaultdict(list)
    for i,r in enumerate(rows):
        r['sequence_group']=lookup[r['tunnel']][int(re.search(r'Camera\d+_(\d+)',r['name']).group(1))]
        with Image.open(ROOT/r['image']) as im:
            im=im.convert('RGB');r['pixel_sha256']=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        r['label_sha256']=file_sha256(ROOT/r['label'])
        group=r['sequence_group'];find(group)
        if r['pixel_sha256'] in bypixel:union(group,bypixel[r['pixel_sha256']])
        bypixel[r['pixel_sha256']]=group
        if i%1000==0:print('HASH',i,'/',len(rows),flush=True)
    for r in rows:r['sequence_group']=find(r['sequence_group']);bygroup[r['sequence_group']].append(r)
    for members in bygroup.values():
        if len({r['tunnel']=='TC' for r in members})!=1:raise ValueError('Pixel duplicates cross TC boundary')
    # Search metadata balance only: counts, positive counts and box counts; no predictions or metrics.
    candidates=[]
    for seed in range(20261205,20262205):
        rng=random.Random(seed);assignment={}
        for t in ['TA','TB']:
            keys=sorted(k for k,v in bygroup.items() if any(r['tunnel']==t for r in v));rng.shuffle(keys)
            nv=max(1,round(len(keys)*.2));nt=nv
            for i,k in enumerate(keys):assignment[k]='val' if i<nv else 'test' if i<nv+nt else 'train'
        score=0
        for t in ['TA','TB']:
            pool=[r for r in rows if r['tunnel']==t]
            for s,frac in [('train',.6),('val',.2),('test',.2)]:
                part=[r for r in pool if assignment[r['sequence_group']]==s]
                for func,weight in [(lambda r:1,1),(lambda r:bool(r['boxes']),1),(lambda r:len(r['boxes']),.25)]:
                    score+=weight*(sum(func(r) for r in part)/sum(func(r) for r in pool)-frac)**2
        candidates.append((score,seed,assignment))
    score,seed,assignment=min(candidates,key=lambda x:(x[0],x[1]))
    for r in rows:r['previous_split']=r['split'];r['split']='unseen_tc' if r['tunnel']=='TC' else assignment[r['sequence_group']]
    for key in ['sequence_group','original_frame','pixel_sha256']:
        mapping=defaultdict(set)
        for r in rows:mapping[r[key]].add(r['split'])
        if any(len(v)>1 for v in mapping.values()):raise ValueError(key+' crosses partitions')
    counts={};files=[]
    for s in ['train','val','test','unseen_tc']:
        group=[r for r in rows if r['split']==s]
        counts[s]=dict(images=len(group),positive=sum(bool(r['boxes']) for r in group),negative=sum(not r['boxes'] for r in group),boxes=sum(len(r['boxes']) for r in group),sequence_groups=len({r['sequence_group'] for r in group}),by_tunnel=dict(Counter(r['tunnel'] for r in group)))
        p=OUT/f'{s}.txt';p.write_text(''.join((ROOT/r['image']).as_posix()+'\n' for r in group),encoding='utf-8');files.append(p)
    # Match the earlier auxiliary sources, without replaying duplicate images.
    old_paths=list(dict.fromkeys(Path(x.strip()) for x in (ROOT/'data/reem_tongji_v1/train.txt').read_text(encoding='utf-8').splitlines() if x.strip()))
    auxiliary=[p for p in old_paths if 'iteration_v2' not in p.parts]
    if len(auxiliary)!=678:raise ValueError('Unexpected auxiliary training count')
    held={r['pixel_sha256'] for r in rows if r['split']!='train'};trainpixels={r['pixel_sha256'] for r in rows if r['split']=='train'}
    for p in auxiliary:
        with Image.open(p) as im:
            im=im.convert('RGB');h=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        if h in held or h in trainpixels:raise ValueError('Auxiliary overlap or duplicate')
        trainpixels.add(h)
    listing=OUT/'detector_train.txt';listing.write_text((OUT/'train.txt').read_text(encoding='utf-8')+''.join(p.as_posix()+'\n' for p in auxiliary),encoding='utf-8');files.append(listing)
    for name,train in [('detector',listing),('target_only',OUT/'train.txt')]:
        p=OUT/f'{name}.yaml';p.write_text(yaml.safe_dump(dict(path=OUT.as_posix(),train=train.as_posix(),val=(OUT/'val.txt').as_posix(),test=(OUT/'test.txt').as_posix(),names={0:'crack'}),sort_keys=False),encoding='utf-8');files.append(p)
    record=dict(created_at=datetime.now().isoformat(),status='frozen',assignment_seed=seed,metadata_balance_score=score,target_ratios=[.6,.2,.2],counts=counts,
        detector_training=dict(TACK=counts['train']['images'],LinkCrack=580,Tongji=98,total_unique=counts['train']['images']+678),scorer_training_images=counts['train']['images'],
        group_rule='Eight consecutive sorted numeric frame IDs per tunnel, across cameras and crops. Merge groups sharing identical RGB pixels.',
        limitation='Adjacent sequence groups may remain visually correlated; historical TACK data have been examined before. This is a new grouped repartition, not a newly collected independent test.',
        excluded_existing=old['excluded'],source='TACK local audited mask-derived crack bounding boxes; auxiliary LinkCrack and Tongji existing training images.',
        source_manifest_sha256=file_sha256(ROOT/'reports/iteration_v2/data.json'),rows=rows,
        files=[dict(path=p.relative_to(ROOT).as_posix(),sha256=file_sha256(p)) for p in files])
    atomic_json(existing,record);print(json.dumps({k:record[k] for k in ['counts','detector_training','assignment_seed']},indent=2),flush=True)
    return record

if __name__=='__main__':prepare()
