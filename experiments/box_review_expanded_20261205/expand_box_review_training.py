"""Expand scorer fitting to unique existing detector-training images; freeze held-out data."""
from pathlib import Path
import sys, json, hashlib, pickle, math
from collections import Counter
from datetime import datetime
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_crack_box_review import collect, fit, predictions, average_precision, threshold_at_budget
from scripts.run_reem_refinement import torch, read, file_sha256, measure
from scripts.run_reem_context_pair import verify_v3, SEAMS
from scripts.verify_reem_refinement import TEST_SEAM_REVIEW
from scripts.experiment_identity import atomic_json

OUT=ROOT/'runs/box_review_expanded_20261205'

def pixel_hash(path):
    with Image.open(path) as im:
        im=im.convert('RGB')
        return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'result.json').exists() and read(OUT/'result.json').get('status')=='complete':
        print('Already complete:',OUT,flush=True);return
    torch.set_num_threads(2)
    tack,_=verify_v3()
    groups={s:{r['name']:r for r in tack['rows'] if r['split']==s and not r['excluded']}
            for s in ['target_train','target_val','target_test','unseen_tc']}
    old=read(ROOT/'work/FYP-120/experiments/crack_box_review/comparison.json')
    prior=read(ROOT/'work/FYP-120/experiments/crack_box_review/dual_budget_verification.json')
    paths=list(dict.fromkeys(Path(x.strip()) for x in (ROOT/'data/reem_tongji_v1/train.txt').read_text(encoding='utf-8').splitlines() if x.strip()))
    training={};seen={};counts=Counter(); duplicates=[]
    for path in paths:
        origin='TACK' if 'iteration_v2' in path.parts else ('Tongji' if 'reem_tongji_v1' in path.parts else 'LinkCrack')
        label=path.parent.parent/'labels'/f'{path.stem}.txt'
        if not label.is_file():raise ValueError(f'Missing label: {label}')
        with Image.open(path) as im:w,h=im.size
        boxes=[]
        for line in label.read_text().splitlines():
            if not line.strip():continue
            c,x,y,bw,bh=map(float,line.split())
            if c!=0 or not(0<=x<=1 and 0<=y<=1 and 0<bw<=1 and 0<bh<=1):raise ValueError('Invalid box')
            boxes.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        digest=pixel_hash(path)
        if digest in seen:
            duplicates.append(dict(image=str(path),duplicate_of=seen[digest]));continue
        seen[digest]=str(path)
        if path.stem in training:raise ValueError('Duplicate image stem')
        training[path.stem]=dict(name=path.stem,image=path.relative_to(ROOT).as_posix(),label=label.relative_to(ROOT).as_posix(),boxes=boxes,source=origin,pixel_sha256=digest,label_sha256=file_sha256(label))
        counts[origin]+=1
    if not set(groups['target_train']).issubset(training):raise ValueError('Original training images missing')
    held=[r for s in ['target_val','target_test','unseen_tc'] for r in groups[s].values()]
    # Also protect the LinkCrack validation/test images, even though this study evaluates on TACK.
    for split in ['val','test']:
        for value in (ROOT/f'data/processed/{split}.txt').read_text(encoding='utf-8').splitlines():
            if value.strip():held.append(dict(image=value.strip()))
    for i,row in enumerate(held):
        path=ROOT/row['image']
        if pixel_hash(path) in seen:raise ValueError(f'Training / held-out pixel overlap: {path}')
        if i%1000==0:print('AUDIT held-out',i,'/',len(held),flush=True)
    inventory=dict(unique_training_images=len(training),source_counts=dict(counts),
        training_positive=sum(bool(r['boxes']) for r in training.values()),training_negative=sum(not r['boxes'] for r in training.values()),
        training_gt_boxes=sum(len(r['boxes']) for r in training.values()),duplicate_images_removed=duplicates,
        old_training_images=140,validation_images=len(groups['target_val']),test_images=len(groups['target_test']),
        held_out_checked=len(held),pixel_overlap=0,rows=list(training.values()))
    atomic_json(OUT/'training_inventory.json',inventory)
    (OUT/'train_unique.txt').write_text(''.join(str(ROOT/r['image'])+'\n' for r in training.values()),encoding='utf-8')
    protocol=dict(created_at=datetime.now().isoformat(),purpose='Fixed detector, 140-image scorer versus expanded unique mixed-training scorer',
        detector_retrained=False,scorer_features=7,fit_C=.1,seed_checkpoints={s:t['checkpoint'] for s,t in old['experiments'].items()},
        training_inventory_sha256=file_sha256(OUT/'training_inventory.json'),runner_sha256=file_sha256(Path(__file__)),
        threshold_rule='For each scorer, use max of validation negative-image budget and validation seam-image budget thresholds; budgets from original fixed detector.',
        evaluation_rule='Keep all outcomes; do not choose training configuration or thresholds on test outcomes.',
        evaluation_status='Existing TACK test set previously examined; a repeated comparison, not a new untouched test.',
        training_change='Add only pre-existing detector-training images. No reassignment from validation, test or TC.',
        target_fingerprint=tack['fingerprint'])
    atomic_json(OUT/'protocol.json',protocol)
    result=dict(status='running',inventory={k:v for k,v in inventory.items() if k!='rows'},experiments={})
    atomic_json(OUT/'result.json',result)
    seams={r['name'] for r in read(SEAMS)['rows'] if r['clear_seam']}
    test_seams={r['name'] for r in read(TEST_SEAM_REVIEW)['rows'] if r['clear_seam']}
    def cached(seed,split,weights,rows):
        path=OUT/f'predictions_{seed}_{split}.pkl'
        identity=hashlib.sha256(json.dumps(dict(weights=file_sha256(weights),rows=rows),sort_keys=True).encode()).hexdigest()
        if path.exists():
            with path.open('rb') as f:record=pickle.load(f)
            if record['identity']!=identity:raise ValueError('Cache mismatch')
            return record['data']
        print('PREDICT',seed,split,len(rows),flush=True)
        data=collect(weights,rows)
        with path.open('wb') as f:pickle.dump(dict(identity=identity,data=data),f)
        return data
    for seed,trial in old['experiments'].items():
        weights=ROOT/trial['checkpoint']
        if file_sha256(weights)!=trial['weights_sha256']:raise ValueError('Checkpoint mismatch')
        data=cached(seed,'expanded_train',weights,training)
        # Hold the historical 140-image scorer fixed instead of silently refitting the control.
        control=trial['calibration']
        expanded=fit(data,training)
        val=cached(seed,'validation',weights,groups['target_val'])
        entry=dict(checkpoint=trial['checkpoint'],calibrations={'original_140':control,'expanded':expanded},thresholds={},validation={},test={})
        for name,cal in entry['calibrations'].items():
            scored=predictions(val,cal)
            budget=trial['baseline']['operating_point']
            threshold=max(threshold_at_budget(scored,groups['target_val'],budget['negative_fp']),
                threshold_at_budget({k:scored[k] for k in seams},{k:groups['target_val'][k] for k in seams},budget['seam_fp']))
            entry['thresholds'][name]=threshold
            entry['validation'][name]=dict(operating_point=measure(scored,groups['target_val'],seams,threshold),**average_precision(scored,groups['target_val']))
        result['experiments'][seed]=entry
        atomic_json(OUT/'result.json',result)
        test=cached(seed,'test',weights,groups['target_test'])
        for name,cal in [('detector_only',None),*entry['calibrations'].items()]:
            threshold=prior['thresholds'][seed]['baseline'] if name=='detector_only' else entry['thresholds'][name]
            scored=predictions(test,cal)
            entry['test'][name]=dict(operating_point=measure(scored,groups['target_test'],test_seams,threshold),**average_precision(scored,groups['target_test']))
        # Reproduce historical control before interpreting the added-data arm.
        expected=prior['test'][seed]['target_test']['with_box_review']['operating_point']
        for key in ['small_tp','all_tp','negative_fp','seam_fp']:
            if entry['test']['original_140']['operating_point'][key]!=expected[key]:raise ValueError(f'Historical control mismatch: {key}')
        atomic_json(OUT/'result.json',result)
        print('RESULT',seed,json.dumps(entry['test']),flush=True)
    result['status']='complete';atomic_json(OUT/'result.json',result)
    lines=['评分器扩大训练集对照实验','',f"独立训练图片：140 → {len(training)}",f"来源：{dict(counts)}",f"含裂缝图片：{inventory['training_positive']}；无裂缝图片：{inventory['training_negative']}",
        '验证集426张、测试集1898张保持不变；未从中挪图。','本轮训练的是7特征逻辑回归评分器，YOLO检测器权重固定。','训练图像去重，并与验证、测试、TC及LinkCrack留出集核对像素哈希，无完全相同图像交叉。',
        '既有数据划分沿用，像素核对不等于排除了所有视觉近似图像。','当前测试集此前已有评估，本轮为同一测试集上的重复对照。','']
    for seed,entry in result['experiments'].items():
        lines.append('种子 '+seed)
        for name,m in entry['test'].items():
            v=m['operating_point'];lines.append(f"{name}：小框检出{v['small_tp']}，全部检出{v['all_tp']}，无裂缝误报图片{v['negative_fp']}，接缝误报图片{v['seam_fp']}，候选框mAP50–95 {100*m['map50_95']:.3f}%")
        lines.append('')
    lines+=['候选框mAP只比较同一批候选框的评分，不替代整模型标准mAP。','增加训练数据是否有益，以以上各项结果比较为准，不能仅凭数量判断。']
    (OUT/'训练结果说明.txt').write_text('\n'.join(lines),encoding='utf-8')
    print('COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
