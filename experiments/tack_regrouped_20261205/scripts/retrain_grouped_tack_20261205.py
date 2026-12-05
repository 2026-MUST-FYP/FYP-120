"""Paired retraining and scorer evaluation on a frozen regrouped TACK partition."""
from pathlib import Path
import sys,json,time,csv
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.repartition_tack_20261205 import prepare,OUT as DATA
from scripts.run_reem_detail_study import train,preflight,SETTINGS,BASELINE,REPO
from scripts.run_reem_pilot import torch,YOLO
from scripts.run_crack_box_review import collect,fit,predictions,threshold_at_budget,average_precision
from scripts.run_reem_refinement import read,file_sha256,measure
from scripts.run_reem_context_pair import SEAMS
from scripts.verify_reem_refinement import TEST_SEAM_REVIEW
from scripts.experiment_identity import atomic_json

OUT=ROOT/'runs/tack_regrouped_20261205'
SEEDS=(20261205,20261206)
EPOCHS=20
VARIANTS=('original_reem','detail_fusion_reem')

def main():
    OUT.mkdir(exist_ok=True,parents=True);data=prepare()
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    torch.set_num_threads(2)
    settings=dict(SETTINGS,epochs=EPOCHS,workers=0,batch=16,amp=False,plots=False,patience=0,close_mosaic=5)
    protocol=dict(created_at=datetime.now().isoformat(),settings=settings,seeds=SEEDS,variants=VARIANTS,
        data_manifest_sha256=file_sha256(DATA/'manifest.json'),initial_weights=str(BASELINE),initial_weights_sha256=file_sha256(BASELINE),
        initialization='Source-only LinkCrack pretrained YOLO11n. No historical TACK-finetuned checkpoint is used.',
        checkpoint_selection='Highest validation standard box mAP50-95 within 20 epochs, using best.pt for every arm.',
        standard_map='Ultralytics full-model val on test split at confidence 0.001; identical settings across arms.',
        operating_point='Original REEM: conf .25. P2: lowest validation threshold satisfying original negative-image and annotated-seam budgets. Review: lowest validation threshold satisfying P2 validation budgets.',
        review='Seven-feature regularized logistic regression C=.1, trained only on new TACK training images. No additional target oversampling.',
        review_test='Fixed same candidate boxes and positions; change only scoring and selection.',
        scope='Twenty-epoch paired training, two seeds. Keep all four arms and all outcomes. No test-driven variant or threshold selection.',
        prior_exposure=data['limitation'],runner_sha256=file_sha256(Path(__file__)),module_sha256=file_sha256(REPO/'src/reem_detail_fusion.py'))
    frozen=OUT/'protocol.json'
    if frozen.exists():
        old=read(frozen)
        for k in ['settings','data_manifest_sha256','initial_weights_sha256','module_sha256']:
            if old[k]!=protocol[k]:raise ValueError('Protocol changed: '+k)
    else:atomic_json(frozen,protocol)
    result_path=OUT/'result.json'
    result=read(result_path) if result_path.exists() else dict(status='training',data_counts=data['counts'],detector_training=data['detector_training'],experiments={},started_at=datetime.now().isoformat())
    groups={s:{r['name']:r for r in data['rows'] if r['split']==s} for s in ['train','val','test','unseen_tc']}
    seam_names={r['name'] for p in [SEAMS,TEST_SEAM_REVIEW] for r in read(p)['rows'] if r['clear_seam']}
    seams={s:set(rows)&seam_names for s,rows in groups.items()}
    for s in seams:
        if any(groups[s][n]['boxes'] for n in seams[s]):raise ValueError('Annotated negative seam contains crack')
    atomic_json(result_path,result)
    def evaluate_native(checkpoint,seed,variant):
        report=OUT/f'seed_{seed}'/f'{variant}_standard_test.json'
        if report.exists():return read(report)
        model=YOLO(str(checkpoint))
        metrics=model.val(data=str(DATA/'detector.yaml'),split='test',imgsz=512,batch=16,workers=0,device=0,
            conf=.001,iou=.5,max_det=300,plots=False,verbose=False,project=str(OUT/f'seed_{seed}'),name=variant+'_test',exist_ok=False)
        values=dict(map50=float(metrics.box.map50),map50_95=float(metrics.box.map),weights_sha256=file_sha256(checkpoint))
        atomic_json(report,values);return values
    for seed in SEEDS:
        folder=OUT/f'seed_{seed}';folder.mkdir(exist_ok=True)
        entry=result['experiments'].setdefault(str(seed),dict(detectors={}))
        preflight(seed,'detail_fusion_reem')
        for variant in VARIANTS:
            trial=folder/variant;complete=trial/'training_complete.json'
            if not complete.exists():
                if trial.exists():raise ValueError(f'Incomplete training requires explicit recovery: {trial}')
                print('START_TRAIN',seed,variant,datetime.now().isoformat(),flush=True)
                start=time.monotonic();last,_,_=train(folder,settings,seed,variant,DATA/'detector.yaml')
                best=trial/'weights/best.pt'
                if not best.exists():raise ValueError('Missing validation-selected checkpoint')
                with (trial/'results.csv').open(encoding='utf-8') as f:history=list(csv.DictReader(f))
                record=dict(checkpoint=best.relative_to(ROOT).as_posix(),weights_sha256=file_sha256(best),epochs=len(history),elapsed_seconds=time.monotonic()-start,
                    best_epoch_by_validation=max(range(len(history)),key=lambda i:float(history[i]['metrics/mAP50-95(B)'].strip()))+1)
                atomic_json(complete,record)
            entry['detectors'][variant]=read(complete)
            atomic_json(result_path,result)
            print('TRAIN_COMPLETE',seed,variant,entry['detectors'][variant],flush=True)
    result['status']='evaluation';atomic_json(result_path,result)
    for seed in SEEDS:
        entry=result['experiments'][str(seed)];folder=OUT/f'seed_{seed}'
        valdata={};testdata={}
        for variant in VARIANTS:
            weights=ROOT/entry['detectors'][variant]['checkpoint']
            if file_sha256(weights)!=entry['detectors'][variant]['weights_sha256']:raise ValueError('Model changed')
            entry['detectors'][variant]['standard_test']=evaluate_native(weights,seed,variant)
            print('COLLECT',seed,variant,'validation',flush=True);valdata[variant]=collect(weights,groups['val'])
            print('COLLECT',seed,variant,'test',flush=True);testdata[variant]=collect(weights,groups['test'])
            atomic_json(result_path,result)
        original_val=predictions(valdata['original_reem'])
        budget=measure(original_val,groups['val'],seams['val'],.25)
        def threshold(scored,negative_budget,seam_budget):
            caps=[threshold_at_budget(scored,groups['val'],negative_budget)]
            if seams['val']:caps.append(threshold_at_budget({n:scored[n] for n in seams['val']},{n:groups['val'][n] for n in seams['val']},seam_budget))
            return max(.05 if scored is p2val else 0.,*caps)
        p2val=predictions(valdata['detail_fusion_reem'])
        p2threshold=threshold(p2val,budget['negative_fp'],budget['seam_fp'])
        p2budget=measure(p2val,groups['val'],seams['val'],p2threshold)
        weights=ROOT/entry['detectors']['detail_fusion_reem']['checkpoint']
        print('FIT_SCORER',seed,len(groups['train']),flush=True)
        training=collect(weights,groups['train']);calibration=fit(training,groups['train'])
        calibration['images_with_candidates']=sum(bool(v[0]) for v in training.values())
        reviewval=predictions(valdata['detail_fusion_reem'],calibration)
        reviewthreshold=threshold(reviewval,p2budget['negative_fp'],p2budget['seam_fp'])
        entry['review']=dict(calibration=calibration,threshold=reviewthreshold)
        entry['thresholds']=dict(original_reem=.25,detail_fusion_reem=p2threshold,box_review=reviewthreshold)
        entry['validation_operating_points']=dict(original_reem=budget,detail_fusion_reem=p2budget,box_review=measure(reviewval,groups['val'],seams['val'],reviewthreshold))
        entry['test_operating_points']={}
        for name,scored,th in [('original_reem',predictions(testdata['original_reem']),.25),('detail_fusion_reem',predictions(testdata['detail_fusion_reem']),p2threshold),('box_review',predictions(testdata['detail_fusion_reem'],calibration),reviewthreshold)]:
            entry['test_operating_points'][name]=measure(scored,groups['test'],seams['test'],th)
        entry['fixed_025_test']={variant:measure(predictions(testdata[variant]),groups['test'],seams['test'],.25) for variant in VARIANTS}
        entry['candidate_only_map']={name:average_precision(predictions(testdata['detail_fusion_reem'],cal),groups['test']) for name,cal in [('before_review',None),('after_review',calibration)]}
        atomic_json(result_path,result)
        print('EVALUATED',seed,json.dumps(entry['test_operating_points']),flush=True)
    result.update(status='complete',finished_at=datetime.now().isoformat(),test_seam_images=len(seams['test']),validation_seam_images=len(seams['val']))
    atomic_json(result_path,result)
    export(result,data)
    print('COMPLETE',OUT,flush=True)

def export(result,data):
    import shutil
    dest=ROOT/'outputs/TACK重新划分与训练_20261205';dest.mkdir(exist_ok=True,parents=True)
    for source in [DATA/'manifest.json',OUT/'protocol.json',OUT/'result.json',DATA/'train.txt',DATA/'val.txt',DATA/'test.txt',DATA/'detector_train.txt',DATA/'detector.yaml']:
        shutil.copy2(source,dest/source.name)
    lines=['TACK重新划分与训练结果','', '数据来源：TACK隧道图像，现有语义掩膜转换为裂缝框；辅助训练为LinkCrack与上海地铁裂缝数据。',
        '同一隧道连续8个帧编号、各摄像头及裁剪图放入同组；像素相同图像所属分组合并。按图片、含裂缝图片和框数量平衡约60/20/20。']
    for split,counts in data['counts'].items():lines.append(f"{split}：{counts['images']}张，其中含裂缝{counts['positive']}张，无裂缝{counts['negative']}张，裂缝框{counts['boxes']}个。")
    lines += [f"检测器训练独立图片合计{data['detector_training']['total_unique']}张（TACK {data['counts']['train']['images']} + LinkCrack 580 + 上海地铁98）。",f"评分器只使用新TACK训练划分的{data['counts']['train']['images']}张图。",
        '原版REEM与P2细节改版各训练20轮、两个随机种子；同一初始权重，同一数据。按验证mAP选择最佳轮次。',
        '标准检测mAP为整模型在新测试集上的指标；候选框评分mAP另存，二者不能混用。','']
    for seed,entry in result['experiments'].items():
        lines.append('种子 '+seed)
        for variant,item in entry['detectors'].items():
            m=item['standard_test'];lines.append(f"{variant}：整模型mAP50–95 {m['map50_95']*100:.3f}%，mAP50 {m['map50']*100:.3f}%，验证选择第{item['best_epoch_by_validation']}轮。")
        for name,m in entry['test_operating_points'].items():lines.append(f"{name}：小框检出{m['small_tp']}，总检出{m['all_tp']}，无裂缝误报图片{m['negative_fp']}，接缝误报图片{m['seam_fp']}。")
        lines.append('')
    lines += [f"新测试集中，已人工核查的无裂缝接缝图有{result['test_seam_images']}张。误报按图片统计。",'小框定义沿用原实验：原图框短边小于64/3像素；IoU 0.50匹配。',
        '新旧划分不同，不能将旧的1898张测试结果与本轮结果拼接，也不能把数值差异全部归因于模块。',
        '这是既有数据的重新分组实验；不属于新采集、从未看过的外部测试。相邻序列组仍可能相关。']
    (dest/'答辩数据与训练结果说明.txt').write_text('\n'.join(lines),encoding='utf-8')
    english=['Dataset and experiment update',f"TACK train / validation / test: {data['counts']['train']['images']} / {data['counts']['val']['images']} / {data['counts']['test']['images']} images.",
        f"Detector training: {data['detector_training']['total_unique']} unique images, including 580 LinkCrack and 98 Tongji images.",
        f"The box scorer uses {data['counts']['train']['images']} TACK training images. Thresholds use validation images only.",
        'Eight consecutive frame IDs from the same tunnel, including all cameras and crops, stay in one group. Identical-pixel groups are merged.',
        'Original REEM and the P2 detail model: 20 epochs per seed, two seeds, identical initialization and training data. Best checkpoints are selected by validation mAP.',
        'This is a grouped repartition of previously examined data, not a newly collected external test set.']
    (dest/'English_Data_Update.txt').write_text('\n'.join(english),encoding='utf-8')

if __name__=='__main__':main()
