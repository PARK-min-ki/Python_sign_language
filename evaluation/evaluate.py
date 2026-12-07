"""Standalone evaluation only: labelled images -> predictions, error copies, graphs."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from inputs import read_inputs,file_sha
from predictor import RGBPredictor
from eval_metrics import metrics,MISS
from error_files import save_error
from ksl.common import read_json,write_json,crop_rgb,xyxy,iou
from ksl.observability import event,thumbnail


def csv_file(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def overlap_info(model,rows):
    path=Path(model).parent/'training_data_provenance.json'
    if not path.is_file():return dict(status='unknown',message='학습 이미지 해시 기록이 없어 독립성 미확인'),{r['id']:'unknown' for r in rows}
    provenance=read_json(path)
    sets={s:set(provenance.get('sha256_pixels',{}).get(s,[])) for s in ('train','val','test')}
    if not sets['train'] and not sets['val']:return dict(status='unknown',message='학습/검증 이미지 해시가 비어 있어 독립성 미확인'),{r['id']:'unknown' for r in rows}
    labels={r['id']:'+'.join(s for s in sets if r['sha256_pixels'] in sets[s]) or 'unseen_pixels' for r in rows}
    counts={s:sum(s in labels[r['id']].split('+') for r in rows) for s in sets}
    status='training_overlap' if counts['train'] or counts['val'] else 'pixel_disjoint'
    return dict(status=status,counts=counts,message=('학습/검증과 겹친 사진이 있습니다. 이 결과는 독립 시험 정확도가 아닙니다.' if status=='training_overlap' else '학습/검증과 동일 픽셀은 없습니다. 별도 촬영 세션임을 보장하지는 않습니다.')),labels


def outcome(scores,names,threshold,margin):
    if scores is None:return dict(predicted_name=MISS,score=None,score_margin=None,accepted=False,decision='보류',top3_text='',top3=[])
    order=np.argsort(scores)[::-1];k=int(order[0]);score=float(scores[k]);difference=score-float(scores[order[1]])
    accepted=score>=threshold and difference>=margin
    top=[dict(name=names[int(i)],score=float(scores[i])) for i in order[:3]]
    return dict(predicted_name=names[k],score=score,score_margin=difference,accepted=bool(accepted),decision=names[k] if accepted else '보류',
        top3_text=' / '.join(f"{x['name']} {x['score']:.3f}" for x in top),top3=top)


def evaluate(data,model,out,detector=None,cropped=False,folder_map=None,class_map=None,threshold=.8,margin=.2,detection_conf=.25,iou_threshold=.5,nms_iou=.45,max_detections=100,save_raw=False):
    model_path=Path(model)/'model.tflite' if Path(model).is_dir() else Path(model)
    if read_json(model_path.parent/'metadata.json').get('mode')=='yolo_detect':
        if cropped or detector:raise ValueError('단일 YOLO 모델은 원본+TXT로 평가합니다. 크롭 옵션과 별도 검출기를 지정하지 마세요.')
        from evaluate_yolo import evaluate_yolo
        return evaluate_yolo(data,model_path,out,folder_map,class_map,threshold,margin,detection_conf,iou_threshold,nms_iou,max_detections,save_raw)
    out=Path(out).resolve()
    if out.exists():raise ValueError('평가 결과는 새 폴더에 저장하세요: '+str(out))
    out.mkdir(parents=True)
    predictor=RGBPredictor(model);names=predictor.names
    if MISS in names:raise ValueError('미검출은 예약된 결과 이름입니다.')
    rows,input_info=read_inputs(data,names,out,folder_map,class_map,cropped,bool(detector))
    mode=input_info['input_mode'];provenance,overlaps=overlap_info(predictor.path,rows)
    locator=None;detector_provenance=None;detector_used=bool(detector) and mode!='cropped'
    if detector_used:
        from ksl.detector import OnnxDetector
        locator=OnnxDetector(detector,threads=2)
        if list(locator.names.values())!=['hand']:raise ValueError('손 위치 검출용 hand 한 클래스 ONNX가 필요합니다.')
        detector_provenance,_=overlap_info(detector,rows)
    elif detector:event('message',stage='입력 안내',message='이미 크롭된 사진이므로 손 검출 평가는 생략합니다.')
    event('message',stage='시험 조건',message=provenance['message'])
    size=int(predictor.meta['image_size']);padding=float(predictor.meta.get('crop_margin',.1))
    predictor.predict(np.zeros((size,size,3),np.uint8)) # Warm-up, not included in per-photo timing.
    records=[];probabilities=[];pipeline_probabilities=[];errors=[];gallery=[];started=time.monotonic()
    from report import card,write_report
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as stream:
        for index,row in enumerate(rows,1):
            with Image.open(row['source']) as opened:image=opened.convert('RGB')
            gt=xyxy(row['bbox'],image.width,image.height) if row['bbox'] is not None else None
            candidates=[];chosen=None;detector_crop=None;detector_scores=None;detector_ms=None;detector_classifier_ms=None
            if locator:
                start=time.perf_counter();candidates=locator.detect(np.asarray(image)[:,:,::-1].copy(),confidence=detection_conf);detector_ms=(time.perf_counter()-start)*1000
                if candidates:
                    chosen=max(candidates,key=lambda x:x['confidence'])
                    detector_crop=crop_rgb(image,chosen['box'],size,padding)
                    start=time.perf_counter();detector_scores=predictor.predict(detector_crop);detector_classifier_ms=(time.perf_counter()-start)*1000
            if mode=='gt_boxes':crop=crop_rgb(image,gt,size,padding)
            elif mode=='cropped':crop=crop_rgb(image,[0,0,image.width,image.height],size,0.)
            else:crop=detector_crop
            if mode=='detector':scores=detector_scores;classifier_ms=detector_classifier_ms
            elif crop is not None:
                start=time.perf_counter();scores=predictor.predict(crop);classifier_ms=(time.perf_counter()-start)*1000
            else:scores=None;classifier_ms=None
            result=outcome(scores,names,threshold,margin)
            result.update(index=index,id=row['id'],original_file=row['original_file'],source_rel=row['source_rel'],true_name=row['name'],
                input_mode=mode,correct=result['predicted_name']==row['name'],classifier_ms=classifier_ms,
                training_overlap=overlaps[row['id']],detector_enabled=detector_used)
            if locator:
                pipe=outcome(detector_scores,names,threshold,margin)
                overlap=float(iou(chosen['box'],gt)) if chosen and gt is not None else None
                pipe_correct=pipe['predicted_name']==row['name'];localized=(overlap>=iou_threshold) if overlap is not None else None
                success=bool(chosen and pipe_correct and (localized if gt is not None else True))
                result.update(detected=bool(chosen),detected_boxes=len(candidates),detector_score=float(chosen['confidence']) if chosen else None,
                    predicted_box=[float(x) for x in chosen['box']] if chosen else None,iou=overlap,
                    pipeline_predicted_name=pipe['predicted_name'],pipeline_score=pipe['score'],pipeline_score_margin=pipe['score_margin'],
                    pipeline_accepted=pipe['accepted'],pipeline_class_correct=pipe_correct,pipeline_correct=success,
                    pipeline_accepted_correct=success and pipe['accepted'],detector_ms=detector_ms,
                    pipeline_ms=detector_ms+(detector_classifier_ms or 0.),localization_evaluated=gt is not None)
                pipeline_probabilities.append(detector_scores if detector_scores is not None else np.full(len(names),np.nan))
                if mode=='gt_boxes' and not success:
                    reason='손 미검출' if not chosen else ('자모 오분류' if not pipe_correct else '자모는 맞지만 손 위치 기준 미달')
                    pipe_record=dict(result,**{k:v for k,v in pipe.items()});pipe_record['reason']=reason
                    pipe_record['correct']=pipe_correct
                    pipe_record['class_scores']={name:float(value) for name,value in zip(names,detector_scores)} if detector_scores is not None else {}
                    errors.append(save_error(out,'pipeline',row,pipe_record,image,detector_crop,gt,chosen['box'] if chosen else None,
                        location_only=bool(chosen and pipe_correct and not localized)))
            result['class_scores']={name:float(value) for name,value in zip(names,scores)} if scores is not None else {}
            result['true_class_score']=float(scores[names.index(row['name'])]) if scores is not None else None
            if not result['correct']:
                copy_record=dict(result,reason='손 미검출' if scores is None else '자모 오분류')
                errors.append(save_error(out,'classifier',row,copy_record,image,crop,gt,chosen['box'] if chosen else None))
            probabilities.append(scores if scores is not None else np.full(len(names),np.nan))
            html=card(result,thumbnail(image,gt,chosen['box'] if chosen else None),thumbnail(Image.fromarray(crop),width=180) if crop is not None else None)
            stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();records.append(result);gallery.append(dict(result,card_html=html))
            event('sample',stage='사진별 평가',current=index,total=len(rows),true_name=row['name'],predicted_name=result['predicted_name'],
                score=result['score'] if result['score'] is not None else 0.,correct=result['correct'],file=row['original_file'],html=html,seconds=time.monotonic()-started)
    report=dict(schema=1,names=names,model=str(predictor.path),model_sha256=file_sha(predictor.path),metadata_sha256=file_sha(predictor.path.parent/'metadata.json'),
        test_samples=len(rows),dataset_sha256=input_info['dataset_sha256'],input_mode=mode,input_summary=input_info,
        classifier=metrics(records,names),classifier_provenance=provenance,detector_enabled=detector_used,detector=str(detector) if detector_used else None,
        detector_provenance=detector_provenance,threshold=threshold,margin=margin,elapsed_seconds=time.monotonic()-started,
        note='정답은 입력 라벨 기준입니다. 오답 여부만 자동 계산하며 원인은 확정하지 않습니다. 점수는 보정된 정답 확률이 아닙니다. 추론 시간은 현재 Colab/실행 CPU 기준이며 Pi FPS가 아닙니다.')
    times=np.asarray([r['classifier_ms'] for r in records if r['classifier_ms'] is not None],dtype=float)
    supported=[r for r in report['classifier']['per_class'] if r['support']]
    report['benchmark']=dict(top1_accuracy=report['classifier']['accuracy'],
        top3_accuracy=sum(any(t['name']==r['true_name'] for t in r['top3']) for r in records)/len(records),
        balanced_accuracy=float(np.mean([r['recall'] for r in supported])),
        macro_f1=report['classifier']['macro_f1'],class_count_tested=len(supported),class_count_model=len(names),
        warmup_excluded=True,timed_samples=len(times),latency_mean_ms=float(np.mean(times)) if len(times) else None,
        latency_p50_ms=float(np.percentile(times,50)) if len(times) else None,
        latency_p95_ms=float(np.percentile(times,95)) if len(times) else None,
        latency_scope='모델 입력 준비 후 predict 호출. 사진 읽기·크롭·결과 저장 제외. Colab CPU 측정, Pi FPS 아님')
    if locator:
        report['detector_sha256']=file_sha(detector)
        report['pipeline']=dict(classification=metrics(records,names,'pipeline_predicted_name','pipeline_accepted','pipeline_score'),
            missed=sum(not r['detected'] for r in records),success_rate=sum(r['pipeline_correct'] for r in records)/len(rows),
            accepted_success_rate=sum(r['pipeline_accepted_correct'] for r in records)/len(rows),
            localization_evaluated=mode=='gt_boxes',iou_threshold=iou_threshold,detection_confidence=detection_conf,
            note='정답 박스가 있으면 IoU와 자모가 모두 맞아야 성공. 박스가 없으면 손 검출+자모만 평가. 미검출은 실패에 포함.')
    write_json(out/'summary.json',report);write_json(out/'model_metadata.json',predictor.meta)
    write_json(out/'benchmark.json',report['benchmark'])
    csv_file(out/'benchmark.csv',[report['benchmark']])
    csv_file(out/'predictions.csv',[{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v) for k,v in r.items()} for r in records])
    csv_file(out/'per_class_metrics.csv',report['classifier']['per_class'])
    csv_file(out/'error_index.csv',errors,['category','true_name','predicted_name','id','original','model_input','review','prediction','original_label'])
    csv_file(out/'confusion_pairs.csv',report['classifier']['top_confusions'],['true','pred','count'])
    csv_file(out/'high_confidence_errors.csv',[{k:r[k] for k in ['id','original_file','true_name','predicted_name','score','true_class_score']} for r in records if not r['correct'] and r['score'] is not None and r['score']>=.85],['id','original_file','true_name','predicted_name','score','true_class_score'])
    for key,prefix in [('classifier',''),('pipeline','pipeline_')]:
        if key=='pipeline' and not locator:continue
        measure=report[key] if key=='classifier' else report[key]['classification']
        with (out/(prefix+'confusion_matrix.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['true / predicted',*measure['confusion_columns']]);writer.writerows([[n,*r] for n,r in zip(names,measure['confusion_matrix'])])
        values=probabilities if key=='classifier' else pipeline_probabilities
        with (out/(prefix+'scores.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['id','true_name',*names]);writer.writerows([[row['id'],row['name'],*[float(x) if np.isfinite(x) else None for x in p]] for row,p in zip(rows,values)])
    np.savez_compressed(out/'scores.npz',names=np.asarray(names),ids=np.asarray([r['id'] for r in rows]),
        probabilities=np.asarray(probabilities),pipeline_probabilities=np.asarray(pipeline_probabilities))
    from plots import make_plots
    event('message',stage='그래프 생성',message='혼동행렬·클래스별 지표·오답 조합·점수 분포')
    plots=make_plots(out,report,records)
    write_report(out,report,gallery,plots)
    event('message',stage='평가 완료',message=f"{len(rows)}장 / 정확도 {report['classifier']['accuracy']:.2%} / {out}")
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--detector',type=Path);p.add_argument('--cropped',action='store_true');p.add_argument('--folder-map',type=Path);p.add_argument('--class-map',type=Path)
    p.add_argument('--threshold',type=float,default=.8);p.add_argument('--margin',type=float,default=.2);p.add_argument('--detection-conf',type=float,default=.25);p.add_argument('--iou-threshold',type=float,default=.5)
    p.add_argument('--nms-iou',type=float,default=.45);p.add_argument('--max-detections',type=int,default=100);p.add_argument('--save-raw',action='store_true')
    a=p.parse_args()
    if a.max_detections<1:p.error('max-detections는 1 이상입니다.')
    if not all(0<=x<=1 for x in (a.threshold,a.margin,a.detection_conf,a.iou_threshold,a.nms_iou)):p.error('임계값은 0~1 범위입니다.')
    evaluate(a.data,a.model,a.out,a.detector,a.cropped,read_json(a.folder_map) if a.folder_map else None,a.class_map,a.threshold,a.margin,a.detection_conf,a.iou_threshold,a.nms_iou,a.max_detections,a.save_raw)
