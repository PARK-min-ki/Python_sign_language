"""Evaluate one-box labelled images against a single 31-class YOLO TFLite detector."""
import json,time
from pathlib import Path
import numpy as np
from PIL import Image
from inputs import read_inputs,file_sha
from evaluate import csv_file,outcome,overlap_info
from eval_metrics import metrics
from error_files import save_error
from ksl.common import write_json,xyxy,iou
from ksl.observability import event,thumbnail
from yolo_lite import YoloLite


def evaluate_yolo(data,model,out,folder_map=None,class_map=None,threshold=.8,margin=.2,
                  detection_conf=.25,iou_threshold=.5,nms_iou=.45,max_detections=100,save_raw=False):
    out=Path(out).resolve()
    if out.exists():raise ValueError('평가 결과는 새 폴더에 저장하세요.')
    out.mkdir(parents=True);predictor=YoloLite(model);names=predictor.names
    rows,input_info=read_inputs(data,names,out,folder_map,class_map,False,False)
    if input_info['input_mode']!='gt_boxes':raise ValueError('YOLO 평가에는 원본 사진과 정답 박스 TXT가 필요합니다.')
    provenance,overlaps=overlap_info(predictor.path,rows)
    predictor.predict(np.zeros((predictor.size,predictor.size,3),np.uint8),detection_conf,nms_iou,max_detections)
    records=[];probabilities=[];errors=[];gallery=[];all_boxes=[];started=time.monotonic()
    from report import card,write_report
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as stream:
        for index,row in enumerate(rows,1):
            with Image.open(row['source']) as opened:image=opened.convert('RGB')
            gt=xyxy(row['bbox'],image.width,image.height)
            detections,debug,model_input,raw=predictor.predict(np.asarray(image),detection_conf,nms_iou,max_detections)
            chosen=detections[0] if detections else None # Independent of ground truth.
            scores=np.asarray(chosen['class_scores']) if chosen else None
            result=outcome(scores,names,threshold,margin)
            overlap=float(iou(chosen['box'],gt)) if chosen else None
            class_correct=result['predicted_name']==row['name'];localized=overlap is not None and overlap>=iou_threshold
            success=bool(class_correct and localized)
            reason='손 미검출' if not chosen else ('자모 오분류' if not class_correct else ('자모 정답·위치 오류' if not localized else '성공'))
            # One GT per image: any correctly classified matching box may count as one TP.
            box_overlaps=[float(iou(d['box'],gt)) for d in detections]
            tp=int(any(d['name']==row['name'] and ov>=iou_threshold for d,ov in zip(detections,box_overlaps)))
            location_any=any(ov>=iou_threshold for ov in box_overlaps)
            result.update(index=index,id=row['id'],original_file=row['original_file'],source_rel=row['source_rel'],
                true_name=row['name'],input_mode='yolo_detection',correct=class_correct,
                classifier_ms=debug['inference_ms'],inference_ms=debug['inference_ms'],training_overlap=overlaps[row['id']],
                detector_enabled=True,detected=bool(chosen),detected_boxes=len(detections),
                detector_score=chosen['confidence'] if chosen else None,predicted_box=chosen['box'] if chosen else None,iou=overlap,
                pipeline_predicted_name=result['predicted_name'],pipeline_score=result['score'],pipeline_score_margin=result['score_margin'],
                pipeline_accepted=result['accepted'],pipeline_class_correct=class_correct,pipeline_correct=success,
                pipeline_accepted_correct=success and result['accepted'],pipeline_ms=debug['inference_ms'],
                localization_evaluated=True,reason=reason,location_any_class=location_any,
                detection_tp=tp,detection_fp=len(detections)-tp,detection_fn=1-tp,raw_max_score=debug['raw_max_score'],
                raw_best_name=debug['raw_best_name'],candidates_above_threshold=debug['candidates_above_threshold'],
                class_scores={n:float(v) for n,v in zip(names,scores)} if scores is not None else {},
                true_class_score=float(scores[names.index(row['name'])]) if scores is not None else None,detections=detections)
            if save_raw:
                directory=out/'raw_outputs';directory.mkdir(exist_ok=True)
                np.savez_compressed(directory/(row['id']+'.npz'),output=raw)
                result['raw_output_file']='raw_outputs/'+row['id']+'.npz'
            if not success:errors.append(save_error(out,'yolo',row,result,image,model_input,gt,chosen['box'] if chosen else None,
                                                     location_only=bool(chosen and class_correct and not localized)))
            for rank,(d,ov) in enumerate(zip(detections,box_overlaps),1):
                all_boxes.append(dict(id=row['id'],original_file=row['original_file'],true_name=row['name'],rank=rank,
                    predicted_name=d['name'],confidence=d['confidence'],iou=ov,box=json.dumps(d['box']),
                    candidate_index=d['candidate_index'],**{f'score_{n}':v for n,v in zip(names,d['class_scores'])}))
            probabilities.append(scores if scores is not None else np.full(len(names),np.nan))
            html=card(result,thumbnail(image,gt,chosen['box'] if chosen else None),thumbnail(Image.fromarray(model_input),width=180))
            stream.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            records.append(result);gallery.append(dict(result,card_html=html))
            event('sample',stage='YOLO 사진별 자모·위치 평가',current=index,total=len(rows),true_name=row['name'],
                  predicted_name=result['predicted_name'],score=result['score'] or 0.,correct=success,file=row['original_file'],
                  html=html,seconds=time.monotonic()-started)
    measure=metrics(records,names);times=np.asarray([r['inference_ms'] for r in records]);supported=[r for r in measure['per_class'] if r['support']]
    tp=sum(r['detection_tp'] for r in records);fp=sum(r['detection_fp'] for r in records);fn=sum(r['detection_fn'] for r in records)
    end_to_end=sum(r['pipeline_correct'] for r in records)/len(records)
    detector_metrics=dict(confidence=detection_conf,iou_threshold=iou_threshold,nms_iou=nms_iou,max_detections=max_detections,
        precision_at_threshold=tp/(tp+fp) if tp+fp else None,recall_at_threshold=tp/(tp+fn),tp=tp,fp=fp,fn=fn,
        top_prediction_success_rate=end_to_end,top_prediction_class_accuracy=measure['accuracy'],
        any_class_box_recall=sum(r['location_any_class'] for r in records)/len(records),
        missed_images=sum(not r['detected'] for r in records),
        note='사진마다 정답 박스 1개. 검출 P/R은 모든 NMS 결과에서 클래스·IoU가 맞는 한 박스까지 TP로 매칭; 나머지는 FP. mAP가 아닙니다.')
    benchmark=dict(model_kind='yolo_detect',top1_accuracy=measure['accuracy'],
        top3_accuracy=sum(any(t['name']==r['true_name'] for t in r['top3']) for r in records)/len(records),
        balanced_accuracy=float(np.mean([r['recall'] for r in supported])),macro_f1=measure['macro_f1'],
        class_count_tested=len(supported),class_count_model=len(names),end_to_end_success_rate=end_to_end,
        detection_precision_at_threshold=detector_metrics['precision_at_threshold'],detection_recall_at_threshold=detector_metrics['recall_at_threshold'],
        missed_images=detector_metrics['missed_images'],detection_confidence=detection_conf,iou_threshold=iou_threshold,
        warmup_excluded=True,timed_samples=len(times),latency_mean_ms=float(times.mean()),latency_p50_ms=float(np.percentile(times,50)),
        latency_p95_ms=float(np.percentile(times,95)),latency_scope='TFLite invoke만 측정. letterbox·NMS·사진 읽기·저장 제외. 현재 CPU 기준, Pi FPS 아님')
    summary=dict(schema=2,names=names,model=str(predictor.path),model_kind='yolo_detect',model_sha256=file_sha(predictor.path),
        metadata_sha256=file_sha(predictor.path.parent/'metadata.json'),test_samples=len(rows),dataset_sha256=input_info['dataset_sha256'],
        input_mode='yolo_detection',input_summary=input_info,classifier=measure,classifier_provenance=provenance,
        detector_enabled=True,detector=str(predictor.path),detector_provenance=dict(message='31자모 YOLO 단일 모델. 정답 박스로 입력을 자르지 않았습니다.'),
        threshold=threshold,margin=margin,elapsed_seconds=time.monotonic()-started,benchmark=benchmark,detection_metrics=detector_metrics,
        pipeline=dict(classification=measure,missed=detector_metrics['missed_images'],success_rate=end_to_end,
            accepted_success_rate=sum(r['pipeline_accepted_correct'] for r in records)/len(records),localization_evaluated=True,
            iou_threshold=iou_threshold,detection_confidence=detection_conf),label_warnings=predictor.meta.get('label_warnings',[]),
        note='원본 전체 입력 → YOLO → NMS → 최고 점수 박스의 자모를 평가. Top-1/Top-3는 그 박스의 클래스 점수 기준이며 미검출도 분모에 포함. 전체 성공은 최고 점수 박스의 IoU와 자모가 모두 맞아야 함. 검출 임계값을 바꾸면 정확도도 변함. sigmoid 점수에 softmax를 다시 적용하지 않음. 분류기 GT crop 정확도와 직접 동등 비교하지 마세요.')
    write_json(out/'summary.json',summary);write_json(out/'model_metadata.json',predictor.meta)
    write_json(out/'benchmark.json',benchmark);csv_file(out/'benchmark.csv',[benchmark])
    write_json(out/'detection_metrics.json',detector_metrics);csv_file(out/'detection_metrics.csv',[detector_metrics])
    csv_file(out/'detections.csv',all_boxes,['id','original_file','true_name','rank','predicted_name','confidence','iou','box','candidate_index',*[f'score_{n}' for n in names]])
    csv_file(out/'predictions.csv',[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in records])
    csv_file(out/'per_class_metrics.csv',measure['per_class'])
    csv_file(out/'error_index.csv',errors,['category','true_name','predicted_name','id','original','model_input','review','prediction','original_label'])
    csv_file(out/'confusion_pairs.csv',measure['top_confusions'],['true','pred','count'])
    cols=['id','original_file','true_name','predicted_name','score','true_class_score','reason']
    csv_file(out/'high_confidence_errors.csv',[{k:r[k] for k in cols} for r in records if not r['pipeline_correct'] and r['score'] is not None and r['score']>=.85],cols)
    import csv
    with (out/'confusion_matrix.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['true / predicted',*measure['confusion_columns']]);w.writerows([[n,*r] for n,r in zip(names,measure['confusion_matrix'])])
    with (out/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','true_name',*names]);w.writerows([[r['id'],r['name'],*[float(x) if np.isfinite(x) else None for x in p]] for r,p in zip(rows,probabilities)])
    np.savez_compressed(out/'scores.npz',names=np.asarray(names),ids=np.asarray([r['id'] for r in rows]),probabilities=np.asarray(probabilities))
    per_failure=[]
    for name in names:
        subset=[r for r in records if r['true_name']==name]
        per_failure.append(dict(name=name,support=len(subset),success=sum(r['pipeline_correct'] for r in subset),
            missed=sum(not r['detected'] for r in subset),wrong_class=sum(r['detected'] and not r['correct'] for r in subset),
            wrong_location=sum(r['detected'] and r['correct'] and not r['pipeline_correct'] for r in subset)))
    csv_file(out/'per_class_failures.csv',per_failure)
    from plots import make_plots
    event('message',stage='그래프 생성',message='자모 혼동행렬·클래스별 성능·미검출/위치 오류')
    plots=make_plots(out,summary,records);write_report(out,summary,gallery,plots)
    event('message',stage='YOLO 평가 완료',message=f"{len(rows)}장 / 자모 Top-1 {measure['accuracy']:.2%} / 자모+위치 {end_to_end:.2%}")
    return summary
