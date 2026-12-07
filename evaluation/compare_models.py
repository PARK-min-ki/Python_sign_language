import json,shutil
from pathlib import Path
import numpy as np
from ksl.common import read_json,write_json
from evaluate import csv_file
from plots import configure


def compare(reference,current,out):
    reference,current,out=map(Path,(reference,current,out));out.mkdir(parents=True,exist_ok=False)
    a,b=read_json(reference/'summary.json'),read_json(current/'summary.json')
    if a['dataset_sha256']!=b['dataset_sha256'] or a['input_mode']!=b['input_mode']:raise ValueError('동일한 사진·정답·입력 방식으로 평가한 결과만 비교합니다.')
    if a.get('detector_sha256')!=b.get('detector_sha256'):raise ValueError('검출 모델이 다릅니다.')
    def records(p):return {r['id']:r for r in (json.loads(s) for s in (p/'predictions.jsonl').read_text().splitlines() if s)}
    old,new=records(reference),records(current)
    if old.keys()!=new.keys():raise ValueError('평가 사진 ID가 다릅니다.')
    source={r['id']:r for r in (json.loads(s) for s in (current/'input_manifest.jsonl').read_text().splitlines())}
    pairs=[]
    for key,r in new.items():
        before=old[key]
        status='fixed' if not before['correct'] and r['correct'] else ('regressed' if before['correct'] and not r['correct'] else ('both_correct' if r['correct'] else 'both_wrong'))
        item=dict(id=key,original_file=r['original_file'],true_name=r['true_name'],previous_prediction=before['predicted_name'],current_prediction=r['predicted_name'],
            previous_score=before['score'],current_score=r['score'],previous_correct=before['correct'],current_correct=r['correct'],change=status)
        pairs.append(item)
        if status in ('fixed','regressed'):
            folder=out/status;folder.mkdir(exist_ok=True)
            path=folder/(key+source[key]['original_suffix']);shutil.copy2(source[key]['source'],path);write_json(folder/(key+'.json'),item)
    previous={r['name']:r for r in a['classifier']['per_class']};changes=[]
    for row in b['classifier']['per_class']:
        if not row['support']:continue
        first=previous[row['name']]
        changes.append(dict(name=row['name'],support=row['support'],previous_errors=first['wrong'],current_errors=row['wrong'],errors_reduced=first['wrong']-row['wrong'],
            previous_recall=first['recall'],current_recall=row['recall'],recall_change_percentage_points=(row['recall']-first['recall'])*100))
    csv_file(out/'image_changes.csv',pairs);csv_file(out/'class_changes.csv',changes)
    summary=dict(samples=len(pairs),previous_accuracy=a['classifier']['accuracy'],current_accuracy=b['classifier']['accuracy'],
        accuracy_change_percentage_points=(b['classifier']['accuracy']-a['classifier']['accuracy'])*100,
        fixed=sum(r['change']=='fixed' for r in pairs),regressed=sum(r['change']=='regressed' for r in pairs),
        previous_model_sha256=a['model_sha256'],current_model_sha256=b['model_sha256'],dataset_sha256=a['dataset_sha256'],
        note='같은 사진의 Top-1 분류 비교입니다. fixed/regressed는 원인 증명이 아니며, 학습/검증 중복 여부는 각 평가 summary를 확인하세요.')
    write_json(out/'comparison_summary.json',summary)
    configure();import matplotlib.pyplot as plt
    y=np.arange(len(changes));fig,ax=plt.subplots(figsize=(10,max(4,len(changes)*.42)))
    ax.barh(y-.17,[r['previous_recall'] for r in changes],.32,label='이전 모델',color='#94a3b8');ax.barh(y+.17,[r['current_recall'] for r in changes],.32,label='현재 모델',color='#2563eb')
    ax.set_yticks(y,[r['name'] for r in changes]);ax.invert_yaxis();ax.set_xlim(0,1.04);ax.set_title('같은 시험 사진 · 자모별 맞힌 비율');ax.set_xlabel('Recall');ax.legend();fig.tight_layout();fig.savefig(out/'class_recall_comparison.png',dpi=150);plt.close(fig)
    return summary

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--current',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(json.dumps(compare(a.reference,a.current,a.out),ensure_ascii=False,indent=2),flush=True)
