import numpy as np
MISS='미검출'


def metrics(records,names,pred_key='predicted_name',accepted_key='accepted',score_key='score'):
    columns=names+([MISS] if any(r.get(pred_key)==MISS for r in records) else [])
    cm=np.zeros((len(names),len(columns)),int)
    lookup={name:i for i,name in enumerate(names)}
    for r in records:cm[lookup[r['true_name']],columns.index(r[pred_key])]+=1
    per=[]
    for i,name in enumerate(names):
        tp=int(cm[i,i]);support=int(cm[i].sum());predictions=int(cm[:,i].sum())
        precision=tp/predictions if predictions else 0.
        recall=tp/support if support else None
        f1=2*precision*recall/(precision+recall) if support and precision+recall else (0. if support else None)
        per.append(dict(name=name,support=support,correct=tp,wrong=support-tp,predicted_count=predictions,
            precision=precision,recall=recall,f1=f1))
    accepted=[r for r in records if r.get(accepted_key,False)]
    top=[dict(true=names[i],pred=columns[j],count=int(cm[i,j])) for i in range(len(names)) for j in range(len(columns)) if names[i]!=columns[j] and cm[i,j]]
    top.sort(key=lambda x:(-x['count'],x['true'],x['pred']))
    chosen=[r for r in per if r['support']]
    correct=sum(r[pred_key]==r['true_name'] for r in records)
    return dict(samples=len(records),correct=correct,wrong=len(records)-correct,accuracy=correct/len(records),
        macro_f1=float(np.mean([r['f1'] for r in chosen])),macro_f1_scope='시험 사진이 있는 정답 클래스만 동일 비중으로 평균',
        coverage=len(accepted)/len(records),accepted_accuracy=sum(r[pred_key]==r['true_name'] for r in accepted)/len(accepted) if accepted else None,
        per_class=per,confusion_rows=names,confusion_columns=columns,confusion_matrix=cm.tolist(),top_confusions=top)
