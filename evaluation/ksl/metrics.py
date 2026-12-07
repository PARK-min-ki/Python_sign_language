import numpy as np


def classification_report(labels, probabilities, names, threshold=.80, margin=.20):
    y=np.asarray(labels,dtype=int); p=np.asarray(probabilities)
    pred=np.argmax(p,axis=1); n=len(names)
    cm=np.zeros((n,n),int)
    for a,b in zip(y,pred): cm[a,b]+=1
    per=[]
    for i,name in enumerate(names):
        tp=int(cm[i,i]); support=int(cm[i].sum()); chosen=int(cm[:,i].sum())
        recall=tp/support if support else 0.; precision=tp/chosen if chosen else 0.
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        per.append({'name':name,'support':support,'precision':precision,'recall':recall,'f1':f1})
    sorted_p=np.sort(p,axis=1)
    accepted=(sorted_p[:,-1]>=threshold)&((sorted_p[:,-1]-sorted_p[:,-2])>=margin)
    confused=sorted([(int(cm[i,j]),names[i],names[j]) for i in range(n) for j in range(n) if i!=j and cm[i,j]],reverse=True)
    return {'samples':len(y),'accuracy':float(np.mean(y==pred)),
            'macro_f1':float(np.mean([r['f1'] for r in per])),
            'coverage':float(np.mean(accepted)),
            'accepted_accuracy':float(np.mean(y[accepted]==pred[accepted])) if accepted.any() else None,
            'threshold':threshold,'margin':margin,'per_class':per,
            'confusion_matrix_rows_true_columns_pred':cm.tolist(),
            'top_confusions':[{'count':c,'true':a,'pred':b} for c,a,b in confused[:20]],
            'note':'ROI classification only. Detector misses, unknown gestures, and text input errors need live evaluation.'}
