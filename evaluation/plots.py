from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


def configure():
    path=Path(__file__).parent/'assets/KSLReport.otf'
    if path.is_file():
        font_manager.fontManager.addfont(str(path));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})


def make_plots(out,summary,records):
    configure();directory=Path(out)/'graphs';directory.mkdir(exist_ok=True);files=[]
    def save(fig,name):
        fig.tight_layout();path=directory/(name+'.png');fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig);files.append(path.relative_to(out).as_posix())
    m=summary['classifier'];n=len(m['confusion_rows']);cm=np.asarray(m['confusion_matrix'])
    for normalized in (False,True):
        values=np.divide(cm,cm.sum(axis=1,keepdims=True),out=np.zeros(cm.shape,float),where=cm.sum(axis=1,keepdims=True)!=0) if normalized else cm
        fig,ax=plt.subplots(figsize=(max(7,cm.shape[1]*.48),max(6,n*.43)))
        im=ax.imshow(values,cmap='Blues',vmin=0,vmax=1 if normalized else max(1,cm.max()))
        ax.set_xticks(range(cm.shape[1]),m['confusion_columns']);ax.set_yticks(range(n),m['confusion_rows'])
        ax.set_xlabel('예측 클래스');ax.set_ylabel('정답 클래스');ax.set_title('혼동행렬 · 정답 클래스 내 비율' if normalized else '혼동행렬 · 사진 수')
        for i in range(n):
            for j in range(cm.shape[1]):
                if cm[i,j]:ax.text(j,i,f'{values[i,j]:.0%}' if normalized else str(cm[i,j]),ha='center',va='center',fontsize=max(6,11-n//10),color='white' if values[i,j]>(.5 if normalized else cm.max()/2) else '#172033')
        fig.colorbar(im,ax=ax,fraction=.045,pad=.03);save(fig,'confusion_normalized' if normalized else 'confusion_counts')
    per=[r for r in m['per_class'] if r['support']];y=np.arange(len(per));labels=[r['name'] for r in per]
    fig,ax=plt.subplots(figsize=(10,max(4,len(per)*.52)))
    for i,(key,color) in enumerate([('precision','#2563eb'),('recall','#16a34a'),('f1','#8b5cf6')]):
        ax.barh(y+(i-1)*.23,[r[key] for r in per],height=.22,label=key,color=color)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,1.03);ax.set_xlabel('0~1');ax.set_title('클래스별 Precision / Recall / F1');ax.legend(loc='lower right');ax.grid(axis='x',alpha=.15);save(fig,'per_class_metrics')
    fig,ax=plt.subplots(figsize=(10,max(4,len(per)*.38)))
    right=np.array([r['correct'] for r in per]);wrong=np.array([r['wrong'] for r in per])
    ax.barh(y,right,label='정답',color='#16a34a');ax.barh(y,wrong,left=right,label='오답 / 미검출',color='#ef4444')
    for i,r in enumerate(per):ax.text(r['support'],i,f"  {r['correct']}/{r['support']}",va='center',fontsize=9)
    ax.set_xlim(0,max(r['support'] for r in per)*1.24);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('사진 수');ax.set_title('클래스별 정답·오답 수');ax.legend();save(fig,'class_correct_wrong')
    pairs=m['top_confusions'][:20];fig,ax=plt.subplots(figsize=(10,max(4,len(pairs)*.36)))
    if pairs:
        ax.barh(range(len(pairs)),[r['count'] for r in pairs],color='#ef4444')
        ax.set_yticks(range(len(pairs)),[f"{r['true']} → {r['pred']}" for r in pairs]);ax.invert_yaxis();ax.set_xlabel('오답 사진 수')
    else:ax.text(.5,.5,'이 시험 세트에서 오답이 없습니다.',ha='center',va='center',transform=ax.transAxes)
    ax.set_title('많이 혼동한 정답 → 예측 조합 · 최대 20개');save(fig,'top_confusions')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for correct,label,color in [(True,'정답','#16a34a'),(False,'오답','#ef4444')]:
        values=[r['score'] for r in records if r['correct']==correct and r['score'] is not None]
        if values:axes[0].hist(values,bins=np.linspace(0,1,21),alpha=.6,label=label,color=color)
    axes[0].set_xlabel('최고 예측 점수');axes[0].set_ylabel('사진 수');axes[0].set_title('정답·오답의 점수 분포');axes[0].axvline(summary['threshold'],ls='--',color='#334155',label='입력 허용 임계값');axes[0].legend()
    times=[r['classifier_ms'] for r in records if r['classifier_ms'] is not None]
    axes[1].hist(times,bins=min(20,max(1,len(times))),color='#2563eb');axes[1].set_xlabel('YOLO invoke 시간 (ms)' if summary.get('model_kind')=='yolo_detect' else '분류 추론 시간 (ms)');axes[1].set_ylabel('사진 수');axes[1].set_title('현재 실행 환경 · Pi 측정 아님');save(fig,'scores_and_latency')
    if summary['detector_enabled']:
        groups={'전체 성공':0,'손 미검출':0,'자모 오분류':0,'자모 정답·위치 오류':0}
        for r in records:
            key='손 미검출' if not r['detected'] else ('자모 오분류' if not r['pipeline_class_correct'] else ('전체 성공' if r['pipeline_correct'] else '자모 정답·위치 오류'))
            groups[key]+=1
        fig,ax=plt.subplots(figsize=(9,4));ax.bar(groups.keys(),groups.values(),color=['#16a34a','#64748b','#ef4444','#f59e0b']);ax.set_title('YOLO 단일 모델 · 자모와 위치' if summary.get('model_kind')=='yolo_detect' else '기존 YOLO → 자모 분류 결과');ax.set_ylabel('사진 수');save(fig,'pipeline_results')
    return files
