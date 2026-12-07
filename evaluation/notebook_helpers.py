import html,json,shutil,time,zipfile
from pathlib import Path
from colab_helpers import status_html


def show_result(folder):
    from IPython.display import HTML,display,Image
    import ipywidgets as w
    import pandas as pd
    folder=Path(folder);s=json.loads((folder/'summary.json').read_text());m=s['classifier']
    title={'gt_boxes':'정답 박스로 분류','cropped':'이미 크롭된 사진 분류','detector':'YOLO로 손을 찾아 분류','yolo_detection':'YOLO 단일 모델 · 원본 사진의 자모와 위치'}[s['input_mode']]
    display(HTML(f"<h3>{title}: {m['samples']}장</h3><p>정확도 <b>{m['accuracy']:.2%}</b> · macro-F1 <b>{m['macro_f1']:.3f}</b> · 오답/미검출 {m['wrong']}장</p><p>{html.escape(s['classifier_provenance']['message'])}</p>"))
    if s['detector_enabled']:
        display(HTML(f"<p>검출 연계 성공: {s['pipeline']['success_rate']:.2%} · 손 미검출 {s['pipeline']['missed']}장 · 위치 평가: {s['pipeline']['localization_evaluated']}</p><p>{html.escape(s['detector_provenance']['message'])}</p>"))
    if s.get('label_warnings'):display(pd.DataFrame(s['label_warnings']))
    if s.get('detection_metrics'):display(pd.DataFrame([s['detection_metrics']]).T)
    display(pd.DataFrame(m['per_class']))
    records=json.loads((folder/'gallery.json').read_text())
    options=[('전체','all'),('분류 오답','wrong'),('정답','right'),('점수 0.85 이상 오답','high'),('입력 보류','rejected')]
    if s['detector_enabled']:options.append(('YOLO 연계 실패','pipeline'))
    filtering=w.Dropdown(options=options,description='보기')
    truth=w.Dropdown(options=['정답 전체',*s['names']],description='정답')
    pred=w.Dropdown(options=['예측 전체',*s['names'],'미검출'],description='예측')
    query=w.Text(description='파일명');page=w.IntSlider(value=1,min=1,max=max(1,(len(records)+5)//6),description='페이지');output=w.Output()
    def render(*args):
        f=filtering.value;q=query.value.lower()
        selected=[r for r in records if (not q or q in r['original_file'].lower()) and (truth.value=='정답 전체' or r['true_name']==truth.value) and (pred.value=='예측 전체' or r['predicted_name']==pred.value) and (f=='all' or f=='wrong' and not r['correct'] or f=='right' and r['correct'] or f=='high' and not r['correct'] and r['score'] is not None and r['score']>=.85 or f=='rejected' and not r['accepted'] or f=='pipeline' and r['detector_enabled'] and not r['pipeline_correct'])]
        page.max=max(1,(len(selected)+5)//6)
        with output:
            output.clear_output(wait=True)
            display(HTML('<style>.pictures{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.pictures img{max-width:340px}.pictures .crop{max-width:140px}article{border:1px solid #ccc;padding:12px;margin:10px 0}.scores{display:flex;gap:8px;flex-wrap:wrap}</style>'+f'<p>검색 결과 {len(selected)}장</p>'+''.join(r['card_html'] for r in selected[(page.value-1)*6:page.value*6])))
    for widget in (filtering,truth,pred,query,page):widget.observe(render,names='value')
    display(w.VBox([filtering,w.HBox([truth,pred]),query,page,output]));render()
    table=pd.read_csv(folder/'predictions.csv')
    display(table[['original_file','true_name','predicted_name','score','correct','decision','training_overlap']].head(30))
    return s


def show_graphs(folder):
    from IPython.display import display,Image
    for path in sorted((Path(folder)/'graphs').glob('*.png')):display(Image(filename=str(path),width=950))


def persist(local,destination,zip_path):
    from IPython.display import display,HTML
    local,destination,zip_path=map(Path,(local,destination,zip_path));destination.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in local.rglob('*') if p.is_file());total=sum(p.stat().st_size for p in files);done=0;started=time.monotonic();last=0
    handle=display(HTML('Drive에 결과 저장 중…'),display_id=True)
    for index,p in enumerate(files,1):
        target=destination/p.relative_to(local)
        if target.exists():raise ValueError('이미 저장된 결과 경로입니다. 설정 셀부터 새 실행을 시작하세요: '+str(target))
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target);done+=p.stat().st_size
        if time.monotonic()-last>.3 or index==len(files):
            handle.update(HTML(status_html('Drive에 결과 폴더 저장',done,total,f'{index}/{len(files)} 파일 · {p.name}',time.monotonic()-started)));last=time.monotonic()
    handle=display(HTML('결과 ZIP 생성 중…'),display_id=True);zip_path.parent.mkdir(parents=True,exist_ok=True)
    if zip_path.exists():raise ValueError('기존 ZIP을 덮어쓰지 않습니다.')
    temporary=zip_path.with_suffix('.partial')
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for index,p in enumerate(files,1):
                z.write(p,p.relative_to(local))
                if index%25==0 or index==len(files):handle.update(HTML(status_html('평가 결과 ZIP 생성',index,len(files),p.name,time.monotonic()-started)))
        temporary.replace(zip_path)
    except BaseException:temporary.unlink(missing_ok=True);raise
    return destination,zip_path
